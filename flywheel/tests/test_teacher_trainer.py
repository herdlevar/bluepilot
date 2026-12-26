"""Unit tests for flywheel/teacher_trainer.py (Teacher QA, YOLO dataset export, 4-gate promotion, hot-push/rollback)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np

from bluepilot.selfdrive.anticipate.model_tools import COMMA4_STAGE1_INPUT_HW, compute_sha256, verify_manifest
from flywheel.config import FlywheelConfig
from flywheel.gpu_lock import GpuBusyError, NightOwlWindowError, PoliteGpuGuard
from flywheel.storage import FlywheelDB, ensure_directories
from flywheel.teacher_trainer import (
  DatasetExportResult,
  STOP_AND_RED_CLASSES,
  _default_ultralytics_student_train,
  box_norm_to_yolo_line,
  crop_image_to_horizon_roi,
  evaluate_golden_wa_onnx,
  evaluate_promotion_decision,
  export_approved_dataset,
  filter_vehicle_rear_proposal,
  hot_push_model,
  is_ego_hood_box,
  normalize_box_dict,
  oversample_rare_train_split,
  probe_device_voltage_v,
  remap_box_to_horizon_crop,
  rollback_model,
  run_night_owl_cycle,
  run_teacher_pass,
  sanitize_review_proposals,
  train_and_evaluate_student,
)


def _write_dummy_png(path: Path, color: tuple[int, int, int] = (80, 90, 100)) -> Path:
  """Write a tiny valid RGB PNG (via Pillow if installed, else minimal bytes)."""
  path.parent.mkdir(parents=True, exist_ok=True)
  try:
    from PIL import Image  # type: ignore[import-not-found]
    arr = np.full((32, 64, 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path)
  except ImportError:
    path.write_bytes(b"\x89PNG\r\n\x1a\nDUMMY")
  return path


def _make_test_cfg(root: Path, **overrides: object) -> FlywheelConfig:
  kwargs: dict[str, object] = {
    "hot_root": root / "hot",
    "cold_routes_root": root / "cold",
    "gpu_lock_file": root / "locks" / "gpu_work.lock",
    "miner_guard_dir": root / "no_miner_guard",
    "min_approved_for_retrain": 4,
  }
  kwargs.update(overrides)
  return FlywheelConfig(**kwargs)  # type: ignore[arg-type]


def _make_guard(cfg: FlywheelConfig, *, hour_pt: int = 2, running_procs: tuple[str, ...] = ()) -> PoliteGpuGuard:
  try:
    tz = ZoneInfo("America/Los_Angeles")
  except (ZoneInfoNotFoundError, KeyError, OSError):
    tz = timezone(timedelta(hours=-8))
  fixed_now = datetime(2026, 12, 20, hour_pt, 30, 0, tzinfo=tz)
  return PoliteGpuGuard(
    cfg,
    use_miner_guard=False,
    process_lister=lambda: list(running_procs),
    now_fn=lambda: fixed_now,
  )


class TestTeacherPass(unittest.TestCase):
  def test_teacher_acquires_gpu_lock_runs_visual_qa_on_ambiguous_clips(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root)
      ensure_directories(cfg, include_cold=False)
      img_clean = _write_dummy_png(cfg.mined_dir / "clean_stop.png")
      img_ambig = _write_dummy_png(cfg.mined_dir / "night_glare_w3_1.png")

      with FlywheelDB(cfg.db_path) as db:
        db.add_mined_clip("clip_clean", "seg_001", 10, "unmapped_vision_hit", img_clean)
        db.add_mined_clip("clip_ambig", "seg_001", 42, "osm_hit_vision_miss", img_ambig)

        lock_seen_active = False
        qa_called_for: list[str] = []

        def _mock_teacher(img_path: Path, clip: dict[str, object], _cfg: FlywheelConfig) -> list[dict[str, object]]:
          nonlocal lock_seen_active
          if cfg.gpu_lock_file.is_file():
            lock_seen_active = True
          if clip["clip_id"] == "clip_clean":
            return [{"cls": "stop_sign", "confidence": 0.93, "bbox_norm": [0.55, 0.35, 0.62, 0.48], "source": "yolo11x"}]
          return [{"cls": "traffic_light_yellow", "confidence": 0.38, "bbox_norm": [0.60, 0.40, 0.66, 0.50], "source": "yolo11x"}]

        def _mock_qa(
          _img_path: Path,
          clip: dict[str, object],
          _proposals: list[dict[str, object]],
          _cfg: FlywheelConfig,
        ) -> list[dict[str, object]]:
          qa_called_for.append(str(clip["clip_id"]))
          # Visual QA correctly identifies a WA Stop Ahead yellow diamond (W3-1) instead of yellow light
          return [{
            "cls": "stop_ahead_w3_1",
            "confidence": 0.88,
            "bbox_norm": [0.60, 0.40, 0.66, 0.50],
            "source": "gemini_qa",
            "qa_note": "Yellow diamond W3-1 Stop Ahead sign",
          }]

        guard = _make_guard(cfg, hour_pt=2)
        res = run_teacher_pass(
          db,
          cfg,
          force_manual=False,
          gpu_guard=guard,
          teacher_backend=_mock_teacher,
          visual_qa_hook=_mock_qa,
        )
        self.assertEqual(res.status, "completed")
        self.assertTrue(lock_seen_active)
        self.assertFalse(cfg.gpu_lock_file.exists())  # lock released cleanly
        self.assertEqual(res.items_queued, 2)
        self.assertEqual(res.qa_refined_clips, 1)
        self.assertEqual(qa_called_for, ["clip_ambig"])

        rev_ambig = db.get_review_item("rev_clip_ambig")
        assert rev_ambig is not None
        self.assertEqual(rev_ambig["status"], "pending")
        self.assertEqual(rev_ambig["proposed_boxes"][0]["cls"], "stop_ahead_w3_1")
        self.assertEqual(rev_ambig["proposed_boxes"][0]["class_id"], cfg.class_to_id["stop_ahead_w3_1"])

        # Second pass sees no unqueued clips -> noop without touching GPU
        res2 = run_teacher_pass(db, cfg, gpu_guard=guard, teacher_backend=_mock_teacher)
        self.assertEqual(res2.status, "noop")
        self.assertEqual(res2.items_queued, 0)

  def test_teacher_enforces_night_owl_window_and_wow_backoff(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root)
      ensure_directories(cfg, include_cold=False)
      img = _write_dummy_png(cfg.mined_dir / "frame.png")

      with FlywheelDB(cfg.db_path) as db:
        db.add_mined_clip("clip_1", "seg_1", 1, "gas_override", img)

        daytime_guard = _make_guard(cfg, hour_pt=14)
        with self.assertRaises(NightOwlWindowError):
          run_teacher_pass(db, cfg, force_manual=False, gpu_guard=daytime_guard, teacher_backend=lambda *_: [])

        wow_guard = _make_guard(cfg, hour_pt=2, running_procs=("Wow.exe",))
        with self.assertRaises(GpuBusyError):
          run_teacher_pass(db, cfg, force_manual=True, gpu_guard=wow_guard, teacher_backend=lambda *_: [])

        # force_manual=True succeeds during daytime when GPU is idle
        res = run_teacher_pass(db, cfg, force_manual=True, gpu_guard=daytime_guard, teacher_backend=lambda *_: [])
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.items_queued, 1)


class TestDatasetExport(unittest.TestCase):
  def test_export_writes_yolo_labels_empty_hard_negatives_golden_and_replay_buffer(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root)
      ensure_directories(cfg, include_cold=False)

      # Seed replay buffer sample to prevent catastrophic forgetting
      replay_dir = root / "replay_buf"
      _write_dummy_png(replay_dir / "images" / "coco_stop_01.png")
      (replay_dir / "labels").mkdir(parents=True, exist_ok=True)
      (replay_dir / "labels" / "coco_stop_01.txt").write_text("0 0.500000 0.500000 0.100000 0.100000\n", encoding="utf-8")

      with FlywheelDB(cfg.db_path) as db:
        # 5 approved train items, 2 hard negatives (OM-3 yellow markers), 2 frozen golden items, 1 rejected
        for i in range(5):
          p = _write_dummy_png(cfg.mined_dir / f"pos_{i}.png")
          db.add_review_item(
            f"item_pos_{i}",
            f"clip_pos_{i}",
            p,
            "unmapped_vision_hit",
            proposed_boxes=[{"cls": "stop_sign", "confidence": 0.9, "bbox_norm": [0.4, 0.3, 0.5, 0.5]}],
            status="pending",
            split="train",
          )
          db.decide_review_item(f"item_pos_{i}", "approved")

        for i in range(2):
          p = _write_dummy_png(cfg.mined_dir / f"neg_{i}.png")
          db.add_review_item(
            f"item_neg_{i}",
            f"clip_neg_{i}",
            p,
            "borderline_or_hard_negative",
            proposed_boxes=[{"cls": "traffic_light_yellow", "confidence": 0.31, "bbox_norm": [0.7, 0.4, 0.74, 0.48]}],
            status="pending",
            split="train",
          )
          db.decide_review_item(f"item_neg_{i}", "hard_negative")

        for i in range(2):
          p = _write_dummy_png(cfg.mined_dir / f"gold_{i}.png")
          db.add_review_item(
            f"item_gold_{i}",
            f"clip_gold_{i}",
            p,
            "osm_hit_vision_miss",
            approved_boxes=[{"cls": "stop_ahead_w3_1", "confidence": 1.0, "bbox_norm": [0.6, 0.4, 0.7, 0.55]}],
            status="approved",
            split="golden",
          )

        p_rej = _write_dummy_png(cfg.mined_dir / "rej.png")
        db.add_review_item("item_rej", "clip_rej", p_rej, "borderline", status="rejected", split="train")

        exp = export_approved_dataset(db, cfg, val_ratio=0.25, replay_buffer_dir=replay_dir)
        self.assertEqual(exp.golden_count, 2)
        self.assertEqual(exp.approved_count, 7)       # 5 train/val + 2 golden
        self.assertEqual(exp.hard_negative_count, 2)
        self.assertEqual(exp.replay_buffer_count, 1)
        self.assertGreaterEqual(exp.train_count, 4)
        self.assertGreaterEqual(exp.val_count, 1)

        # Verify frozen golden items NEVER leaked into train/val
        train_files = {p.name for p in (cfg.dataset_dir / "images" / "train").iterdir()}
        val_files = {p.name for p in (cfg.dataset_dir / "images" / "val").iterdir()}
        golden_files = {p.name for p in (cfg.dataset_dir / "images" / "golden").iterdir()}
        self.assertEqual(len(golden_files), 2)
        self.assertTrue(all("item_gold_" not in f for f in train_files | val_files))
        self.assertIn("replay_coco_stop_01.png", train_files)
        self.assertTrue(all("item_rej" not in f for f in train_files | val_files | golden_files))

        # Verify hard negatives wrote EMPTY .txt label files
        neg_labels = list((cfg.dataset_dir / "labels").rglob("item_neg_*.txt"))
        self.assertEqual(len(neg_labels), 2)
        for lbl in neg_labels:
          self.assertEqual(lbl.read_text(encoding="utf-8"), "")

        # Verify positive label format (cls cx cy w h)
        gold_labels = list((cfg.dataset_dir / "labels" / "golden").glob("item_gold_*.txt"))
        self.assertEqual(len(gold_labels), 2)
        parts = gold_labels[0].read_text(encoding="utf-8").strip().split()
        self.assertEqual(len(parts), 5)
        self.assertEqual(int(parts[0]), cfg.class_to_id["stop_ahead_w3_1"])
        self.assertAlmostEqual(float(parts[1]), 0.65, places=4)

        # Verify dataset.yaml
        yaml_txt = Path(exp.dataset_yaml).read_text(encoding="utf-8")
        self.assertIn("nc: 8", yaml_txt)
        self.assertIn("0: stop_sign", yaml_txt)
        self.assertIn("1: stop_ahead_w3_1", yaml_txt)
        self.assertIn("test: images/golden", yaml_txt)


class TestStudentTrainAndPromotion(unittest.TestCase):
  def test_promotion_decision_rules(self) -> None:
    # Strictly better + zero FP regression + 4 gates pass -> PROMOTE
    ok, gates, better, no_fp, _ = evaluate_promotion_decision(
      {"map50": 0.91, "recall": 0.93, "fp_rate": 0.0, "gates_passed": True},
      {"map50": 0.85, "recall": 0.88, "fp_rate": 0.0, "gates_passed": True},
    )
    self.assertTrue(ok and gates and better and no_fp)

    # Higher mAP but ANY FP regression -> REJECT
    ok_fp, _, _, no_fp_fail, reason_fp = evaluate_promotion_decision(
      {"map50": 0.95, "recall": 0.96, "fp_rate": 0.02, "gates_passed": True},
      {"map50": 0.85, "recall": 0.88, "fp_rate": 0.0, "gates_passed": True},
    )
    self.assertFalse(ok_fp)
    self.assertFalse(no_fp_fail)
    self.assertIn("fp_regression", reason_fp)

    # Same/lower mAP -> REJECT
    ok_flat, _, better_flat, _, _ = evaluate_promotion_decision(
      {"map50": 0.85, "recall": 0.88, "fp_rate": 0.0, "gates_passed": True},
      {"map50": 0.85, "recall": 0.88, "fp_rate": 0.0, "gates_passed": True},
    )
    self.assertFalse(ok_flat)
    self.assertFalse(better_flat)

    # Replay gate failure -> REJECT
    ok_gate, gates_ok, _, _, _ = evaluate_promotion_decision(
      {"map50": 0.99, "recall": 0.99, "fp_rate": 0.0, "gates_passed": False},
      {"map50": 0.80, "recall": 0.80, "fp_rate": 0.0, "gates_passed": True},
    )
    self.assertFalse(ok_gate)
    self.assertFalse(gates_ok)

  def test_student_train_evaluates_and_records_versions(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root, min_approved_for_retrain=4)
      ensure_directories(cfg, include_cold=False)
      guard = _make_guard(cfg, hour_pt=3)

      with FlywheelDB(cfg.db_path) as db:
        # Insufficient samples -> skipped before acquiring GPU
        skip_res = train_and_evaluate_student(db, cfg, gpu_guard=guard)
        self.assertEqual(skip_res.status, "skipped_insufficient_data")

        # Add 4 approved + 1 golden sample
        for i in range(4):
          p = _write_dummy_png(cfg.mined_dir / f"tr_{i}.png")
          db.add_review_item(
            f"rev_{i}", f"c_{i}", p, "unmapped_vision_hit",
            approved_boxes=[{"cls": "stop_sign", "confidence": 1.0, "bbox_norm": [0.4, 0.3, 0.5, 0.5]}],
            status="approved", split="train",
          )
        p_g = _write_dummy_png(cfg.mined_dir / "gold.png")
        db.add_review_item(
          "rev_g", "c_g", p_g, "osm_hit_vision_miss",
          approved_boxes=[{"cls": "stop_sign", "confidence": 1.0, "bbox_norm": [0.4, 0.3, 0.5, 0.5]}],
          status="approved", split="golden",
        )

        def _fake_train(
          _ds: object,
          ver_dir: Path,
          c: FlywheelConfig,
          imgsz: tuple[int, int],
          _epochs: int,
        ) -> tuple[Path, dict[str, object]]:
          self.assertEqual(imgsz, COMMA4_STAGE1_INPUT_HW)
          out = ver_dir / c.device_model_filename
          out.write_bytes(f"ONNX_WEIGHTS_{ver_dir.name}".encode())
          return out, {"train_loss": 0.42}

        # Version v001: baseline promoted
        res1 = train_and_evaluate_student(
          db, cfg, gpu_guard=guard, train_backend=_fake_train,
          eval_backend=lambda *_: {"map50": 0.84, "recall": 0.86, "fp_rate": 0.0, "gates_passed": True},
        )
        self.assertEqual(res1.status, "completed")
        self.assertEqual(res1.version_id, "v001")
        self.assertTrue(res1.should_promote)
        self.assertEqual(res1.sha256, compute_sha256(Path(res1.onnx_path)))
        db.set_active_model_version("v001", promoted=True)

        # Version v002: FP regression -> NOT promoted
        res2 = train_and_evaluate_student(
          db, cfg, gpu_guard=guard, train_backend=_fake_train,
          eval_backend=lambda *_: {"map50": 0.92, "recall": 0.94, "fp_rate": 0.05, "gates_passed": True},
        )
        self.assertEqual(res2.version_id, "v002")
        self.assertFalse(res2.should_promote)
        self.assertFalse(res2.zero_fp_regression)

        # Version v003: strictly better mAP + 0 FP regression -> PROMOTED
        res3 = train_and_evaluate_student(
          db, cfg, gpu_guard=guard, train_backend=_fake_train,
          eval_backend=lambda *_: {"map50": 0.93, "recall": 0.95, "fp_rate": 0.0, "gates_passed": True},
        )
        self.assertEqual(res3.version_id, "v003")
        self.assertTrue(res3.should_promote)

        # Verify model_manifest.json was generated with matching SHA256
        manifest_path = cfg.models_dir / "model_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest_data["artifacts"][0]["sha256"], res3.sha256)
        self.assertEqual(manifest_data["artifacts"][0]["input_shape"], [1, 3, 192, 384])


class TestHotPushAndRollback(unittest.TestCase):
  def test_voltage_gate_sha256_mismatch_atomic_hot_push_and_rollback(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root)
      ensure_directories(cfg, include_cold=False)

      v1_path = cfg.models_dir / "v001" / cfg.device_model_filename
      v2_path = cfg.models_dir / "v002" / cfg.device_model_filename
      v1_path.parent.mkdir(parents=True, exist_ok=True)
      v2_path.parent.mkdir(parents=True, exist_ok=True)
      v1_path.write_bytes(b"MODEL_V001_BYTES")
      v2_path.write_bytes(b"MODEL_V002_BETTER_BYTES")
      sha_v1 = compute_sha256(v1_path)
      sha_v2 = compute_sha256(v2_path)

      with FlywheelDB(cfg.db_path) as db:
        db.add_model_version("v001", v1_path, sha_v1, gates_passed=True, promoted=True, active_on_device=True)
        db.add_model_version("v002", v2_path, sha_v2, gates_passed=True, promoted=True, active_on_device=False)
        db.add_model_version("v003_bad", v2_path, sha_v2, gates_passed=False, promoted=False, active_on_device=False)

        # 1. Reject unpromoted/failed-gate version
        bad_gate = hot_push_model(db, cfg, "v003_bad", voltage_probe=lambda _c: 12.60)
        self.assertFalse(bad_gate.ok)
        self.assertEqual(bad_gate.reason, "model_failed_gates")

        # 2. Reject low 12V battery (< 12.00V) and log voltage reading
        low_v = hot_push_model(db, cfg, "v002", voltage_probe=lambda _c: 11.92)
        self.assertFalse(low_v.ok)
        self.assertIn("battery_too_low", low_v.reason)
        latest_v = db.get_latest_voltage()
        assert latest_v is not None
        self.assertEqual(latest_v["voltage_mv"], 11920)

        # 3. Reject device SHA256 mismatch and clean up .new without swapping
        ssh_cmds_bad: list[str] = []

        def _ssh_bad_sha(_c: FlywheelConfig, script: str) -> tuple[int, str, str]:
          ssh_cmds_bad.append(script)
          if "sha256sum" in script:
            return 0, "000000000000deadbeef  /data/media/0/models/yolo11n_192x384_fp32.onnx.new\n", ""
          return 0, "", ""

        bad_sha = hot_push_model(
          db, cfg, "v002",
          ssh_runner=_ssh_bad_sha,
          scp_runner=lambda _c, _l, _r: (0, "", ""),
          voltage_probe=lambda _c: 12.55,
        )
        self.assertFalse(bad_sha.ok)
        self.assertIn("device_sha256_mismatch", bad_sha.reason)
        self.assertTrue(any("rm -f" in cmd for cmd in ssh_cmds_bad))
        self.assertEqual(db.get_active_model_version()["version_id"], "v001")  # type: ignore[index]

        # 4. Successful atomic hot-push (stages .new -> verifies SHA256 -> backs up .prev.onnx -> mv -f -> updates DB)
        ssh_cmds: list[str] = []
        scp_uploads: list[tuple[str, str]] = []

        def _ssh_ok(_c: FlywheelConfig, script: str) -> tuple[int, str, str]:
          ssh_cmds.append(script)
          if "sha256sum" in script and ".new" in script:
            return 0, f"{sha_v2}  /data/media/0/models/yolo11n_192x384_fp32.onnx.new\n", ""
          if "VOLTAGE_MV" in script:
            return 0, "VOLTAGE_MV=12540\n", ""
          if ".prev.onnx" in script and "sha256sum" in script:
            return 0, f"{sha_v1}  /data/media/0/models/yolo11n_192x384_fp32.onnx\n", ""
          return 0, "", ""

        def _scp_ok(_c: FlywheelConfig, local_p: Path, remote_p: str) -> tuple[int, str, str]:
          scp_uploads.append((local_p.name, remote_p))
          return 0, "", ""

        # Also verify SSH voltage parser directly
        self.assertAlmostEqual(probe_device_voltage_v(cfg, ssh_runner=_ssh_ok) or 0.0, 12.54, places=3)

        ok_push = hot_push_model(db, cfg, "v002", ssh_runner=_ssh_ok, scp_runner=_scp_ok)
        self.assertTrue(ok_push.ok, ok_push.reason)
        self.assertEqual(ok_push.device_sha256, sha_v2)
        self.assertEqual(ok_push.backup_path, "/data/media/0/models/yolo11n_192x384_fp32.prev.onnx")
        self.assertEqual(scp_uploads[0][1], "/data/media/0/models/yolo11n_192x384_fp32.onnx.new")
        self.assertEqual(scp_uploads[1][1], "/data/media/0/models/model_manifest.json")
        self.assertTrue(any(".prev.onnx" in c and "mv -f" in c for c in ssh_cmds))
        self.assertEqual(db.get_active_model_version()["version_id"], "v002")  # type: ignore[index]

        # Local manifest verifies cleanly against v002 copied next to it
        (cfg.models_dir / cfg.device_model_filename).write_bytes(v2_path.read_bytes())
        self.assertTrue(verify_manifest(cfg.models_dir / "model_manifest.json").ok)

        # 5. Atomic rollback restores .prev.onnx -> active and flips DB back to v001
        rb = rollback_model(db, cfg, ssh_runner=_ssh_ok, voltage_probe=lambda _c: 12.52)
        self.assertTrue(rb.ok, rb.reason)
        self.assertEqual(rb.version_id, "v001")
        self.assertEqual(rb.device_sha256, sha_v1)
        self.assertEqual(db.get_active_model_version()["version_id"], "v001")  # type: ignore[index]


class TestNightOwlCycleAndHelpers(unittest.TestCase):
  def test_night_owl_defers_politely_outside_window(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root)
      ensure_directories(cfg, include_cold=False)
      img = _write_dummy_png(cfg.mined_dir / "a.png")
      with FlywheelDB(cfg.db_path) as db:
        db.add_mined_clip("c1", "s1", 1, "gas_override", img)
        summary = run_night_owl_cycle(db, cfg, force_manual=False, gpu_guard=_make_guard(cfg, hour_pt=15))
        self.assertEqual(summary["status"], "deferred")
        self.assertIn("outside Night Owl window", summary["reason"])

  def test_box_normalization_and_yolo_conversion(self) -> None:
    cfg = FlywheelConfig()
    b = normalize_box_dict({"cls": "stop_sign", "yolo_xywh": [0.5, 0.5, 0.2, 0.4], "confidence": 0.85}, cfg)
    assert b is not None
    self.assertEqual(b["bbox_norm"], [0.4, 0.3, 0.6, 0.7])
    line = box_norm_to_yolo_line(b, cfg)
    self.assertEqual(line, "0 0.500000 0.500000 0.200000 0.400000")
    self.assertIsNone(normalize_box_dict({"cls": "unknown_class", "bbox_norm": [0.1, 0.1, 0.2, 0.2]}, cfg))
    self.assertIsNone(normalize_box_dict({"cls": "stop_sign", "bbox_norm": [0.5, 0.5, 0.5, 0.5]}, cfg))

  def test_vehicle_rear_filters_ego_hood_side_headlights_and_oncoming(self) -> None:
    # Maverick ego hood
    self.assertTrue(is_ego_hood_box([0.001, 0.625, 0.999, 0.988]))
    self.assertFalse(is_ego_hood_box([0.42, 0.48, 0.58, 0.68]))

    keep, reason = filter_vehicle_rear_proposal([0.001, 0.625, 0.999, 0.988])
    self.assertFalse(keep)
    self.assertEqual(reason, "ego_hood")

    # Side-profile vehicle (ar_px > 1.85 on 1344x760)
    keep, reason = filter_vehicle_rear_proposal([0.40, 0.50, 0.72, 0.68])
    self.assertFalse(keep)
    self.assertEqual(reason, "side_profile")

    # Synthetic 1344x760 images for light-strip checks
    hl_img = np.full((760, 1344, 3), 40, dtype=np.uint8)
    hl_img[420:470, 620:665] = (250, 250, 245)  # left headlight
    hl_img[420:470, 735:780] = (250, 250, 245)  # right headlight
    keep, reason = filter_vehicle_rear_proposal([0.45, 0.48, 0.59, 0.68], hl_img)
    self.assertFalse(keep)
    self.assertEqual(reason, "headlights_front")

    # Oncoming left-lane car without red taillights -> dropped
    dark_img = np.full((760, 1344, 3), 50, dtype=np.uint8)
    keep, reason = filter_vehicle_rear_proposal([0.20, 0.48, 0.34, 0.68], dark_img)
    self.assertFalse(keep)
    self.assertEqual(reason, "oncoming_left_lane")

    # Left-lane car WITH strong red taillights -> kept
    tl_img = np.full((760, 1344, 3), 50, dtype=np.uint8)
    tl_img[420:470, 285:330] = (220, 25, 25)
    tl_img[420:470, 395:440] = (220, 25, 25)
    keep, reason = filter_vehicle_rear_proposal([0.20, 0.48, 0.34, 0.68], tl_img)
    self.assertTrue(keep)
    self.assertEqual(reason, "ok")

    # Forward-corridor rear vehicle -> kept
    keep, reason = filter_vehicle_rear_proposal([0.44, 0.48, 0.58, 0.68], dark_img)
    self.assertTrue(keep)
    self.assertEqual(reason, "ok")

  def test_sanitize_review_proposals_preserves_signs_and_drops_bad_cars(self) -> None:
    props = [
      {"cls": "stop_sign", "confidence": 0.90, "bbox_norm": [0.70, 0.30, 0.76, 0.42]},
      {"cls": "vehicle_rear", "confidence": 0.85, "bbox_norm": [0.001, 0.625, 0.999, 0.988]},
      {"cls": "vehicle_rear", "confidence": 0.80, "bbox_norm": [0.15, 0.48, 0.29, 0.68]},
      {"cls": "vehicle_rear", "confidence": 0.88, "bbox_norm": [0.45, 0.48, 0.58, 0.68]},
    ]
    kept, dropped = sanitize_review_proposals(props, load_image=False)
    self.assertEqual([b["cls"] for b in kept], ["stop_sign", "vehicle_rear"])
    self.assertEqual(kept[1]["bbox_norm"], [0.45, 0.48, 0.58, 0.68])
    self.assertEqual(dropped, {"ego_hood": 1, "oncoming_left_lane": 1})

  def test_default_ultralytics_student_train_uses_zero_workers_on_windows(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root)
      ver_dir = root / "ver"
      weights_dir = ver_dir / "train" / "weights"
      weights_dir.mkdir(parents=True, exist_ok=True)
      (weights_dir / "best.pt").write_bytes(b"pt")
      ds = DatasetExportResult(
        dataset_dir=str(root / "ds"),
        dataset_yaml=str(root / "ds" / "dataset.yaml"),
        train_count=1,
        val_count=1,
        golden_count=0,
        approved_count=1,
        hard_negative_count=0,
        replay_buffer_count=0,
        total_boxes=1,
        skipped_missing_images=0,
      )

      calls: list[dict[str, object]] = []

      class _FakeYOLO:
        def __init__(self, _weights: str) -> None:
          pass

        def train(self, **kwargs: object) -> object:
          calls.append(kwargs)
          return types.SimpleNamespace(results_dict={"metrics/mAP50(B)": 0.5})

      fake_ultralytics = types.SimpleNamespace(YOLO=_FakeYOLO)
      fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))

      with mock.patch.dict(sys.modules, {"ultralytics": fake_ultralytics, "torch": fake_torch}), \
           mock.patch("flywheel.teacher_trainer.export_yolo_to_onnx", return_value=ver_dir / cfg.device_model_filename), \
           mock.patch("flywheel.teacher_trainer.os.name", "nt"):
        _default_ultralytics_student_train(ds, ver_dir, cfg, COMMA4_STAGE1_INPUT_HW, 2)
        _default_ultralytics_student_train(ds, ver_dir, cfg, COMMA4_STAGE1_INPUT_HW, 2, workers=3)

      self.assertEqual(calls[0]["workers"], 0)
      self.assertEqual(calls[1]["workers"], 3)
      self.assertEqual(calls[0]["imgsz"], 384)
      self.assertTrue(calls[0]["rect"])
      self.assertEqual(calls[0]["fliplr"], 0.0)
      self.assertTrue(calls[0]["cos_lr"])
      self.assertEqual(calls[0]["close_mosaic"], 1)

  def test_evaluate_golden_wa_onnx_explicit_stop_and_red_recall(self) -> None:
    self.assertEqual(
      STOP_AND_RED_CLASSES,
      frozenset({"stop_sign", "traffic_light_red", "traffic_light_red_left"}),
    )
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root)
      ds_dir = root / "ds"
      img_dir = ds_dir / "images" / "golden"
      lbl_dir = ds_dir / "labels" / "golden"
      img_dir.mkdir(parents=True, exist_ok=True)
      lbl_dir.mkdir(parents=True, exist_ok=True)
      _write_dummy_png(img_dir / "g0.png")
      cid_stop = cfg.class_to_id["stop_sign"]
      cid_red = cfg.class_to_id["traffic_light_red"]
      cid_veh = cfg.class_to_id["vehicle_rear"]
      (lbl_dir / "g0.txt").write_text(
        f"{cid_stop} 0.25 0.50 0.10 0.20\n"
        f"{cid_red} 0.50 0.50 0.10 0.20\n"
        f"{cid_veh} 0.75 0.50 0.10 0.20\n",
        encoding="utf-8",
      )
      ds = DatasetExportResult(
        dataset_dir=str(ds_dir),
        dataset_yaml=str(ds_dir / "dataset.yaml"),
        golden_count=1,
      )
      onnx_path = root / "fake.onnx"
      onnx_path.write_bytes(b"onnx")
      fake_rgb = np.zeros((32, 64, 3), dtype=np.uint8)

      def _make_fake_det(preds: list[types.SimpleNamespace]):
        class _FakeDetector:
          def __init__(self, _cfg: object) -> None:
            self.model_loaded = True

          def detect(self, _crop: object, _meta: object) -> list[types.SimpleNamespace]:
            return preds
        return _FakeDetector

      # Case 1: Only vehicle_rear matched -> stop_and_red_recall MUST honestly be 0.0
      det_miss_all = _make_fake_det([
        types.SimpleNamespace(cls="vehicle_rear", confidence=0.90, bbox_norm=(0.70, 0.40, 0.80, 0.60)),
      ])
      with mock.patch("flywheel.teacher_trainer.Stage1Detector", det_miss_all), \
           mock.patch("flywheel.teacher_trainer._load_rgb_array", return_value=fake_rgb):
        m0 = evaluate_golden_wa_onnx(onnx_path, ds, cfg, run_replay_gates=False)
      self.assertEqual(m0["stop_and_red_tp"], 0)
      self.assertEqual(m0["stop_and_red_fn"], 2)
      self.assertEqual(m0["stop_and_red_recall"], 0.0)
      self.assertAlmostEqual(m0["recall"], round(1.0 / 3.0, 4))

      # Case 2: 1 stop_sign matched, 1 traffic_light_red missed -> 0.5
      det_half = _make_fake_det([
        types.SimpleNamespace(cls="stop_sign", confidence=0.95, bbox_norm=(0.20, 0.40, 0.30, 0.60)),
      ])
      with mock.patch("flywheel.teacher_trainer.Stage1Detector", det_half), \
           mock.patch("flywheel.teacher_trainer._load_rgb_array", return_value=fake_rgb):
        m_half = evaluate_golden_wa_onnx(onnx_path, ds, cfg, run_replay_gates=False)
      self.assertEqual(m_half["stop_and_red_tp"], 1)
      self.assertEqual(m_half["stop_and_red_fn"], 1)
      self.assertEqual(m_half["stop_and_red_recall"], 0.5)

      # Case 3: No stop/red GT boxes in golden split -> stop_and_red_recall MUST be None (never 1.0)
      (lbl_dir / "g0.txt").write_text(f"{cid_veh} 0.75 0.50 0.10 0.20\n", encoding="utf-8")
      with mock.patch("flywheel.teacher_trainer.Stage1Detector", det_miss_all), \
           mock.patch("flywheel.teacher_trainer._load_rgb_array", return_value=fake_rgb):
        m_fb = evaluate_golden_wa_onnx(onnx_path, ds, cfg, run_replay_gates=False)
      self.assertEqual(m_fb["stop_and_red_tp"], 0)
      self.assertEqual(m_fb["stop_and_red_fn"], 0)
      self.assertIsNone(m_fb["stop_and_red_recall"])
      self.assertEqual(m_fb["recall"], 1.0)
      self.assertEqual(m_fb["gt_outside_roi"], 0)

      # Case 4: GT box outside HorizonCropper ROI (y in [0.05..0.15]) is tracked
      (lbl_dir / "g0.txt").write_text(f"{cid_stop} 0.50 0.10 0.10 0.10\n", encoding="utf-8")
      with mock.patch("flywheel.teacher_trainer.Stage1Detector", _make_fake_det([])), \
           mock.patch("flywheel.teacher_trainer._load_rgb_array", return_value=fake_rgb):
        m_roi = evaluate_golden_wa_onnx(onnx_path, ds, cfg, run_replay_gates=False)
      self.assertEqual(m_roi["gt_outside_roi"], 1)
      self.assertEqual(m_roi["stop_and_red_recall"], 0.0)

      # Case 5: Fail-closed when detector cannot load model or zero frames exist
      class _UnloadedDetector:
        def __init__(self, _cfg: object) -> None:
          self.model_loaded = False

      with mock.patch("flywheel.teacher_trainer.Stage1Detector", _UnloadedDetector), \
           mock.patch("flywheel.teacher_trainer._load_rgb_array", return_value=fake_rgb):
        m_unload = evaluate_golden_wa_onnx(onnx_path, ds, cfg, run_replay_gates=True)
      self.assertFalse(m_unload["model_loaded"])
      self.assertFalse(m_unload["gates_passed"])
      self.assertEqual(m_unload["recall"], 0.0)
      self.assertEqual(m_unload["map50"], 0.0)
      self.assertIsNone(m_unload["stop_and_red_recall"])
      self.assertEqual(m_unload["eval_error"], "model_not_loaded")

      empty_ds = DatasetExportResult(
        dataset_dir=str(root / "empty_ds"),
        dataset_yaml=str(root / "empty_ds" / "dataset.yaml"),
        golden_count=0,
      )
      with mock.patch("flywheel.teacher_trainer.Stage1Detector", _make_fake_det([])):
        m_empty = evaluate_golden_wa_onnx(onnx_path, empty_ds, cfg, run_replay_gates=True)
      self.assertFalse(m_empty["gates_passed"])
      self.assertEqual(m_empty["recall"], 0.0)
      self.assertIsNone(m_empty["stop_and_red_recall"])
      self.assertEqual(m_empty["eval_error"], "no_golden_frames")

  def test_horizon_crop_remap_and_image_resize(self) -> None:
    cfg = FlywheelConfig()
    # Centered inside ROI [0.05..0.95] x [0.22..0.68] -> exact remap
    remapped = remap_box_to_horizon_crop({"cls": "stop_sign", "confidence": 0.9, "bbox_norm": [0.50, 0.45, 0.59, 0.542]}, cfg)
    assert remapped is not None
    self.assertAlmostEqual(remapped["bbox_norm"][0], 0.50, places=4)
    self.assertAlmostEqual(remapped["bbox_norm"][1], 0.50, places=4)
    self.assertAlmostEqual(remapped["bbox_norm"][2], 0.60, places=4)
    self.assertAlmostEqual(remapped["bbox_norm"][3], 0.70, places=4)

    # Mostly visible partial clip (>= 25% area) -> kept & clamped to crop edges
    partial = remap_box_to_horizon_crop({"cls": "traffic_light_red", "confidence": 0.8, "bbox_norm": [0.40, 0.18, 0.50, 0.28]}, cfg)
    assert partial is not None
    self.assertEqual(partial["bbox_norm"][1], 0.0)

    # Mostly outside ROI (< 25% visible) -> dropped
    self.assertIsNone(remap_box_to_horizon_crop({"cls": "stop_sign", "confidence": 0.9, "bbox_norm": [0.40, 0.05, 0.50, 0.23]}, cfg))
    self.assertIsNone(remap_box_to_horizon_crop({"cls": "vehicle_rear", "confidence": 0.9, "bbox_norm": [0.40, 0.75, 0.60, 0.90]}, cfg))

    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      src = root / "full.png"
      dst = root / "crop.png"
      try:
        from PIL import Image  # type: ignore[import-not-found]
        Image.fromarray(np.full((760, 1344, 3), (60, 80, 100), dtype=np.uint8)).save(src)
        ok = crop_image_to_horizon_roi(src, dst, target_hw=COMMA4_STAGE1_INPUT_HW)
        self.assertTrue(ok)
        out_arr = np.asarray(Image.open(dst))
        self.assertEqual(out_arr.shape[:2], COMMA4_STAGE1_INPUT_HW)
      except ImportError:
        self.skipTest("PIL not installed")

  def test_oversample_rare_train_split_balances_only_rare_classes(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = _make_test_cfg(root)
      img_dir = root / "images" / "train"
      lbl_dir = root / "labels" / "train"
      img_dir.mkdir(parents=True, exist_ok=True)
      lbl_dir.mkdir(parents=True, exist_ok=True)

      cid_stop = cfg.class_to_id["stop_sign"]
      cid_veh = cfg.class_to_id["vehicle_rear"]
      _write_dummy_png(img_dir / "stop0.png")
      (lbl_dir / "stop0.txt").write_text(f"{cid_stop} 0.5 0.5 0.1 0.2\n", encoding="utf-8")
      _write_dummy_png(img_dir / "veh0.png")
      (lbl_dir / "veh0.txt").write_text(f"{cid_veh} 0.5 0.5 0.2 0.2\n", encoding="utf-8")

      stats = oversample_rare_train_split(img_dir, lbl_dir, cfg, target_per_class=5, max_repeat_per_image=10)
      self.assertEqual(stats["added_copies"], 4)
      self.assertEqual(stats["rare_class_counts_before"], {"stop_sign": 1})
      self.assertEqual(stats["rare_class_counts_after"], {"stop_sign": 5})
      self.assertEqual(len(list(img_dir.glob("stop0*.png"))), 5)
      self.assertEqual(len(list(img_dir.glob("veh0*.png"))), 1)

  def test_evaluate_promotion_decision_blocks_low_or_missing_stop_and_red_recall(self) -> None:
    ok0, _, _, _, reason0 = evaluate_promotion_decision(
      {"gates_passed": True, "map50": 0.85, "recall": 0.80, "fp_rate": 0.0, "stop_and_red_recall": 0.0},
      None,
    )
    self.assertFalse(ok0)
    self.assertIn("stop_and_red_recall_below_min", reason0)

    ok_none, _, _, _, reason_none = evaluate_promotion_decision(
      {"gates_passed": True, "map50": 0.85, "recall": 0.80, "fp_rate": 0.0, "stop_and_red_recall": None},
      None,
    )
    self.assertFalse(ok_none)
    self.assertIn("stop_and_red_recall_below_min", reason_none)

    ok_pass, _, _, _, reason_pass = evaluate_promotion_decision(
      {"gates_passed": True, "map50": 0.85, "recall": 0.80, "fp_rate": 0.0, "stop_and_red_recall": 0.50},
      None,
    )
    self.assertTrue(ok_pass)
    self.assertEqual(reason_pass, "initial_promoted")


if __name__ == "__main__":
  unittest.main()
