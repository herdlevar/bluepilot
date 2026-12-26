"""Unit & end-to-end offline HTTP tests for `flywheel.teacher_daemon` and `flywheel.rtx5080_worker`."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from bluepilot.selfdrive.anticipate.model_tools import compute_sha256
from flywheel.config import FlywheelConfig
from flywheel.control_center import FlywheelControlCenter
from flywheel.gpu_lock import PoliteGpuGuard
from flywheel.hard_case_miner import save_rgb_png
from flywheel.rtx5080_worker import (
  DEFAULT_RTX5080_WORKER_ID,
  HttpControlCenterClient,
  Rtx5080Worker,
  is_in_night_owl_window_precise,
  materialize_dataset_from_manifest,
)
from flywheel.storage import FlywheelDB, ensure_directories
from flywheel.teacher_daemon import (
  CudaFallbackTeacherBackend,
  DEFAULT_TEACHER_WORKER_ID,
  TeacherDaemon,
  main as teacher_daemon_main,
)

PST = timezone(timedelta(hours=-8))


class _FakeMinerGuard:
  def __init__(self) -> None:
    self.pause_calls = 0
    self.resume_calls = 0
    self.running = True

  def pause_miner(self) -> dict[str, object]:
    self.pause_calls += 1
    self.running = False
    return {"action": "paused"}

  def resume_miner(self) -> dict[str, object]:
    self.resume_calls += 1
    self.running = True
    return {"action": "resumed"}

  def get_miner_status(self) -> dict[str, object]:
    return {"doomsday_app_running": self.running}


class TestTeacherDaemon(unittest.TestCase):
  def test_teacher_daemon_labels_unqueued_clips_and_updates_heartbeat(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = FlywheelConfig(
        hot_root=tmp / "hot",
        cold_routes_root=tmp / "cold",
        gpu_lock_file=tmp / "gpu_work.lock",
        miner_guard_dir=tmp / "no_guard",
      )
      ensure_directories(cfg, include_cold=False)
      img = save_rgb_png(np.full((40, 64, 3), 100, dtype=np.uint8), cfg.mined_dir / "clip_a.png")

      with FlywheelDB(cfg.db_path) as db:
        daemon = TeacherDaemon(
          db,
          cfg,
          teacher_backend=lambda _p, _c, _cfg: [
            {"cls": "stop_sign", "confidence": 0.92, "bbox_norm": [0.4, 0.3, 0.55, 0.5]},
          ],
          gpu_info_fn=lambda: {"cuda_available": True, "gpu_name": "NVIDIA GeForce RTX 4060", "device": "0"},
          hostname="nr200",
        )

        # Empty queue -> noop + idle heartbeat
        r0 = daemon.run_once()
        self.assertEqual(r0.status, "noop")
        w0 = db.get_worker(DEFAULT_TEACHER_WORKER_ID)
        assert w0 is not None
        self.assertEqual(w0["status"], "idle")
        self.assertEqual(w0["gpu_name"], "NVIDIA GeForce RTX 4060")

        # Add unqueued clip -> labels & populates review_items
        db.add_mined_clip("clip_a", "seg_1", 10, "osm_hit_vision_miss", img)
        r1 = daemon.run_once()
        self.assertEqual(r1.status, "completed")
        self.assertEqual(r1.items_queued, 1)
        rev = db.get_review_item("rev_clip_a")
        assert rev is not None
        self.assertEqual(rev["status"], "pending")
        self.assertEqual(rev["proposed_boxes"][0]["cls"], "stop_sign")

        w1 = db.get_worker(DEFAULT_TEACHER_WORKER_ID)
        assert w1 is not None
        self.assertEqual(w1["status"], "idle")
        self.assertEqual(w1["meta"]["total_labeled"], 1)

      # CLI --once with no remaining unqueued clips exits 0
      buf = io.StringIO()
      with mock.patch("sys.stdout", buf):
        rc = teacher_daemon_main(["--once", "--hot-root", str(cfg.hot_root)])
      self.assertEqual(rc, 0)
      parsed = json.loads(buf.getvalue())
      self.assertEqual(parsed["status"], "noop")

  def test_cuda_fallback_teacher_backend_retries_on_cpu_when_cuda_busy(self) -> None:
    calls: list[str] = []

    class _FlakyCudaBackend:
      def __init__(self) -> None:
        self._device = "0"
        self._model = None

      def __call__(self, image_path: Path, clip: dict, cfg: FlywheelConfig) -> list[dict]:
        del image_path, clip, cfg
        calls.append(self._device)
        if self._device == "0":
          raise RuntimeError("CUDA out of memory while allocating tensor")
        return [{"cls": "stop_sign", "confidence": 0.85, "bbox_norm": [0.2, 0.2, 0.4, 0.4]}]

    wrapper = CudaFallbackTeacherBackend(inner_backend=_FlakyCudaBackend())
    out = wrapper(Path("frame.png"), {}, FlywheelConfig())
    self.assertTrue(wrapper.used_cpu_fallback)
    self.assertEqual(wrapper.active_device, "cpu")
    self.assertEqual(calls, ["0", "cpu"])
    self.assertEqual(len(out), 1)


class TestRtx5080Worker(unittest.TestCase):
  def test_worker_module_never_imports_sqlite_or_flywheel_db(self) -> None:
    src = Path(__file__).resolve().parents[1] / "rtx5080_worker.py"
    text = src.read_text(encoding="utf-8")
    self.assertNotIn("import sqlite3", text)
    self.assertNotIn("FlywheelDB", text)

  def test_precise_night_owl_window_0030_to_0630_pt(self) -> None:
    self.assertFalse(is_in_night_owl_window_precise(datetime(2026, 12, 20, 0, 29, tzinfo=PST)))
    self.assertTrue(is_in_night_owl_window_precise(datetime(2026, 12, 20, 0, 30, tzinfo=PST)))
    self.assertTrue(is_in_night_owl_window_precise(datetime(2026, 12, 20, 3, 15, tzinfo=PST)))
    self.assertTrue(is_in_night_owl_window_precise(datetime(2026, 12, 20, 6, 29, tzinfo=PST)))
    self.assertFalse(is_in_night_owl_window_precise(datetime(2026, 12, 20, 6, 30, tzinfo=PST)))
    self.assertFalse(is_in_night_owl_window_precise(datetime(2026, 12, 20, 14, 0, tzinfo=PST)))

  def test_http_client_falls_back_to_mdns_when_primary_unreachable(self) -> None:
    seen_urls: list[str] = []

    def _fake_req(method: str, url: str, body: bytes | None, headers: dict, timeout: float) -> tuple[int, bytes]:
      del method, body, headers, timeout
      seen_urls.append(url)
      if "192.168.86.58" in url:
        raise OSError("connection refused")
      return 200, json.dumps({"ok": True, "job": None}).encode("utf-8")

    client = HttpControlCenterClient(
      "http://192.168.86.58:8095",
      fallback_urls=("http://nr200.local:8095", "http://100.73.208.174:8095"),
      request_fn=_fake_req,
    )
    job = client.claim_next_train_job("pc-rtx5080-trainer")
    self.assertIsNone(job)
    self.assertEqual(len(seen_urls), 2)
    self.assertIn("nr200.local:8095", client.active_url)

  def test_outbound_http_end_to_end_1click_train_all_with_gpu_guard(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = FlywheelConfig(
        hot_root=tmp / "hot",
        cold_routes_root=tmp / "cold",
        gpu_lock_file=tmp / "locks" / "gpu_work.lock",
        miner_guard_dir=tmp / "no_guard",
      )
      ensure_directories(cfg, include_cold=True)

      # Seed 3 approved + 1 hard_negative static PNGs under hot_root/mined
      with FlywheelDB(cfg.db_path) as db:
        for i in range(3):
          p = save_rgb_png(np.full((32, 48, 3), 100 + i * 10, dtype=np.uint8), cfg.mined_dir / f"pos_{i}.png")
          db.add_review_item(
            f"rev_pos_{i}",
            f"clip_pos_{i}",
            p,
            "unmapped_vision_hit",
            approved_boxes=[{"cls": "stop_sign", "confidence": 1.0, "bbox_norm": [0.4, 0.3, 0.55, 0.5]}],
            status="approved",
            split="train",
          )
        p_hn = save_rgb_png(np.full((32, 48, 3), 60, dtype=np.uint8), cfg.mined_dir / "hn_0.png")
        db.add_review_item("rev_hn_0", "clip_hn_0", p_hn, "borderline_or_hard_negative", approved_boxes=[], status="hard_negative", split="golden")

        # Enqueue 1-click "all" job via DB / Control Center
        queued = db.enqueue_train_job("all", requested_by="ui", force_now=True)

        center = FlywheelControlCenter(cfg, db=db, host="127.0.0.1", port=0)
        center.start()
        self.addCleanup(center.stop)
        url = f"http://127.0.0.1:{center.port}"

        fake_miner = _FakeMinerGuard()
        lock_observed_active = False

        def _fake_s1_train(ds, ver_dir: Path, c: FlywheelConfig, imgsz, epochs: int):
          nonlocal lock_observed_active
          del imgsz, epochs
          if cfg.gpu_lock_file.is_file():
            lock_observed_active = True
          self.assertGreaterEqual(ds.train_count + ds.val_count, 3)
          out = ver_dir / c.device_model_filename
          out.write_bytes(b"STAGE1_RTX5080_ONNX_PAYLOAD")
          return out, {"train_loss": 0.21}

        def _fake_s1_eval(onnx_path: Path, ds, c: FlywheelConfig) -> dict:
          del onnx_path, ds, c
          return {"map50": 0.94, "recall": 0.96, "fp_rate": 0.0, "gates_passed": True}

        def _fake_s2_train(head: str, out_dir: Path, crops_dir: Path | None, c: FlywheelConfig, epochs: int) -> dict:
          del crops_dir, epochs
          fname = c.stage2_tl_model_filename if head == "tl" else c.stage2_sl_model_filename
          out = out_dir / fname
          out.write_bytes(f"STAGE2_{head.upper()}_ONNX_PAYLOAD".encode("utf-8"))
          return {"task": head, "onnx_path": str(out), "val_acc": 0.98, "cv2_ok": True, "gates_passed": True}

        # Daytime 14:00 PT, force_now=True should still run while pausing Doomsday miner
        guard = PoliteGpuGuard(
          cfg,
          miner_guard=fake_miner,
          process_lister=lambda: [],
          now_fn=lambda: datetime(2026, 12, 20, 14, 0, tzinfo=PST),
        )
        worker = Rtx5080Worker(
          cfg,
          nr200_url=url,
          gpu_guard=guard,
          work_dir=tmp / "worker_scratch",
          stage1_train_fn=_fake_s1_train,
          stage1_eval_fn=_fake_s1_eval,
          stage2_train_fn=_fake_s2_train,
          gpu_name_fn=lambda: "NVIDIA GeForce RTX 5080",
          now_fn=lambda: datetime(2026, 12, 20, 14, 0, tzinfo=PST),
          hostname="gaming-pc",
        )

        res = worker.run_once()
        self.assertEqual(res.status, "succeeded", res.error)
        self.assertEqual(res.job_id, queued["job_id"])
        self.assertEqual(len(res.models_registered), 3)
        self.assertTrue(lock_observed_active)
        self.assertFalse(cfg.gpu_lock_file.exists())
        self.assertEqual(fake_miner.pause_calls, 1)
        self.assertEqual(fake_miner.resume_calls, 1)

        # Verify ONNX artifacts copied into shared models_dir (Y:\MaverickPilot\models\)
        self.assertTrue((cfg.models_dir / cfg.stage2_tl_model_filename).is_file())
        self.assertTrue((cfg.models_dir / cfg.stage2_sl_model_filename).is_file())
        s1_vid = res.models_registered[0]
        s1_file = cfg.models_dir / s1_vid / cfg.device_model_filename
        self.assertTrue(s1_file.is_file())

        # Verify DB state updated strictly via nr200 Control Center HTTP endpoints
        job_row = db.get_train_job(queued["job_id"])
        assert job_row is not None
        self.assertEqual(job_row["status"], "succeeded")
        self.assertEqual(job_row["progress_pct"], 100.0)
        self.assertEqual(job_row["worker_id"], DEFAULT_RTX5080_WORKER_ID)

        model_row = db.get_model_version(s1_vid)
        assert model_row is not None
        self.assertEqual(model_row["sha256"], compute_sha256(s1_file))
        self.assertTrue(model_row["gates_passed"])
        self.assertTrue(model_row["promoted"])

        worker_row = db.get_worker(DEFAULT_RTX5080_WORKER_ID)
        assert worker_row is not None
        self.assertEqual(worker_row["status"], "idle")
        self.assertEqual(worker_row["gpu_name"], "NVIDIA GeForce RTX 5080")

  def test_worker_backs_off_without_claiming_when_wow_running(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = FlywheelConfig(
        hot_root=tmp / "hot",
        cold_routes_root=tmp / "cold",
        gpu_lock_file=tmp / "locks" / "gpu_work.lock",
        miner_guard_dir=tmp / "no_guard",
      )
      ensure_directories(cfg, include_cold=False)

      with FlywheelDB(cfg.db_path) as db:
        queued = db.enqueue_train_job("stage1", requested_by="ui", force_now=True)
        center = FlywheelControlCenter(cfg, db=db, host="127.0.0.1", port=0)
        center.start()
        self.addCleanup(center.stop)

        busy_guard = PoliteGpuGuard(
          cfg,
          use_miner_guard=False,
          process_lister=lambda: ["Wow.exe"],
          now_fn=lambda: datetime(2026, 12, 20, 2, 0, tzinfo=PST),
        )
        worker = Rtx5080Worker(
          cfg,
          nr200_url=f"http://127.0.0.1:{center.port}",
          gpu_guard=busy_guard,
          work_dir=tmp / "scratch",
          gpu_name_fn=lambda: "NVIDIA GeForce RTX 5080",
          now_fn=lambda: datetime(2026, 12, 20, 2, 0, tzinfo=PST),
        )
        res = worker.run_once()
        self.assertEqual(res.status, "deferred")
        self.assertIn("Wow.exe", res.reason)
        # Queued job MUST remain queued so it executes as soon as WoW closes!
        still_queued = db.get_train_job(queued["job_id"])
        assert still_queued is not None
        self.assertEqual(still_queued["status"], "queued")
        w = db.get_worker(DEFAULT_RTX5080_WORKER_ID)
        assert w is not None
        self.assertEqual(w["status"], "deferred")

  def test_night_owl_auto_triggers_at_20_new_approved_clips(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = FlywheelConfig(
        hot_root=tmp / "hot",
        cold_routes_root=tmp / "cold",
        gpu_lock_file=tmp / "locks" / "gpu_work.lock",
        miner_guard_dir=tmp / "no_guard",
        rtx5080_auto_train_min_new=20,
      )
      ensure_directories(cfg, include_cold=False)

      with FlywheelDB(cfg.db_path) as db:
        for i in range(20):
          p = save_rgb_png(np.full((24, 32, 3), 80, dtype=np.uint8), cfg.mined_dir / f"auto_{i}.png")
          db.add_review_item(
            f"rev_auto_{i}",
            f"clip_auto_{i}",
            p,
            "gas_override",
            approved_boxes=[{"cls": "stop_sign", "confidence": 1.0, "bbox_norm": [0.4, 0.3, 0.5, 0.5]}],
            status="approved",
            split="train",
          )

        center = FlywheelControlCenter(cfg, db=db, host="127.0.0.1", port=0)
        center.start()
        self.addCleanup(center.stop)
        url = f"http://127.0.0.1:{center.port}"

        def _s1_train(_ds, ver_dir: Path, c: FlywheelConfig, _hw, _ep):
          out = ver_dir / c.device_model_filename
          out.write_bytes(b"AUTO_S1_ONNX")
          return out, {}

        def _s2_train(head: str, out_dir: Path, _crops, c: FlywheelConfig, _ep):
          fname = c.stage2_tl_model_filename if head == "tl" else c.stage2_sl_model_filename
          out = out_dir / fname
          out.write_bytes(b"AUTO_S2_ONNX")
          return {"onnx_path": str(out), "gates_passed": True}

        # 06:15 PT (inside 00:30-06:30 Night Owl!) -> auto-enqueues & executes job!
        night_dt = datetime(2026, 12, 20, 6, 15, tzinfo=PST)
        guard = PoliteGpuGuard(cfg, use_miner_guard=False, process_lister=lambda: [], now_fn=lambda: night_dt)
        worker = Rtx5080Worker(
          cfg,
          nr200_url=url,
          gpu_guard=guard,
          work_dir=tmp / "auto_scratch",
          stage1_train_fn=_s1_train,
          stage1_eval_fn=lambda *_: {"map50": 0.90, "recall": 0.92, "fp_rate": 0.0, "gates_passed": True},
          stage2_train_fn=_s2_train,
          gpu_name_fn=lambda: "NVIDIA GeForce RTX 5080",
          now_fn=lambda: night_dt,
        )
        res1 = worker.run_once()
        self.assertTrue(res1.auto_triggered)
        self.assertEqual(res1.status, "succeeded", res1.error)
        self.assertEqual(worker.last_trained_approved_count, 20)

        # Second cycle with 0 additional approved clips -> stays idle (no duplicate auto-train!)
        res2 = worker.run_once()
        self.assertFalse(res2.auto_triggered)
        self.assertEqual(res2.status, "idle")

  def test_night_owl_failure_sets_cooldown_and_prevents_retry_spam(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = FlywheelConfig(
        hot_root=tmp / "hot",
        cold_routes_root=tmp / "cold",
        gpu_lock_file=tmp / "locks" / "gpu_work.lock",
        miner_guard_dir=tmp / "no_guard",
        rtx5080_auto_train_min_new=20,
      )
      ensure_directories(cfg, include_cold=False)
      now_box = [datetime(2026, 12, 21, 2, 0, tzinfo=PST)]

      with FlywheelDB(cfg.db_path) as db:
        for i in range(20):
          p = save_rgb_png(np.full((24, 32, 3), 80, dtype=np.uint8), cfg.mined_dir / f"fail_{i}.png")
          db.add_review_item(
            f"rev_fail_{i}",
            f"clip_fail_{i}",
            p,
            "borderline",
            approved_boxes=[{"cls": "stop_sign", "confidence": 1.0, "bbox_norm": [0.4, 0.3, 0.5, 0.5]}],
            status="approved",
            split="train",
          )

        center = FlywheelControlCenter(cfg, db=db, host="127.0.0.1", port=0)
        center.start()
        self.addCleanup(center.stop)
        url = f"http://127.0.0.1:{center.port}"

        def _boom(*_a, **_kw):
          raise RuntimeError("missing ultralytics")

        def _s1_train(_ds, ver_dir: Path, c: FlywheelConfig, _hw, _ep):
          out = ver_dir / c.device_model_filename
          out.write_bytes(b"OK_S1_ONNX")
          return out, {}

        def _s2_train(head: str, out_dir: Path, _crops, c: FlywheelConfig, _ep):
          fname = c.stage2_tl_model_filename if head == "tl" else c.stage2_sl_model_filename
          out = out_dir / fname
          out.write_bytes(b"OK_S2_ONNX")
          return {"onnx_path": str(out), "gates_passed": True}

        guard = PoliteGpuGuard(cfg, use_miner_guard=False, process_lister=lambda: [], now_fn=lambda: now_box[0])
        worker = Rtx5080Worker(
          cfg,
          nr200_url=url,
          gpu_guard=guard,
          work_dir=tmp / "worker_fail",
          stage1_train_fn=_boom,
          stage1_eval_fn=lambda *_: {"map50": 0.90, "recall": 0.92, "fp_rate": 0.0, "gates_passed": True},
          stage2_train_fn=_s2_train,
          gpu_name_fn=lambda: "NVIDIA GeForce RTX 5080",
          now_fn=lambda: now_box[0],
          auto_train_min_new=20,
          auto_fail_cooldown_s=3600.0,
        )

        # First cycle auto-enqueues and fails -> sets cooldown timestamp
        res1 = worker.run_once()
        self.assertTrue(res1.auto_triggered)
        self.assertEqual(res1.status, "failed")
        self.assertIn("last_auto_fail_ts", worker._state)

        # 60s later -> suppressed by 1-hour cooldown (no retry spam!)
        now_box[0] = now_box[0] + timedelta(seconds=60)
        res2 = worker.run_once()
        self.assertFalse(res2.auto_triggered)
        self.assertEqual(res2.status, "idle")

        # Manual job still runs and clears the cooldown upon success
        worker._stage1_train_fn = _s1_train
        db.enqueue_train_job("stage1", requested_by="ui", force_now=True)
        res3 = worker.run_once()
        self.assertEqual(res3.status, "succeeded")
        self.assertNotIn("last_auto_fail_ts", worker._state)

  def test_materialize_dataset_crops_train_val_keeps_golden_full_and_oversamples_train_only(self) -> None:
    try:
      from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
      self.skipTest("PIL not installed")
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = FlywheelConfig(
        hot_root=tmp / "hot",
        cold_routes_root=tmp / "cold",
        gpu_lock_file=tmp / "gpu_work.lock",
        miner_guard_dir=tmp / "no_guard",
      )
      ensure_directories(cfg, include_cold=False)

      def _make_full_png(name: str) -> Path:
        p = cfg.mined_dir / name
        Image.fromarray(np.full((760, 1344, 3), (70, 90, 110), dtype=np.uint8)).save(p)
        return p

      p_stop = _make_full_png("train_stop.png")
      p_veh = _make_full_png("train_veh.png")
      p_val = _make_full_png("val_stop.png")
      p_gold = _make_full_png("gold_stop.png")

      manifest = {
        "items": [
          {
            "item_id": "t_stop",
            "split": "train",
            "status": "approved",
            "relative_image_path": str(p_stop.relative_to(cfg.hot_root)),
            "approved_boxes": [{"cls": "stop_sign", "confidence": 1.0, "bbox_norm": [0.50, 0.45, 0.59, 0.542]}],
          },
          {
            "item_id": "t_veh",
            "split": "train",
            "status": "approved",
            "relative_image_path": str(p_veh.relative_to(cfg.hot_root)),
            "approved_boxes": [{"cls": "vehicle_rear", "confidence": 1.0, "bbox_norm": [0.45, 0.45, 0.55, 0.55]}],
          },
          {
            "item_id": "v_stop",
            "split": "val",
            "status": "approved",
            "relative_image_path": str(p_val.relative_to(cfg.hot_root)),
            "approved_boxes": [{"cls": "stop_sign", "confidence": 1.0, "bbox_norm": [0.50, 0.45, 0.59, 0.542]}],
          },
          {
            "item_id": "g_stop",
            "split": "golden",
            "status": "approved",
            "relative_image_path": str(p_gold.relative_to(cfg.hot_root)),
            "approved_boxes": [{"cls": "stop_sign", "confidence": 1.0, "bbox_norm": [0.50, 0.45, 0.59, 0.542]}],
          },
        ],
      }

      ds = materialize_dataset_from_manifest(
        manifest,
        cfg,
        tmp / "work",
        val_ratio=0.0,
        crop_to_horizon_roi=True,
        oversample_rare_classes=True,
        oversample_target_per_class=4,
      )
      ds_dir = Path(ds.dataset_dir)
      # Train stop_sign oversampled 1 -> 4; train vehicle_rear untouched (1); val & golden untouched (1 each)
      self.assertEqual(len(list((ds_dir / "images" / "train").glob("t_stop*.png"))), 4)
      self.assertEqual(len(list((ds_dir / "images" / "train").glob("t_veh*.png"))), 1)
      self.assertEqual(len(list((ds_dir / "images" / "val").glob("*.png"))), 1)
      self.assertEqual(len(list((ds_dir / "images" / "golden").glob("*.png"))), 1)

      # Train/val cropped to 192x384; golden stays full-frame 760x1344
      tr_img = np.asarray(Image.open(next((ds_dir / "images" / "train").glob("t_stop*.png"))))
      va_img = np.asarray(Image.open(next((ds_dir / "images" / "val").glob("*.png"))))
      go_img = np.asarray(Image.open(next((ds_dir / "images" / "golden").glob("*.png"))))
      self.assertEqual(tr_img.shape[:2], (192, 384))
      self.assertEqual(va_img.shape[:2], (192, 384))
      self.assertEqual(go_img.shape[:2], (760, 1344))

      # Golden label stays full-frame (cx=0.545, cy=0.496), train label remapped (cx=0.55, cy=0.60)
      g_lbl = next((ds_dir / "labels" / "golden").glob("*.txt")).read_text(encoding="utf-8").strip().split()
      t_lbl = next((ds_dir / "labels" / "train").glob("t_stop_train_stop.txt")).read_text(encoding="utf-8").strip().split()
      self.assertAlmostEqual(float(g_lbl[1]), 0.545, places=3)
      self.assertAlmostEqual(float(g_lbl[2]), 0.496, places=3)
      self.assertAlmostEqual(float(t_lbl[1]), 0.55, places=3)
      self.assertAlmostEqual(float(t_lbl[2]), 0.60, places=3)


if __name__ == "__main__":
  unittest.main()
