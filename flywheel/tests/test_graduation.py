"""Comprehensive tests for Strict 6-Gate Shadow-to-Active Graduation (flywheel/graduation.py & storage.py)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest import mock

from flywheel.config import FlywheelConfig
from flywheel.graduation import (
  DEFAULT_MIN_GOLDEN_CLIPS,
  DEFAULT_MIN_RECALL,
  DEFAULT_REQUIRED_MILES,
  _commit_meets_baseline,
  commits_match,
  evaluate_shadow_graduation,
  import_hil_soak_report,
)
from flywheel.storage import FlywheelDB


def _seed_passing_state(db: FlywheelDB, root: Path, *, git_commit: str = "a1b2c3d4e5f6", model_sha: str = "deadbeef12345678") -> None:
  """Populate FlywheelDB with a fully passing 6-gate state."""
  db.upsert_segment(
    "seg-wa-01",
    route_id="r1",
    status="archived",
    miles=62.5,
    git_commit=git_commit,
    anticipate_frames=600,
  )
  db.upsert_segment(
    "seg-wa-02",
    route_id="r2",
    status="archived",
    miles=42.5,
    git_commit=git_commit,
    anticipate_frames=600,
  )
  for idx in range(DEFAULT_MIN_GOLDEN_CLIPS):
    cid = f"clip-golden-{idx:02d}"
    img = str(root / f"{cid}.png")
    db.add_mined_clip(cid, "seg-wa-01", idx, "osm_hit_vision_miss", img, {"watchdog_mode": "FULL"})
    db.add_review_item(
      f"item-{cid}",
      cid,
      img,
      "osm_hit_vision_miss",
      approved_boxes=[{"cls": "stop_sign", "xyxy": [0.4, 0.4, 0.5, 0.5]}],
      status="approved",
      split="golden",
    )
  db.add_model_version(
    "v010-wa",
    onnx_path=str(root / "stage1.onnx"),
    sha256=model_sha,
    metrics={"stop_and_red_recall": 0.991},
    gates_passed=True,
    promoted=True,
    active_on_device=True,
  )
  db.add_hil_soak_run(
    "soak-001",
    git_commit=git_commit,
    model_sha256=model_sha,
    mode="onroad_soak",
    duration_s=180.0,
    passed=True,
    selfdrived_lag_count=0,
    modeld_lag_count=0,
    controls_mismatch_count=0,
    process_not_running_count=0,
    max_stage1_ms=112.4,
    thread_isolation_ok=True,
  )


class TestStrictSixGateGraduation(unittest.TestCase):
  def test_commits_match_helper(self) -> None:
    self.assertTrue(commits_match("a1b2c3d", "a1b2c3d4e5f6"))
    self.assertTrue(commits_match("A1B2C3D4E5F6", "a1b2c3d4e5f67890"))
    self.assertFalse(commits_match("a1b2c3", "a1b2c3d4e5f6"))  # < 7 chars
    self.assertFalse(commits_match("", "a1b2c3d4e5f6"))
    self.assertFalse(commits_match("1111111", "2222222"))

  def test_empty_db_blocks_with_honest_blockers(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      with FlywheelDB(Path(tmp) / "fw.sqlite") as db:
        g = evaluate_shadow_graduation(db)
        self.assertFalse(g["active_ready"])
        self.assertEqual(g["status_label"], "SHADOW REQUIRED")
        self.assertEqual(len(g["gates"]), 6)
        self.assertEqual(len(g["gate_details"]), 6)
        self.assertFalse(g["gates"]["real_wa_miles"])
        self.assertFalse(g["gates"]["rt_health_clean"])
        self.assertFalse(g["gates"]["stop_and_red_recall"])
        self.assertFalse(g["gates"]["hil_soak_passed"])
        self.assertTrue(g["gates"]["safety_and_watchdog_clean"])
        self.assertTrue(g["gates"]["zero_phantom_stops"])
        self.assertGreaterEqual(len(g["blockers"]), 4)

  def test_all_six_gates_pass_and_each_single_failure_revokes_active_ready(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root)
        g = evaluate_shadow_graduation(db, expected_git_commit="a1b2c3d4e5f6")
        self.assertTrue(g["active_ready"], msg=f"Unexpected blockers: {g['blockers']}")
        self.assertEqual(g["status_label"], "ACTIVE-READY")
        self.assertEqual(g["blockers"], [])
        self.assertTrue(all(g["gates"].values()))

  def test_legacy_bp60_segments_without_anticipate_frames_do_not_count(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        # 150 miles on BP 6.0 (anticipate_frames=0) must NOT satisfy the 100-mile gate!
        db.upsert_segment("seg-bp60-1", route_id="bp60", status="archived", miles=150.0, anticipate_frames=0)
        g = evaluate_shadow_graduation(db)
        self.assertEqual(g["real_wa_miles"], 0.0)
        self.assertEqual(g["total_synced_miles"], 150.0)
        self.assertEqual(g["legacy_non_anticipate_miles"], 150.0)
        self.assertFalse(g["gates"]["real_wa_miles"])
        self.assertFalse(g["gates"]["rt_health_clean"])

  def test_rt_lag_or_process_crash_immediately_blocks(self) -> None:
    for field in (
      "selfdrived_lag_count",
      "modeld_lag_count",
      "controls_mismatch_count",
      "process_not_running_count",
    ):
      with self.subTest(rt_fault=field):
        with tempfile.TemporaryDirectory() as tmp:
          root = Path(tmp)
          with FlywheelDB(root / "fw.sqlite") as db:
            _seed_passing_state(db, root)
            db.update_segment("seg-wa-02", **{field: 1})
            g = evaluate_shadow_graduation(db)
            self.assertFalse(g["active_ready"])
            self.assertFalse(g["gates"]["rt_health_clean"])
            self.assertEqual(g["rt_telemetry"][field], 1)

  def test_watchdog_disabled_and_safety_trip_detected_from_segment_and_clip_without_double_count(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root)
        # Segment reports 1 watchdog drop AND clip reports 1 watchdog_mode=DISABLED on same segment -> count=1
        db.update_segment("seg-wa-01", watchdog_disabled_count=1)
        db.add_mined_clip(
          "clip-wd",
          "seg-wa-01",
          50,
          "osm_hit_vision_miss",
          str(root / "wd.png"),
          {"watchdog_mode": "DISABLED"},
        )
        g = evaluate_shadow_graduation(db)
        self.assertFalse(g["active_ready"])
        self.assertFalse(g["gates"]["safety_and_watchdog_clean"])
        self.assertEqual(g["watchdog_drops"], 1)

  def test_pending_review_item_blocks_zero_phantom_stops_gate(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root)
        db.add_mined_clip("clip-p1", "seg-wa-02", 99, "gas_override", str(root / "p1.png"))
        db.add_review_item("item-p1", "clip-p1", str(root / "p1.png"), "gas_override", status="pending")
        g = evaluate_shadow_graduation(db)
        self.assertFalse(g["active_ready"])
        self.assertFalse(g["gates"]["zero_phantom_stops"])
        self.assertEqual(g["pending_review_count"], 1)

  def test_fewer_than_20_golden_clips_or_failed_model_gates_blocks_recall(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root)
        # Remove 1 golden clip so only 19 remain
        db.execute("DELETE FROM review_items WHERE item_id = 'item-clip-golden-00'")
        g = evaluate_shadow_graduation(db)
        self.assertFalse(g["active_ready"])
        self.assertFalse(g["gates"]["stop_and_red_recall"])
        self.assertEqual(g["golden_clip_count"], DEFAULT_MIN_GOLDEN_CLIPS - 1)

    # Also test active model with gates_passed=False even with >= 20 golden clips & 0.99 recall
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root)
        db.add_model_version(
          "v011-failed",
          onnx_path=str(root / "bad.onnx"),
          sha256="deadbeef12345678",
          metrics={"stop_and_red_recall": 0.995},
          gates_passed=False,
          promoted=False,
          active_on_device=True,
        )
        g = evaluate_shadow_graduation(db)
        self.assertFalse(g["active_ready"])
        self.assertFalse(g["gates"]["stop_and_red_recall"])

  def test_hil_soak_commit_mismatch_model_mismatch_short_duration_or_smoke_mode_blocks(self) -> None:
    # Commit mismatch
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root, git_commit="a1b2c3d4e5f6")
        g = evaluate_shadow_graduation(db, expected_git_commit="ffffffff0000")
        self.assertFalse(g["active_ready"])
        self.assertFalse(g["gates"]["hil_soak_passed"])

    # Model SHA mismatch
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root, model_sha="deadbeef12345678")
        db.add_hil_soak_run(
          "soak-wrong-model",
          git_commit="a1b2c3d4e5f6",
          model_sha256="1111111122222222",
          mode="onroad_soak",
          duration_s=180.0,
          passed=True,
          max_stage1_ms=95.0,
          thread_isolation_ok=True,
        )
        g = evaluate_shadow_graduation(db)
        self.assertFalse(g["active_ready"])
        self.assertFalse(g["gates"]["hil_soak_passed"])

    # Short 3s driveway smoke cannot satisfy onroad soak
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root)
        db.execute("DELETE FROM hil_soak_runs")
        db.add_hil_soak_run(
          "smoke-3s",
          git_commit="a1b2c3d4e5f6",
          model_sha256="deadbeef12345678",
          mode="driveway_smoke",
          duration_s=3.0,
          passed=True,
          max_stage1_ms=95.0,
          thread_isolation_ok=True,
        )
        g = evaluate_shadow_graduation(db)
        self.assertFalse(g["active_ready"])
        self.assertFalse(g["gates"]["hil_soak_passed"])

  def test_import_hil_soak_report_and_legacy_db_schema_migration(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      db_path = root / "legacy_v1.sqlite"
      # Create a pre-Phase-2 v1 segments table without the new telemetry columns
      conn = sqlite3.connect(str(db_path))
      conn.execute(
        """
        CREATE TABLE segments (
          segment_id TEXT PRIMARY KEY,
          route_id TEXT NOT NULL DEFAULT '',
          pulled_at TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'pulled',
          hard_case_count INTEGER NOT NULL DEFAULT 0,
          miles REAL NOT NULL DEFAULT 0.0,
          archived_path TEXT,
          pruned INTEGER NOT NULL DEFAULT 0,
          voltage_mv INTEGER
        )
        """
      )
      conn.execute(
        "INSERT INTO segments (segment_id, route_id, pulled_at, status, miles) VALUES ('old-seg-1', 'old-r', '2026-12-20T00:00:00Z', 'archived', 12.5)"
      )
      conn.commit()
      conn.close()

      # Opening FlywheelDB must idempotently migrate columns while preserving old-seg-1
      with FlywheelDB(db_path) as db:
        seg = db.get_segment("old-seg-1")
        self.assertIsNotNone(seg)
        self.assertEqual(seg["miles"], 12.5)
        self.assertEqual(seg["anticipate_frames"], 0)
        self.assertEqual(seg["selfdrived_lag_count"], 0)

        # Upserting status only preserves telemetry fields already stored
        db.upsert_segment("seg-keep", route_id="r", miles=5.0, anticipate_frames=200, git_commit="1234567890ab")
        db.upsert_segment("seg-keep", route_id="r", status="archived", miles=5.0)
        kept = db.get_segment("seg-keep")
        self.assertEqual(kept["anticipate_frames"], 200)
        self.assertEqual(kept["git_commit"], "1234567890ab")

        # Ingest JSON soak report produced by scripts/maverick_hil_soak.ps1
        soak_json = root / "hil_soak_20261221.json"
        soak_json.write_text(
          json.dumps({
            "run_id": "hil-soak-20261221",
            "git_commit": "1234567890ab",
            "model_sha256": "cafebabe00112233",
            "mode": "onroad_soak",
            "duration_s": 182.4,
            "passed": True,
            "selfdrived_lag_count": 0,
            "modeld_lag_count": 0,
            "controls_mismatch_count": 0,
            "process_not_running_count": 0,
            "max_stage1_ms": 119.5,
            "thread_isolation_ok": True,
          }),
          encoding="utf-8",
        )
        imported = import_hil_soak_report(db, soak_json)
        self.assertEqual(imported["run_id"], "hil-soak-20261221")
        self.assertTrue(imported["passed"])
        self.assertTrue(imported["thread_isolation_ok"])
        latest = db.get_latest_hil_soak_run(mode="onroad_soak")
        self.assertIsNotNone(latest)
        self.assertEqual(latest["max_stage1_ms"], 119.5)
        self.assertEqual(DEFAULT_REQUIRED_MILES, 100.0)
        self.assertEqual(DEFAULT_MIN_RECALL, 0.98)

  def _init_three_commit_repo(self, repo_dir: Path) -> tuple[str, str, str]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["GIT_AUTHOR_NAME"] = "Test"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = "Test"
    env["GIT_COMMITTER_EMAIL"] = "test@example.com"

    def _git(*args: str) -> str:
      proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        env=env,
        capture_output=True,
        text=True,
        check=True,
      )
      return proc.stdout.strip()

    _git("init")
    f = repo_dir / "state.txt"
    f.write_text("old\n", encoding="utf-8")
    _git("add", "state.txt")
    _git("commit", "-m", "old")
    c_old = _git("rev-parse", "HEAD")

    f.write_text("base\n", encoding="utf-8")
    _git("add", "state.txt")
    _git("commit", "-m", "base")
    c_base = _git("rev-parse", "HEAD")

    f.write_text("new\n", encoding="utf-8")
    _git("add", "state.txt")
    _git("commit", "-m", "new")
    c_new = _git("rev-parse", "HEAD")
    return c_old, c_base, c_new

  def test_min_baseline_commit_excludes_pre_fix_miles_faults_and_clips(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      repo_dir = root / "repo"
      c_old, c_base, c_new = self._init_three_commit_repo(repo_dir)

      with FlywheelDB(root / "fw.sqlite") as db:
        # Pre-baseline segment with lots of miles & RT/safety/watchdog faults
        db.upsert_segment(
          "seg-old",
          route_id="r-old",
          miles=60.0,
          git_commit=c_old,
          anticipate_frames=500,
          controls_mismatch_count=5,
          process_not_running_count=3,
          watchdog_disabled_count=10,
          safety_trip_count=2,
        )
        db.add_mined_clip(
          "clip-old-safety",
          "seg-old",
          1,
          "safety_invariant_trip",
          str(root / "old.png"),
          {"watchdog_mode": "DISABLED"},
        )
        # Empty-commit segment must also be excluded when baseline is active
        db.upsert_segment(
          "seg-empty",
          route_id="r-empty",
          miles=20.0,
          git_commit="",
          anticipate_frames=200,
          controls_mismatch_count=1,
        )
        # Post-baseline segments (exact match c_base + descendant c_new)
        db.upsert_segment(
          "seg-base",
          route_id="r-base",
          miles=45.0,
          git_commit=c_base,
          anticipate_frames=400,
        )
        db.upsert_segment(
          "seg-new",
          route_id="r-new",
          miles=60.0,
          git_commit=c_new,
          anticipate_frames=600,
        )
        for idx in range(DEFAULT_MIN_GOLDEN_CLIPS):
          cid = f"clip-g-{idx:02d}"
          img = str(root / f"{cid}.png")
          db.add_mined_clip(cid, "seg-new", idx, "osm_hit_vision_miss", img, {"watchdog_mode": "FULL"})
          db.add_review_item(
            f"item-{cid}",
            cid,
            img,
            "osm_hit_vision_miss",
            approved_boxes=[{"cls": "stop_sign", "bbox_norm": [0.4, 0.4, 0.5, 0.5]}],
            status="approved",
            split="golden",
          )
        db.add_model_version(
          "v010-wa",
          onnx_path=str(root / "stage1.onnx"),
          sha256="deadbeef12345678",
          metrics={"stop_and_red_recall": 0.991},
          gates_passed=True,
          promoted=True,
          active_on_device=True,
        )
        db.add_hil_soak_run(
          "soak-new",
          git_commit=c_new,
          model_sha256="deadbeef12345678",
          mode="onroad_soak",
          duration_s=180.0,
          passed=True,
          max_stage1_ms=105.0,
          thread_isolation_ok=True,
        )

        # Without baseline filter: legacy behavior is 100% unchanged
        g_no_base = evaluate_shadow_graduation(db)
        self.assertEqual(g_no_base["min_baseline_commit"], "")
        self.assertEqual(g_no_base["pre_baseline_segments_excluded"], 0)
        self.assertEqual(g_no_base["pre_baseline_miles_excluded"], 0.0)
        self.assertEqual(g_no_base["real_wa_miles"], 185.0)
        self.assertFalse(g_no_base["gates"]["rt_health_clean"])
        self.assertFalse(g_no_base["gates"]["safety_and_watchdog_clean"])

        # With baseline = c_base: pre-fix miles, faults, and clips are cleanly excluded
        g_base = evaluate_shadow_graduation(db, min_baseline_commit=c_base[:10], repo_dir=repo_dir)
        self.assertEqual(g_base["min_baseline_commit"], c_base[:10])
        self.assertEqual(g_base["pre_baseline_segments_excluded"], 2)
        self.assertEqual(g_base["pre_baseline_miles_excluded"], 80.0)
        self.assertEqual(g_base["real_wa_miles"], 105.0)
        self.assertTrue(g_base["gates"]["real_wa_miles"])
        self.assertTrue(g_base["gates"]["rt_health_clean"])
        self.assertTrue(g_base["gates"]["safety_and_watchdog_clean"])
        self.assertTrue(g_base["active_ready"], msg=f"Unexpected blockers: {g_base['blockers']}")

        # Post-baseline RT fault MUST still fail Gate 2
        db.update_segment("seg-new", controls_mismatch_count=1)
        g_rt_fail = evaluate_shadow_graduation(db, min_baseline_commit=c_base, repo_dir=repo_dir)
        self.assertFalse(g_rt_fail["gates"]["rt_health_clean"])
        self.assertFalse(g_rt_fail["active_ready"])
        db.update_segment("seg-new", controls_mismatch_count=0)

        # Post-baseline clip safety trip MUST still fail Gate 3
        db.add_mined_clip(
          "clip-post-safety",
          "seg-base",
          9,
          "safety_invariant_trip",
          str(root / "post.png"),
        )
        g_saf_fail = evaluate_shadow_graduation(db, min_baseline_commit=c_base, repo_dir=repo_dir)
        self.assertFalse(g_saf_fail["gates"]["safety_and_watchdog_clean"])
        self.assertFalse(g_saf_fail["active_ready"])

  def test_min_baseline_commit_prevents_pre_fix_miles_from_satisfying_100mi_gate(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      repo_dir = root / "repo"
      c_old, c_base, c_new = self._init_three_commit_repo(repo_dir)
      with FlywheelDB(root / "fw.sqlite") as db:
        db.upsert_segment("seg-old", route_id="r1", miles=120.0, git_commit=c_old, anticipate_frames=1000)
        db.upsert_segment("seg-new", route_id="r2", miles=5.0, git_commit=c_new, anticipate_frames=100)
        g = evaluate_shadow_graduation(db, min_baseline_commit=c_base, repo_dir=repo_dir)
        self.assertEqual(g["real_wa_miles"], 5.0)
        self.assertEqual(g["pre_baseline_segments_excluded"], 1)
        self.assertEqual(g["pre_baseline_miles_excluded"], 120.0)
        self.assertFalse(g["gates"]["real_wa_miles"])
        self.assertIn("pre-baseline", g["gate_details"][0]["reason"])

  def test_commit_meets_baseline_and_config_env(self) -> None:
    self.assertTrue(_commit_meets_baseline("389f40fff448", "389f40f", repo_dir=None))
    self.assertFalse(_commit_meets_baseline("", "389f40f", repo_dir=None))
    self.assertFalse(_commit_meets_baseline("abcdef123456", "389f40f", repo_dir=None))
    with mock.patch.dict(os.environ, {"MAVERICK_GRADUATION_MIN_BASELINE_COMMIT": " d674339 "}):
      cfg = FlywheelConfig.from_env()
      self.assertEqual(cfg.graduation_min_baseline_commit, "d674339")
      self.assertEqual(cfg.to_dict()["graduation_min_baseline_commit"], "d674339")

  def test_stage_scoped_active_models_and_null_recall_block(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with FlywheelDB(root / "fw.sqlite") as db:
        _seed_passing_state(db, root, model_sha="deadbeef12345678")
        # Activate Stage-2 TL and Stage-2 SL models — MUST NOT clear Stage-1 active_on_device!
        db.add_model_version(
          "stage2_tl_20261223_061857",
          onnx_path=str(root / "stage2_tl_32x64_fp32.onnx"),
          sha256="a4d56fc1946941b5",
          metrics={"stage": "stage2_tl", "val_acc": 0.9587},
          gates_passed=True,
          promoted=True,
          active_on_device=True,
        )
        db.add_model_version(
          "stage2_sl_20261223_061939",
          onnx_path=str(root / "stage2_sl_48x48_fp32.onnx"),
          sha256="dcd97b359d9e9e59",
          metrics={"stage": "stage2_sl", "val_acc": 0.8286},
          gates_passed=True,
          promoted=True,
          active_on_device=True,
        )
        self.assertEqual(db.get_active_model_version(stage="stage1")["version_id"], "v010-wa")  # type: ignore[index]
        self.assertEqual(db.get_active_model_version(stage="stage2_tl")["version_id"], "stage2_tl_20261223_061857")  # type: ignore[index]
        self.assertEqual(db.get_active_model_version(stage="stage2_sl")["version_id"], "stage2_sl_20261223_061939")  # type: ignore[index]

        # Graduation MUST still evaluate Stage-1 (passes both Gate 5 & Gate 6!)
        g = evaluate_shadow_graduation(db, expected_git_commit="a1b2c3d4e5f6")
        self.assertTrue(g["active_ready"], msg=f"Unexpected blockers: {g['blockers']}")

        # Replacing Stage-1 keeps both Stage-2 models active
        db.add_model_version(
          "v011-wa",
          onnx_path=str(root / "stage1_v011.onnx"),
          sha256="deadbeef12345678",
          metrics={"stop_and_red_recall": None, "recall": 1.0},
          gates_passed=True,
          promoted=True,
          active_on_device=True,
        )
        self.assertFalse(db.get_model_version("v010-wa")["active_on_device"])  # type: ignore[index]
        self.assertTrue(db.get_model_version("stage2_tl_20261223_061857")["active_on_device"])  # type: ignore[index]
        self.assertTrue(db.get_model_version("stage2_sl_20261223_061939")["active_on_device"])  # type: ignore[index]

        # Explicit stop_and_red_recall=None MUST FAIL Gate 5 (never masked by recall=1.0!)
        g_null = evaluate_shadow_graduation(db, expected_git_commit="a1b2c3d4e5f6")
        self.assertFalse(g_null["gates"]["stop_and_red_recall"])
        self.assertIsNone(g_null["stop_and_red_recall"])
        self.assertFalse(g_null["active_ready"])


if __name__ == "__main__":
  unittest.main()
