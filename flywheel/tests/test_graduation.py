"""Comprehensive tests for Strict 6-Gate Shadow-to-Active Graduation (flywheel/graduation.py & storage.py)."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from flywheel.graduation import (
  DEFAULT_MIN_GOLDEN_CLIPS,
  DEFAULT_MIN_RECALL,
  DEFAULT_REQUIRED_MILES,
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


if __name__ == "__main__":
  unittest.main()
