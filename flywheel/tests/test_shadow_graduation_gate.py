"""Tests for Strict 100-Mile Shadow-to-Active Graduation Gate and safety_invariant_trip mining."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import urllib.request

from flywheel.config import FlywheelConfig
from flywheel.control_center import FlywheelControlCenter
from flywheel.hard_case_miner import REASON_SAFETY_INVARIANT_TRIP, VALID_MINE_REASONS
from flywheel.storage import FlywheelDB


class TestShadowGraduationGate(unittest.TestCase):
  def test_four_strict_gates_block_until_all_pass_and_expose_api(self) -> None:
    self.assertIn(REASON_SAFETY_INVARIANT_TRIP, VALID_MINE_REASONS)
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      cfg = FlywheelConfig(hot_root=root, cold_routes_root=root / "cold")
      with FlywheelDB(cfg.db_path) as db:
        # Initial state: 0 miles, 0 golden -> SHADOW REQUIRED
        g0 = db.get_shadow_graduation_status()
        self.assertFalse(g0["active_ready"])
        self.assertEqual(g0["status_label"], "SHADOW REQUIRED")
        self.assertFalse(g0["gates"]["real_wa_miles"])
        self.assertTrue(g0["gates"]["zero_phantom_stops"])
        self.assertFalse(g0["gates"]["stop_and_red_recall"])
        self.assertTrue(g0["gates"]["safety_and_watchdog_clean"])

        # Add 105 WA miles + golden clip + active model with 98.5% recall -> ACTIVE-READY
        db.upsert_segment("seg-wa-1", route_id="r1", status="archived", miles=60.0)
        db.upsert_segment("seg-wa-2", route_id="r2", status="archived", miles=45.0)
        db.add_mined_clip("clip-g1", "seg-wa-1", 10, "osm_hit_vision_miss", str(root / "g1.png"))
        db.add_review_item(
          "item-g1",
          "clip-g1",
          str(root / "g1.png"),
          "osm_hit_vision_miss",
          approved_boxes=[{"cls": "stop_sign", "xyxy": [0.4, 0.4, 0.5, 0.5]}],
          status="approved",
          split="golden",
        )
        db.add_model_version(
          "v003-wa",
          onnx_path=str(root / "m.onnx"),
          sha256="abc",
          metrics={"stop_and_red_recall": 0.985},
          gates_passed=True,
          promoted=True,
          active_on_device=True,
        )

        g_pass = db.get_shadow_graduation_status()
        self.assertTrue(g_pass["active_ready"])
        self.assertEqual(g_pass["status_label"], "ACTIVE-READY")
        self.assertEqual(g_pass["miles_progress_pct"], 100.0)
        self.assertTrue(all(g_pass["gates"].values()))

        # A single safety_invariant_trip immediately revokes ACTIVE-READY
        db.add_mined_clip("clip-trip", "seg-wa-2", 25, REASON_SAFETY_INVARIANT_TRIP, str(root / "trip.png"))
        g_trip = db.get_shadow_graduation_status()
        self.assertFalse(g_trip["active_ready"])
        self.assertFalse(g_trip["gates"]["safety_and_watchdog_clean"])
        self.assertEqual(g_trip["safety_invariant_trips"], 1)

        # Verify HTTP GET /api/graduation on live Control Center
        cc = FlywheelControlCenter(cfg, db=db, host="127.0.0.1", port=0)
        cc.start()
        try:
          with urllib.request.urlopen(f"http://127.0.0.1:{cc.port}/api/graduation", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(body["ok"])
            self.assertEqual(body["graduation"]["status_label"], "SHADOW REQUIRED")
            self.assertEqual(body["graduation"]["safety_invariant_trips"], 1)
        finally:
          cc.stop()


if __name__ == "__main__":
  unittest.main()
