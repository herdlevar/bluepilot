"""Tests for forensic rlog.zst drive auditor (scripts/analyze_drive_logs.py).

Verifies:
  1. Zero crashes on real Ford Maverick rlog.zst segments (specifically regression-testing
     the ModelDataV2.frameDrops AttributeError and vehicleParameters/lateralDelay/controllerStateBP).
  2. Resilient recovery on BOTH truncated zstd streams AND truncated trailing Cap'n Proto messages.
  3. Accurate extraction of selfdrivedLagging, modeldLagging, controlsMismatch, processNotRunning,
     carControl.cruiseControl.cancel, controllerStateBP.{activeLateralMode,curvatureDeviationLimited},
     vehicleParameters.steerRatio, modelV2.{frameDropPerc,frameAge}, and anticipateState.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[4]
LOCAL_ROUTES_DIR = REPO_ROOT / "routes"


def _load_analyzer_module():
  script_path = REPO_ROOT / "scripts" / "analyze_drive_logs.py"
  spec = importlib.util.spec_from_file_location("maverick_analyze_drive_logs", script_path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


_ANALYZER = _load_analyzer_module()
_load_log_schema = _ANALYZER._load_log_schema
analyze_segment = _ANALYZER.analyze_segment


def _has_capnp_zstd() -> bool:
  try:
    import capnp  # noqa: F401
    import zstandard  # noqa: F401
    return True
  except ImportError:
    return False


@unittest.skipUnless(_has_capnp_zstd(), "pycapnp and zstandard required for forensic rlog tests")
class TestAnalyzeDriveLogs(unittest.TestCase):
  def test_real_maverick_routes_decode_without_frame_drops_crash(self) -> None:
    segs = sorted(p for p in LOCAL_ROUTES_DIR.glob("00000*") if (p / "rlog.zst").is_file())
    if not segs:
      self.skipTest("No local routes/*/rlog.zst segments present")

    # Test first real route thoroughly and verify true ~60s duration & BP telemetry
    r = analyze_segment(segs[0] / "rlog.zst")
    self.assertFalse(r["truncated"])
    self.assertGreater(r["events_decoded"], 1000)
    self.assertGreater(r["duration_s"], 50.0)
    self.assertLess(r["duration_s"], 75.0)
    self.assertGreater(r["modeld"]["frames"], 100)
    self.assertIn("drop_perc_max", r["modeld"])
    self.assertIn("frame_age_max", r["modeld"])
    self.assertNotIn("drops_total", r["modeld"])
    self.assertIsNotNone(r["lateral"]["steer_ratio_learned"])
    self.assertIsNotNone(r["lateral"]["lat_delay_s"])
    self.assertTrue(r["lateral"]["active_lateral_modes"])

  def test_synthetic_rlog_extracts_lag_cancel_lateral_and_anticipate_fields(self) -> None:
    import zstandard as zstd

    log_schema = _load_log_schema()
    chunks: list[bytes] = []

    # 1. modelV2 with frameDropPerc and frameAge
    e1 = log_schema.Event.new_message()
    e1.logMonoTime = 1_000_000_000
    mv2 = e1.init("modelV2")
    mv2.frameDropPerc = 1.75
    mv2.frameAge = 3
    mv2.modelExecutionTime = 0.029
    chunks.append(e1.to_bytes())

    # 2. onroadEvents with selfdrivedLagging + processNotRunning
    e2 = log_schema.Event.new_message()
    e2.logMonoTime = 2_000_000_000
    evs = e2.init("onroadEvents", 2)
    evs[0].name = "selfdrivedLagging"
    evs[1].name = "processNotRunning"
    chunks.append(e2.to_bytes())

    # 3. carControl with cruiseControl.cancel = True
    e3 = log_schema.Event.new_message()
    e3.logMonoTime = 3_000_000_000
    cc = e3.init("carControl")
    cc.latActive = True
    cc.actuators.curvature = 0.012
    cc.cruiseControl.cancel = True
    chunks.append(e3.to_bytes())

    # 4. controllerStateBP with angle mode + curvatureDeviationLimited
    e4 = log_schema.Event.new_message()
    e4.logMonoTime = 4_000_000_000
    cbp = e4.init("controllerStateBP")
    cbp.activeLateralMode = "angle"
    cbp.curvatureDeviationLimited = True
    cbp.angleRateLimited = True
    chunks.append(e4.to_bytes())

    # 5. vehicleParameters with steerRatio
    e5 = log_schema.Event.new_message()
    e5.logMonoTime = 5_000_000_000
    vp = e5.init("vehicleParameters")
    vp.valid = True
    vp.steerRatio = 17.85
    vp.angleOffsetDeg = 0.42
    vp.stiffnessFactor = 0.96
    chunks.append(e5.to_bytes())

    # 6. anticipateState with safety trip + inferMs
    e6 = log_schema.Event.new_message()
    e6.logMonoTime = 6_000_000_000
    ant = e6.init("anticipateState")
    ant.valid = True
    ant.enabled = True
    ant.shadowMode = True
    ant.inferMs = 88.5
    ant.watchdogMode = "full10Hz"
    ant.state = "clear"
    ant.reason = "safety_invariant_trip:test"
    chunks.append(e6.to_bytes())

    raw_stream = b"".join(chunks)
    cctx = zstd.ZstdCompressor()
    with tempfile.TemporaryDirectory() as tmp:
      full_path = Path(tmp) / "rlog.zst"
      full_path.write_bytes(cctx.compress(raw_stream))

      res = analyze_segment(full_path)
      self.assertFalse(res["truncated"])
      self.assertEqual(res["events_decoded"], 6)
      self.assertAlmostEqual(res["modeld"]["drop_perc_max"], 1.75, places=2)
      self.assertEqual(res["modeld"]["frame_age_max"], 3)
      self.assertEqual(res["onroad_events"]["selfdrivedLagging"], 1)
      self.assertEqual(res["onroad_events"]["processNotRunning"], 1)
      self.assertEqual(res["lateral"]["cc_cancel_frames"], 1)
      self.assertEqual(res["lateral"]["active_lateral_modes"]["angle"], 1)
      self.assertEqual(res["lateral"]["curvature_deviation_limited_frames"], 1)
      self.assertEqual(res["lateral"]["angle_rate_limited_frames"], 1)
      self.assertAlmostEqual(res["lateral"]["steer_ratio_learned"], 17.85, places=2)
      self.assertEqual(res["anticipate"]["frames"], 1)
      self.assertEqual(res["anticipate"]["safety_trips"], 1)

      # Truncated trailing Cap'n Proto message (chop 25 bytes off raw stream before compressing)
      trunc_capnp_path = Path(tmp) / "trunc_capnp.rlog.zst"
      trunc_capnp_path.write_bytes(cctx.compress(raw_stream[:-25]))
      res_tc = analyze_segment(trunc_capnp_path)
      self.assertTrue(res_tc["truncated"])
      self.assertEqual(res_tc["events_decoded"], 5)
      self.assertEqual(res_tc["lateral"]["cc_cancel_frames"], 1)
      self.assertAlmostEqual(res_tc["lateral"]["steer_ratio_learned"], 17.85, places=2)

      # Truncated zstd frame (chop trailing compressed bytes)
      compressed = cctx.compress(raw_stream)
      trunc_zstd_path = Path(tmp) / "trunc_zstd.rlog.zst"
      trunc_zstd_path.write_bytes(compressed[: max(12, len(compressed) - 18)])
      res_tz = analyze_segment(trunc_zstd_path)
      self.assertTrue(res_tz["truncated"])
      self.assertIsNotNone(res_tz["truncation_error"])


if __name__ == "__main__":
  unittest.main()
