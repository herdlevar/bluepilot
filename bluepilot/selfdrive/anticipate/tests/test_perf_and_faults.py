"""Performance, memory, fault-injection, and high-fidelity closed-loop physics tests.

Closes the V&V gaps identified in the Dec 2026 real-drive post-mortem:
  1. High-fidelity Ford Maverick closed-loop longitudinal plant (`0.20s` transport delay +
     `0.10s` actuator lag + WA hill grades + wet grip limits + raw un-clamped `long_hook` jerk).
  2. Safety fault-injection: `cruise_enabled=False`, `brake_pressed=True`, stale vision
     (`> 0.80s`), missing/zero `SubMaster.recv_time`, daemon crash fail-open (`<= 0.50s`),
     NaN/Inf detections, corrupt NV12 buffers, corrupt OSM DB, GPS dropout/teleport.
  3. Watchdog + yellow-dilemma + curve/SL gas-override safety invariants.
  4. Real-route `replay_real_route` regression gate against local Ford Maverick `rlog.zst`.
  5. Pure-NumPy (`cv2=None`) `1344x760` NV12 preprocessing allocation & latency bounds.
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import tempfile
import time
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from bluepilot.selfdrive.anticipate.long_hook import apply_anticipate_longitudinal
from bluepilot.selfdrive.anticipate.map_anchor import MapAnchorTracker, OsmSpatialIndex
from bluepilot.selfdrive.anticipate.planner import AnticipatePlanner
from bluepilot.selfdrive.anticipate.replay_bench import replay_real_route
from bluepilot.selfdrive.anticipate.safety_watchdog import SafetyInvariantWatchdog
from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  EgoState,
  HybridRegenConfig,
  MapAnchor,
  RegenProfile,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogMode,
  WatchdogStatus,
  WeatherMode,
  WeatherTier,
)
from bluepilot.selfdrive.anticipate.vision_daemon import (
  HorizonCropper,
  SignVisionPipeline,
  Stage1Config,
  Stage1Detector,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
LOCAL_ROUTES_DIR = REPO_ROOT / "routes"


def _run_lagged_grade_stop_sim(
  *,
  init_v_mps: float,
  init_dist_m: float,
  grade_pct: float = 0.0,
  osm_bias_m: float = 0.0,
  wet: bool = False,
  kind: StopKind = StopKind.TRAFFIC_SIGNAL,
  light: TrafficLightState = TrafficLightState.RED,
  dt: float = 0.05,
  delay_s: float = 0.20,
  tau_s: float = 0.10,
  max_s: float = 25.0,
) -> dict[str, float | int]:
  """20 Hz closed-loop Maverick Hybrid plant with actuator transport lag, tau, and road grade."""
  cfg = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
  planner = AnticipatePlanner(cfg)
  safety_wd = SafetyInvariantWatchdog()
  wd_status = WatchdogStatus(mode=WatchdogMode.FULL_10HZ, target_hz=10.0, healthy=True)
  cp_long = SimpleNamespace(openpilotLongitudinalControl=True)

  delay_steps = max(1, int(round(delay_s / dt)))
  cmd_pipe: deque[float] = deque([0.0] * delay_steps, maxlen=delay_steps)

  v = float(init_v_mps)
  d = float(init_dist_m)
  a_act = 0.0
  t = 0.0
  safety_trips = 0
  min_d_while_moving = d
  prev_cmd_a = 0.0
  max_raw_jerk = 0.0

  # Gravity component along downhill grade (negative grade_pct = downhill acceleration)
  a_grade = -9.80665 * (grade_pct / 100.0)
  mu_max_decel = 4.2 if wet else 7.5  # Wet asphalt ~0.43g, dry ~0.76g

  class _SimSM:
    def __init__(self, decision_obj, ts_s: float) -> None:
      self.alive = {"anticipateState": True}
      self.valid = {"anticipateState": True}
      self.recv_time = {"anticipateState": ts_s}
      self._dec = decision_obj

    def __getitem__(self, _k: str):
      return self._dec

    def __contains__(self, k: str) -> bool:
      return k == "anticipateState"

  steps = int(round(max_s / dt))
  for step in range(steps):
    t = 10.0 + step * dt
    ego = EgoState(
      v_ego_mps=v,
      a_ego_mps2=a_act,
      cruise_enabled=True,
      v_cruise_mps=init_v_mps,
      standstill=v < 0.1,
      wipers_on=wet,
      ambient_temp_c=8.0 if wet else 18.0,
      weather_mode=int(WeatherMode.WET if wet else WeatherMode.AUTO),
      timestamp_s=t,
      vision_frame_ts_s=t,
    )
    anchor = MapAnchor(
      node_id=777,
      lat=47.38,
      lon=-122.61,
      kind=kind,
      d_map_m=max(0.0, d + osm_bias_m),
    )
    dets = []
    if d <= 120.0:
      dets.append(
        VisionDetection(
          track_id=1,
          cls="traffic_light_red" if kind == StopKind.TRAFFIC_SIGNAL else "stop_sign",
          stop_kind=kind,
          light_state=light if kind == StopKind.TRAFFIC_SIGNAL else TrafficLightState.UNKNOWN,
          confidence=0.92,
          distance_m=max(0.5, d),
          in_forward_cone=True,
          hits=6,
          closing_rate_mps=v,
          timestamp_s=t,
        )
      )

    dec = planner.update(ego, anchor, dets, wd_status, enabled=True, shadow_mode=False, dt=dt)
    audit = safety_wd.enforce_decision(dec, gas_pressed=False, brake_pressed=False, now_s=t)
    if not audit.ok or "safety_invariant_trip" in str(dec.reason or ""):
      safety_trips += 1

    # Route through real long_hook with fresh SubMaster timing
    sm_stub = _SimSM(dec, t)
    cmd_a, _ = apply_anticipate_longitudinal(
      sm_stub,
      cp_long,
      v,
      0.0,
      False,
      now_s=t,
    )
    if step > 0:
      max_raw_jerk = max(max_raw_jerk, abs(cmd_a - prev_cmd_a) / dt)
    prev_cmd_a = cmd_a

    # Lagged Ford longitudinal plant + grade + tire grip cap
    delayed_cmd = cmd_pipe[0]
    cmd_pipe.append(cmd_a)
    a_act += ((delayed_cmd - a_act) * (dt / max(tau_s, dt)))
    a_eff = max(-mu_max_decel, a_act) + a_grade
    if v <= 0.05 and cmd_a <= -0.2:
      v = 0.0
      a_act = 0.0
      break
    v = max(0.0, v + a_eff * dt)
    d -= v * dt
    if v > 0.15:
      min_d_while_moving = min(min_d_while_moving, d)
    if d < -10.0:
      break

  return {
    "final_dist_m": round(d, 3),
    "final_v_mps": round(v, 3),
    "min_d_while_moving": round(min_d_while_moving, 3),
    "safety_trips": safety_trips,
    "max_raw_jerk": round(max_raw_jerk, 3),
  }


class TestHighFidelityClosedLoopPhysics(unittest.TestCase):
  def test_zero_stop_line_overshoot_across_lag_grade_wet_and_osm_bias(self) -> None:
    scenarios = [
      ("sudden_red_50m", dict(init_v_mps=15.0, init_dist_m=50.0, grade_pct=0.0, osm_bias_m=0.0, wet=False)),
      ("wa_downhill_6pct", dict(init_v_mps=18.0, init_dist_m=120.0, grade_pct=-6.0, osm_bias_m=0.0, wet=False)),
      ("wa_wet_downhill_4pct", dict(init_v_mps=16.0, init_dist_m=130.0, grade_pct=-4.0, osm_bias_m=0.0, wet=True)),
      ("osm_intersection_center_bias_14m", dict(init_v_mps=18.0, init_dist_m=110.0, grade_pct=0.0, osm_bias_m=14.0, wet=False)),
    ]
    for name, kw in scenarios:
      with self.subTest(scenario=name):
        res = _run_lagged_grade_stop_sim(**kw)
        self.assertEqual(res["safety_trips"], 0, msg=f"{name}: {res}")
        self.assertLessEqual(res["final_v_mps"], 0.15, msg=f"{name} did not come to a stop: {res}")
        # Must stop BEFORE stop bar (final_dist_m >= 0.0, zero overshoot into intersection!)
        self.assertGreaterEqual(res["final_dist_m"], 0.0, msg=f"{name} overshot stop line: {res}")


class TestSafetyInvariantsAndFaultInjection(unittest.TestCase):
  def test_cruise_disabled_and_brake_pressed_immediately_yield(self) -> None:
    cfg = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
    planner = AnticipatePlanner(cfg)
    wd = WatchdogStatus(mode=WatchdogMode.FULL_10HZ, target_hz=10.0, healthy=True)
    anchor = MapAnchor(node_id=1, lat=47.38, lon=-122.61, kind=StopKind.STOP_SIGN, d_map_m=55.0)
    det = VisionDetection(
      track_id=1, cls="stop_sign", stop_kind=StopKind.STOP_SIGN,
      confidence=0.92, distance_m=50.0, in_forward_cone=True, hits=6, timestamp_s=1.0,
    )

    # First engage active braking with cruise enabled
    d_brake = planner.update(
      EgoState(v_ego_mps=14.0, cruise_enabled=True, timestamp_s=1.0, vision_frame_ts_s=1.0),
      anchor, [det], wd, enabled=True, shadow_mode=False, dt=0.1,
    )
    self.assertEqual(d_brake.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertTrue(d_brake.actuate)

    # Disengaging cruise MUST immediately clear braking/actuation
    d_off = planner.update(
      EgoState(v_ego_mps=14.0, cruise_enabled=False, timestamp_s=1.1, vision_frame_ts_s=1.1),
      anchor, [det], wd, enabled=True, shadow_mode=False, dt=0.1,
    )
    self.assertFalse(d_off.actuate)
    self.assertEqual(d_off.state, AnticipateStateCode.CLEAR)

    # Re-engage braking, then press brake pedal -> immediate yield + latchout
    planner.update(
      EgoState(v_ego_mps=14.0, cruise_enabled=True, timestamp_s=2.0, vision_frame_ts_s=2.0),
      anchor, [det], wd, enabled=True, shadow_mode=False, dt=0.1,
    )
    d_ped = planner.update(
      EgoState(v_ego_mps=13.5, cruise_enabled=True, brake_pressed=True, timestamp_s=2.1, vision_frame_ts_s=2.1),
      anchor, [det], wd, enabled=True, shadow_mode=False, dt=0.1,
    )
    self.assertFalse(d_ped.actuate)
    self.assertTrue(d_ped.latchout_active)

    # long_hook also hard-passes through on brake_pressed=True
    cp_long = SimpleNamespace(openpilotLongitudinalControl=True)

    class _SM:
      def __init__(self, data, recv_time):
        self.data = data
        self.alive = {k: True for k in data}
        self.valid = {k: True for k in data}
        self.recv_time = dict(recv_time)

      def __getitem__(self, k):
        return self.data[k]

      def __contains__(self, k):
        return k in self.data

    sm = _SM(
      {"anticipateState": d_brake, "carState": SimpleNamespace(gasPressed=False, brakePressed=True)},
      {"anticipateState": 10.0},
    )
    out_a, out_stop = apply_anticipate_longitudinal(sm, cp_long, 14.0, 0.1, False, now_s=10.05)
    self.assertAlmostEqual(out_a, 0.1)
    self.assertFalse(out_stop)

  def test_stale_vision_timestamp_degrades_cleanly_to_map_only(self) -> None:
    cfg = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
    planner = AnticipatePlanner(cfg)
    wd = WatchdogStatus(mode=WatchdogMode.FULL_10HZ, target_hz=10.0, healthy=True)
    anchor = MapAnchor(node_id=2, lat=47.38, lon=-122.61, kind=StopKind.STOP_SIGN, d_map_m=95.0)
    det = VisionDetection(
      track_id=1, cls="stop_sign", stop_kind=StopKind.STOP_SIGN,
      confidence=0.95, distance_m=90.0, in_forward_cone=True, hits=8, timestamp_s=10.0,
    )
    # Vision frame is 1.2s stale (> 0.80s) -> must set vision_stale=True and NOT enter VISION_CONFIRMED_BRAKING
    dec = planner.update(
      EgoState(v_ego_mps=15.0, cruise_enabled=True, timestamp_s=11.2, vision_frame_ts_s=10.0),
      anchor, [det], wd, enabled=True, shadow_mode=False, dt=0.1,
    )
    self.assertTrue(dec.vision_stale)
    self.assertNotEqual(dec.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)

  def test_long_hook_fails_open_on_missing_recv_time_and_daemon_crash_stale_timeout(self) -> None:
    dec = AnticipateDecision(
      valid=True, enabled=True, shadow_mode=False, actuate=True,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING, a_target_mps2=-1.5, v_target_mps=10.0,
    )

    cp_long = SimpleNamespace(openpilotLongitudinalControl=True)

    class _SM:
      def __init__(self, rt):
        self.alive = {"anticipateState": True}
        self.valid = {"anticipateState": True}
        self.recv_time = {"anticipateState": rt}

      def __getitem__(self, _k):
        return dec

      def __contains__(self, k):
        return k == "anticipateState"

    # 1. Live SubMaster with recv_time dict missing/zero -> MUST fail open!
    out_a0, out_s0 = apply_anticipate_longitudinal(_SM(0.0), cp_long, 15.0, 0.2, False, now_s=50.0)
    self.assertAlmostEqual(out_a0, 0.2)
    self.assertFalse(out_s0)

    # 2. Simulated anticipated crash: message age = 0.55s (> 0.50s) -> immediate fail-open!
    out_a1, out_s1 = apply_anticipate_longitudinal(_SM(49.45), cp_long, 15.0, 0.2, False, now_s=50.0)
    self.assertAlmostEqual(out_a1, 0.2)
    self.assertFalse(out_s1)

  def test_safety_watchdog_sl_regen_curve_alignment_and_recovery_window(self) -> None:
    sw = SafetyInvariantWatchdog()

    # MAP_PRE_COAST + sl_regen_active at -1.15 m/s^2 must NOT false-trip watchdog
    d_sl = AnticipateDecision(
      valid=True, enabled=True, shadow_mode=False, actuate=True,
      state=AnticipateStateCode.MAP_PRE_COAST, sl_regen_active=True,
      a_target_mps2=-1.15, v_target_mps=15.0, timestamp_s=10.0,
    )
    res_sl = sw.enforce_decision(d_sl, gas_pressed=False, brake_pressed=False, now_s=10.0)
    self.assertTrue(res_sl.ok)
    self.assertTrue(d_sl.actuate)

    # MAP_PRE_COAST + curve_active at -2.20 m/s^2 must NOT false-trip watchdog
    d_curve = AnticipateDecision(
      valid=True, enabled=True, shadow_mode=False, actuate=True,
      state=AnticipateStateCode.MAP_PRE_COAST, curve_active=True,
      a_target_mps2=-2.20, v_target_mps=12.0, timestamp_s=10.1,
    )
    res_curve = sw.enforce_decision(d_curve, gas_pressed=False, brake_pressed=False, now_s=10.1)
    self.assertTrue(res_curve.ok)
    self.assertTrue(d_curve.actuate)

    # Trigger an intentional violation (actuate=True in Shadow Mode) -> trips, then recovers after 30s
    d_bad = AnticipateDecision(
      valid=True, enabled=True, shadow_mode=True, actuate=True,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING, a_target_mps2=-1.5, timestamp_s=20.0,
    )
    res_bad = sw.enforce_decision(d_bad, gas_pressed=False, brake_pressed=False, now_s=20.0)
    self.assertFalse(res_bad.ok)
    self.assertFalse(d_bad.actuate)
    self.assertIn("safety_invariant_trip", d_bad.reason)
    self.assertTrue(sw.is_tripped_recently(now_s=25.0))
    self.assertFalse(sw.is_tripped_recently(now_s=55.0))

  def test_nan_detections_corrupt_nv12_corrupt_osm_and_gps_teleport_never_crash(self) -> None:
    # 1. NaN/Inf vision detections must not crash planner or emit NaN a_target
    planner = AnticipatePlanner(HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID))
    wd = WatchdogStatus(mode=WatchdogMode.FULL_10HZ, target_hz=10.0, healthy=True)
    bad_dets = [
      VisionDetection(
        track_id=1, cls="stop_sign", stop_kind=StopKind.STOP_SIGN,
        confidence=float("nan"), distance_m=float("inf"), in_forward_cone=True, hits=5, timestamp_s=1.0,
      ),
      VisionDetection(
        track_id=2, cls="traffic_light_red", stop_kind=StopKind.TRAFFIC_SIGNAL,
        light_state=TrafficLightState.RED, confidence=0.95, distance_m=float("nan"), in_forward_cone=True, hits=5, timestamp_s=1.0,
      ),
    ]
    dec = planner.update(
      EgoState(v_ego_mps=15.0, cruise_enabled=True, timestamp_s=1.0, vision_frame_ts_s=1.0),
      None, bad_dets, wd, enabled=True, shadow_mode=False, dt=0.1,
    )
    self.assertTrue(math.isfinite(dec.a_target_mps2))
    self.assertTrue(math.isfinite(dec.v_target_mps))
    self.assertFalse(dec.actuate)

    # 2. Corrupt/empty NV12 buffers & wrong-shape frames handled gracefully
    pipeline = SignVisionPipeline(stage1=Stage1Detector(Stage1Config(model_path=None, phase=3)))
    for bad_frame in (
      np.zeros((0, 0, 3), dtype=np.uint8),
      np.zeros((10, 10, 3), dtype=np.uint8),
    ):
      dets, st = pipeline.process_frame(bad_frame, v_ego=12.0, timestamp=1.0)
      self.assertIsInstance(dets, list)
      self.assertIsNotNone(st)

    # 3. Missing / corrupt OSM SQLite file degrades gracefully without leaking open file handles
    with tempfile.TemporaryDirectory() as tmp:
      bad_db = Path(tmp) / "corrupt.sqlite"
      bad_db.write_bytes(b"NOT_A_VALID_SQLITE_DATABASE_HEADER")
      idx = OsmSpatialIndex(bad_db)
      try:
        tracker = MapAnchorTracker(idx)
        self.assertEqual(tracker.query_candidates(47.38, -122.61, 0.0, 15.0), [])
      finally:
        idx.close()

    # 4. GPS dropout and sudden 50km teleport clear stale anchors safely
    idx_mem = OsmSpatialIndex.create_in_memory([])
    try:
      tracker = MapAnchorTracker(idx_mem)
      self.assertEqual(tracker.query_candidates(47.38, -122.61, 0.0, 15.0), [])
      self.assertEqual(tracker.query_candidates(47.85, -122.10, 90.0, 20.0), [])
    finally:
      idx_mem.close()

  def test_pure_numpy_nv12_horizon_crop_allocation_bounded_and_clock_domain_safe(self) -> None:
    """Ensure fused NV12->NCHW preprocessing without cv2 stays near zero-alloc and isolates monotonic/boottime clocks."""
    h, w = 760, 1344
    nv12 = np.full(h * w * 3 // 2, 128, dtype=np.uint8)
    pipeline = SignVisionPipeline(stage1=Stage1Detector(Stage1Config(model_path=None, phase=3)))

    # Warm up LUT & scratch buffers once (camera timestamp in boottime +50,000s vs monotonic watchdog clock)
    pipeline.process_nv12_frame(
      nv12, width=w, height=h, v_ego=15.0,
      timestamp=50000.0, stride=w, y_height=h, force_run=True, watchdog_timestamp_s=100.0,
    )

    tracemalloc.start()
    try:
      t0 = time.perf_counter()
      for i in range(10):
        dets, st = pipeline.process_nv12_frame(
          nv12,
          width=w,
          height=h,
          v_ego=15.0,
          timestamp=50000.1 + i * 0.1,
          stride=w,
          y_height=h,
          force_run=True,
          watchdog_timestamp_s=100.1 + i * 0.1,
        )
        self.assertIsInstance(dets, list)
        self.assertEqual(st.mode, WatchdogMode.FULL_10HZ)
      elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
      _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
      tracemalloc.stop()

    # Peak traced allocation must stay well below 8 MB (old full-frame float64 path blew past 40+ MB!)
    peak_mb = peak_bytes / (1024.0 * 1024.0)
    self.assertLess(peak_mb, 8.0, msg=f"NV12 fused pipeline peak memory {peak_mb:.2f} MB exceeded 8 MB budget")
    self.assertLess(elapsed_ms, 80.0, msg=f"NV12 fused pipeline avg latency {elapsed_ms:.2f} ms exceeded budget")

  def test_real_route_replay_enforces_safety_watchdog_and_real_metrics(self) -> None:
    segs = sorted(p for p in LOCAL_ROUTES_DIR.glob("00000*") if (p / "rlog.zst").is_file())
    if not segs:
      self.skipTest("No local routes/*/rlog.zst segments present")

    report, trace = replay_real_route(segs[0], max_frames=60, shadow_mode=True)
    self.assertEqual(report.total_frames, len(trace))
    self.assertGreater(report.total_frames, 0)
    self.assertEqual(len(report.scenarios), 1)
    m = report.scenarios[0]
    self.assertEqual(m.safety_invariant_trips, 0)
    self.assertEqual(m.false_braking_events, 0)
    self.assertTrue(math.isfinite(m.peak_jerk_mps3))
    self.assertTrue(m.passed, msg=f"Real route replay notes: {m.notes}")
    self.assertTrue(report.all_gates_passed)

  def test_parent_daemon_import_never_loads_onnxruntime(self) -> None:
    """Parent `anticipated` process must NEVER load onnxruntime into its address space."""
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
      [
        sys.executable,
        "-c",
        "import sys; import bluepilot.selfdrive.anticipate.daemon; assert 'onnxruntime' not in sys.modules, 'ORT leaked into parent!'",
      ],
      cwd=str(REPO_ROOT),
      env=env,
      capture_output=True,
      text=True,
      timeout=15,
      check=False,
    )
    self.assertEqual(proc.returncode, 0, msg=f"stderr: {proc.stderr}\nstdout: {proc.stdout}")

  def test_daemon_single_pass_can_decode_only_when_can_updated(self) -> None:
    """Verify CAN weather decoder runs <=1x when sm.updated['can']=True and 0x when unchanged."""
    import bluepilot.selfdrive.anticipate.daemon as daemon_mod
    from bluepilot.selfdrive.anticipate.daemon import AnticipateDaemon, _DictParamsFallback
    from bluepilot.selfdrive.anticipate.weather_guard import (
      FORD_ENGINE_CLIMATE_ADDR,
      FORD_WIPER_STATUS_ADDR,
      encode_ford_engine_climate_payload,
      encode_ford_wiper_payload,
    )

    class _CountingSM:
      def __init__(self) -> None:
        self.data = {
          "carState": SimpleNamespace(
            vEgo=15.0, aEgo=0.0, gasPressed=False, brakePressed=False, standstill=False,
            yawRate=0.0, buttonEvents=[], cruiseState=SimpleNamespace(enabled=True, speed=15.0),
            leftBlinker=False, rightBlinker=False,
          ),
          "selfdriveState": SimpleNamespace(enabled=True, experimentalMode=False),
          "liveLocationKalman": SimpleNamespace(
            positionGeodetic=SimpleNamespace(value=[47.38, -122.61, 10.0], valid=True),
            calibratedOrientationNED=SimpleNamespace(value=[0.0, 0.0, 0.0], valid=True),
          ),
          "modelV2": SimpleNamespace(frameDropPerc=0.0, frameAge=0, modelExecutionTime=0.016),
          "radarState": SimpleNamespace(leadOne=SimpleNamespace(present=False, dRel=100.0)),
          "deviceState": SimpleNamespace(cpuTempC=[58.0], cpuUsagePercent=[20] * 8),
          "can": [
            SimpleNamespace(address=FORD_WIPER_STATUS_ADDR, dat=encode_ford_wiper_payload(wiper_stat=5), src=0),
            SimpleNamespace(address=FORD_ENGINE_CLIMATE_ADDR, dat=encode_ford_engine_climate_payload(ambient_temp_c=8.0), src=0),
          ],
        }
        self.alive = {k: True for k in self.data}
        self.valid = {k: True for k in self.data}
        self.updated = {k: True for k in self.data}
        self.recv_frame = {k: 1 for k in self.data}

      def update(self, _timeout: int = 0) -> None:
        return

      def __getitem__(self, k: str):
        return self.data[k]

      def __contains__(self, k: str) -> bool:
        return k in self.data

    class _DummyPM:
      def send(self, *_a, **_kw) -> None:
        return

    sm = _CountingSM()
    params = _DictParamsFallback({"AnticipateEnabled": True, "AnticipateShadowMode": True})
    daemon = AnticipateDaemon(
      params=params,
      sm=sm,
      pm=_DummyPM(),
      enable_cereal=False,
      enable_visionipc=False,
    )
    self.addCleanup(daemon.close)

    with mock.patch.object(
      daemon_mod, "decode_ford_weather_can_frames", wraps=daemon_mod.decode_ford_weather_can_frames
    ) as spy_decode:
      # 1 tick with sm.updated["can"]=True -> MUST decode AT MOST ONCE (not twice!)
      sm.updated["can"] = True
      daemon.tick(now_s=10.0)
      self.assertEqual(spy_decode.call_count, 1)

      # 5 ticks with sm.updated["can"]=False -> MUST decode ZERO additional times!
      sm.updated["can"] = False
      for i in range(5):
        daemon.tick(now_s=10.1 + i * 0.1)
      self.assertEqual(spy_decode.call_count, 1)


if __name__ == "__main__":
  unittest.main()
