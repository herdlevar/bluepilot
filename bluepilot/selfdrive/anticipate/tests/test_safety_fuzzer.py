"""10,000-Tick Adversarial Safety Fuzzer, Runtime Watchdog & Closed-Loop MPC Smoothness Tests.

Hammers `AnticipatePlanner`, `WeatherGuard`, `SafetyInvariantWatchdog`, and
`long_hook.combine_anticipate_decision` with chaotic real-world failure modes:
  - GPS teleports (+/- 500 m under WA evergreens / tunnels)
  - NaN / +/-inf speeds, accelerations, distances, and confidences
  - 10 Hz LED PWM RED <-> GREEN <-> OFF traffic light flicker
  - Simultaneous gas + brake + resume presses
  - Mid-braking daemon freeze / stale message timeout (> 0.50 s)
  - Malformed, wrong-bus, and fault-coded Ford CAN frames
  - Sudden espActive / FWD wheel-slip snow transitions

Also simulates a 20 Hz jerk-limited closed-loop Ford Maverick longitudinal MPC
follower to verify smooth handoffs and zero phantom re-braking after release.
"""

from __future__ import annotations

import math
import random
from types import SimpleNamespace
import unittest

from bluepilot.selfdrive.anticipate.long_hook import (
  apply_anticipate_longitudinal,
  combine_anticipate_decision,
)
from bluepilot.selfdrive.anticipate.planner import AnticipatePlanner
from bluepilot.selfdrive.anticipate.safety_watchdog import (
  HARD_DECEL_FLOOR_MPS2,
  MAX_STALE_AGE_S,
  SafetyInvariantWatchdog,
)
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
from bluepilot.selfdrive.anticipate.weather_guard import (
  FORD_BODY_INFO_3_FD1_ADDR,
  FORD_ENGINE_CLIMATE_ADDR,
  FORD_WIPER_STATUS_ADDR,
  decode_ford_weather_can_frames,
  encode_ford_engine_climate_payload,
  encode_ford_wiper_payload,
)


class TestRuntimeSafetyInvariantWatchdog(unittest.TestCase):
  def test_watchdog_trips_and_fails_open_on_every_hard_invariant(self) -> None:
    wd = SafetyInvariantWatchdog()

    # 1. Gas pressed while actuate=True -> fail open immediately
    d1 = AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=False,
      actuate=True,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      a_target_mps2=-1.5,
      should_stop=True,
    )
    r1 = wd.enforce_decision(d1, gas_pressed=True, now_s=1.0)
    self.assertFalse(r1.ok)
    self.assertTrue(r1.fail_open)
    self.assertFalse(d1.actuate)
    self.assertEqual(d1.a_target_mps2, 0.0)
    self.assertFalse(d1.should_stop)
    self.assertIn("safety_invariant_trip:gas_override_actuate", d1.reason)

    # 2. Shadow/snow-shadow with actuate=True -> fail open
    d2 = AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=False,
      weather_shadow_latched=True,
      actuate=True,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      a_target_mps2=-1.2,
    )
    r2 = wd.enforce_decision(d2, gas_pressed=False, now_s=2.0)
    self.assertFalse(r2.ok)
    self.assertFalse(d2.actuate)
    self.assertIn("shadow_mode_actuate", d2.reason)

    # 3. Positive accel & NaN accel & below -3.0 hard floor
    for bad_a, code in ((0.4, "positive_accel_command"), (float("nan"), "non_finite_accel"), (-4.2, "hard_decel_floor_exceeded")):
      d = AnticipateDecision(
        valid=True,
        enabled=True,
        shadow_mode=False,
        actuate=True,
        state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
        a_target_mps2=bad_a,
      )
      res = wd.enforce_decision(d, now_s=3.0)
      self.assertFalse(res.ok)
      self.assertFalse(d.actuate)
      self.assertEqual(d.a_target_mps2, 0.0)
      self.assertIn(code, d.reason)

    # 4. State decel cap exceeded (MAP_PRE_COAST < -0.75) & STOP_AHEAD should_stop=True
    d4 = AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=False,
      actuate=True,
      state=AnticipateStateCode.MAP_PRE_COAST,
      stop_kind=StopKind.STOP_AHEAD,
      a_target_mps2=-1.4,
      should_stop=True,
    )
    r4 = wd.enforce_decision(d4, now_s=4.0)
    self.assertFalse(r4.ok)
    self.assertIn("state_decel_cap_exceeded", d4.reason)
    self.assertIn("non_stopping_kind_stop", d4.reason)
    self.assertGreaterEqual(wd.trip_count, 6)

  def test_long_hook_stale_daemon_timeout_fails_open_immediately(self) -> None:
    wd = SafetyInvariantWatchdog(max_stale_age_s=0.50)
    active_brake = AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=False,
      actuate=True,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      stop_kind=StopKind.STOP_SIGN,
      a_target_mps2=-1.8,
      x_virtual_stop_m=15.0,
      should_stop=False,
    )
    # Fresh (0.10 s) -> applies -1.8 m/s^2
    a_fresh, _ = combine_anticipate_decision(
      active_brake, v_ego=12.0, output_a_target=0.2, output_should_stop=False, msg_age_s=0.10, safety_watchdog=wd
    )
    self.assertAlmostEqual(a_fresh, -1.8, places=2)
    self.assertEqual(wd.trip_count, 0)

    # Stale (0.65 s > 0.50 s, e.g., anticipated crashed mid-braking!) -> fail-open to stock ACC!
    a_stale, stop_stale = combine_anticipate_decision(
      active_brake, v_ego=12.0, output_a_target=0.2, output_should_stop=False, msg_age_s=0.65, safety_watchdog=wd
    )
    self.assertAlmostEqual(a_stale, 0.2, places=3)
    self.assertFalse(stop_stale)
    self.assertEqual(wd.trip_count, 1)

    # Via apply_anticipate_longitudinal using sm.recv_time
    sm = SimpleNamespace(
      data={"anticipateState": active_brake, "carState": SimpleNamespace(gasPressed=False)},
      alive={"anticipateState": True},
      valid={"anticipateState": True},
      recv_time={"anticipateState": 100.0},
    )
    cp = SimpleNamespace(openpilotLongitudinalControl=True)
    sm.__getitem__ = lambda k: sm.data[k]  # type: ignore[attr-defined]

    class _SubMock:
      def __init__(self) -> None:
        self.data = sm.data
        self.alive = sm.alive
        self.valid = sm.valid
        self.recv_time = sm.recv_time

      def __getitem__(self, k: str):
        return self.data[k]

    a_stale_sm, _ = apply_anticipate_longitudinal(
      _SubMock(), cp, v_ego=12.0, output_a_target=0.35, output_should_stop=False, now_s=100.8, safety_watchdog=wd
    )
    self.assertAlmostEqual(a_stale_sm, 0.35, places=3)
    self.assertEqual(wd.trip_count, 2)


class TestAdversarialSafetyFuzzer(unittest.TestCase):
  def test_10000_tick_seeded_chaos_fuzzer_zero_safety_violations(self) -> None:
    """Hammer planner + WeatherGuard + SafetyWatchdog + long_hook across 10,000 chaotic ticks."""
    rng = random.Random(20261221)
    planner = AnticipatePlanner(HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID))
    wd_daemon = SafetyInvariantWatchdog()
    wd_hook = SafetyInvariantWatchdog()

    bad_floats = (float("nan"), float("inf"), float("-inf"), -50.0, 0.0, 1e6)
    all_lights = tuple(TrafficLightState)
    all_kinds = tuple(StopKind)
    all_wd_modes = tuple(WatchdogMode)

    ts = 1000.0
    lat, lon = 47.38899, -122.61950

    for tick in range(10000):
      ts += 0.1
      # Periodically reset snow-shadow latch so both active & latched paths get hammered
      if tick % 750 == 0:
        planner.weather_guard.reset_latch()

      # Random GPS teleport jumps (+/- 500 m) or smooth motion
      if rng.random() < 0.05:
        lat += rng.uniform(-0.005, 0.005)
        lon += rng.uniform(-0.005, 0.005)
      else:
        lat += 0.000012

      # Chaotic CAN batch (mix of valid 0x083/0x178, 0x3B3 dimming, junk bytes, wrong bus)
      can_batch = []
      if rng.random() < 0.4:
        can_batch.append(
          (FORD_WIPER_STATUS_ADDR, encode_ford_wiper_payload(wiper_stat=rng.randint(0, 15)), rng.choice([0, 0, 1]))
        )
      if rng.random() < 0.4:
        t_val = None if rng.random() < 0.15 else rng.uniform(-25.0, 42.0)
        can_batch.append(
          (FORD_ENGINE_CLIMATE_ADDR, encode_ford_engine_climate_payload(ambient_temp_c=t_val, qf=rng.randint(0, 3)), 0)
        )
      if rng.random() < 0.3:
        can_batch.append((FORD_BODY_INFO_3_FD1_ADDR, bytes.fromhex("4488c20c10000002"), 0))
      if rng.random() < 0.2:
        can_batch.append((rng.randint(0, 0x7FF), bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 8))), 0))

      can_reading = decode_ford_weather_can_frames(can_batch)

      # Inject occasional NaN/inf speeds, simultaneous gas+brake+resume, espActive spikes
      v_ego = rng.choice(bad_floats) if rng.random() < 0.03 else rng.uniform(0.0, 35.0)
      gas_pressed = rng.random() < 0.15
      brake_pressed = rng.random() < 0.10
      resume_pressed = rng.random() < 0.05
      shadow_mode = rng.random() < 0.20

      ego = EgoState(
        v_ego_mps=v_ego,
        a_ego_mps2=rng.choice(bad_floats) if rng.random() < 0.02 else rng.uniform(-3.0, 2.0),
        lat=lat,
        lon=lon,
        bearing_deg=rng.uniform(0.0, 360.0),
        gas_pressed=gas_pressed,
        brake_pressed=brake_pressed,
        resume_pressed=resume_pressed,
        standstill=(math.isfinite(v_ego) and v_ego < 0.15),
        cruise_enabled=rng.random() < 0.9,
        v_cruise_mps=rng.uniform(10.0, 32.0),
        gps_valid=rng.random() < 0.85,
        timestamp_s=ts,
        left_blinker=rng.random() < 0.15,
        esp_active=rng.random() < 0.005,
        wheel_slip_mps=rng.uniform(0.0, 2.5) if rng.random() < 0.03 else 0.0,
        wipers_on=bool(can_reading.wipers_on),
        ambient_temp_c=can_reading.ambient_temp_c,
        cam_snow_glare=rng.random() < 0.05,
        cam_wet_glare=rng.random() < 0.08,
        hv_soc_perc=rng.choice([-1.0, rng.uniform(35.0, 82.0)]),
        hv_soc_max_perc=78.0,
        hv_volt_actual=rng.uniform(190.0, 230.0),
        hv_volt_high_limit=224.0,
        lead_present=rng.random() < 0.35,
        lead_d_rel_m=rng.uniform(3.0, 80.0),
        lead_v_lead_mps=rng.uniform(0.0, 25.0),
        weather_mode=rng.choice([int(WeatherMode.AUTO), int(WeatherMode.AUTO), int(WeatherMode.WET)]),
        speed_limit_mode=rng.choice([0, 1, 2]),
        speed_limit_offset_mph=rng.choice([0, 5, 10]),
        green_chime_enabled=True,
      )

      anchor = None
      if rng.random() < 0.55:
        d_map = rng.choice(bad_floats) if rng.random() < 0.03 else rng.uniform(-5.0, 220.0)
        anchor = MapAnchor(
          node_id=rng.randint(1, 5),
          lat=lat + 0.0004,
          lon=lon,
          kind=rng.choice([StopKind.STOP_SIGN, StopKind.TRAFFIC_SIGNAL, StopKind.RAILWAY_CROSSING]),
          d_map_m=d_map,
          along_x_m=d_map,
          lateral_y_m=rng.uniform(-4.0, 4.0),
        )

      # Include 10 Hz LED PWM RED <-> GREEN <-> OFF flicker detections
      dets: list[VisionDetection] = []
      for det_i in range(rng.randint(0, 3)):
        kind = rng.choice(all_kinds)
        d_vis = rng.choice(bad_floats) if rng.random() < 0.03 else rng.uniform(0.5, 220.0)
        dets.append(
          VisionDetection(
            track_id=det_i + 1,
            cls="traffic_light" if kind == StopKind.TRAFFIC_SIGNAL else "stop_sign",
            stop_kind=kind,
            light_state=rng.choice(all_lights),
            confidence=rng.choice(bad_floats) if rng.random() < 0.02 else rng.uniform(0.0, 1.0),
            light_confidence=rng.uniform(0.0, 1.0),
            distance_m=d_vis,
            lateral_offset_m=rng.uniform(-4.0, 4.0),
            in_forward_cone=rng.random() < 0.85,
            hits=rng.randint(1, 10),
            closing_rate_mps=rng.uniform(-2.0, 12.0),
            bbox_growth_rate=rng.uniform(0.0, 0.3),
            brake_lights_on=rng.random() < 0.3,
            speed_limit_mph=rng.choice([0, 25, 35, 45, 55]),
            timestamp_s=ts,
          )
        )

      watchdog = WatchdogStatus(
        mode=rng.choice(all_wd_modes),
        cpu_temp_c=rng.uniform(45.0, 92.0),
        infer_ms=rng.uniform(30.0, 260.0),
        timestamp_s=ts,
      )
      curves = [(rng.uniform(10.0, 180.0), rng.uniform(0.0, 0.03))] if rng.random() < 0.25 else None

      dec = planner.update(
        ego,
        map_anchor=anchor,
        detections=dets,
        watchdog=watchdog,
        enabled=True,
        shadow_mode=shadow_mode,
        upcoming_curves=curves,
        dt=0.1,
      )

      # Every single planner output MUST pass SafetyInvariantWatchdog with ZERO trips!
      audit = wd_daemon.enforce_decision(dec, gas_pressed=gas_pressed, now_s=ts)
      self.assertTrue(audit.ok, f"tick={tick} planner invariant tripped: {audit.to_dict()}")

      # Combine with random ACC/leadOne output (including hard lead braking) + occasional stale timeout
      acc_a = rng.uniform(-3.2, 1.5)
      acc_stop = rng.random() < 0.05
      stale_age = 0.85 if rng.random() < 0.02 else rng.uniform(0.0, 0.20)
      final_a, final_stop = combine_anticipate_decision(
        dec,
        v_ego=max(0.0, v_ego) if math.isfinite(v_ego) else 0.0,
        output_a_target=acc_a,
        output_should_stop=acc_stop,
        gas_pressed=gas_pressed,
        msg_age_s=stale_age,
        safety_watchdog=wd_hook,
        now_s=ts,
      )

      # Core safety invariants must NEVER fail across all 10,000 ticks:
      self.assertTrue(math.isfinite(final_a), f"tick={tick} non-finite final_a")
      self.assertLessEqual(final_a, acc_a + 1e-4, f"tick={tick} leadOne priority violated")
      if gas_pressed or shadow_mode or dec.weather_shadow_latched or stale_age > MAX_STALE_AGE_S:
        self.assertAlmostEqual(final_a, acc_a, places=4, msg=f"tick={tick} failed passthrough")
        self.assertEqual(final_stop, acc_stop, msg=f"tick={tick} stop flag mutated during passthrough")
      if dec.actuate and stale_age <= MAX_STALE_AGE_S:
        self.assertGreaterEqual(dec.a_target_mps2, HARD_DECEL_FLOOR_MPS2 - 1e-4)
        self.assertLessEqual(dec.a_target_mps2, 1e-4)

    self.assertEqual(wd_daemon.trip_count, 0)


class TestClosedLoopLongitudinalMpcSmoothness(unittest.TestCase):
  def test_20hz_closed_loop_approach_handoff_and_gas_release_smoothness(self) -> None:
    """Verify jerk-limited closed-loop Maverick MPC smoothness & zero phantom re-braking."""
    planner = AnticipatePlanner(HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID))
    wd = SafetyInvariantWatchdog()

    dt = 0.05  # 20 Hz longitudinal_planner cadence
    v_ego = 20.0  # ~45 mph WA arterial
    a_actual = 0.0
    x_ego = 0.0
    x_stop = 175.0
    peak_jerk = 0.0
    max_decel = 0.0
    seen_states: list[AnticipateStateCode] = []

    lat_base, lon_base = 47.38899, -122.61950
    meters_per_deg_lat = 111320.0

    # Phase A: Full approach CLEAR -> MAP_PRE_COAST -> VISION_CONFIRMED_BRAKING -> STOPPED_HOLD
    for step in range(420):  # up to 21 seconds
      t_s = step * dt
      d_rem = x_stop - x_ego
      lat = lat_base + (x_ego / meters_per_deg_lat)

      ego = EgoState(
        v_ego_mps=v_ego,
        a_ego_mps2=a_actual,
        lat=lat,
        lon=lon_base,
        bearing_deg=0.0,
        standstill=(v_ego < 0.08),
        cruise_enabled=True,
        v_cruise_mps=20.0,
        timestamp_s=t_s,
        hv_soc_perc=58.0,
      )
      anchor = MapAnchor(
        node_id=9001,
        lat=lat_base + (x_stop / meters_per_deg_lat),
        lon=lon_base,
        kind=StopKind.STOP_SIGN,
        d_map_m=d_rem,
        along_x_m=d_rem,
        lateral_y_m=0.0,
      )
      dets = []
      if d_rem <= 115.0:
        dets.append(
          VisionDetection(
            track_id=1,
            cls="stop_sign",
            stop_kind=StopKind.STOP_SIGN,
            confidence=0.88,
            distance_m=max(1.0, d_rem),
            lateral_offset_m=1.2,
            in_forward_cone=True,
            hits=6,
            timestamp_s=t_s,
          )
        )

      dec = planner.update(ego, map_anchor=anchor, detections=dets, enabled=True, shadow_mode=False, dt=dt)
      self.assertTrue(wd.enforce_decision(dec, gas_pressed=False, now_s=t_s).ok)
      if not seen_states or seen_states[-1] != dec.state:
        seen_states.append(dec.state)

      # Stock Chill/ACC wants gentle cruise acceleration toward 20 m/s
      acc_a = min(0.8, (20.0 - v_ego) * 0.4)
      a_cmd, should_stop = combine_anticipate_decision(
        dec, v_ego=v_ego, output_a_target=acc_a, output_should_stop=False, msg_age_s=0.02, safety_watchdog=wd
      )

      # Jerk-limited longitudinal MPC actuator plant (1.5 m/s^3 comfort slew)
      max_da = 1.5 * dt
      a_next = max(a_actual - max_da, min(a_actual + max_da, a_cmd))
      if should_stop and v_ego < 0.25:
        a_next = min(a_next, -0.4)
      jerk = abs(a_next - a_actual) / dt
      peak_jerk = max(peak_jerk, jerk)
      max_decel = min(max_decel, a_next)

      a_actual = a_next
      v_ego = max(0.0, v_ego + a_actual * dt)
      x_ego += v_ego * dt

      if dec.state == AnticipateStateCode.STOPPED_HOLD and v_ego < 0.05:
        break

    self.assertIn(AnticipateStateCode.MAP_PRE_COAST, seen_states)
    self.assertIn(AnticipateStateCode.VISION_CONFIRMED_BRAKING, seen_states)
    self.assertIn(AnticipateStateCode.STOPPED_HOLD, seen_states)
    self.assertLessEqual(peak_jerk, 1.60, f"MPC jerk exceeded comfort bound: {peak_jerk:.2f} m/s^3")
    self.assertGreaterEqual(max_decel, -2.15, f"Peak decel exceeded comfort envelope: {max_decel:.2f} m/s^2")
    self.assertGreater(x_stop - x_ego, 0.5, "Must stop cleanly before stop line (no overshoot)")
    self.assertLess(x_stop - x_ego, 9.0, "Must stop reasonably close to stop line")

    # Phase B: Driver taps gas to roll through stop sign -> lifts off gas -> ZERO phantom re-braking!
    for step in range(80):  # 4 seconds accelerating through intersection
      t_s = 30.0 + step * dt
      gas_now = step < 12  # press gas for 0.6 s then release
      d_rem = x_stop - x_ego
      lat = lat_base + (x_ego / meters_per_deg_lat)
      ego = EgoState(
        v_ego_mps=v_ego,
        a_ego_mps2=a_actual,
        lat=lat,
        lon=lon_base,
        bearing_deg=0.0,
        gas_pressed=gas_now,
        standstill=(v_ego < 0.08),
        cruise_enabled=True,
        v_cruise_mps=20.0,
        timestamp_s=t_s,
      )
      dec = planner.update(ego, map_anchor=anchor, detections=dets, enabled=True, shadow_mode=False, dt=dt)
      a_cmd, should_stop = combine_anticipate_decision(
        dec, v_ego=v_ego, output_a_target=0.8, output_should_stop=False, gas_pressed=gas_now, msg_age_s=0.02
      )
      # Must NEVER re-brake after lifting off gas while clearing the stop sign!
      self.assertAlmostEqual(a_cmd, 0.8, places=3, msg=f"Phantom re-brake on post-release step {step}!")
      self.assertFalse(should_stop)
      v_ego = min(15.0, v_ego + 1.2 * dt)
      x_ego += v_ego * dt


if __name__ == "__main__":
  unittest.main()
