"""Unit tests for AnticipatePlanner, Early-Glide Hybrid Regen, PSCM Curve Envelope,
and long_hook safety invariants.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

from bluepilot.selfdrive.anticipate.long_hook import apply_anticipate_longitudinal, combine_anticipate_decision
from bluepilot.selfdrive.anticipate.planner import (
  AnticipatePlanner,
  compute_hybrid_regen_headroom,
  compute_pscm_curve_speed,
  compute_yellow_dilemma_decel,
)
from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  AudioCue,
  EgoState,
  HybridRegenConfig,
  MapAnchor,
  RegenProfile,
  SpeedLimitMode,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogMode,
  WatchdogStatus,
  WeatherMode,
  WeatherTier,
)

_BASE_LAT = 45.500000
_BASE_LON = -122.650000


def _lat_north(meters: float) -> float:
  return _BASE_LAT + meters / 111_132.954


def _make_anchor(
  d_map_m: float,
  kind: StopKind = StopKind.STOP_SIGN,
  node_id: int = 1001,
  stop_north_m: float = 160.0,
) -> MapAnchor:
  return MapAnchor(
    node_id=node_id,
    lat=_lat_north(stop_north_m),
    lon=_BASE_LON,
    kind=kind,
    bearing_deg=0.0,
    along_x_m=d_map_m,
    lateral_y_m=0.0,
    d_map_m=d_map_m,
    confidence=0.95,
  )


def _make_stop_det(
  distance_m: float,
  *,
  hits: int = 6,
  confidence: float = 0.85,
  closing_rate_mps: float = 15.0,
  in_forward_cone: bool = True,
  right_of_path: bool = True,
  bbox_norm: tuple[float, float, float, float] = (0.62, 0.42, 0.68, 0.50),
  track_id: int = 11,
) -> VisionDetection:
  return VisionDetection(
    track_id=track_id,
    cls="stop_sign",
    stop_kind=StopKind.STOP_SIGN,
    confidence=confidence,
    bbox_norm=bbox_norm,
    distance_m=distance_m,
    in_forward_cone=in_forward_cone,
    right_of_path=right_of_path,
    hits=hits,
    closing_rate_mps=closing_rate_mps,
    bbox_growth_rate=0.05,
  )


def _make_light_det(
  distance_m: float,
  light_state: TrafficLightState,
  *,
  hits: int = 6,
  confidence: float = 0.88,
  light_confidence: float = 0.88,
  closing_rate_mps: float = 15.0,
  track_id: int = 21,
) -> VisionDetection:
  return VisionDetection(
    track_id=track_id,
    cls="traffic_light",
    stop_kind=StopKind.TRAFFIC_SIGNAL,
    light_state=light_state,
    confidence=confidence,
    light_confidence=light_confidence,
    distance_m=distance_m,
    in_forward_cone=True,
    hits=hits,
    closing_rate_mps=closing_rate_mps,
    bbox_growth_rate=0.04,
  )


class TestEarlyGlideKinematicsAndProfiles(unittest.TestCase):
  def test_profiles_and_defaults(self) -> None:
    early = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
    normal = HybridRegenConfig.from_profile(RegenProfile.NORMAL)
    assertive = HybridRegenConfig.from_profile(RegenProfile.ASSERTIVE)

    self.assertAlmostEqual(early.max_jerk_mps3, 0.90)
    self.assertAlmostEqual(early.stop_margin_m, 2.80)
    self.assertAlmostEqual(early.feather_speed_mps, 2.50)
    self.assertAlmostEqual(early.feather_decel_mps2, 0.40)
    self.assertAlmostEqual(early.pscm_lat_accel_cap_mps2, 1.65)
    self.assertAlmostEqual(normal.pscm_lat_accel_cap_mps2, 1.85)
    self.assertAlmostEqual(assertive.pscm_lat_accel_cap_mps2, 2.05)
    self.assertAlmostEqual(early.pscm_kappa_max_inv_m, 0.018)

  def test_closed_loop_45mph_early_glide_stop_smoothness_and_feathering(self) -> None:
    """Simulate a 45 mph (20.1 m/s) approach to a confirmed stop sign 160m ahead."""
    planner = AnticipatePlanner(RegenProfile.EARLY_GLIDE_HYBRID)
    dt = 0.1
    v_ego = 20.1
    x_ego = 0.0
    x_stop = 160.0
    prev_a = 0.0
    max_jerk = 0.0
    min_accel = 0.0
    low_speed_accels: list[float] = []
    entered_hold = False
    t = 0.0

    for _ in range(400):
      d_rem = x_stop - x_ego
      ego = EgoState(
        v_ego_mps=v_ego,
        a_ego_mps2=prev_a,
        lat=_lat_north(x_ego),
        lon=_BASE_LON,
        bearing_deg=0.0,
        v_cruise_mps=20.1,
        standstill=(v_ego < 0.05),
        timestamp_s=t,
      )
      anchor = _make_anchor(d_rem, StopKind.STOP_SIGN, node_id=501, stop_north_m=x_stop)
      det = _make_stop_det(d_rem, closing_rate_mps=max(v_ego, 0.1))
      dec = planner.update(ego, anchor, [det], enabled=True, shadow_mode=False, dt=dt)

      if dec.state == AnticipateStateCode.STOPPED_HOLD:
        entered_hold = True
        self.assertTrue(dec.should_stop)
        self.assertEqual(dec.v_target_mps, 0.0)
        break

      self.assertEqual(dec.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
      self.assertTrue(dec.actuate)

      jerk = abs(dec.a_target_mps2 - prev_a) / dt
      max_jerk = max(max_jerk, jerk)
      min_accel = min(min_accel, dec.a_target_mps2)
      if 0.2 <= v_ego <= 2.2:
        low_speed_accels.append(dec.a_target_mps2)

      prev_a = dec.a_target_mps2
      # Integrate point-mass kinematics
      v_next = max(0.0, v_ego + dec.a_target_mps2 * dt)
      x_ego += 0.5 * (v_ego + v_next) * dt
      v_ego = v_next
      t += dt

    self.assertTrue(entered_hold, f"Failed to reach STOPPED_HOLD (v={v_ego:.2f}, d={x_stop - x_ego:.2f})")
    # Strict S-curve jerk compliance (<= 0.9 m/s^3)
    self.assertLessEqual(max_jerk, 0.90 + 1e-6)
    # Peak decel stays inside comfort / hybrid regen envelope (never exceeds -2.0 m/s^2)
    self.assertGreaterEqual(min_accel, -2.0)
    self.assertLessEqual(min_accel, -0.8)  # actually uses hybrid regen sweet spot
    # Zero-lurch final feathering below 2.5 m/s: settles near -0.40 m/s^2
    self.assertTrue(low_speed_accels)
    self.assertGreaterEqual(min(low_speed_accels), -0.55)
    self.assertAlmostEqual(low_speed_accels[-1], -0.40, delta=0.10)
    # Stops cleanly before the stop line (around 2.8m margin, never overshooting 0.0m)
    final_d_rem = x_stop - x_ego
    self.assertGreater(final_d_rem, 1.0)
    self.assertLess(final_d_rem, 5.0)


class TestFusionAndDisagreementRules(unittest.TestCase):
  def test_map_only_never_exceeds_075_mps2(self) -> None:
    planner = AnticipatePlanner(RegenProfile.EARLY_GLIDE_HYBRID)
    # Even at high speed and closer distance with no vision lock, map-only MUST cap <= 0.75
    for i in range(30):
      ego = EgoState(v_ego_mps=22.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=i * 0.1)
      anchor = _make_anchor(d_map_m=max(20.0, 150.0 - i * 4.0), kind=StopKind.STOP_SIGN)
      dec = planner.update(ego, anchor, detections=[], enabled=True, shadow_mode=False, dt=0.1)
      self.assertEqual(dec.state, AnticipateStateCode.MAP_PRE_COAST)
      self.assertGreaterEqual(dec.a_target_mps2, -0.75)
      self.assertGreaterEqual(dec.a_target_mps2, -0.70 - 1e-6)
      self.assertTrue(dec.actuate)

  def test_map_pre_coast_releases_on_green_light(self) -> None:
    planner = AnticipatePlanner()
    ego = EgoState(v_ego_mps=18.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    anchor = _make_anchor(d_map_m=140.0, kind=StopKind.TRAFFIC_SIGNAL, node_id=2001)

    dec1 = planner.update(ego, anchor, detections=[], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec1.state, AnticipateStateCode.MAP_PRE_COAST)
    self.assertEqual(dec1.audio_cue, AudioCue.SOFT_LOCK_TICK)

    # Vision confirms GREEN light -> smooth release to CLEAR
    green = _make_light_det(110.0, TrafficLightState.GREEN)
    ego2 = EgoState(v_ego_mps=17.5, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.5)
    dec2 = planner.update(ego2, anchor, detections=[green], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec2.state, AnticipateStateCode.CLEAR)
    self.assertEqual(dec2.a_target_mps2, 0.0)
    self.assertFalse(dec2.actuate)

  def test_map_pre_coast_releases_after_passing_unconfirmed(self) -> None:
    planner = AnticipatePlanner()
    ego1 = EgoState(v_ego_mps=15.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    anchor = _make_anchor(d_map_m=100.0, kind=StopKind.TRAFFIC_SIGNAL, node_id=2002)
    dec1 = planner.update(ego1, anchor, detections=[], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec1.state, AnticipateStateCode.MAP_PRE_COAST)

    # Ego passes clearance window unconfirmed (no anchor ahead)
    ego2 = EgoState(v_ego_mps=15.0, lat=_lat_north(105.0), lon=_BASE_LON, timestamp_s=7.0)
    dec2 = planner.update(ego2, None, detections=[], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec2.state, AnticipateStateCode.CLEAR)
    self.assertFalse(dec2.actuate)

  def test_unmapped_vision_stop_sign_5_frame_geometry_and_closing_gates(self) -> None:
    planner = AnticipatePlanner()
    ego = EgoState(v_ego_mps=14.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)

    # 1..4 consecutive frames MUST NOT trigger braking
    for hits in (1, 2, 3, 4):
      det = _make_stop_det(75.0, hits=hits, closing_rate_mps=14.0, right_of_path=True, in_forward_cone=True)
      dec = planner.update(ego, None, [det], enabled=True, shadow_mode=False, dt=0.1)
      self.assertEqual(dec.state, AnticipateStateCode.CLEAR)

    # 5 frames, but wrong geometry (not right-of-path) -> MUST NOT trigger
    det_left = _make_stop_det(
      70.0, hits=5, closing_rate_mps=14.0, right_of_path=False, bbox_norm=(0.15, 0.42, 0.21, 0.50)
    )
    self.assertEqual(planner.update(ego, None, [det_left], enabled=True, shadow_mode=False, dt=0.1).state, AnticipateStateCode.CLEAR)

    # 5 frames, outside forward cone -> MUST NOT trigger
    det_wide = _make_stop_det(70.0, hits=5, closing_rate_mps=14.0, in_forward_cone=False, right_of_path=True)
    self.assertEqual(planner.update(ego, None, [det_wide], enabled=True, shadow_mode=False, dt=0.1).state, AnticipateStateCode.CLEAR)

    # 5 frames, non-positive closing rate -> MUST NOT trigger
    det_receding = _make_stop_det(70.0, hits=5, closing_rate_mps=0.0, in_forward_cone=True, right_of_path=True)
    self.assertEqual(planner.update(ego, None, [det_receding], enabled=True, shadow_mode=False, dt=0.1).state, AnticipateStateCode.CLEAR)

    # 5 frames + forward-cone right-of-path + positive closing rate -> CONFIRMED BRAKING!
    det_valid = _make_stop_det(70.0, hits=5, closing_rate_mps=14.0, in_forward_cone=True, right_of_path=True)
    dec_ok = planner.update(ego, None, [det_valid], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_ok.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertTrue(dec_ok.actuate)
    self.assertLess(dec_ok.a_target_mps2, 0.0)

  def test_yellow_dilemma_zone_stop_vs_commit_and_hysteresis(self) -> None:
    # Stop side: v=15 m/s, d=60 m, d_margin=2.8 -> a_req = 225 / 114.4 = 1.967 <= 2.2 => STOP
    self.assertLessEqual(compute_yellow_dilemma_decel(15.0, 60.0, 2.8), 2.2)
    planner_stop = AnticipatePlanner()
    ego_stop = EgoState(v_ego_mps=15.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    anchor_stop = _make_anchor(60.0, StopKind.TRAFFIC_SIGNAL, node_id=3001)
    yellow_far = _make_light_det(60.0, TrafficLightState.YELLOW)
    dec_stop = planner_stop.update(ego_stop, anchor_stop, [yellow_far], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_stop.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertTrue(dec_stop.actuate)

    # Commit side (point of no return): v=18 m/s, d=45 m -> a_req = 324 / 84.4 = 3.84 > 2.2 => YELLOW_COMMIT
    self.assertGreater(compute_yellow_dilemma_decel(18.0, 45.0, 2.8), 2.2)
    planner_commit = AnticipatePlanner()
    ego_commit = EgoState(v_ego_mps=18.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    anchor_near = _make_anchor(45.0, StopKind.TRAFFIC_SIGNAL, node_id=3002)
    yellow_near = _make_light_det(45.0, TrafficLightState.YELLOW)
    dec_commit = planner_commit.update(ego_commit, anchor_near, [yellow_near], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_commit.state, AnticipateStateCode.YELLOW_COMMIT)
    self.assertEqual(dec_commit.a_target_mps2, 0.0)
    self.assertFalse(dec_commit.actuate)
    self.assertEqual(dec_commit.audio_cue, AudioCue.YELLOW_COMMIT_WARN)

    # Hysteresis: 0.5s later light flips RED right before stop line -> stays YELLOW_COMMIT (never slams brakes!)
    red_late = _make_light_det(35.0, TrafficLightState.RED)
    dec_hyst = planner_commit.update(
      EgoState(v_ego_mps=18.0, lat=_lat_north(10.0), lon=_BASE_LON, timestamp_s=0.5),
      _make_anchor(35.0, StopKind.TRAFFIC_SIGNAL, node_id=3002),
      [red_late],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(dec_hyst.state, AnticipateStateCode.YELLOW_COMMIT)
    self.assertEqual(dec_hyst.a_target_mps2, 0.0)
    self.assertFalse(dec_hyst.actuate)

  def test_phase2_distant_stopped_vehicle_early_regen(self) -> None:
    planner = AnticipatePlanner()
    ego = EgoState(v_ego_mps=20.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    veh = VisionDetection(
      track_id=88,
      cls="vehicle_rear",
      stop_kind=StopKind.STOPPED_VEHICLE,
      confidence=0.80,
      distance_m=130.0,
      in_forward_cone=True,
      hits=4,
      closing_rate_mps=18.0,
      brake_lights_on=True,
    )
    for i in range(15):
      ego.timestamp_s = i * 0.1
      dec = planner.update(ego, None, [veh], enabled=True, shadow_mode=False, dt=0.1)
      self.assertEqual(dec.state, AnticipateStateCode.MAP_PRE_COAST)
      self.assertEqual(dec.stop_kind, StopKind.STOPPED_VEHICLE)
      self.assertGreaterEqual(dec.a_target_mps2, -0.80 - 1e-6)
    self.assertLessEqual(dec.a_target_mps2, -0.75)

  def test_watchdog_disabled_degrades_cleanly_to_map_only(self) -> None:
    planner = AnticipatePlanner()
    ego = EgoState(v_ego_mps=18.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    anchor = _make_anchor(90.0, StopKind.STOP_SIGN, node_id=4001)
    det = _make_stop_det(90.0)
    wd_dead = WatchdogStatus(mode=WatchdogMode.DISABLED, cpu_temp_c=86.0, infer_ms=270.0, healthy=False, reason="overtemp")

    dec = planner.update(ego, anchor, [det], watchdog=wd_dead, enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec.state, AnticipateStateCode.MAP_PRE_COAST)
    self.assertEqual(dec.audio_cue, AudioCue.WATCHDOG_DEGRADED)
    self.assertGreaterEqual(dec.a_target_mps2, -0.75)


class TestStandstillHoldAndZeroRelatchOverride(unittest.TestCase):
  def _bring_to_standstill_hold(self, planner: AnticipatePlanner, node_id: int = 7001) -> MapAnchor:
    stop_pos = 50.0
    anchor = _make_anchor(3.0, StopKind.STOP_SIGN, node_id=node_id, stop_north_m=stop_pos)
    det = _make_stop_det(3.0, closing_rate_mps=0.2)
    ego = EgoState(v_ego_mps=0.05, lat=_lat_north(stop_pos - 3.0), lon=_BASE_LON, standstill=True, timestamp_s=0.0)
    dec = planner.update(ego, anchor, [det], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec.state, AnticipateStateCode.STOPPED_HOLD)
    self.assertEqual(dec.audio_cue, AudioCue.HOLD_CHIME)
    self.assertTrue(dec.should_stop)
    return anchor

  def test_standstill_hold_never_auto_proceeds(self) -> None:
    planner = AnticipatePlanner()
    anchor = self._bring_to_standstill_hold(planner, node_id=7001)
    green = _make_light_det(3.0, TrafficLightState.GREEN)
    for i in range(1, 20):
      ego = EgoState(v_ego_mps=0.0, lat=_lat_north(47.0), lon=_BASE_LON, standstill=True, timestamp_s=i * 0.1)
      dec = planner.update(ego, anchor, [green], enabled=True, shadow_mode=False, dt=0.1)
      self.assertEqual(dec.state, AnticipateStateCode.STOPPED_HOLD)
      self.assertTrue(dec.should_stop)
      self.assertEqual(dec.v_target_mps, 0.0)

  def test_gas_release_and_zero_relatch_after_liftoff(self) -> None:
    planner = AnticipatePlanner()
    anchor = self._bring_to_standstill_hold(planner, node_id=7002)
    det = _make_stop_det(3.0, track_id=99)

    # Driver taps gas -> immediately transitions to DRIVER_RELEASED_LATCHOUT
    ego_gas = EgoState(v_ego_mps=0.5, lat=_lat_north(47.0), lon=_BASE_LON, gas_pressed=True, timestamp_s=1.0)
    dec_rel = planner.update(ego_gas, anchor, [det], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_rel.state, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT)
    self.assertTrue(dec_rel.latchout_active)
    self.assertEqual(dec_rel.a_target_mps2, 0.0)
    self.assertFalse(dec_rel.should_stop)
    self.assertFalse(dec_rel.actuate)

    # Driver LIFTS OFF GAS immediately while still at the same intersection -> MUST NEVER re-slam brakes!
    for i in range(1, 30):
      ego_lift = EgoState(
        v_ego_mps=4.0,
        lat=_lat_north(47.0 + i * 0.4),
        lon=_BASE_LON,
        gas_pressed=False,
        timestamp_s=1.0 + i * 0.1,
      )
      dec_after = planner.update(ego_lift, anchor, [det], enabled=True, shadow_mode=False, dt=0.1)
      self.assertEqual(dec_after.state, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT)
      self.assertEqual(dec_after.a_target_mps2, 0.0)
      self.assertFalse(dec_after.actuate)
      self.assertFalse(dec_after.should_stop)

    # After > 15s cooldown AND > 25m away from intersection -> clears to CLEAR
    ego_far = EgoState(v_ego_mps=12.0, lat=_lat_north(120.0), lon=_BASE_LON, gas_pressed=False, timestamp_s=18.0)
    dec_clear = planner.update(ego_far, None, [], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_clear.state, AnticipateStateCode.CLEAR)
    self.assertFalse(dec_clear.latchout_active)

  def test_resume_button_releases_standstill_hold_with_zero_relatch(self) -> None:
    planner = AnticipatePlanner()
    anchor = self._bring_to_standstill_hold(planner, node_id=7003)

    # Steering wheel RES/+ releases STOPPED_HOLD cleanly
    ego_res = EgoState(v_ego_mps=0.0, lat=_lat_north(47.0), lon=_BASE_LON, resume_pressed=True, timestamp_s=1.0)
    dec_res = planner.update(ego_res, anchor, [], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_res.state, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT)
    self.assertFalse(dec_res.should_stop)
    self.assertFalse(dec_res.actuate)

    # Button released on next frame -> still latched out, zero re-braking!
    ego_go = EgoState(v_ego_mps=2.5, lat=_lat_north(48.0), lon=_BASE_LON, resume_pressed=False, timestamp_s=1.2)
    dec_go = planner.update(ego_go, anchor, [], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_go.state, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT)
    self.assertEqual(dec_go.a_target_mps2, 0.0)
    self.assertFalse(dec_go.actuate)

  def test_gas_override_during_map_pre_coast_prevents_relatch(self) -> None:
    planner = AnticipatePlanner()
    anchor = _make_anchor(90.0, StopKind.STOP_SIGN, node_id=7004, stop_north_m=90.0)
    ego1 = EgoState(v_ego_mps=15.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    self.assertEqual(planner.update(ego1, anchor, [], enabled=True, shadow_mode=False, dt=0.1).state, AnticipateStateCode.MAP_PRE_COAST)

    # Press gas mid-coast
    ego2 = EgoState(v_ego_mps=15.0, lat=_lat_north(10.0), lon=_BASE_LON, gas_pressed=True, timestamp_s=0.5)
    self.assertEqual(
      planner.update(ego2, _make_anchor(80.0, node_id=7004, stop_north_m=90.0), [], enabled=True, shadow_mode=False, dt=0.1).state,
      AnticipateStateCode.DRIVER_RELEASED_LATCHOUT,
    )

    # Release gas -> stays latched out for same node_id
    ego3 = EgoState(v_ego_mps=15.0, lat=_lat_north(20.0), lon=_BASE_LON, gas_pressed=False, timestamp_s=1.2)
    dec3 = planner.update(ego3, _make_anchor(70.0, node_id=7004, stop_north_m=90.0), [], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec3.state, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT)
    self.assertFalse(dec3.actuate)


class TestPscmCurveEnvelope(unittest.TestCase):
  def test_pscm_curve_speed_by_profile_and_kappa_ceiling(self) -> None:
    early = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
    normal = HybridRegenConfig.from_profile(RegenProfile.NORMAL)
    assertive = HybridRegenConfig.from_profile(RegenProfile.ASSERTIVE)

    # Moderate curve kappa=0.010 (R=100m, <= 0.018)
    v_e = compute_pscm_curve_speed(0.010, early)
    v_n = compute_pscm_curve_speed(0.010, normal)
    v_a = compute_pscm_curve_speed(0.010, assertive)
    self.assertAlmostEqual(v_e, math.sqrt(1.65 / 0.010), places=4)
    self.assertAlmostEqual(v_n, math.sqrt(1.85 / 0.010), places=4)
    self.assertAlmostEqual(v_a, math.sqrt(2.05 / 0.010), places=4)
    self.assertLess(v_e, v_n)
    self.assertLess(v_n, v_a)

    # Tight ramp exceeding PSCM kappa_max=0.018 applies conservative rolloff
    v_ceiling = compute_pscm_curve_speed(0.018, early)
    v_tight = compute_pscm_curve_speed(0.025, early)
    self.assertLess(v_tight, math.sqrt(1.65 / 0.025))
    self.assertAlmostEqual(v_tight, v_ceiling * (0.018 / 0.025), places=4)

  def test_early_curve_regen_and_gas_override_and_stop_priority(self) -> None:
    planner = AnticipatePlanner(RegenProfile.EARLY_GLIDE_HYBRID)
    ego = EgoState(v_ego_mps=20.0, v_cruise_mps=22.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    # Tight curve 115m ahead (d_eff = 100m with 15m pre-apex buffer): v_curve = sqrt(1.65/0.01) = 12.845 m/s
    # a_req = (400 - 165) / 200 = 1.175 m/s^2 (right in Maverick hybrid regen sweet spot!)
    curves = [(115.0, 0.010)]

    for i in range(20):
      ego.timestamp_s = i * 0.1
      dec = planner.update(ego, None, [], enabled=True, shadow_mode=False, dt=0.1, upcoming_curves=curves)
    self.assertEqual(dec.state, AnticipateStateCode.CLEAR)
    self.assertTrue(dec.curve_active)
    self.assertTrue(dec.actuate)
    self.assertAlmostEqual(dec.curve_v_target_mps, math.sqrt(1.65 / 0.010), places=2)
    self.assertLessEqual(dec.a_target_mps2, -0.80)
    self.assertGreaterEqual(dec.a_target_mps2, -1.50)

    # Gas pedal overrides curve regen immediately without fighting driver
    ego_gas = EgoState(v_ego_mps=20.0, v_cruise_mps=22.0, gas_pressed=True, timestamp_s=2.5)
    dec_gas = planner.update(ego_gas, None, [], enabled=True, shadow_mode=False, dt=0.1, upcoming_curves=curves)
    self.assertFalse(dec_gas.curve_active)
    self.assertFalse(dec_gas.actuate)
    self.assertEqual(dec_gas.a_target_mps2, 0.0)

    # Virtual stop wall wins via min(...) when stricter than curve regen
    planner2 = AnticipatePlanner(RegenProfile.EARLY_GLIDE_HYBRID)
    anchor_close = _make_anchor(95.0, StopKind.STOP_SIGN, node_id=8001)
    det_close = _make_stop_det(95.0, closing_rate_mps=20.0)
    for i in range(30):
      dec_both = planner2.update(
        EgoState(v_ego_mps=20.0, v_cruise_mps=22.0, timestamp_s=i * 0.1),
        anchor_close,
        [det_close],
        enabled=True,
        shadow_mode=False,
        dt=0.1,
        upcoming_curves=[(140.0, 0.008)],
      )
    self.assertEqual(dec_both.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertLess(dec_both.a_target_mps2, -1.5)


class TestShadowModeAndLongHookSafety(unittest.TestCase):
  def test_shadow_mode_computes_full_decision_with_actuate_false(self) -> None:
    planner = AnticipatePlanner()
    ego = EgoState(v_ego_mps=18.0, lat=_BASE_LAT, lon=_BASE_LON, timestamp_s=0.0)
    anchor = _make_anchor(100.0, StopKind.STOP_SIGN, node_id=9001)
    det = _make_stop_det(100.0, closing_rate_mps=18.0)

    dec = planner.update(ego, anchor, [det], enabled=True, shadow_mode=True, dt=0.1)
    self.assertTrue(dec.enabled)
    self.assertTrue(dec.shadow_mode)
    self.assertFalse(dec.actuate)
    self.assertEqual(dec.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertLess(dec.a_target_mps2, 0.0)
    self.assertGreater(dec.x_virtual_stop_m, 0.0)
    self.assertGreaterEqual(dec.v_target_mps, 0.0)
    # JSON-safe dict serialization check
    payload = dec.to_dict()
    self.assertEqual(payload["state_name"], "VISION_CONFIRMED_BRAKING")
    self.assertTrue(payload["shadow_mode"])
    self.assertFalse(payload["actuate"])

  def _make_sm(
    self,
    anticipate_msg: object | None,
    *,
    gas_pressed: bool = False,
    experimental_mode: bool = False,
    alive: bool = True,
    valid: bool = True,
  ) -> object:
    data: dict[str, object] = {
      "carState": SimpleNamespace(gasPressed=gas_pressed),
      "selfdriveState": SimpleNamespace(experimentalMode=experimental_mode),
    }
    alive_map = {"carState": True, "selfdriveState": True}
    valid_map = {"carState": True, "selfdriveState": True}
    if anticipate_msg is not None:
      data["anticipateState"] = anticipate_msg
      alive_map["anticipateState"] = alive
      valid_map["anticipateState"] = valid

    class _MockSM:
      def __init__(self) -> None:
        self.data = data
        self.alive = alive_map
        self.valid = valid_map

      def __getitem__(self, key: str) -> object:
        return self.data[key]

    return _MockSM()

  def test_long_hook_bit_for_bit_passthrough_when_gated_off(self) -> None:
    cp_on = SimpleNamespace(openpilotLongitudinalControl=True)
    cp_off = SimpleNamespace(openpilotLongitudinalControl=False)

    # Missing anticipateState service
    sm_missing = self._make_sm(None)
    self.assertEqual(apply_anticipate_longitudinal(sm_missing, cp_on, 15.0, 0.42, False), (0.42, False))

    # Shadow mode ON -> bit-for-bit unchanged even if aTarget is negative
    msg_shadow = SimpleNamespace(
      valid=True, enabled=True, shadowMode=True, actuate=False,
      state=int(AnticipateStateCode.VISION_CONFIRMED_BRAKING), aTargetMps2=-1.5, xVirtualStopM=40.0,
    )
    self.assertEqual(apply_anticipate_longitudinal(self._make_sm(msg_shadow), cp_on, 15.0, 0.42, False), (0.42, False))

    # Active decision but CP.openpilotLongitudinalControl is False
    msg_active = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=int(AnticipateStateCode.VISION_CONFIRMED_BRAKING), aTargetMps2=-1.5, xVirtualStopM=40.0,
    )
    self.assertEqual(apply_anticipate_longitudinal(self._make_sm(msg_active), cp_off, 15.0, 0.42, False), (0.42, False))

    # Gas pressed -> instant 20 Hz pass-through
    self.assertEqual(
      apply_anticipate_longitudinal(self._make_sm(msg_active, gas_pressed=True), cp_on, 15.0, 0.42, False),
      (0.42, False),
    )

    # Experimental Mode ON -> yields cleanly
    self.assertEqual(
      apply_anticipate_longitudinal(self._make_sm(msg_active, experimental_mode=True), cp_on, 15.0, 0.42, False),
      (0.42, False),
    )

    # Stale / not alive anticipateState -> pass-through
    self.assertEqual(
      apply_anticipate_longitudinal(self._make_sm(msg_active, alive=False), cp_on, 15.0, 0.42, False),
      (0.42, False),
    )

  def test_long_hook_lead_priority_and_safety_clamps(self) -> None:
    cp_on = SimpleNamespace(openpilotLongitudinalControl=True)

    # Real leadOne braking harder (-2.4) MUST beat virtual stop (-1.2)
    msg_brake = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=int(AnticipateStateCode.VISION_CONFIRMED_BRAKING),
      stopKind=int(StopKind.STOP_SIGN), aTargetMps2=-1.2, xVirtualStopM=50.0,
    )
    a_out, stop_out = apply_anticipate_longitudinal(self._make_sm(msg_brake), cp_on, 15.0, -2.4, False)
    self.assertAlmostEqual(a_out, -2.4)
    self.assertFalse(stop_out)

    # Virtual stop braking (-1.2) beats free cruise (+0.5)
    a_out2, stop_out2 = apply_anticipate_longitudinal(self._make_sm(msg_brake), cp_on, 15.0, 0.5, False)
    self.assertAlmostEqual(a_out2, -1.2)
    self.assertFalse(stop_out2)

    # Positive aTarget in anticipateState is clamped to 0.0 (never accelerates past ACC!)
    msg_pos = AnticipateDecision(
      valid=True, enabled=True, shadow_mode=False, actuate=True,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING, a_target_mps2=1.5, x_virtual_stop_m=50.0,
    )
    a_pos, _ = combine_anticipate_decision(msg_pos, 15.0, -0.3, False)
    self.assertAlmostEqual(a_pos, -0.3)

    # Map-only MAP_PRE_COAST is hard-clamped to -0.75 m/s^2 even if upstream requested -2.5
    msg_map_hard = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=int(AnticipateStateCode.MAP_PRE_COAST),
      stopKind=int(StopKind.STOP_SIGN), aTargetMps2=-2.5, xVirtualStopM=80.0,
    )
    a_map, _ = apply_anticipate_longitudinal(self._make_sm(msg_map_hard), cp_on, 18.0, 0.2, False)
    self.assertAlmostEqual(a_map, -0.75)

    # YELLOW_COMMIT and DRIVER_RELEASED_LATCHOUT always pass through unchanged
    for bypass_state in (AnticipateStateCode.YELLOW_COMMIT, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT):
      msg_bypass = SimpleNamespace(
        valid=True, enabled=True, shadowMode=False, actuate=True,
        state=int(bypass_state), aTargetMps2=-2.0, xVirtualStopM=10.0,
      )
      self.assertEqual(apply_anticipate_longitudinal(self._make_sm(msg_bypass), cp_on, 15.0, 0.3, False), (0.3, False))

    # STOPPED_HOLD requests standstill hold (should_stop=True)
    msg_hold = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=int(AnticipateStateCode.STOPPED_HOLD), aTargetMps2=-0.4, xVirtualStopM=0.0,
    )
    a_hold, stop_hold = apply_anticipate_longitudinal(self._make_sm(msg_hold), cp_on, 0.05, 0.5, False)
    self.assertAlmostEqual(a_hold, -0.4)
    self.assertTrue(stop_hold)

    # Curve-active in CLEAR state applies gentle curve regen
    msg_curve = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=int(AnticipateStateCode.CLEAR), curveActive=True, aTargetMps2=-1.1, xVirtualStopM=-1.0,
    )
    a_curve, stop_curve = apply_anticipate_longitudinal(self._make_sm(msg_curve), cp_on, 18.0, 0.4, False)
    self.assertAlmostEqual(a_curve, -1.1)
    self.assertFalse(stop_curve)

    # pycapnp-style _DynamicEnum (.raw attribute) works seamlessly
    dyn_enum = SimpleNamespace(raw=int(AnticipateStateCode.VISION_CONFIRMED_BRAKING))
    dyn_kind = SimpleNamespace(raw=int(StopKind.STOP_SIGN))
    msg_capnp = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=dyn_enum, stopKind=dyn_kind, aTargetMps2=-1.35, xVirtualStopM=35.0,
    )
    a_capnp, stop_capnp = apply_anticipate_longitudinal(self._make_sm(msg_capnp), cp_on, 16.0, 0.5, False)
    self.assertAlmostEqual(a_capnp, -1.35)
    self.assertFalse(stop_capnp)

    # v2 belt-and-suspenders: weatherShadowLatched forces pass-through even if shadowMode=False & actuate=True
    msg_snow_latched = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, weatherShadowLatched=True, actuate=True,
      state=int(AnticipateStateCode.VISION_CONFIRMED_BRAKING),
      stopKind=int(StopKind.STOP_SIGN), aTargetMps2=-1.5, xVirtualStopM=35.0,
    )
    self.assertEqual(apply_anticipate_longitudinal(self._make_sm(msg_snow_latched), cp_on, 16.0, 0.4, False), (0.4, False))

    # v2 belt-and-suspenders: STOP_AHEAD cap at -0.65 and never should_stop
    msg_stop_ahead = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=int(AnticipateStateCode.MAP_PRE_COAST),
      stopKind=int(StopKind.STOP_AHEAD), aTargetMps2=-1.8, xVirtualStopM=-1.0, shouldStop=True,
    )
    a_sa, stop_sa = apply_anticipate_longitudinal(self._make_sm(msg_stop_ahead), cp_on, 16.0, 0.3, False)
    self.assertAlmostEqual(a_sa, -0.65)
    self.assertFalse(stop_sa)

    # v2 belt-and-suspenders: distant STOPPED_VEHICLE queue looming cap at -1.00
    msg_queue = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=int(AnticipateStateCode.MAP_PRE_COAST),
      stopKind=int(StopKind.STOPPED_VEHICLE), aTargetMps2=-2.2, xVirtualStopM=120.0,
    )
    a_q, stop_q = apply_anticipate_longitudinal(self._make_sm(msg_queue), cp_on, 22.0, 0.3, False)
    self.assertAlmostEqual(a_q, -1.00)
    self.assertFalse(stop_q)

    # v2 belt-and-suspenders: SPEED_LIMIT early-regen in CLEAR capped cleanly at -1.20 and never should_stop
    msg_sl = SimpleNamespace(
      valid=True, enabled=True, shadowMode=False, actuate=True,
      state=int(AnticipateStateCode.CLEAR),
      stopKind=int(StopKind.SPEED_LIMIT),
      speedLimitMph=35,
      speedLimitTargetMps=17.88,
      aTargetMps2=-2.5,
      xVirtualStopM=-1.0,
      shouldStop=True,
    )
    a_sl, stop_sl = apply_anticipate_longitudinal(self._make_sm(msg_sl), cp_on, 24.5, 0.4, False)
    self.assertAlmostEqual(a_sl, -1.20)
    self.assertFalse(stop_sl)


class TestMaverickV2PlannerFeatures(unittest.TestCase):
  def test_weather_snow_shadow_latch_and_wet_decel_softening(self) -> None:
    # 1. Snow-shadow latch via esp_active forces effective shadow mode / actuate=False
    planner = AnticipatePlanner()
    anchor = _make_anchor(100.0, StopKind.STOP_SIGN, node_id=9101)
    det = _make_stop_det(100.0, closing_rate_mps=18.0)

    dec_esp = planner.update(
      EgoState(v_ego_mps=18.0, esp_active=True, timestamp_s=0.0),
      anchor,
      [det],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(dec_esp.weather_tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(dec_esp.weather_shadow_latched)
    self.assertTrue(dec_esp.shadow_mode)
    self.assertFalse(dec_esp.actuate)

    # Persists on next frame even after esp_active clears
    dec_persist = planner.update(
      EgoState(v_ego_mps=18.0, esp_active=False, timestamp_s=0.5),
      anchor,
      [det],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(dec_persist.weather_tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(dec_persist.weather_shadow_latched)
    self.assertFalse(dec_persist.actuate)

    # Manual DRY override clears latch and restores actuation
    dec_dry = planner.update(
      EgoState(v_ego_mps=18.0, weather_mode=int(WeatherMode.DRY), timestamp_s=1.0),
      anchor,
      [det],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(dec_dry.weather_tier, WeatherTier.DRY)
    self.assertFalse(dec_dry.weather_shadow_latched)
    self.assertFalse(dec_dry.shadow_mode)
    self.assertTrue(dec_dry.actuate)

    # 2. WET tier softens comfort decel (-2.0 -> -1.2), extends pre-coast (180 -> 225 m),
    #    and softens yellow dilemma commit (2.2 -> 1.5 m/s^2)
    dry_planner = AnticipatePlanner()
    wet_planner = AnticipatePlanner()
    for i in range(30):
      d_dry = dry_planner.update(
        EgoState(v_ego_mps=18.0, timestamp_s=i * 0.1),
        _make_anchor(100.0, StopKind.STOP_SIGN, node_id=9102),
        [_make_stop_det(100.0, closing_rate_mps=18.0)],
        enabled=True,
        shadow_mode=False,
        dt=0.1,
      )
      d_wet = wet_planner.update(
        EgoState(v_ego_mps=18.0, wipers_on=True, ambient_temp_c=9.0, timestamp_s=i * 0.1),
        _make_anchor(100.0, StopKind.STOP_SIGN, node_id=9102),
        [_make_stop_det(100.0, closing_rate_mps=18.0)],
        enabled=True,
        shadow_mode=False,
        dt=0.1,
      )
    self.assertEqual(d_wet.weather_tier, WeatherTier.WET)
    self.assertTrue(d_wet.actuate)
    self.assertLess(d_dry.a_target_mps2, -1.5)
    self.assertGreaterEqual(d_wet.a_target_mps2, -1.20 - 1e-6)
    self.assertAlmostEqual(d_wet.a_target_mps2, -1.20, places=2)

    # Extended pre-coast at 210 m: DRY is CLEAR, WET starts MAP_PRE_COAST
    far_anchor = _make_anchor(210.0, StopKind.STOP_SIGN, node_id=9103)
    self.assertEqual(
      AnticipatePlanner().update(EgoState(v_ego_mps=20.0), far_anchor, [], enabled=True, shadow_mode=False).state,
      AnticipateStateCode.CLEAR,
    )
    self.assertEqual(
      AnticipatePlanner().update(EgoState(v_ego_mps=20.0, wipers_on=True), far_anchor, [], enabled=True, shadow_mode=False).state,
      AnticipateStateCode.MAP_PRE_COAST,
    )

    # Yellow dilemma at v=15 m/s, d=60 m (a_req=1.97): DRY stops, WET commits (threshold 1.5)
    y_anchor = _make_anchor(60.0, StopKind.TRAFFIC_SIGNAL, node_id=9104)
    y_det = _make_light_det(60.0, TrafficLightState.YELLOW)
    self.assertEqual(
      AnticipatePlanner().update(EgoState(v_ego_mps=15.0), y_anchor, [y_det], enabled=True, shadow_mode=False).state,
      AnticipateStateCode.VISION_CONFIRMED_BRAKING,
    )
    self.assertEqual(
      AnticipatePlanner().update(EgoState(v_ego_mps=15.0, wipers_on=True), y_anchor, [y_det], enabled=True, shadow_mode=False).state,
      AnticipateStateCode.YELLOW_COMMIT,
    )

  def test_maverick_hybrid_regen_ceiling_soc_and_voltage_scaling(self) -> None:
    # Unavailable or nominal SOC -> headroom 1.0
    self.assertAlmostEqual(compute_hybrid_regen_headroom(EgoState()), 1.0)
    self.assertAlmostEqual(compute_hybrid_regen_headroom(EgoState(hv_soc_perc=65.0, hv_soc_max_perc=78.0)), 1.0)
    self.assertAlmostEqual(compute_hybrid_regen_headroom(EgoState(hv_soc_perc=70.0, hv_soc_max_perc=78.0)), 1.0)
    # Midpoint & ceiling ramp
    self.assertAlmostEqual(compute_hybrid_regen_headroom(EgoState(hv_soc_perc=74.0, hv_soc_max_perc=78.0)), 0.725, places=3)
    self.assertAlmostEqual(compute_hybrid_regen_headroom(EgoState(hv_soc_perc=78.0, hv_soc_max_perc=78.0)), 0.45, places=3)
    self.assertAlmostEqual(compute_hybrid_regen_headroom(EgoState(hv_soc_perc=84.0, hv_soc_max_perc=78.0)), 0.45, places=3)
    # Unset soc_max (0.0) uses 68%..78% default ramp
    self.assertAlmostEqual(compute_hybrid_regen_headroom(EgoState(hv_soc_perc=68.0, hv_soc_max_perc=0.0)), 1.0, places=3)
    self.assertAlmostEqual(compute_hybrid_regen_headroom(EgoState(hv_soc_perc=73.0, hv_soc_max_perc=0.0)), 0.725, places=3)
    # Voltage ceiling within 6 V of hv_volt_high_limit
    self.assertAlmostEqual(
      compute_hybrid_regen_headroom(EgoState(hv_soc_perc=50.0, hv_volt_actual=297.0, hv_volt_high_limit=300.0)),
      0.725,
      places=3,
    )
    self.assertAlmostEqual(
      compute_hybrid_regen_headroom(EgoState(hv_soc_perc=50.0, hv_volt_actual=300.0, hv_volt_high_limit=300.0)),
      0.45,
      places=3,
    )

    # Planner scales regen_sweet_max_mps2 and extends map_pre_coast_start_m smoothly up to 240 m
    planner = AnticipatePlanner()
    far_anchor = _make_anchor(230.0, StopKind.STOP_SIGN, node_id=9201)
    dec_low_soc = planner.update(EgoState(v_ego_mps=20.0, hv_soc_perc=55.0), far_anchor, [], enabled=True, shadow_mode=False)
    self.assertEqual(dec_low_soc.state, AnticipateStateCode.CLEAR)
    self.assertAlmostEqual(dec_low_soc.regen_headroom, 1.0)

    dec_hi_soc = planner.update(
      EgoState(v_ego_mps=20.0, hv_soc_perc=78.0, hv_soc_max_perc=78.0, timestamp_s=0.2),
      far_anchor,
      [],
      enabled=True,
      shadow_mode=False,
    )
    self.assertEqual(dec_hi_soc.state, AnticipateStateCode.MAP_PRE_COAST)
    self.assertAlmostEqual(dec_hi_soc.regen_headroom, 0.45, places=3)
    self.assertAlmostEqual(dec_hi_soc.hv_soc_perc, 78.0)
    self.assertAlmostEqual(planner.last_effective_config.map_pre_coast_start_m, 240.0, places=2)
    self.assertAlmostEqual(planner.last_effective_config.regen_sweet_max_mps2, 1.50 * 0.45, places=3)

  def test_stop_ahead_w3_1_pre_coast_never_full_stops_and_primes_stop_sign(self) -> None:
    planner = AnticipatePlanner()
    sa_det = VisionDetection(
      track_id=501,
      cls="stop_ahead_w3_1",
      confidence=0.80,
      distance_m=90.0,
      in_forward_cone=True,
      right_of_path=True,
      hits=3,
      closing_rate_mps=16.0,
    )
    self.assertEqual(sa_det.resolved_stop_kind, StopKind.STOP_AHEAD)

    # Confirming unmapped STOP_AHEAD initiates gentle MAP_PRE_COAST (<= 0.65 m/s^2, never full stop)
    for i in range(15):
      dec = planner.update(
        EgoState(v_ego_mps=18.0, timestamp_s=i * 0.1),
        None,
        [sa_det] if i == 0 else [],
        enabled=True,
        shadow_mode=False,
        dt=0.1,
      )
      self.assertEqual(dec.state, AnticipateStateCode.MAP_PRE_COAST)
      self.assertEqual(dec.stop_kind, StopKind.STOP_AHEAD)
      self.assertGreaterEqual(dec.a_target_mps2, -0.65 - 1e-6)
      self.assertFalse(dec.should_stop)
      self.assertEqual(dec.x_virtual_stop_m, -1.0)
    self.assertLess(dec.a_target_mps2, -0.30)

    # At low speed (<= 4.5 m/s), STOP_AHEAD NEVER stops the vehicle or enters STOPPED_HOLD
    for i in range(15, 30):
      dec_slow = planner.update(
        EgoState(v_ego_mps=4.0, timestamp_s=i * 0.1),
        None,
        [],
        enabled=True,
        shadow_mode=False,
        dt=0.1,
      )
      self.assertNotEqual(dec_slow.state, AnticipateStateCode.STOPPED_HOLD)
      self.assertFalse(dec_slow.should_stop)
    self.assertAlmostEqual(dec_slow.a_target_mps2, 0.0, places=3)
    self.assertFalse(dec_slow.actuate)

    # While primed, unmapped STOP_SIGN confirms at lowered threshold (3 frames, conf 0.48)
    weak_stop = _make_stop_det(70.0, hits=3, confidence=0.48, closing_rate_mps=14.0)
    # Without STOP_AHEAD priming, fresh planner stays CLEAR
    self.assertEqual(
      AnticipatePlanner().update(EgoState(v_ego_mps=14.0), None, [weak_stop], enabled=True, shadow_mode=False).state,
      AnticipateStateCode.CLEAR,
    )
    # With STOP_AHEAD priming active, confirms immediately into VISION_CONFIRMED_BRAKING!
    dec_primed = planner.update(
      EgoState(v_ego_mps=14.0, timestamp_s=3.5),
      None,
      [weak_stop],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(dec_primed.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertEqual(dec_primed.stop_kind, StopKind.STOP_SIGN)

    # Expiry after > 8.0 s returns to CLEAR
    planner_exp = AnticipatePlanner()
    planner_exp.update(EgoState(v_ego_mps=10.0, timestamp_s=0.0), None, [sa_det], enabled=True, shadow_mode=False, dt=0.1)
    dec_expired = planner_exp.update(EgoState(v_ego_mps=10.0, timestamp_s=9.0), None, [], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_expired.state, AnticipateStateCode.CLEAR)

  def test_turn_arrow_lane_awareness_red_left_blinker_gating(self) -> None:
    anchor = _make_anchor(85.0, StopKind.TRAFFIC_SIGNAL, node_id=9301)
    straight_green = _make_light_det(85.0, TrafficLightState.GREEN, confidence=0.82, light_confidence=0.82, track_id=31)
    adj_red_left = _make_light_det(85.0, TrafficLightState.RED_LEFT, confidence=0.95, light_confidence=0.95, track_id=32)

    # 1. Going straight (left_blinker=False) with straight GREEN + higher-conf adjacent RED_LEFT -> CLEAR!
    planner_straight = AnticipatePlanner()
    dec_straight = planner_straight.update(
      EgoState(v_ego_mps=18.0, left_blinker=False),
      anchor,
      [adj_red_left, straight_green],
      enabled=True,
      shadow_mode=False,
    )
    self.assertEqual(dec_straight.state, AnticipateStateCode.CLEAR)
    self.assertEqual(dec_straight.a_target_mps2, 0.0)
    self.assertFalse(dec_straight.actuate)

    # 2. Unmapped RED_LEFT with left_blinker=False -> CLEAR (never false-stops!)
    dec_unmapped_off = AnticipatePlanner().update(
      EgoState(v_ego_mps=18.0, left_blinker=False),
      None,
      [adj_red_left],
      enabled=True,
      shadow_mode=False,
    )
    self.assertEqual(dec_unmapped_off.state, AnticipateStateCode.CLEAR)

    # 3. Left turn intended (left_blinker=True) with straight GREEN + RED_LEFT -> VISION_CONFIRMED_BRAKING!
    planner_left = AnticipatePlanner()
    dec_left = planner_left.update(
      EgoState(v_ego_mps=18.0, left_blinker=True),
      anchor,
      [adj_red_left, straight_green],
      enabled=True,
      shadow_mode=False,
    )
    self.assertEqual(dec_left.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertEqual(dec_left.light_state, TrafficLightState.RED_LEFT)
    self.assertTrue(dec_left.actuate)
    self.assertLess(dec_left.a_target_mps2, 0.0)

    # 4. Left turn intended (left_blinker=True) with unmapped RED_LEFT -> VISION_CONFIRMED_BRAKING!
    dec_unmapped_on = AnticipatePlanner().update(
      EgoState(v_ego_mps=18.0, left_blinker=True),
      None,
      [adj_red_left],
      enabled=True,
      shadow_mode=False,
    )
    self.assertEqual(dec_unmapped_on.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)

  def test_speed_limit_display_only_vs_early_regen_and_gas_override(self) -> None:
    sl_det_low_conf = VisionDetection(track_id=601, cls="speed_limit", confidence=0.60, speed_limit_mph=35, hits=5)
    sl_det_ok = VisionDetection(track_id=602, cls="speed_limit", confidence=0.82, speed_limit_mph=35, hits=1)

    # 1. Low confidence (< 0.70) or < 3 frames never locks
    planner = AnticipatePlanner()
    dec0 = planner.update(
      EgoState(v_ego_mps=24.6, speed_limit_mode=int(SpeedLimitMode.DISPLAY_ONLY), speed_limit_offset_mph=5, timestamp_s=0.0),
      None,
      [sl_det_low_conf],
      enabled=True,
      shadow_mode=False,
    )
    self.assertEqual(dec0.speed_limit_mph, 0)
    self.assertEqual(dec0.speed_limit_target_mps, -1.0)

    # 2 consecutive frames -> still not locked; 3rd frame locks 35 mph!
    for i in range(2):
      d_pre = planner.update(
        EgoState(v_ego_mps=24.6, speed_limit_mode=int(SpeedLimitMode.DISPLAY_ONLY), speed_limit_offset_mph=5, timestamp_s=0.1 * (i + 1)),
        None,
        [sl_det_ok],
        enabled=True,
        shadow_mode=False,
      )
      self.assertEqual(d_pre.speed_limit_mph, 0)

    d_disp = planner.update(
      EgoState(v_ego_mps=24.6, speed_limit_mode=int(SpeedLimitMode.DISPLAY_ONLY), speed_limit_offset_mph=5, timestamp_s=0.3),
      None,
      [sl_det_ok],
      enabled=True,
      shadow_mode=False,
    )
    expected_target = (35 + 5) * 0.44704
    self.assertEqual(d_disp.speed_limit_mph, 35)
    self.assertAlmostEqual(d_disp.speed_limit_target_mps, expected_target, places=4)
    # DISPLAY_ONLY publishes telemetry with ZERO braking!
    self.assertEqual(d_disp.a_target_mps2, 0.0)
    self.assertFalse(d_disp.actuate)

    # 2. Switch to EARLY_REGEN at 55 mph (24.6 m/s) > target + 0.5 -> smooth -0.8..-1.2 m/s^2 regen
    for i in range(20):
      d_regen = planner.update(
        EgoState(v_ego_mps=24.6, speed_limit_mode=int(SpeedLimitMode.EARLY_REGEN), speed_limit_offset_mph=5, timestamp_s=0.4 + i * 0.1),
        None,
        [],
        enabled=True,
        shadow_mode=False,
        dt=0.1,
      )
    self.assertEqual(d_regen.speed_limit_mph, 35)
    self.assertEqual(d_regen.stop_kind, StopKind.SPEED_LIMIT)
    self.assertTrue(d_regen.actuate)
    self.assertFalse(d_regen.should_stop)
    self.assertLessEqual(d_regen.a_target_mps2, -0.80)
    self.assertGreaterEqual(d_regen.a_target_mps2, -1.20 - 1e-6)

    # 3. Gas override yields immediately
    d_gas = planner.update(
      EgoState(
        v_ego_mps=24.6,
        gas_pressed=True,
        speed_limit_mode=int(SpeedLimitMode.EARLY_REGEN),
        speed_limit_offset_mph=5,
        timestamp_s=3.0,
      ),
      None,
      [],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(d_gas.a_target_mps2, 0.0)
    self.assertFalse(d_gas.actuate)

    # 4. Mode OFF clears speed limit telemetry
    d_off = planner.update(
      EgoState(v_ego_mps=24.6, speed_limit_mode=int(SpeedLimitMode.OFF), timestamp_s=3.2),
      None,
      [sl_det_ok],
      enabled=True,
      shadow_mode=False,
    )
    self.assertEqual(d_off.speed_limit_mph, 0)
    self.assertEqual(d_off.speed_limit_target_mps, -1.0)
    self.assertFalse(d_off.actuate)

  def test_smart_green_light_chime_lead_gating_cooldown_and_param_disable(self) -> None:
    planner = AnticipatePlanner()
    anchor = _make_anchor(3.0, StopKind.TRAFFIC_SIGNAL, node_id=9401, stop_north_m=50.0)
    red_sig = _make_light_det(3.0, TrafficLightState.RED, confidence=0.90, light_confidence=0.90, track_id=41)
    green_sig = _make_light_det(3.0, TrafficLightState.GREEN, confidence=0.90, light_confidence=0.85, track_id=41)
    green_low = _make_light_det(3.0, TrafficLightState.GREEN, confidence=0.90, light_confidence=0.50, track_id=41)

    # Bring to STOPPED_HOLD at red traffic signal
    dec_hold = planner.update(
      EgoState(v_ego_mps=0.02, standstill=True, lat=_lat_north(47.0), lon=_BASE_LON, timestamp_s=0.0),
      anchor,
      [red_sig],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(dec_hold.state, AnticipateStateCode.STOPPED_HOLD)
    self.assertEqual(dec_hold.audio_cue, AudioCue.HOLD_CHIME)
    self.assertFalse(dec_hold.green_light_ready)

    # Low-confidence green (< 0.60) never fires chime
    for i in range(4):
      d_low = planner.update(
        EgoState(v_ego_mps=0.0, standstill=True, lat=_lat_north(47.0), lon=_BASE_LON, timestamp_s=0.1 * (i + 1)),
        anchor,
        [green_low],
        enabled=True,
        shadow_mode=False,
        dt=0.1,
      )
      self.assertFalse(d_low.green_light_ready)
      self.assertEqual(d_low.audio_cue, AudioCue.NONE)

    # Stopped lead vehicle within 12 m blocks chime even after 3+ high-conf green frames
    for i in range(4):
      d_blk = planner.update(
        EgoState(
          v_ego_mps=0.0,
          standstill=True,
          lat=_lat_north(47.0),
          lon=_BASE_LON,
          lead_present=True,
          lead_d_rel_m=6.0,
          lead_v_lead_mps=0.1,
          timestamp_s=1.0 + i * 0.1,
        ),
        anchor,
        [green_sig],
        enabled=True,
        shadow_mode=False,
        dt=0.1,
      )
      self.assertEqual(d_blk.state, AnticipateStateCode.STOPPED_HOLD)
      self.assertFalse(d_blk.green_light_ready)
      self.assertEqual(d_blk.audio_cue, AudioCue.NONE)

    # Lead vehicle pulls away (v_lead > 0.8 m/s) -> fires GREEN_LIGHT_CHIME + green_light_ready=True!
    d_go = planner.update(
      EgoState(
        v_ego_mps=0.0,
        standstill=True,
        lat=_lat_north(47.0),
        lon=_BASE_LON,
        lead_present=True,
        lead_d_rel_m=7.5,
        lead_v_lead_mps=1.2,
        timestamp_s=1.5,
      ),
      anchor,
      [green_sig],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(d_go.state, AnticipateStateCode.STOPPED_HOLD)  # still never auto-proceeds!
    self.assertTrue(d_go.should_stop)
    self.assertTrue(d_go.green_light_ready)
    self.assertEqual(d_go.audio_cue, AudioCue.GREEN_LIGHT_CHIME)

    # Within 8 s cooldown: stays green_light_ready=True, does NOT spam audio cue
    d_cool = planner.update(
      EgoState(v_ego_mps=0.0, standstill=True, lat=_lat_north(47.0), lon=_BASE_LON, lead_present=False, timestamp_s=5.0),
      anchor,
      [green_sig],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertTrue(d_cool.green_light_ready)
    self.assertEqual(d_cool.audio_cue, AudioCue.NONE)

    # After 8 s cooldown (t=9.6 >= 1.5 + 8.0): fires reminder chime cleanly
    d_remind = planner.update(
      EgoState(v_ego_mps=0.0, standstill=True, lat=_lat_north(47.0), lon=_BASE_LON, lead_present=False, timestamp_s=9.6),
      anchor,
      [green_sig],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertTrue(d_remind.green_light_ready)
    self.assertEqual(d_remind.audio_cue, AudioCue.GREEN_LIGHT_CHIME)

    # Gated off when ego.green_chime_enabled=False
    d_disabled = planner.update(
      EgoState(
        v_ego_mps=0.0,
        standstill=True,
        lat=_lat_north(47.0),
        lon=_BASE_LON,
        lead_present=False,
        green_chime_enabled=False,
        timestamp_s=20.0,
      ),
      anchor,
      [green_sig],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertFalse(d_disabled.green_light_ready)
    self.assertEqual(d_disabled.audio_cue, AudioCue.NONE)

  def test_distant_stopped_queue_looming_corridor_radar_yield_and_gas_yield(self) -> None:
    # 1. Adjacent-lane vehicle (|lateral_offset_m| > 2.2) or outside 95..220 m must NOT trigger
    adj_veh = VisionDetection(
      track_id=701, cls="vehicle_rear", confidence=0.85, distance_m=140.0,
      lateral_offset_m=3.1, in_forward_cone=True, closing_rate_mps=15.0, bbox_growth_rate=0.15, brake_lights_on=True,
    )
    near_veh = VisionDetection(
      track_id=702, cls="vehicle_rear", confidence=0.85, distance_m=80.0,
      lateral_offset_m=0.2, in_forward_cone=True, closing_rate_mps=15.0, bbox_growth_rate=0.15, brake_lights_on=True,
    )
    far_veh = VisionDetection(
      track_id=703, cls="vehicle_rear", confidence=0.85, distance_m=240.0,
      lateral_offset_m=0.2, in_forward_cone=True, closing_rate_mps=15.0, bbox_growth_rate=0.15, brake_lights_on=True,
    )
    for bad in (adj_veh, near_veh, far_veh):
      dec = AnticipatePlanner().update(EgoState(v_ego_mps=25.0), None, [bad], enabled=True, shadow_mode=False)
      self.assertEqual(dec.state, AnticipateStateCode.CLEAR)
      self.assertFalse(dec.queue_looming_active)

    # 2. In-lane looming via closing_rate >= 4.0 & bbox_growth_rate >= 0.08 (even without brake lights)
    loom_growth = VisionDetection(
      track_id=704, cls="vehicle_rear", confidence=0.82, distance_m=150.0,
      lateral_offset_m=-1.5, in_forward_cone=True, closing_rate_mps=6.5, bbox_growth_rate=0.10, brake_lights_on=False,
    )
    planner = AnticipatePlanner()
    for i in range(15):
      dec_loom = planner.update(EgoState(v_ego_mps=25.0, timestamp_s=i * 0.1), None, [loom_growth], enabled=True, shadow_mode=False, dt=0.1)
    self.assertEqual(dec_loom.state, AnticipateStateCode.MAP_PRE_COAST)
    self.assertEqual(dec_loom.stop_kind, StopKind.STOPPED_VEHICLE)
    self.assertTrue(dec_loom.queue_looming_active)
    self.assertTrue(dec_loom.actuate)
    self.assertGreaterEqual(dec_loom.a_target_mps2, -1.00 - 1e-6)
    self.assertLess(dec_loom.a_target_mps2, -0.50)

    # 3. Closer radar lead (< 110 m) causes immediate yield to stock Ford radar!
    dec_radar = planner.update(
      EgoState(v_ego_mps=25.0, lead_present=True, lead_d_rel_m=95.0, lead_v_lead_mps=20.0, timestamp_s=2.0),
      None,
      [loom_growth],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(dec_radar.state, AnticipateStateCode.CLEAR)
    self.assertFalse(dec_radar.queue_looming_active)
    self.assertFalse(dec_radar.actuate)

    # 4. Gas press yields immediately (even on first frame)
    dec_gas = AnticipatePlanner().update(
      EgoState(v_ego_mps=25.0, gas_pressed=True),
      None,
      [loom_growth],
      enabled=True,
      shadow_mode=False,
      dt=0.1,
    )
    self.assertEqual(dec_gas.state, AnticipateStateCode.CLEAR)
    self.assertFalse(dec_gas.queue_looming_active)
    self.assertFalse(dec_gas.actuate)


if __name__ == "__main__":
  unittest.main()
