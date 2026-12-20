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
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogMode,
  WatchdogStatus,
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


if __name__ == "__main__":
  unittest.main()
