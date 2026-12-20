"""Anticipatory Fusion State Machine, Early-Glide Maverick Hybrid Regen Planner,
and PSCM-Aware Curve Speed Envelope.

Architecture:
- Chill/ACC baseline + deterministic virtual stop wall.
- Real radar/vision leads (`leadOne`) and SCC curve limits ALWAYS retain top
  safety priority via `min(a_acc_lead, a_curve, a_virtual_stop)` in `long_hook`.
- Pure stdlib Python (runs identically on comma four aarch64 and Windows/Linux PC).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math

from .map_anchor import haversine_m
from .types import (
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

# OSM anchor kinds that trigger map pre-coast without a vision lock
_ACTIONABLE_MAP_KINDS: frozenset[StopKind] = frozenset(
  {
    StopKind.STOP_SIGN,
    StopKind.TRAFFIC_SIGNAL,
    StopKind.RAILWAY_CROSSING,
  }
)


def _clamp(value: float, low: float, high: float) -> float:
  return max(low, min(high, value))


def compute_pscm_curve_speed(abs_kappa_inv_m: float, cfg: HybridRegenConfig) -> float:
  """Compute Maverick PSCM-safe curve speed target (m/s) for `abs_kappa_inv_m`.

  Uses `v = sqrt(a_lat_pscm / max(|kappa|, 1e-5))` and respects the Ford Maverick
  low-speed PSCM curvature ceiling `kappa_max = 0.018 m^-1` by applying extra
  conservative margin whenever `|kappa| > kappa_max`.
  """
  kappa = abs(abs_kappa_inv_m)
  if not math.isfinite(kappa) or kappa < 1e-5:
    return 1e3
  v_curve = math.sqrt(cfg.pscm_lat_accel_cap_mps2 / max(kappa, 1e-5))
  if kappa > cfg.pscm_kappa_max_inv_m:
    v_at_ceiling = math.sqrt(cfg.pscm_lat_accel_cap_mps2 / cfg.pscm_kappa_max_inv_m)
    v_curve = min(v_curve, v_at_ceiling * (cfg.pscm_kappa_max_inv_m / kappa))
  return max(cfg.curve_min_speed_mps, v_curve)


def evaluate_curve_envelope(
  v_ego_mps: float,
  v_cruise_mps: float,
  upcoming_curves: Sequence[tuple[float, float]] | None,
  cfg: HybridRegenConfig,
  *,
  gas_pressed: bool = False,
) -> tuple[bool, float, float]:
  """Evaluate Maverick PSCM-aware early curve speed envelope.

  Args:
    v_ego_mps: Current ego speed (m/s).
    v_cruise_mps: Current cruise set speed (m/s).
    upcoming_curves: Optional sequence of `(distance_m, abs_curvature_inv_m)`.
    cfg: Hybrid regen / PSCM configuration.
    gas_pressed: Driver gas pedal override (yields immediately when True).

  Returns:
    `(curve_active, curve_v_target_mps, curve_a_des_mps2)` where
    `curve_a_des_mps2 <= 0.0` (0.0 when inactive).
  """
  if gas_pressed or not upcoming_curves:
    return False, -1.0, 0.0

  v_ego = max(0.0, float(v_ego_mps))
  v_cruise = max(0.0, float(v_cruise_mps))

  best_active = False
  best_v_curve = -1.0
  best_a_des = 0.0  # most negative deceleration wins

  for sample in upcoming_curves:
    if len(sample) < 2:
      continue
    dist_m = float(sample[0])
    kappa = abs(float(sample[1]))
    if not (math.isfinite(dist_m) and math.isfinite(kappa)):
      continue
    if dist_m < 0.0 or kappa < 1e-4:
      continue

    v_curve = compute_pscm_curve_speed(kappa, cfg)
    if v_curve >= v_ego and v_curve >= v_cruise:
      continue

    d_eff = max(dist_m - cfg.curve_pre_apex_buffer_m, 0.5)
    if v_ego > v_curve:
      a_req = (v_ego * v_ego - v_curve * v_curve) / (2.0 * d_eff)
      # Begin gentle early-glide regen once required decel reaches early regen zone
      # or ego is within pre-apex buffer approach.
      if a_req >= 0.45 or dist_m <= cfg.curve_pre_apex_buffer_m + 10.0:
        a_des = -min(cfg.comfort_decel_max_mps2, max(a_req, 0.0))
        if not best_active or a_des < best_a_des or (a_des == best_a_des and v_curve < best_v_curve):
          best_active = True
          best_v_curve = v_curve
          best_a_des = a_des
    elif v_curve < v_cruise and dist_m <= cfg.curve_pre_apex_buffer_m:
      # Already at or below curve speed inside pre-apex window: hold speed cap
      if not best_active or (best_a_des == 0.0 and v_curve < best_v_curve):
        best_active = True
        best_v_curve = v_curve
        best_a_des = min(best_a_des, 0.0)

  return best_active, best_v_curve, best_a_des


def compute_yellow_dilemma_decel(v_ego_mps: float, d_stop_m: float, d_margin_m: float) -> float:
  """Required uniform deceleration magnitude (m/s^2) to stop before stop margin."""
  v = max(0.0, float(v_ego_mps))
  return (v * v) / (2.0 * max(float(d_stop_m) - float(d_margin_m), 0.5))


@dataclass(slots=True)
class _LatchoutEntry:
  """Recorded driver release preventing re-braking after lifting off the gas."""

  node_id: int
  anchor_lat: float
  anchor_lon: float
  release_lat: float
  release_lon: float
  gps_valid: bool
  created_t: float
  expires_t: float
  track_ids: set[int] = field(default_factory=set)
  dist_traveled_m: float = 0.0


class AnticipatePlanner:
  """Fusion state machine and Maverick Hybrid Early-Glide longitudinal planner."""

  def __init__(self, config: HybridRegenConfig | int | RegenProfile | None = None) -> None:
    if isinstance(config, HybridRegenConfig):
      self.cfg = config
    elif config is None:
      self.cfg = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
    else:
      self.cfg = HybridRegenConfig.from_profile(config)

    self._state: AnticipateStateCode = AnticipateStateCode.CLEAR
    self._prev_watchdog_mode: WatchdogMode = WatchdogMode.FULL_10HZ
    self._a_cmd_prev: float = 0.0
    self._clock_s: float = 0.0
    self._last_ego_ts: float | None = None

    self._active_node_id: int = 0
    self._active_anchor_lat: float = 0.0
    self._active_anchor_lon: float = 0.0
    self._active_anchor_gps: bool = False
    self._active_stop_kind: StopKind = StopKind.NONE
    self._active_track_ids: set[int] = set()
    self._yellow_commit_node_id: int | None = None
    self._yellow_commit_until_s: float = 0.0

    self._latchouts: list[_LatchoutEntry] = []

  def set_profile(self, profile: int | RegenProfile) -> None:
    """Update Hybrid regen profile live without resetting active latchouts."""
    self.cfg = HybridRegenConfig.from_profile(profile)

  def reset(self) -> None:
    """Reset planner state cleanly (e.g. when disabled or offroad)."""
    self._state = AnticipateStateCode.CLEAR
    self._prev_watchdog_mode = WatchdogMode.FULL_10HZ
    self._a_cmd_prev = 0.0
    self._active_node_id = 0
    self._active_anchor_lat = 0.0
    self._active_anchor_lon = 0.0
    self._active_anchor_gps = False
    self._active_stop_kind = StopKind.NONE
    self._active_track_ids.clear()
    self._yellow_commit_node_id = None
    self._yellow_commit_until_s = 0.0
    self._latchouts.clear()

  @property
  def state(self) -> AnticipateStateCode:
    return self._state

  @property
  def latchout_active(self) -> bool:
    return bool(self._latchouts)

  def _advance_clock(self, ego: EgoState, dt: float | None) -> float:
    if dt is not None:
      step_dt = _clamp(float(dt), 0.01, 0.5)
      if ego.timestamp_s > self._clock_s:
        self._clock_s = ego.timestamp_s
      else:
        self._clock_s += step_dt
    else:
      if self._last_ego_ts is not None and ego.timestamp_s > self._last_ego_ts:
        raw_dt = ego.timestamp_s - self._last_ego_ts
        step_dt = _clamp(raw_dt, 0.01, 0.5)
        self._clock_s = ego.timestamp_s
      else:
        step_dt = 0.1
        self._clock_s += step_dt
    self._last_ego_ts = ego.timestamp_s
    return step_dt

  def _update_latchouts(self, ego: EgoState, dt: float) -> None:
    remaining: list[_LatchoutEntry] = []
    for rec in self._latchouts:
      rec.dist_traveled_m += max(0.0, ego.v_ego_mps) * dt
      cooldown_done = self._clock_s >= rec.expires_t
      if ego.gps_valid and rec.gps_valid:
        d_anchor = haversine_m(ego.lat, ego.lon, rec.anchor_lat, rec.anchor_lon)
        d_release = haversine_m(ego.lat, ego.lon, rec.release_lat, rec.release_lon)
        outside_geofence = d_anchor > self.cfg.latchout_geofence_m and d_release > self.cfg.latchout_geofence_m
      else:
        outside_geofence = rec.dist_traveled_m > self.cfg.latchout_geofence_m

      if not (cooldown_done and outside_geofence):
        remaining.append(rec)
    self._latchouts = remaining

  def _record_latchout(
    self,
    ego: EgoState,
    map_anchor: MapAnchor | None,
    detections: Sequence[VisionDetection],
  ) -> None:
    node_id = self._active_node_id
    anchor_lat = self._active_anchor_lat
    anchor_lon = self._active_anchor_lon
    anchor_gps = self._active_anchor_gps

    if map_anchor is not None:
      node_id = map_anchor.node_id
      anchor_lat = map_anchor.lat
      anchor_lon = map_anchor.lon
      anchor_gps = True
    elif not anchor_gps:
      anchor_lat = ego.lat
      anchor_lon = ego.lon
      anchor_gps = ego.gps_valid

    track_ids = set(self._active_track_ids)
    for det in detections:
      if det.track_id != 0 and det.resolved_stop_kind in (
        StopKind.STOP_SIGN,
        StopKind.TRAFFIC_SIGNAL,
        StopKind.STOPPED_VEHICLE,
      ):
        track_ids.add(det.track_id)

    self._latchouts.append(
      _LatchoutEntry(
        node_id=node_id,
        anchor_lat=anchor_lat,
        anchor_lon=anchor_lon,
        release_lat=ego.lat,
        release_lon=ego.lon,
        gps_valid=bool(ego.gps_valid or anchor_gps),
        created_t=self._clock_s,
        expires_t=self._clock_s + self.cfg.latchout_cooldown_s,
        track_ids=track_ids,
        dist_traveled_m=0.0,
      )
    )
    self._a_cmd_prev = 0.0
    self._yellow_commit_node_id = None
    self._yellow_commit_until_s = 0.0
    self._active_track_ids.clear()

  def _is_anchor_latched_out(self, anchor: MapAnchor, ego: EgoState) -> bool:
    for rec in self._latchouts:
      if rec.node_id != 0 and anchor.node_id == rec.node_id:
        return True
      if rec.gps_valid and haversine_m(anchor.lat, anchor.lon, rec.anchor_lat, rec.anchor_lon) <= self.cfg.latchout_geofence_m:
        return True
      if ego.gps_valid and rec.gps_valid and haversine_m(ego.lat, ego.lon, rec.anchor_lat, rec.anchor_lon) <= self.cfg.latchout_geofence_m:
        return True
    return False

  def _is_detection_latched_out(self, det: VisionDetection, ego: EgoState) -> bool:
    for rec in self._latchouts:
      if det.track_id != 0 and det.track_id in rec.track_ids:
        return True
      if self._clock_s < rec.expires_t:
        if ego.gps_valid and rec.gps_valid:
          d_anchor = haversine_m(ego.lat, ego.lon, rec.anchor_lat, rec.anchor_lon)
          d_release = haversine_m(ego.lat, ego.lon, rec.release_lat, rec.release_lon)
          if d_anchor <= self.cfg.latchout_geofence_m or d_release <= self.cfg.latchout_geofence_m:
            return True
          if rec.node_id == 0:
            return True
        else:
          return True
      if ego.gps_valid and rec.gps_valid and haversine_m(ego.lat, ego.lon, rec.anchor_lat, rec.anchor_lon) <= self.cfg.latchout_geofence_m:
        return True
    return False

  def _passes_unmapped_geometry(self, det: VisionDetection, *, require_right_of_path: bool) -> bool:
    if not det.in_forward_cone:
      return False
    if not require_right_of_path:
      return True
    if not det.right_of_path:
      return False
    x1, _, x2, _ = det.bbox_norm
    if x1 != 0.0 or x2 != 0.0:
      cx = 0.5 * (x1 + x2)
      if cx < 0.45 or cx > 0.95:
        return False
    return True

  def _passes_unmapped_stop_checks(self, det: VisionDetection, ego: EgoState) -> bool:
    kind = det.resolved_stop_kind
    if kind not in (StopKind.STOP_SIGN, StopKind.TRAFFIC_SIGNAL):
      return False
    if det.confidence < self.cfg.unmapped_min_confidence:
      return False
    if det.hits < self.cfg.unmapped_min_frames:
      return False
    if not self._passes_unmapped_geometry(det, require_right_of_path=(kind == StopKind.STOP_SIGN)):
      return False
    if det.distance_m <= 0.0 or det.distance_m > self.cfg.map_pre_coast_start_m:
      return False
    # Require positive closing rate (reject stationary/receding/side-road signs)
    if det.closing_rate_mps <= 0.0:
      return False
    if ego.v_ego_mps >= 2.0 and det.closing_rate_mps < self.cfg.unmapped_min_closing_mps:
      return False
    if det.bbox_growth_rate < 0.0:
      return False
    return True

  def _select_vision_for_anchor(
    self,
    anchor: MapAnchor,
    detections: Sequence[VisionDetection],
    ego: EgoState,
  ) -> VisionDetection | None:
    best: VisionDetection | None = None
    best_score = -1.0
    for det in detections:
      if self._is_detection_latched_out(det, ego):
        continue
      if det.confidence < self.cfg.vision_confirm_min_conf:
        continue
      if not det.in_forward_cone:
        continue
      kind = det.resolved_stop_kind
      if anchor.kind == StopKind.STOP_SIGN and kind != StopKind.STOP_SIGN:
        continue
      if anchor.kind == StopKind.TRAFFIC_SIGNAL and kind != StopKind.TRAFFIC_SIGNAL:
        continue
      if anchor.kind not in (StopKind.STOP_SIGN, StopKind.TRAFFIC_SIGNAL) and kind != anchor.kind:
        continue
      score = det.confidence + 0.05 * min(det.hits, 10)
      if score > best_score:
        best_score = score
        best = det
    return best

  def _select_unmapped_stop(self, detections: Sequence[VisionDetection], ego: EgoState) -> VisionDetection | None:
    candidates: list[VisionDetection] = []
    for det in detections:
      if self._is_detection_latched_out(det, ego):
        continue
      if not self._passes_unmapped_stop_checks(det, ego):
        continue
      kind = det.resolved_stop_kind
      if kind == StopKind.TRAFFIC_SIGNAL and det.light_state not in (TrafficLightState.RED, TrafficLightState.YELLOW):
        continue
      candidates.append(det)
    if not candidates:
      return None
    candidates.sort(key=lambda d: d.distance_m)
    return candidates[0]

  def _select_distant_stopped_vehicle(self, detections: Sequence[VisionDetection], ego: EgoState) -> VisionDetection | None:
    candidates: list[VisionDetection] = []
    for det in detections:
      if self._is_detection_latched_out(det, ego):
        continue
      if det.resolved_stop_kind != StopKind.STOPPED_VEHICLE:
        continue
      if not det.in_forward_cone or det.confidence < self.cfg.vision_confirm_min_conf:
        continue
      if det.distance_m <= 0.0 or det.distance_m > self.cfg.map_pre_coast_start_m:
        continue
      if det.brake_lights_on or (det.hits >= 3 and det.closing_rate_mps >= 2.0):
        candidates.append(det)
    if not candidates:
      return None
    candidates.sort(key=lambda d: d.distance_m)
    return candidates[0]

  @staticmethod
  def _fuse_distances(d_map: float, d_vis: float) -> float:
    if d_map >= 0.0 and d_vis > 0.0:
      tol = max(30.0, 0.40 * d_map)
      if abs(d_vis - d_map) > tol:
        return d_map
      w_map = 0.70 if d_map > 45.0 else 0.55
      return w_map * d_map + (1.0 - w_map) * d_vis
    if d_map >= 0.0:
      return d_map
    if d_vis > 0.0:
      return d_vis
    return -1.0

  def _compute_map_pre_coast_accel(self, v_ego: float, d_stop: float, *, max_decel_cap: float) -> float:
    """Compute gentle map-only or looming-vehicle regen coast deceleration."""
    d_eff = max(d_stop - self.cfg.stop_margin_m, 0.5)
    if v_ego <= 0.2:
      return 0.0
    a_kin = (v_ego * v_ego) / (2.0 * d_eff)
    # Cap strictly at max_decel_cap (<= 0.70 m/s^2 for map-only, NEVER > 0.75!)
    a_mag = min(max_decel_cap, a_kin)
    return -max(0.0, a_mag)

  def _compute_early_glide_braking_accel(self, v_ego: float, d_stop: float) -> float:
    """Compute Maverick Hybrid Early-Glide S-curve deceleration toward stop margin."""
    cfg = self.cfg
    d_eff = max(d_stop - cfg.stop_margin_m, 0.0)
    v_f = cfg.feather_speed_mps
    a_f = cfg.feather_decel_mps2
    j_max = cfg.max_jerk_mps3
    d_feather = (v_f * v_f) / (2.0 * max(a_f, 0.05))

    if v_ego < cfg.standstill_speed_mps and d_stop <= cfg.standstill_dist_m:
      return -a_f

    if d_eff <= 0.15:
      if v_ego <= v_f:
        return -a_f
      return -min(cfg.comfort_decel_max_mps2, max(v_ego / 0.8, a_f))

    # Below feather speed (2.5 m/s): zero-lurch final feathering to -0.4 m/s^2
    if v_ego <= v_f:
      a_kin = (v_ego * v_ego) / (2.0 * max(d_eff, 0.20))
      if a_kin <= a_f * 1.45:
        if d_eff <= 0.5:
          return -a_f
        return -min(a_f, max(a_kin, 0.15))
      return -min(cfg.emergency_decel_max_mps2, a_kin)

    # Check if we should begin the jerk-limited S-curve ease-out into feathering
    # so decel arrives smoothly at -0.4 m/s^2 right as speed reaches 2.5 m/s.
    cur_decel = max(0.0, -self._a_cmd_prev)
    if cur_decel > a_f + 0.05:
      t_ramp = (cur_decel - a_f) / max(j_max, 0.1)
      dv_ramp = 0.5 * (cur_decel + a_f) * t_ramp
      if v_ego <= v_f + dv_ramp + 0.15:
        v_end = max(0.0, v_ego - dv_ramp)
        d_ramp = v_ego * t_ramp - 0.5 * cur_decel * (t_ramp * t_ramp) + (j_max / 6.0) * (t_ramp ** 3)
        d_after = (v_end * v_end) / (2.0 * max(a_f, 0.05))
        if d_eff >= d_ramp + d_after - 0.25:
          return -a_f

    # Nominal early-glide regen deceleration targeting (d_feather, v_feather)
    if d_eff > d_feather + 0.5:
      a_to_feather = max(0.0, (v_ego * v_ego - v_f * v_f) / (2.0 * (d_eff - d_feather)))
      a_mag = min(cfg.emergency_decel_max_mps2, a_to_feather)
      return -a_mag

    # Inside final feather distance while still above v_f: finish safely within caps
    a_kin = (v_ego * v_ego) / (2.0 * max(d_eff, 0.25))
    return -min(cfg.emergency_decel_max_mps2, a_kin)

  def _apply_jerk_limit(self, a_raw: float, dt: float, *, allow_emergency_jerk: bool = False) -> float:
    j_lim = self.cfg.max_jerk_mps3
    if allow_emergency_jerk and a_raw < -self.cfg.comfort_decel_max_mps2:
      j_lim = self.cfg.max_jerk_mps3 * 2.0
    da_max = j_lim * dt
    a_cmd = _clamp(a_raw, self._a_cmd_prev - da_max, self._a_cmd_prev + da_max)
    self._a_cmd_prev = a_cmd
    return a_cmd

  def _compute_v_target(self, state: AnticipateStateCode, v_ego: float, d_stop: float, a_cmd: float, v_cruise: float) -> float:
    if state == AnticipateStateCode.STOPPED_HOLD:
      return 0.0
    if state in (AnticipateStateCode.MAP_PRE_COAST, AnticipateStateCode.VISION_CONFIRMED_BRAKING):
      d_eff = max(d_stop - self.cfg.stop_margin_m, 0.0)
      if state == AnticipateStateCode.VISION_CONFIRMED_BRAKING:
        v_prof = math.sqrt(max(0.0, 2.0 * self.cfg.regen_sweet_min_mps2 * d_eff))
        return min(v_cruise, max(0.0, min(v_prof, v_ego + a_cmd)))
      return min(v_cruise, max(0.0, v_ego + a_cmd))
    return -1.0

  def _resolve_audio_cue(
    self,
    prev_state: AnticipateStateCode,
    new_state: AnticipateStateCode,
    wd_mode: WatchdogMode,
  ) -> AudioCue:
    if wd_mode == WatchdogMode.DISABLED and self._prev_watchdog_mode != WatchdogMode.DISABLED:
      return AudioCue.WATCHDOG_DEGRADED
    if new_state == prev_state:
      return AudioCue.NONE
    if new_state == AnticipateStateCode.YELLOW_COMMIT:
      return AudioCue.YELLOW_COMMIT_WARN
    if new_state == AnticipateStateCode.STOPPED_HOLD:
      return AudioCue.HOLD_CHIME
    if prev_state == AnticipateStateCode.CLEAR and new_state in (
      AnticipateStateCode.MAP_PRE_COAST,
      AnticipateStateCode.VISION_CONFIRMED_BRAKING,
    ):
      return AudioCue.SOFT_LOCK_TICK
    return AudioCue.NONE

  def update(
    self,
    ego: EgoState,
    map_anchor: MapAnchor | None = None,
    detections: Sequence[VisionDetection] = (),
    watchdog: WatchdogStatus | None = None,
    *,
    enabled: bool = True,
    shadow_mode: bool = True,
    dt: float | None = 0.1,
    upcoming_curves: Sequence[tuple[float, float]] | None = None,
  ) -> AnticipateDecision:
    """Run one fusion + kinematics tick and return a complete `AnticipateDecision`."""
    step_dt = self._advance_clock(ego, dt)
    wd_mode = watchdog.mode if watchdog is not None else WatchdogMode.FULL_10HZ
    cpu_temp_c = watchdog.cpu_temp_c if watchdog is not None else 0.0
    infer_ms = watchdog.infer_ms if watchdog is not None else 0.0
    vision_usable = wd_mode != WatchdogMode.DISABLED

    if not enabled:
      self.reset()
      self._prev_watchdog_mode = wd_mode
      return AnticipateDecision(
        valid=True,
        enabled=False,
        shadow_mode=shadow_mode,
        actuate=False,
        state=AnticipateStateCode.CLEAR,
        watchdog_mode=wd_mode,
        cpu_temp_c=cpu_temp_c,
        infer_ms=infer_ms,
        reason="disabled",
        timestamp_s=self._clock_s,
      )

    prev_state = self._state
    self._update_latchouts(ego, step_dt)

    # 1. Immediate driver override check -> DRIVER_RELEASED_LATCHOUT
    driver_override = (
      (ego.gas_pressed and prev_state in (
        AnticipateStateCode.MAP_PRE_COAST,
        AnticipateStateCode.VISION_CONFIRMED_BRAKING,
        AnticipateStateCode.YELLOW_COMMIT,
        AnticipateStateCode.STOPPED_HOLD,
      ))
      or (ego.resume_pressed and prev_state == AnticipateStateCode.STOPPED_HOLD)
    )
    if driver_override:
      self._record_latchout(ego, map_anchor, detections)
      self._state = AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
      audio_cue = self._resolve_audio_cue(prev_state, self._state, wd_mode)
      self._prev_watchdog_mode = wd_mode
      return AnticipateDecision(
        valid=True,
        enabled=True,
        shadow_mode=shadow_mode,
        actuate=False,
        state=AnticipateStateCode.DRIVER_RELEASED_LATCHOUT,
        active_node_id=self._active_node_id,
        latchout_active=True,
        watchdog_mode=wd_mode,
        cpu_temp_c=cpu_temp_c,
        infer_ms=infer_ms,
        audio_cue=audio_cue,
        reason="driver_release_latchout",
        timestamp_s=self._clock_s,
      )

    # 2. Standstill hold persistence (never auto-proceed until gas or RES/+)
    if prev_state == AnticipateStateCode.STOPPED_HOLD:
      a_cmd = self._apply_jerk_limit(-self.cfg.feather_decel_mps2, step_dt)
      self._state = AnticipateStateCode.STOPPED_HOLD
      audio_cue = self._resolve_audio_cue(prev_state, self._state, wd_mode)
      self._prev_watchdog_mode = wd_mode
      return AnticipateDecision(
        valid=True,
        enabled=True,
        shadow_mode=shadow_mode,
        actuate=not shadow_mode,
        state=AnticipateStateCode.STOPPED_HOLD,
        stop_kind=self._active_stop_kind,
        map_dist_m=map_anchor.d_map_m if map_anchor is not None else -1.0,
        fused_dist_m=0.0,
        confidence=1.0,
        v_target_mps=0.0,
        a_target_mps2=a_cmd,
        x_virtual_stop_m=0.0,
        should_stop=True,
        active_node_id=self._active_node_id,
        latchout_active=bool(self._latchouts),
        watchdog_mode=wd_mode,
        cpu_temp_c=cpu_temp_c,
        infer_ms=infer_ms,
        audio_cue=audio_cue,
        reason="standstill_hold_await_driver",
        timestamp_s=self._clock_s,
      )

    # 3. Filter usable OSM anchor and vision detections against latchouts & bounds
    active_anchor: MapAnchor | None = None
    anchor_suppressed = False
    if map_anchor is not None and map_anchor.kind in _ACTIONABLE_MAP_KINDS:
      if self._is_anchor_latched_out(map_anchor, ego):
        anchor_suppressed = True
      elif -self.cfg.map_clearance_pass_m <= map_anchor.d_map_m <= self.cfg.map_pre_coast_start_m:
        active_anchor = map_anchor

    usable_detections: Sequence[VisionDetection] = detections if vision_usable else ()

    # Evaluate PSCM-aware early curve speed envelope in parallel
    curve_active, curve_v_target, curve_a_des = evaluate_curve_envelope(
      ego.v_ego_mps,
      ego.v_cruise_mps,
      upcoming_curves,
      self.cfg,
      gas_pressed=ego.gas_pressed,
    )

    # 4. Yellow Commit hysteresis: never re-slam brakes once committed through intersection
    if self._yellow_commit_node_id is not None:
      same_node = active_anchor is not None and active_anchor.node_id == self._yellow_commit_node_id
      still_within_window = self._clock_s < self._yellow_commit_until_s
      if same_node or (active_anchor is None and still_within_window and prev_state == AnticipateStateCode.YELLOW_COMMIT):
        self._state = AnticipateStateCode.YELLOW_COMMIT
        self._a_cmd_prev = 0.0
        audio_cue = self._resolve_audio_cue(prev_state, self._state, wd_mode)
        self._prev_watchdog_mode = wd_mode
        return AnticipateDecision(
          valid=True,
          enabled=True,
          shadow_mode=shadow_mode,
          actuate=False,
          state=AnticipateStateCode.YELLOW_COMMIT,
          stop_kind=StopKind.TRAFFIC_SIGNAL,
          light_state=TrafficLightState.YELLOW,
          map_dist_m=active_anchor.d_map_m if active_anchor is not None else -1.0,
          fused_dist_m=active_anchor.d_map_m if active_anchor is not None else -1.0,
          confidence=1.0,
          v_target_mps=-1.0,
          a_target_mps2=0.0,
          x_virtual_stop_m=-1.0,
          should_stop=False,
          active_node_id=self._yellow_commit_node_id,
          latchout_active=bool(self._latchouts),
          watchdog_mode=wd_mode,
          cpu_temp_c=cpu_temp_c,
          infer_ms=infer_ms,
          audio_cue=audio_cue,
          curve_v_target_mps=curve_v_target,
          curve_active=curve_active,
          reason="yellow_commit_hold",
          timestamp_s=self._clock_s,
        )
      self._yellow_commit_node_id = None
      self._yellow_commit_until_s = 0.0

    # 5. Sensor Fusion State Machine
    new_state = AnticipateStateCode.CLEAR
    stop_kind = StopKind.NONE
    light_state = TrafficLightState.UNKNOWN
    map_dist_m = active_anchor.d_map_m if active_anchor is not None else -1.0
    vision_dist_m = -1.0
    fused_dist_m = -1.0
    confidence = 0.0
    active_node_id = active_anchor.node_id if active_anchor is not None else 0
    a_stop_raw = 0.0
    reason = "clear"
    matched_tracks: set[int] = set()

    if active_anchor is not None and active_anchor.d_map_m >= -1.0:
      matched_vis = self._select_vision_for_anchor(active_anchor, usable_detections, ego)
      stop_kind = active_anchor.kind
      self._active_node_id = active_anchor.node_id
      self._active_anchor_lat = active_anchor.lat
      self._active_anchor_lon = active_anchor.lon
      self._active_anchor_gps = True
      self._active_stop_kind = active_anchor.kind

      if matched_vis is not None:
        if matched_vis.track_id != 0:
          matched_tracks.add(matched_vis.track_id)
        vision_dist_m = matched_vis.distance_m
        light_state = matched_vis.light_state
        fused_dist_m = self._fuse_distances(active_anchor.d_map_m, matched_vis.distance_m)
        confidence = max(active_anchor.confidence, matched_vis.confidence)

        if active_anchor.kind == StopKind.TRAFFIC_SIGNAL:
          light_conf = matched_vis.light_confidence if matched_vis.light_confidence > 0.0 else matched_vis.confidence
          if matched_vis.light_state == TrafficLightState.GREEN and light_conf >= self.cfg.green_release_min_conf:
            # Confirmed green light -> release smoothly to CLEAR!
            new_state = AnticipateStateCode.CLEAR
            a_stop_raw = 0.0
            reason = "green_light_release"
          elif matched_vis.light_state == TrafficLightState.RED:
            new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
            a_stop_raw = self._compute_early_glide_braking_accel(ego.v_ego_mps, fused_dist_m)
            reason = "osm_vision_red_light"
          elif matched_vis.light_state == TrafficLightState.YELLOW:
            a_req = compute_yellow_dilemma_decel(ego.v_ego_mps, fused_dist_m, self.cfg.stop_margin_m)
            if a_req <= self.cfg.yellow_commit_decel_mps2:
              new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
              a_stop_raw = self._compute_early_glide_braking_accel(ego.v_ego_mps, fused_dist_m)
              reason = "yellow_dilemma_stop"
            else:
              new_state = AnticipateStateCode.YELLOW_COMMIT
              self._yellow_commit_node_id = active_anchor.node_id
              self._yellow_commit_until_s = self._clock_s + 5.0
              a_stop_raw = 0.0
              reason = "yellow_dilemma_commit"
          else:
            # Light state UNKNOWN/OFF -> stay in gentle MAP_PRE_COAST (never hard brake blind)
            new_state = AnticipateStateCode.MAP_PRE_COAST
            cap = min(self.cfg.map_only_max_decel_mps2, self.cfg.map_only_hard_cap_mps2)
            a_stop_raw = self._compute_map_pre_coast_accel(ego.v_ego_mps, active_anchor.d_map_m, max_decel_cap=cap)
            reason = "osm_signal_state_unknown"
        else:
          # OSM + Vision confirmed STOP_SIGN / RAILWAY_CROSSING
          new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
          a_stop_raw = self._compute_early_glide_braking_accel(ego.v_ego_mps, fused_dist_m)
          reason = "osm_vision_confirmed_stop"
      else:
        # Map-only pre-coast (<= 180m, strictly capped <= -0.70 m/s^2, NEVER > -0.75)
        fused_dist_m = active_anchor.d_map_m
        confidence = active_anchor.confidence * 0.65
        new_state = AnticipateStateCode.MAP_PRE_COAST
        cap = min(self.cfg.map_only_max_decel_mps2, self.cfg.map_only_hard_cap_mps2)
        a_stop_raw = self._compute_map_pre_coast_accel(ego.v_ego_mps, active_anchor.d_map_m, max_decel_cap=cap)
        reason = "osm_map_pre_coast"
    else:
      # No active OSM anchor -> check vision-only unmapped stop sign/signal
      unmapped = self._select_unmapped_stop(usable_detections, ego)
      if unmapped is not None:
        if unmapped.track_id != 0:
          matched_tracks.add(unmapped.track_id)
        stop_kind = unmapped.resolved_stop_kind
        light_state = unmapped.light_state
        vision_dist_m = unmapped.distance_m
        fused_dist_m = unmapped.distance_m
        confidence = unmapped.confidence
        self._active_node_id = 0
        self._active_anchor_lat = ego.lat
        self._active_anchor_lon = ego.lon
        self._active_anchor_gps = ego.gps_valid
        self._active_stop_kind = stop_kind

        if stop_kind == StopKind.TRAFFIC_SIGNAL and light_state == TrafficLightState.YELLOW:
          a_req = compute_yellow_dilemma_decel(ego.v_ego_mps, fused_dist_m, self.cfg.stop_margin_m)
          if a_req > self.cfg.yellow_commit_decel_mps2:
            new_state = AnticipateStateCode.YELLOW_COMMIT
            self._yellow_commit_node_id = 0
            self._yellow_commit_until_s = self._clock_s + 5.0
            a_stop_raw = 0.0
            reason = "unmapped_yellow_commit"
          else:
            new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
            a_stop_raw = self._compute_early_glide_braking_accel(ego.v_ego_mps, fused_dist_m)
            reason = "unmapped_yellow_stop"
        else:
          new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
          a_stop_raw = self._compute_early_glide_braking_accel(ego.v_ego_mps, fused_dist_m)
          reason = "unmapped_vision_confirmed_stop"
      else:
        # Phase 2 hook: distant stopped vehicle / brake-light looming cue
        looming_veh = self._select_distant_stopped_vehicle(usable_detections, ego)
        if looming_veh is not None:
          if looming_veh.track_id != 0:
            matched_tracks.add(looming_veh.track_id)
          stop_kind = StopKind.STOPPED_VEHICLE
          vision_dist_m = looming_veh.distance_m
          fused_dist_m = looming_veh.distance_m
          confidence = looming_veh.confidence
          new_state = AnticipateStateCode.MAP_PRE_COAST
          a_stop_raw = self._compute_map_pre_coast_accel(
            ego.v_ego_mps,
            looming_veh.distance_m,
            max_decel_cap=self.cfg.stopped_vehicle_coast_decel_mps2,
          )
          reason = "distant_stopped_vehicle_coast"
        elif self._latchouts and (anchor_suppressed or prev_state == AnticipateStateCode.DRIVER_RELEASED_LATCHOUT):
          new_state = AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
          reason = "latchout_active"
        else:
          new_state = AnticipateStateCode.CLEAR
          reason = "passed_clearance_unconfirmed" if prev_state == AnticipateStateCode.MAP_PRE_COAST else "clear"

    self._active_track_ids = matched_tracks

    # 6. Standstill hold transition near stop line
    if (
      new_state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
      and fused_dist_m >= 0.0
      and fused_dist_m <= self.cfg.standstill_dist_m
      and (ego.v_ego_mps < self.cfg.standstill_speed_mps or (ego.standstill and ego.v_ego_mps < 0.15))
    ):
      new_state = AnticipateStateCode.STOPPED_HOLD
      a_stop_raw = -self.cfg.feather_decel_mps2
      reason = "entered_standstill_hold"

    # 7. Combine virtual stop wall with Maverick PSCM-aware early curve envelope
    # Real leads (in long_hook) and stricter stop walls ALWAYS win via min(...)
    if new_state in (AnticipateStateCode.YELLOW_COMMIT, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT):
      a_cmd = 0.0
      self._a_cmd_prev = 0.0
      v_target_mps = -1.0
      x_virtual_stop_m = -1.0
      should_stop_flag = False
      actuate = False
    elif new_state == AnticipateStateCode.CLEAR:
      if curve_active and not ego.gas_pressed:
        a_cmd = self._apply_jerk_limit(min(0.0, curve_a_des), step_dt)
        v_target_mps = curve_v_target
        x_virtual_stop_m = -1.0
        should_stop_flag = False
        actuate = not shadow_mode
        reason = "pscm_curve_regen" if reason == "clear" else f"{reason}_pscm_curve"
      else:
        a_cmd = 0.0
        self._a_cmd_prev = 0.0
        v_target_mps = -1.0
        x_virtual_stop_m = -1.0
        should_stop_flag = False
        actuate = False
    else:
      # MAP_PRE_COAST, VISION_CONFIRMED_BRAKING, or STOPPED_HOLD
      combined_raw = a_stop_raw
      if curve_active and not ego.gas_pressed:
        combined_raw = min(a_stop_raw, curve_a_des)

      # Enforce strict map-only cap even after jerk smoothing when map-only without curve
      if new_state == AnticipateStateCode.MAP_PRE_COAST and not curve_active:
        cap = (
          self.cfg.stopped_vehicle_coast_decel_mps2
          if stop_kind == StopKind.STOPPED_VEHICLE
          else min(self.cfg.map_only_max_decel_mps2, self.cfg.map_only_hard_cap_mps2)
        )
        combined_raw = max(combined_raw, -cap)

      allow_emg = new_state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
      a_cmd = self._apply_jerk_limit(combined_raw, step_dt, allow_emergency_jerk=allow_emg)

      if new_state == AnticipateStateCode.MAP_PRE_COAST and not curve_active and stop_kind != StopKind.STOPPED_VEHICLE:
        a_cmd = max(a_cmd, -self.cfg.map_only_hard_cap_mps2)
        self._a_cmd_prev = a_cmd

      v_target_mps = self._compute_v_target(new_state, ego.v_ego_mps, fused_dist_m, a_cmd, ego.v_cruise_mps)
      if curve_active and curve_v_target >= 0.0 and v_target_mps >= 0.0:
        v_target_mps = min(v_target_mps, curve_v_target)

      x_virtual_stop_m = 0.0 if new_state == AnticipateStateCode.STOPPED_HOLD else max(fused_dist_m - self.cfg.stop_margin_m, 0.0)
      should_stop_flag = new_state == AnticipateStateCode.STOPPED_HOLD
      actuate = (not shadow_mode) and (not ego.gas_pressed)

    self._state = new_state
    audio_cue = self._resolve_audio_cue(prev_state, new_state, wd_mode)
    self._prev_watchdog_mode = wd_mode

    return AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=shadow_mode,
      actuate=actuate,
      state=new_state,
      stop_kind=stop_kind,
      light_state=light_state,
      map_dist_m=map_dist_m,
      vision_dist_m=vision_dist_m,
      fused_dist_m=fused_dist_m,
      confidence=confidence,
      v_target_mps=v_target_mps,
      a_target_mps2=a_cmd,
      x_virtual_stop_m=x_virtual_stop_m,
      should_stop=should_stop_flag,
      active_node_id=active_node_id,
      latchout_active=bool(self._latchouts),
      watchdog_mode=wd_mode,
      cpu_temp_c=cpu_temp_c,
      infer_ms=infer_ms,
      audio_cue=audio_cue,
      curve_v_target_mps=curve_v_target,
      curve_active=curve_active,
      reason=reason,
      timestamp_s=self._clock_s,
    )
