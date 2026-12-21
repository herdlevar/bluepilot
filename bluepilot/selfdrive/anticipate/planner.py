"""Anticipatory Fusion State Machine, Early-Glide Maverick Hybrid Regen Planner,
Weather Auto-Guard, Hybrid Regen-Ceiling, Speed-Zone Regen, Smart Green Chime,
STOP AHEAD Pre-Coast, Turn-Arrow Lane Logic, Queue Looming, and PSCM Curve Envelope.

Architecture:
- Chill/ACC baseline + deterministic virtual stop wall.
- Real radar/vision leads (`leadOne`) and SCC curve limits ALWAYS retain top
  safety priority via `min(a_acc_lead, a_curve, a_virtual_stop)` in `long_hook`.
- Pure stdlib Python (runs identically on comma four aarch64 and Windows/Linux PC).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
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
  SpeedLimitMode,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogMode,
  WatchdogStatus,
  WeatherTier,
)
from .weather_guard import WeatherAssessment, WeatherGuard

# OSM anchor kinds that trigger map pre-coast without a vision lock
_ACTIONABLE_MAP_KINDS: frozenset[StopKind] = frozenset(
  {
    StopKind.STOP_SIGN,
    StopKind.TRAFFIC_SIGNAL,
    StopKind.RAILWAY_CROSSING,
  }
)

MPH_TO_MPS: float = 0.44704

# Hybrid regen-ceiling parameters (2022-2024 Ford Maverick Hybrid)
HYBRID_REGEN_HEADROOM_MIN: float = 0.45
HYBRID_REGEN_HEADROOM_MAX: float = 1.00
HYBRID_SOC_RAMP_BAND_PERC: float = 8.0
HYBRID_DEFAULT_SOC_START_PERC: float = 68.0
HYBRID_DEFAULT_SOC_MAX_PERC: float = 78.0
HYBRID_VOLT_RAMP_BAND_V: float = 6.0
HYBRID_MAX_PRE_COAST_START_M: float = 240.0

# STOP AHEAD (W3-1) early pre-coast parameters
_STOP_AHEAD_MAX_DECEL_MPS2: float = 0.65
_STOP_AHEAD_WINDOW_S: float = 8.0
_STOP_AHEAD_WINDOW_M: float = 180.0
_STOP_AHEAD_MIN_SPEED_MPS: float = 4.5
_STOP_AHEAD_MIN_FRAMES: int = 3
_STOP_AHEAD_MIN_CONF: float = 0.50

# Speed Limit early-regen parameters
_SPEED_LIMIT_MIN_FRAMES: int = 3
_SPEED_LIMIT_MIN_CONF: float = 0.70
_SPEED_LIMIT_HYSTERESIS_MPS: float = 0.50
_SPEED_LIMIT_REGEN_MIN_MPS2: float = 0.80
_SPEED_LIMIT_REGEN_MAX_MPS2: float = 1.20

# Smart Green-Light Chime parameters
_GREEN_CHIME_MIN_FRAMES: int = 3
_GREEN_CHIME_MIN_CONF: float = 0.60
_GREEN_CHIME_LEAD_CLEAR_DIST_M: float = 12.0
_GREEN_CHIME_LEAD_MOVING_MPS: float = 0.80
_GREEN_CHIME_COOLDOWN_S: float = 8.0

# Distant Stopped-Queue Looming parameters
_QUEUE_LOOM_MIN_DIST_M: float = 95.0
_QUEUE_LOOM_MAX_DIST_M: float = 220.0
_QUEUE_LOOM_MAX_LAT_M: float = 2.2
_QUEUE_LOOM_RADAR_HANDOFF_M: float = 110.0
_QUEUE_LOOM_CLOSING_GROWTH_MPS: float = 4.0
_QUEUE_LOOM_BBOX_GROWTH_MIN: float = 0.08
_QUEUE_LOOM_CLOSING_BRAKE_MPS: float = 2.5
_QUEUE_LOOM_HARD_CAP_MPS2: float = 1.00

# Async vision staleness, curve gas-override latchout, and safety floor constants
_VISION_MAX_STALE_AGE_S: float = 0.80
_CURVE_GAS_LATCHOUT_S: float = 8.0
_CURVE_REGEN_HARD_CAP_MPS2: float = 2.60
_HARD_DECEL_FLOOR_MPS2: float = 3.00
_STATIC_STOP_COMMIT_MAX_DIST_M: float = 14.0
_STATIC_STOP_COMMIT_MAX_SPEED_MPS: float = 6.5
_STATIC_STOP_COMMIT_ABORT_SPEED_MPS: float = 8.5
_STATIC_STOP_COMMIT_MAX_S: float = 9.0
_STATIC_STOP_KINDS: frozenset[StopKind] = frozenset({StopKind.STOP_SIGN, StopKind.RAILWAY_CROSSING})


def _clamp(value: float, low: float, high: float) -> float:
  return max(low, min(high, value))


def _safe_float(value: float, default: float = -1.0) -> float:
  return float(value) if math.isfinite(float(value)) else default


def compute_hybrid_regen_headroom(ego: EgoState) -> float:
  """Compute Ford Maverick Hybrid regen headroom in `[0.45, 1.0]`.

  Ramps smoothly down from `1.0` to `0.45` as:
  - HV battery SOC approaches `hv_soc_max_perc` starting from `soc_max - 8%`
    (or `68%..78%` when `hv_soc_max_perc` is unset/default `<= 10%`), OR
  - HV battery voltage comes within `6.0 V` of `hv_volt_high_limit`.
  """
  soc_headroom = HYBRID_REGEN_HEADROOM_MAX
  soc = _safe_float(ego.hv_soc_perc, -1.0)
  if soc >= 0.0:
    soc_max_raw = _safe_float(ego.hv_soc_max_perc, 0.0)
    if soc_max_raw > 10.0:
      soc_end = soc_max_raw
      soc_start = max(0.0, soc_end - HYBRID_SOC_RAMP_BAND_PERC)
    else:
      soc_start = HYBRID_DEFAULT_SOC_START_PERC
      soc_end = HYBRID_DEFAULT_SOC_MAX_PERC

    if soc >= soc_end:
      soc_headroom = HYBRID_REGEN_HEADROOM_MIN
    elif soc > soc_start:
      frac = (soc - soc_start) / max(soc_end - soc_start, 1e-3)
      soc_headroom = HYBRID_REGEN_HEADROOM_MAX - frac * (HYBRID_REGEN_HEADROOM_MAX - HYBRID_REGEN_HEADROOM_MIN)

  volt_headroom = HYBRID_REGEN_HEADROOM_MAX
  v_act = _safe_float(ego.hv_volt_actual, -1.0)
  v_hi = _safe_float(ego.hv_volt_high_limit, -1.0)
  if v_act > 0.0 and v_hi > 0.0:
    v_margin = v_hi - v_act
    if v_margin <= 0.0:
      volt_headroom = HYBRID_REGEN_HEADROOM_MIN
    elif v_margin < HYBRID_VOLT_RAMP_BAND_V:
      frac = (HYBRID_VOLT_RAMP_BAND_V - v_margin) / HYBRID_VOLT_RAMP_BAND_V
      volt_headroom = HYBRID_REGEN_HEADROOM_MAX - frac * (HYBRID_REGEN_HEADROOM_MAX - HYBRID_REGEN_HEADROOM_MIN)

  return _clamp(min(soc_headroom, volt_headroom), HYBRID_REGEN_HEADROOM_MIN, HYBRID_REGEN_HEADROOM_MAX)


def apply_regen_headroom_to_config(cfg: HybridRegenConfig, regen_headroom: float) -> HybridRegenConfig:
  """Scale `regen_sweet_max_mps2` and smoothly extend `map_pre_coast_start_m` up to 240 m."""
  hr = _clamp(float(regen_headroom), HYBRID_REGEN_HEADROOM_MIN, HYBRID_REGEN_HEADROOM_MAX)
  if hr >= 1.0 - 1e-6:
    return cfg

  loss_frac = (HYBRID_REGEN_HEADROOM_MAX - hr) / (HYBRID_REGEN_HEADROOM_MAX - HYBRID_REGEN_HEADROOM_MIN)
  scaled_regen_max = max(0.50, cfg.regen_sweet_max_mps2 * hr)
  scaled_regen_min = min(cfg.regen_sweet_min_mps2, scaled_regen_max)
  target_coast = min(
    HYBRID_MAX_PRE_COAST_START_M,
    cfg.map_pre_coast_start_m + loss_frac * max(0.0, HYBRID_MAX_PRE_COAST_START_M - cfg.map_pre_coast_start_m),
  )
  return replace(
    cfg,
    map_pre_coast_start_m=max(cfg.map_pre_coast_start_m, target_coast),
    regen_sweet_min_mps2=scaled_regen_min,
    regen_sweet_max_mps2=scaled_regen_max,
  )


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


def compute_yellow_dilemma_decel(
  v_ego_mps: float,
  d_stop_m: float,
  d_margin_m: float,
  *,
  actuator_delay_s: float = 0.20,
  cur_decel_mps2: float = 0.0,
) -> float:
  """Required uniform deceleration magnitude (m/s^2) accounting for actuator lag."""
  v = max(0.0, _safe_float(v_ego_mps, 0.0))
  d_stop = _safe_float(d_stop_m, 0.0)
  d_margin = _safe_float(d_margin_m, 0.0)
  t_lag = max(0.0, _safe_float(actuator_delay_s, 0.20))
  cur_d = max(0.0, _safe_float(cur_decel_mps2, 0.0))
  d_lag = max(0.0, v * t_lag - 0.5 * cur_d * (t_lag * t_lag)) if cur_d < 0.8 else 0.0
  d_avail = max(d_stop - d_margin - d_lag, 0.5)
  return (v * v) / (2.0 * d_avail)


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
  """Fusion state machine and Maverick Hybrid Early-Glide longitudinal planner v2."""

  def __init__(
    self,
    config: HybridRegenConfig | int | RegenProfile | None = None,
    *,
    weather_guard: WeatherGuard | None = None,
  ) -> None:
    if isinstance(config, HybridRegenConfig):
      self.cfg = config
    elif config is None:
      self.cfg = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
    else:
      self.cfg = HybridRegenConfig.from_profile(config)

    self.weather_guard: WeatherGuard = weather_guard if weather_guard is not None else WeatherGuard()
    self._last_weather: WeatherAssessment = WeatherAssessment()
    self._last_effective_cfg: HybridRegenConfig = self.cfg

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
    self._yellow_braking_latched_node_id: int | None = None
    self._curve_latchout_until_s: float = 0.0
    self._prev_curve_active: bool = False
    self._prev_sl_regen_active: bool = False
    # Close-range narrow-FOV blind-spot finish latch (static STOP_SIGN / RAILWAY_CROSSING ONLY)
    self._static_commit_active: bool = False
    self._static_commit_kind: StopKind = StopKind.NONE
    self._static_commit_node_id: int = 0
    self._static_commit_rem_m: float = 0.0
    self._static_commit_until_s: float = 0.0

    # v2 STOP_AHEAD (W3-1) priming & pre-coast window
    self._stop_ahead_until_s: float = 0.0
    self._stop_ahead_remaining_m: float = 0.0
    self._stop_ahead_conf: float = 0.0
    self._stop_ahead_track_id: int = 0

    # v2 Speed Limit confirmation & suppression state
    self._sl_candidate_mph: int = 0
    self._sl_candidate_frames: int = 0
    self._confirmed_speed_limit_mph: int = 0
    self._sl_suppressed_mph: int = 0

    # v2 Smart Green-Light Chime state
    self._hold_saw_red: bool = False
    self._hold_green_frames: int = 0
    self._last_green_chime_s: float = -1e9
    self._hold_light_state: TrafficLightState = TrafficLightState.UNKNOWN

    self._latchouts: list[_LatchoutEntry] = []

  def set_profile(self, profile: int | RegenProfile) -> None:
    """Update Hybrid regen profile live without resetting active latchouts."""
    self.cfg = HybridRegenConfig.from_profile(profile)

  def reset_weather_latch(self) -> None:
    """Clear the ignition-cycle SNOW_SHADOW latch."""
    self.weather_guard.reset_latch()
    self._last_weather = WeatherAssessment()

  def _clear_active_longitudinal_state(self) -> None:
    """Clear active longitudinal braking/hold state while keeping ignition latchouts & weather."""
    self._state = AnticipateStateCode.CLEAR
    self._a_cmd_prev = 0.0
    self._active_node_id = 0
    self._active_anchor_lat = 0.0
    self._active_anchor_lon = 0.0
    self._active_anchor_gps = False
    self._active_stop_kind = StopKind.NONE
    self._active_track_ids.clear()
    self._yellow_commit_node_id = None
    self._yellow_commit_until_s = 0.0
    self._yellow_braking_latched_node_id = None
    self._hold_saw_red = False
    self._hold_green_frames = 0
    self._hold_light_state = TrafficLightState.UNKNOWN
    self._prev_curve_active = False
    self._prev_sl_regen_active = False
    self._static_commit_active = False
    self._static_commit_kind = StopKind.NONE
    self._static_commit_node_id = 0
    self._static_commit_rem_m = 0.0
    self._static_commit_until_s = 0.0

  def reset(self) -> None:
    """Reset planner state cleanly (e.g. when disabled or offroad)."""
    self._clear_active_longitudinal_state()
    self._prev_watchdog_mode = WatchdogMode.FULL_10HZ
    self._stop_ahead_until_s = 0.0
    self._stop_ahead_remaining_m = 0.0
    self._stop_ahead_conf = 0.0
    self._stop_ahead_track_id = 0
    self._sl_candidate_mph = 0
    self._sl_candidate_frames = 0
    self._confirmed_speed_limit_mph = 0
    self._sl_suppressed_mph = 0
    self._last_green_chime_s = -1e9
    self._curve_latchout_until_s = 0.0
    self._latchouts.clear()
    self.weather_guard.reset_latch()
    self._last_weather = WeatherAssessment()
    self._last_effective_cfg = self.cfg

  @property
  def state(self) -> AnticipateStateCode:
    return self._state

  @property
  def latchout_active(self) -> bool:
    return bool(self._latchouts)

  @property
  def last_weather(self) -> WeatherAssessment:
    return self._last_weather

  @property
  def last_effective_config(self) -> HybridRegenConfig:
    return self._last_effective_cfg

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
    v_ego_safe = max(0.0, _safe_float(ego.v_ego_mps, 0.0))
    remaining: list[_LatchoutEntry] = []
    for rec in self._latchouts:
      rec.dist_traveled_m += v_ego_safe * dt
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
    if self._stop_ahead_track_id != 0:
      track_ids.add(self._stop_ahead_track_id)
    for det in detections:
      if det.track_id != 0 and det.resolved_stop_kind in (
        StopKind.STOP_SIGN,
        StopKind.TRAFFIC_SIGNAL,
        StopKind.STOPPED_VEHICLE,
        StopKind.STOP_AHEAD,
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
    self._yellow_braking_latched_node_id = None
    self._stop_ahead_until_s = 0.0
    self._stop_ahead_remaining_m = 0.0
    self._stop_ahead_conf = 0.0
    self._stop_ahead_track_id = 0
    self._hold_saw_red = False
    self._hold_green_frames = 0
    self._hold_light_state = TrafficLightState.UNKNOWN
    self._active_track_ids.clear()
    self._prev_curve_active = False
    self._prev_sl_regen_active = False
    self._static_commit_active = False
    self._static_commit_kind = StopKind.NONE
    self._static_commit_node_id = 0
    self._static_commit_rem_m = 0.0
    self._static_commit_until_s = 0.0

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

  @staticmethod
  def _resolve_speed_limit_mode(raw_mode: int | SpeedLimitMode) -> SpeedLimitMode:
    try:
      return SpeedLimitMode(int(raw_mode))
    except (ValueError, TypeError):
      return SpeedLimitMode.DISPLAY_ONLY

  def _update_speed_limit_state(
    self,
    ego: EgoState,
    detections: Sequence[VisionDetection],
    eff_cfg: HybridRegenConfig,
  ) -> tuple[int, float, bool, float]:
    """Track confirmed US speed limit signs and compute optional early-regen decel.

    Returns:
      `(speed_limit_mph, target_mps, regen_active, a_sl_des_mps2)`.
    """
    mode = self._resolve_speed_limit_mode(ego.speed_limit_mode)
    if mode == SpeedLimitMode.OFF:
      self._sl_candidate_mph = 0
      self._sl_candidate_frames = 0
      self._confirmed_speed_limit_mph = 0
      self._sl_suppressed_mph = 0
      return 0, -1.0, False, 0.0

    # Find highest-confidence speed limit sign detection this tick
    best_sl: VisionDetection | None = None
    for det in detections:
      if det.speed_limit_mph <= 0:
        continue
      if det.resolved_stop_kind not in (StopKind.SPEED_LIMIT, StopKind.NONE):
        continue
      if not math.isfinite(det.confidence) or det.confidence < _SPEED_LIMIT_MIN_CONF:
        continue
      if best_sl is None or det.confidence > best_sl.confidence:
        best_sl = det

    if best_sl is not None:
      mph = int(best_sl.speed_limit_mph)
      if mph == self._sl_candidate_mph:
        self._sl_candidate_frames += 1
      else:
        self._sl_candidate_mph = mph
        self._sl_candidate_frames = 1
      effective_frames = max(int(best_sl.hits), self._sl_candidate_frames)
      if effective_frames >= _SPEED_LIMIT_MIN_FRAMES:
        if mph != self._confirmed_speed_limit_mph:
          self._sl_suppressed_mph = 0
        self._confirmed_speed_limit_mph = mph
    else:
      self._sl_candidate_mph = 0
      self._sl_candidate_frames = 0

    if self._confirmed_speed_limit_mph <= 0:
      return 0, -1.0, False, 0.0

    offset_mph = int(_clamp(float(ego.speed_limit_offset_mph), 0.0, 10.0))
    target_mps = (self._confirmed_speed_limit_mph + offset_mph) * MPH_TO_MPS

    if mode != SpeedLimitMode.EARLY_REGEN:
      return self._confirmed_speed_limit_mph, target_mps, False, 0.0

    # Yield immediately on cruise RES/+ or gas press during active early-regen
    # (suppresses current speed zone until a new speed limit sign is confirmed)
    v_ego_safe = max(0.0, _safe_float(ego.v_ego_mps, 0.0))
    if ego.resume_pressed and v_ego_safe > target_mps + _SPEED_LIMIT_HYSTERESIS_MPS:
      self._sl_suppressed_mph = self._confirmed_speed_limit_mph
    if ego.gas_pressed and self._prev_sl_regen_active:
      self._sl_suppressed_mph = self._confirmed_speed_limit_mph

    if ego.gas_pressed or self._sl_suppressed_mph == self._confirmed_speed_limit_mph:
      return self._confirmed_speed_limit_mph, target_mps, False, 0.0

    overspeed = v_ego_safe - target_mps
    if overspeed <= _SPEED_LIMIT_HYSTERESIS_MPS:
      return self._confirmed_speed_limit_mph, target_mps, False, 0.0

    # Smooth proportional early-glide regen strictly within [-1.2, -0.8] m/s^2
    ramp_t = _clamp((overspeed - _SPEED_LIMIT_HYSTERESIS_MPS) / 4.0, 0.0, 1.0)
    a_mag = _SPEED_LIMIT_REGEN_MIN_MPS2 + ramp_t * (_SPEED_LIMIT_REGEN_MAX_MPS2 - _SPEED_LIMIT_REGEN_MIN_MPS2)
    a_mag = min(a_mag, eff_cfg.comfort_decel_max_mps2, _SPEED_LIMIT_REGEN_MAX_MPS2)
    return self._confirmed_speed_limit_mph, target_mps, True, -a_mag

  def _update_stop_ahead_window(
    self,
    ego: EgoState,
    detections: Sequence[VisionDetection],
    eff_cfg: HybridRegenConfig,
    dt: float,
  ) -> bool:
    """Update W3-1 STOP AHEAD warning sign priming & early-coast window."""
    v_ego_safe = max(0.0, _safe_float(ego.v_ego_mps, 0.0))
    if self._stop_ahead_remaining_m > 0.0:
      self._stop_ahead_remaining_m -= v_ego_safe * dt
      if self._clock_s >= self._stop_ahead_until_s or self._stop_ahead_remaining_m <= 0.0:
        self._stop_ahead_until_s = 0.0
        self._stop_ahead_remaining_m = 0.0
        self._stop_ahead_conf = 0.0
        self._stop_ahead_track_id = 0

    best_det: VisionDetection | None = None
    for det in detections:
      if det.resolved_stop_kind != StopKind.STOP_AHEAD:
        continue
      if self._is_detection_latched_out(det, ego):
        continue
      if not det.in_forward_cone:
        continue
      if not math.isfinite(det.confidence) or det.confidence < _STOP_AHEAD_MIN_CONF or det.hits < _STOP_AHEAD_MIN_FRAMES:
        continue
      if math.isfinite(det.distance_m) and det.distance_m > 0.0 and det.distance_m > eff_cfg.map_pre_coast_start_m:
        continue
      if not math.isfinite(det.closing_rate_mps) or det.closing_rate_mps < 0.0:
        continue
      if best_det is None or det.confidence > best_det.confidence:
        best_det = det

    if best_det is not None:
      self._stop_ahead_until_s = self._clock_s + _STOP_AHEAD_WINDOW_S
      self._stop_ahead_remaining_m = _STOP_AHEAD_WINDOW_M
      self._stop_ahead_conf = max(self._stop_ahead_conf, best_det.confidence)
      if best_det.track_id != 0:
        self._stop_ahead_track_id = best_det.track_id

    return (self._clock_s < self._stop_ahead_until_s) and (self._stop_ahead_remaining_m > 0.0)

  def _evaluate_green_light_chime(
    self,
    ego: EgoState,
    detections: Sequence[VisionDetection],
  ) -> tuple[bool, AudioCue]:
    """Evaluate Smart Green-Light Chime while in STOPPED_HOLD for a TRAFFIC_SIGNAL."""
    if self._active_stop_kind != StopKind.TRAFFIC_SIGNAL:
      return False, AudioCue.NONE

    best_sig = self._select_signal_detection(detections, ego, min_conf=0.40)
    if best_sig is not None:
      ls = best_sig.light_state
      light_conf = best_sig.light_confidence if best_sig.light_confidence > 0.0 else best_sig.confidence
      self._hold_light_state = ls
      is_red = ls == TrafficLightState.RED or (ego.left_blinker and ls == TrafficLightState.RED_LEFT)
      is_green = ls == TrafficLightState.GREEN or (ego.left_blinker and ls == TrafficLightState.GREEN_LEFT)
      if is_red:
        self._hold_saw_red = True
        self._hold_green_frames = 0
      elif is_green and light_conf >= _GREEN_CHIME_MIN_CONF:
        self._hold_green_frames += 1
      else:
        self._hold_green_frames = 0
    else:
      self._hold_green_frames = 0

    lead_clear = (
      (not ego.lead_present)
      or (ego.lead_d_rel_m > _GREEN_CHIME_LEAD_CLEAR_DIST_M)
      or (ego.lead_v_lead_mps > _GREEN_CHIME_LEAD_MOVING_MPS)
    )
    if not (self._hold_saw_red and self._hold_green_frames >= _GREEN_CHIME_MIN_FRAMES and lead_clear):
      return False, AudioCue.NONE

    if not ego.green_chime_enabled:
      return False, AudioCue.NONE

    if (self._clock_s - self._last_green_chime_s) + 1e-9 >= _GREEN_CHIME_COOLDOWN_S:
      self._last_green_chime_s = self._clock_s
      return True, AudioCue.GREEN_LIGHT_CHIME
    return True, AudioCue.NONE

  def _select_signal_detection(
    self,
    detections: Sequence[VisionDetection],
    ego: EgoState,
    *,
    min_conf: float,
    skip_latched: bool = False,
  ) -> VisionDetection | None:
    """Select the lane-relevant TRAFFIC_SIGNAL detection honoring turn-arrow blinker rules.

    - When `ego.left_blinker` is False: ignore `RED_LEFT`/`GREEN_LEFT` arrows so an
      adjacent red left-turn arrow never causes braking on a straight-through green!
    - When `ego.left_blinker` is True: prefer left-arrow detections (`RED_LEFT`/`GREEN_LEFT`)
      if present, otherwise fall back to standard straight traffic signals.
    """
    straight_best: VisionDetection | None = None
    straight_score = -1.0
    left_best: VisionDetection | None = None
    left_score = -1.0

    for det in detections:
      if skip_latched and self._is_detection_latched_out(det, ego):
        continue
      if det.resolved_stop_kind != StopKind.TRAFFIC_SIGNAL:
        continue
      if not math.isfinite(det.confidence) or det.confidence < min_conf or not det.in_forward_cone:
        continue

      ls = det.light_state
      is_left_arrow = ls in (TrafficLightState.RED_LEFT, TrafficLightState.GREEN_LEFT)
      if is_left_arrow and not ego.left_blinker:
        continue

      score = det.confidence + 0.05 * min(det.hits, 10)
      if is_left_arrow:
        if score > left_score:
          left_score = score
          left_best = det
      else:
        if score > straight_score:
          straight_score = score
          straight_best = det

    if ego.left_blinker and left_best is not None:
      return left_best
    return straight_best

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

  def _passes_unmapped_stop_checks(
    self,
    det: VisionDetection,
    ego: EgoState,
    eff_cfg: HybridRegenConfig,
    *,
    stop_ahead_primed: bool = False,
  ) -> bool:
    kind = det.resolved_stop_kind
    if kind not in (StopKind.STOP_SIGN, StopKind.TRAFFIC_SIGNAL):
      return False

    min_conf = eff_cfg.unmapped_min_confidence
    min_frames = eff_cfg.unmapped_min_frames
    if stop_ahead_primed and kind == StopKind.STOP_SIGN:
      min_conf = max(0.42, min_conf - 0.10)
      min_frames = max(3, min_frames - 2)

    if not math.isfinite(det.confidence) or det.confidence < min_conf:
      return False
    if det.hits < min_frames:
      return False
    if not self._passes_unmapped_geometry(det, require_right_of_path=(kind == StopKind.STOP_SIGN)):
      return False
    if not math.isfinite(det.distance_m) or det.distance_m <= 0.0 or det.distance_m > eff_cfg.map_pre_coast_start_m:
      return False
    # Require positive closing rate (reject stationary/receding/side-road signs)
    if not math.isfinite(det.closing_rate_mps) or det.closing_rate_mps <= 0.0:
      return False
    v_ego_safe = max(0.0, _safe_float(ego.v_ego_mps, 0.0))
    if v_ego_safe >= 2.0 and det.closing_rate_mps < eff_cfg.unmapped_min_closing_mps:
      return False
    if not math.isfinite(det.bbox_growth_rate) or det.bbox_growth_rate < 0.0:
      return False
    return True

  def _select_vision_for_anchor(
    self,
    anchor: MapAnchor,
    detections: Sequence[VisionDetection],
    ego: EgoState,
    eff_cfg: HybridRegenConfig,
    *,
    stop_ahead_primed: bool = False,
  ) -> VisionDetection | None:
    if anchor.kind == StopKind.TRAFFIC_SIGNAL:
      return self._select_signal_detection(
        detections,
        ego,
        min_conf=eff_cfg.vision_confirm_min_conf,
        skip_latched=True,
      )

    min_conf = eff_cfg.vision_confirm_min_conf
    if stop_ahead_primed and anchor.kind == StopKind.STOP_SIGN:
      min_conf = max(0.35, min_conf - 0.10)

    best: VisionDetection | None = None
    best_score = -1.0
    for det in detections:
      if self._is_detection_latched_out(det, ego):
        continue
      if not math.isfinite(det.confidence) or det.confidence < min_conf:
        continue
      if not det.in_forward_cone:
        continue
      kind = det.resolved_stop_kind
      if anchor.kind == StopKind.STOP_SIGN and kind != StopKind.STOP_SIGN:
        continue
      if anchor.kind not in (StopKind.STOP_SIGN, StopKind.TRAFFIC_SIGNAL) and kind != anchor.kind:
        continue
      score = det.confidence + 0.05 * min(det.hits, 10)
      if score > best_score:
        best_score = score
        best = det
    return best

  def _select_unmapped_stop(
    self,
    detections: Sequence[VisionDetection],
    ego: EgoState,
    eff_cfg: HybridRegenConfig,
    *,
    stop_ahead_primed: bool = False,
  ) -> VisionDetection | None:
    candidates: list[VisionDetection] = []
    for det in detections:
      if self._is_detection_latched_out(det, ego):
        continue
      if not self._passes_unmapped_stop_checks(det, ego, eff_cfg, stop_ahead_primed=stop_ahead_primed):
        continue
      kind = det.resolved_stop_kind
      if kind == StopKind.TRAFFIC_SIGNAL:
        if det.light_state == TrafficLightState.RED_LEFT:
          if not ego.left_blinker:
            continue
        elif det.light_state not in (TrafficLightState.RED, TrafficLightState.YELLOW):
          continue
      candidates.append(det)
    if not candidates:
      return None
    candidates.sort(key=lambda d: d.distance_m)
    return candidates[0]

  def _select_distant_stopped_vehicle(
    self,
    detections: Sequence[VisionDetection],
    ego: EgoState,
    eff_cfg: HybridRegenConfig,
  ) -> VisionDetection | None:
    if ego.gas_pressed:
      return None
    candidates: list[VisionDetection] = []
    for det in detections:
      if self._is_detection_latched_out(det, ego):
        continue
      if det.resolved_stop_kind != StopKind.STOPPED_VEHICLE:
        continue
      if not det.in_forward_cone or not math.isfinite(det.confidence) or det.confidence < eff_cfg.vision_confirm_min_conf:
        continue
      if not math.isfinite(det.distance_m) or det.distance_m < _QUEUE_LOOM_MIN_DIST_M or det.distance_m > _QUEUE_LOOM_MAX_DIST_M:
        continue
      if not math.isfinite(det.lateral_offset_m) or abs(det.lateral_offset_m) > _QUEUE_LOOM_MAX_LAT_M:
        continue
      # Yield smoothly to Ford radar whenever radar already tracks a closer lead
      if ego.lead_present and 0.0 <= ego.lead_d_rel_m and (
        ego.lead_d_rel_m < _QUEUE_LOOM_RADAR_HANDOFF_M or ego.lead_d_rel_m < det.distance_m
      ):
        continue
      looming_growth = (
        det.closing_rate_mps >= _QUEUE_LOOM_CLOSING_GROWTH_MPS
        and det.bbox_growth_rate >= _QUEUE_LOOM_BBOX_GROWTH_MIN
      )
      looming_brake = det.brake_lights_on and det.closing_rate_mps >= _QUEUE_LOOM_CLOSING_BRAKE_MPS
      if looming_growth or looming_brake:
        candidates.append(det)
    if not candidates:
      return None
    candidates.sort(key=lambda d: d.distance_m)
    return candidates[0]

  @staticmethod
  def _fuse_distances(d_map: float, d_vis: float) -> float:
    map_ok = math.isfinite(d_map) and d_map >= 0.0
    vis_ok = math.isfinite(d_vis) and d_vis > 0.0
    if map_ok and vis_ok:
      tol = max(30.0, 0.40 * d_map)
      if abs(d_vis - d_map) > tol:
        # Guard against OSM intersection-center nodes (10-25 m past stop bar) while
        # rejecting extreme pinhole outliers (< 35% of map distance).
        if d_vis < d_map and d_vis >= max(3.0, 0.35 * d_map):
          return 0.35 * d_map + 0.65 * d_vis
        return d_map
      # Bias toward shorter validated vision distance near intersections where OSM
      # traffic_signals nodes commonly sit 10-20 m past the stop bar at center.
      if d_vis < d_map and (d_map - d_vis) <= 22.0 and d_vis <= 55.0:
        w_map = _clamp((d_vis - 20.0) / 35.0, 0.0, 0.30)
      elif d_vis < d_map and d_map <= 75.0:
        w_map = 0.30
      else:
        w_map = 0.70 if d_map > 45.0 else 0.55
      return w_map * d_map + (1.0 - w_map) * d_vis
    if map_ok:
      return d_map
    if vis_ok:
      return d_vis
    return -1.0

  def _compute_map_pre_coast_accel(
    self,
    v_ego: float,
    d_stop: float,
    *,
    max_decel_cap: float,
    cfg: HybridRegenConfig,
  ) -> float:
    """Compute gentle map-only or looming-vehicle regen coast deceleration."""
    v_ego = max(0.0, _safe_float(v_ego, 0.0))
    d_stop = max(0.0, _safe_float(d_stop, 0.0))
    d_eff = max(d_stop - cfg.stop_margin_m, 0.5)
    if v_ego <= 0.2:
      return 0.0
    a_kin = (v_ego * v_ego) / (2.0 * d_eff)
    # Cap strictly at max_decel_cap (<= 0.70 m/s^2 for map-only, NEVER > 0.75!)
    a_mag = min(max_decel_cap, a_kin)
    return -max(0.0, a_mag)

  def _compute_early_glide_braking_accel(
    self,
    v_ego: float,
    d_stop: float,
    *,
    cfg: HybridRegenConfig,
    cap_nominal_to_comfort: bool = False,
  ) -> float:
    """Compute Maverick Hybrid Early-Glide S-curve deceleration toward stop margin."""
    v_ego = max(0.0, _safe_float(v_ego, 0.0))
    d_stop = max(0.0, _safe_float(d_stop, 0.0))
    d_eff = max(d_stop - cfg.stop_margin_m, 0.0)
    v_f = cfg.feather_speed_mps
    a_f = cfg.feather_decel_mps2
    j_max = cfg.max_jerk_mps3
    t_lag = max(0.0, _safe_float(cfg.long_actuator_delay_s, 0.20))
    d_feather = (v_f * v_f) / (2.0 * max(a_f, 0.05))
    emg_cap = min(cfg.emergency_decel_max_mps2, _HARD_DECEL_FLOOR_MPS2)

    if v_ego < cfg.standstill_speed_mps and d_stop <= cfg.standstill_dist_m:
      return -a_f

    # At or past stop margin: command real kinematic braking to stop before painted bar
    # (never cap to -0.40 m/s^2 feather or comfort_decel when moving fast near stop bar).
    if d_eff <= 0.15:
      if v_ego <= cfg.standstill_speed_mps:
        return -a_f
      d_bar = max(d_stop - 0.40, 0.25)
      d_bar_eff = max(d_bar - (0.5 * v_ego * t_lag if v_ego > 0.5 else 0.0), 0.20)
      a_bar = (v_ego * v_ego) / (2.0 * d_bar_eff)
      return -min(emg_cap, max(a_bar, a_f))

    # Below feather speed (2.5 m/s): zero-lurch final feathering without under-braking
    if v_ego <= v_f:
      d_lag_low = 0.5 * v_ego * t_lag
      a_kin = (v_ego * v_ego) / (2.0 * max(d_eff - d_lag_low, 0.20))
      if a_kin <= a_f:
        if d_eff <= 0.5:
          return -a_f
        return -max(a_kin, 0.15)
      if a_kin <= a_f * 1.35:
        return -a_kin
      return -min(emg_cap, a_kin)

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
        if d_eff >= d_ramp + d_after + 0.5 * v_ego * t_lag:
          return -a_f

    # Account for longitudinal actuator lag & jerk ramp-up shortfall when increasing decel
    d_to_feather_raw = d_eff - d_feather
    a_est = (
      max(0.0, (v_ego * v_ego - v_f * v_f) / (2.0 * max(d_to_feather_raw, 0.5)))
      if d_to_feather_raw > 0.5
      else (v_ego * v_ego) / (2.0 * max(d_eff, 0.25))
    )
    da_needed = max(0.0, min(emg_cap, a_est) - cur_decel)
    d_delay = 0.0
    if da_needed > 0.05 and a_est > 0.15:
      j_eff = j_max * 2.0 if a_est > cfg.comfort_decel_max_mps2 else j_max
      t_ramp_up = da_needed / max(j_eff, 0.2)
      shortfall_ratio = min(1.0, da_needed / max(a_est, 0.2))
      d_delay = min(0.40 * d_eff, 18.0, v_ego * (t_lag + 0.5 * t_ramp_up) * shortfall_ratio)

    # Nominal early-glide regen deceleration targeting (d_feather, v_feather)
    if d_eff > d_feather + 0.5:
      d_avail = max(d_eff - d_feather - d_delay, 0.5)
      a_to_feather = max(0.0, (v_ego * v_ego - v_f * v_f) / (2.0 * d_avail))
      if cap_nominal_to_comfort:
        # Smooth WET transition from comfort_decel_max (-1.2) -> emergency_decel_max (-2.5)
        # inside 55 m so wet downhill approaches never overshoot while preserving -1.2 at range.
        blend_start = 55.0
        blend_end = d_feather + 0.5
        alpha = _clamp((blend_start - d_eff) / max(blend_start - blend_end, 1.0), 0.0, 1.0)
        cap = cfg.comfort_decel_max_mps2 + alpha * max(0.0, emg_cap - cfg.comfort_decel_max_mps2)
      else:
        cap = emg_cap
      a_mag = min(cap, a_to_feather)
      return -a_mag

    # Inside final feather distance while still above v_f: finish safely within caps
    d_close = max(d_eff - min(0.35 * d_eff, v_ego * t_lag), 0.25)
    a_kin = (v_ego * v_ego) / (2.0 * d_close)
    return -min(emg_cap, a_kin)

  def _apply_jerk_limit(
    self,
    a_raw: float,
    dt: float,
    cfg: HybridRegenConfig,
    *,
    allow_emergency_jerk: bool = False,
  ) -> float:
    a_raw = _clamp(_safe_float(a_raw, 0.0), -_HARD_DECEL_FLOOR_MPS2, 0.0)
    j_lim = cfg.max_jerk_mps3
    if allow_emergency_jerk:
      if a_raw < -cfg.comfort_decel_max_mps2 - 0.15:
        j_lim = cfg.max_jerk_mps3 * 3.0
      elif a_raw < -cfg.comfort_decel_max_mps2 or (a_raw <= -1.90 and (a_raw - self._a_cmd_prev) < -1.80):
        j_lim = cfg.max_jerk_mps3 * 2.0
    da_max = j_lim * dt
    a_cmd = _clamp(a_raw, self._a_cmd_prev - da_max, self._a_cmd_prev + da_max)
    a_cmd = _clamp(a_cmd, -_HARD_DECEL_FLOOR_MPS2, 0.0)
    self._a_cmd_prev = a_cmd
    return a_cmd

  def _compute_v_target(
    self,
    state: AnticipateStateCode,
    v_ego: float,
    d_stop: float,
    a_cmd: float,
    v_cruise: float,
    cfg: HybridRegenConfig,
  ) -> float:
    if state == AnticipateStateCode.STOPPED_HOLD:
      return 0.0
    if state in (AnticipateStateCode.MAP_PRE_COAST, AnticipateStateCode.VISION_CONFIRMED_BRAKING):
      d_eff = max(d_stop - cfg.stop_margin_m, 0.0)
      if state == AnticipateStateCode.VISION_CONFIRMED_BRAKING:
        v_prof = math.sqrt(max(0.0, 2.0 * cfg.regen_sweet_min_mps2 * d_eff))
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
    vision_frame_ts_s: float | None = None,
  ) -> AnticipateDecision:
    """Run one fusion + kinematics tick and return a complete `AnticipateDecision`."""
    step_dt = self._advance_clock(ego, dt)
    wd_mode = watchdog.mode if watchdog is not None else WatchdogMode.FULL_10HZ
    cpu_temp_c = watchdog.cpu_temp_c if watchdog is not None else 0.0
    infer_ms = watchdog.infer_ms if watchdog is not None else 0.0
    v_ego = max(0.0, _safe_float(ego.v_ego_mps, 0.0))
    v_cruise = max(0.0, _safe_float(ego.v_cruise_mps, 0.0))
    hv_soc_perc = _safe_float(ego.hv_soc_perc, -1.0)
    op_long = bool(getattr(ego, "openpilot_longitudinal", True))

    # Async vision-worker freshness check: if timestamped vision is > 0.80 s old,
    # degrade safely to map-only/clear so frozen detections never drive braking.
    vis_ts = vision_frame_ts_s
    if vis_ts is None or not math.isfinite(vis_ts) or vis_ts <= 0.0:
      ego_vts = float(getattr(ego, "vision_frame_ts_s", -1.0))
      wd_vts = float(getattr(watchdog, "vision_frame_ts_s", -1.0)) if watchdog is not None else -1.0
      if math.isfinite(ego_vts) and ego_vts > 0.0:
        vis_ts = ego_vts
      elif math.isfinite(wd_vts) and wd_vts > 0.0:
        vis_ts = wd_vts
      else:
        vis_ts = -1.0

    vision_stale = False
    if vis_ts > 0.0 and ego.timestamp_s > 0.0 and math.isfinite(ego.timestamp_s):
      if (ego.timestamp_s - vis_ts) > _VISION_MAX_STALE_AGE_S:
        vision_stale = True
    vision_usable = (wd_mode != WatchdogMode.DISABLED) and (not vision_stale)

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
        weather_tier=WeatherTier.DRY,
        weather_shadow_latched=False,
        regen_headroom=1.0,
        hv_soc_perc=hv_soc_perc,
        vision_stale=vision_stale,
        openpilot_longitudinal=op_long,
      )

    # 0. Weather Auto-Guard & Maverick Hybrid Regen-Ceiling
    weather = self.weather_guard.update(ego, dt=step_dt)
    self._last_weather = weather
    effective_shadow_mode = bool(shadow_mode or weather.shadow_latched)

    regen_headroom = compute_hybrid_regen_headroom(ego)
    eff_cfg = weather.apply_to_config(self.cfg)
    eff_cfg = apply_regen_headroom_to_config(eff_cfg, regen_headroom)
    self._last_effective_cfg = eff_cfg

    prev_state = self._state
    self._update_latchouts(ego, step_dt)

    # 0b. Cruise disengaged: never accumulate braking/STOPPED_HOLD state during manual driving
    if not ego.cruise_enabled:
      self._clear_active_longitudinal_state()
      self._prev_watchdog_mode = wd_mode
      return AnticipateDecision(
        valid=True,
        enabled=True,
        shadow_mode=effective_shadow_mode,
        actuate=False,
        state=AnticipateStateCode.CLEAR,
        latchout_active=bool(self._latchouts),
        watchdog_mode=wd_mode,
        cpu_temp_c=cpu_temp_c,
        infer_ms=infer_ms,
        reason="cruise_disabled",
        timestamp_s=self._clock_s,
        weather_tier=weather.tier,
        weather_shadow_latched=weather.shadow_latched,
        regen_headroom=regen_headroom,
        hv_soc_perc=hv_soc_perc,
        vision_stale=vision_stale,
        openpilot_longitudinal=op_long,
      )

    # 0c. Manual brake pedal override: yield immediately (never fight driver braking)
    if ego.brake_pressed:
      if prev_state in (
        AnticipateStateCode.MAP_PRE_COAST,
        AnticipateStateCode.VISION_CONFIRMED_BRAKING,
        AnticipateStateCode.YELLOW_COMMIT,
        AnticipateStateCode.STOPPED_HOLD,
      ):
        self._record_latchout(ego, map_anchor, detections)
        self._state = AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
      else:
        self._clear_active_longitudinal_state()
      self._prev_watchdog_mode = wd_mode
      return AnticipateDecision(
        valid=True,
        enabled=True,
        shadow_mode=effective_shadow_mode,
        actuate=False,
        state=self._state,
        active_node_id=self._active_node_id,
        latchout_active=bool(self._latchouts),
        watchdog_mode=wd_mode,
        cpu_temp_c=cpu_temp_c,
        infer_ms=infer_ms,
        reason="driver_brake_override",
        timestamp_s=self._clock_s,
        weather_tier=weather.tier,
        weather_shadow_latched=weather.shadow_latched,
        regen_headroom=regen_headroom,
        hv_soc_perc=hv_soc_perc,
        vision_stale=vision_stale,
        openpilot_longitudinal=op_long,
      )

    usable_detections: Sequence[VisionDetection] = detections if vision_usable else ()

    # Track confirmed speed limit sign & optional early-regen slowdown in parallel
    sl_mph, sl_target_mps, sl_regen_active, sl_a_des = self._update_speed_limit_state(
      ego,
      usable_detections,
      eff_cfg,
    )

    # Gas override during active curve envelope latches out curve braking briefly
    if ego.gas_pressed and self._prev_curve_active:
      self._curve_latchout_until_s = self._clock_s + _CURVE_GAS_LATCHOUT_S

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
        shadow_mode=effective_shadow_mode,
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
        weather_tier=weather.tier,
        weather_shadow_latched=weather.shadow_latched,
        regen_headroom=regen_headroom,
        hv_soc_perc=hv_soc_perc,
        speed_limit_mph=sl_mph,
        speed_limit_target_mps=sl_target_mps,
        green_light_ready=False,
        queue_looming_active=False,
        sl_regen_active=False,
        vision_stale=vision_stale,
        openpilot_longitudinal=op_long,
      )

    # 2. Standstill hold persistence (never auto-proceed until gas or RES/+)
    if prev_state == AnticipateStateCode.STOPPED_HOLD:
      a_cmd = self._apply_jerk_limit(-eff_cfg.feather_decel_mps2, step_dt, eff_cfg)
      self._state = AnticipateStateCode.STOPPED_HOLD
      self._prev_curve_active = False
      self._prev_sl_regen_active = False
      green_ready, green_cue = self._evaluate_green_light_chime(ego, usable_detections)
      audio_cue = self._resolve_audio_cue(prev_state, self._state, wd_mode)
      if audio_cue == AudioCue.NONE and green_cue != AudioCue.NONE:
        audio_cue = green_cue
      self._prev_watchdog_mode = wd_mode
      return AnticipateDecision(
        valid=True,
        enabled=True,
        shadow_mode=effective_shadow_mode,
        actuate=not effective_shadow_mode,
        state=AnticipateStateCode.STOPPED_HOLD,
        stop_kind=self._active_stop_kind,
        light_state=self._hold_light_state,
        map_dist_m=map_anchor.d_map_m if (map_anchor is not None and math.isfinite(map_anchor.d_map_m)) else -1.0,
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
        reason="standstill_hold_green_ready" if green_ready else "standstill_hold_await_driver",
        timestamp_s=self._clock_s,
        weather_tier=weather.tier,
        weather_shadow_latched=weather.shadow_latched,
        regen_headroom=regen_headroom,
        hv_soc_perc=hv_soc_perc,
        speed_limit_mph=sl_mph,
        speed_limit_target_mps=sl_target_mps,
        green_light_ready=green_ready,
        queue_looming_active=False,
        sl_regen_active=False,
        vision_stale=vision_stale,
        openpilot_longitudinal=op_long,
      )

    # Update W3-1 STOP AHEAD warning sign priming & early pre-coast window
    stop_ahead_primed = self._update_stop_ahead_window(ego, usable_detections, eff_cfg, step_dt)

    # 3. Filter usable OSM anchor against latchouts & effective pre-coast bounds
    active_anchor: MapAnchor | None = None
    anchor_suppressed = False
    if map_anchor is not None and map_anchor.kind in _ACTIONABLE_MAP_KINDS and math.isfinite(map_anchor.d_map_m):
      if self._is_anchor_latched_out(map_anchor, ego):
        anchor_suppressed = True
      elif -eff_cfg.map_clearance_pass_m <= map_anchor.d_map_m <= eff_cfg.map_pre_coast_start_m:
        active_anchor = map_anchor

    # Evaluate PSCM-aware early curve speed envelope in parallel (using weather/regen eff_cfg)
    curve_suppressed = ego.gas_pressed or (self._clock_s < self._curve_latchout_until_s)
    curve_active, curve_v_target, curve_a_des = evaluate_curve_envelope(
      v_ego,
      v_cruise,
      upcoming_curves,
      eff_cfg,
      gas_pressed=curve_suppressed,
    )

    # 4. Yellow Commit hysteresis: never re-slam brakes once committed through intersection
    if self._yellow_commit_node_id is not None:
      same_node = active_anchor is not None and active_anchor.node_id == self._yellow_commit_node_id
      still_within_window = self._clock_s < self._yellow_commit_until_s
      if same_node or (active_anchor is None and still_within_window and prev_state == AnticipateStateCode.YELLOW_COMMIT):
        self._state = AnticipateStateCode.YELLOW_COMMIT
        self._a_cmd_prev = 0.0
        self._prev_curve_active = False
        self._prev_sl_regen_active = False
        audio_cue = self._resolve_audio_cue(prev_state, self._state, wd_mode)
        self._prev_watchdog_mode = wd_mode
        return AnticipateDecision(
          valid=True,
          enabled=True,
          shadow_mode=effective_shadow_mode,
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
          weather_tier=weather.tier,
          weather_shadow_latched=weather.shadow_latched,
          regen_headroom=regen_headroom,
          hv_soc_perc=hv_soc_perc,
          speed_limit_mph=sl_mph,
          speed_limit_target_mps=sl_target_mps,
          green_light_ready=False,
          queue_looming_active=False,
          sl_regen_active=False,
          vision_stale=vision_stale,
          openpilot_longitudinal=op_long,
        )
      self._yellow_commit_node_id = None
      self._yellow_commit_until_s = 0.0

    # Advance/expire close-range static-stop narrow-FOV finish latch
    if self._static_commit_active:
      self._static_commit_rem_m -= v_ego * step_dt
      if (
        anchor_suppressed
        or self._clock_s >= self._static_commit_until_s
        or self._static_commit_rem_m < -eff_cfg.map_clearance_pass_m
        or v_ego > _STATIC_STOP_COMMIT_ABORT_SPEED_MPS
      ):
        self._static_commit_active = False
        self._static_commit_kind = StopKind.NONE
        self._static_commit_node_id = 0
        self._static_commit_rem_m = 0.0
        self._static_commit_until_s = 0.0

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
    queue_looming_active = False
    cap_nominal_to_comfort = weather.tier == WeatherTier.WET
    map_only_cap = min(eff_cfg.map_only_max_decel_mps2, eff_cfg.map_only_hard_cap_mps2, eff_cfg.regen_sweet_max_mps2)

    if active_anchor is not None and active_anchor.d_map_m >= -1.0:
      matched_vis = self._select_vision_for_anchor(
        active_anchor,
        usable_detections,
        ego,
        eff_cfg,
        stop_ahead_primed=stop_ahead_primed,
      )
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
          is_green_release = (
            matched_vis.light_state == TrafficLightState.GREEN
            or (ego.left_blinker and matched_vis.light_state == TrafficLightState.GREEN_LEFT)
          )
          is_red_stop = (
            matched_vis.light_state == TrafficLightState.RED
            or (ego.left_blinker and matched_vis.light_state == TrafficLightState.RED_LEFT)
          )
          if is_green_release and light_conf >= eff_cfg.green_release_min_conf:
            # Confirmed green (or green left with left blinker) -> release smoothly to CLEAR!
            new_state = AnticipateStateCode.CLEAR
            self._yellow_braking_latched_node_id = None
            a_stop_raw = 0.0
            reason = "green_left_release" if matched_vis.light_state == TrafficLightState.GREEN_LEFT else "green_light_release"
          elif is_red_stop:
            new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
            self._yellow_braking_latched_node_id = None
            a_stop_raw = self._compute_early_glide_braking_accel(
              v_ego,
              fused_dist_m,
              cfg=eff_cfg,
              cap_nominal_to_comfort=cap_nominal_to_comfort,
            )
            reason = "osm_vision_red_left_arrow" if matched_vis.light_state == TrafficLightState.RED_LEFT else "osm_vision_red_light"
          elif matched_vis.light_state == TrafficLightState.YELLOW:
            a_req = compute_yellow_dilemma_decel(
              v_ego,
              fused_dist_m,
              eff_cfg.stop_margin_m,
              actuator_delay_s=eff_cfg.long_actuator_delay_s,
              cur_decel_mps2=max(0.0, -self._a_cmd_prev),
            )
            already_braking_yellow = (
              prev_state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
              and self._yellow_braking_latched_node_id == active_anchor.node_id
            )
            commit_thresh = (
              min(eff_cfg.emergency_decel_max_mps2, _HARD_DECEL_FLOOR_MPS2)
              if already_braking_yellow
              else eff_cfg.yellow_commit_decel_mps2
            )
            if a_req <= commit_thresh:
              new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
              self._yellow_braking_latched_node_id = active_anchor.node_id
              a_stop_raw = self._compute_early_glide_braking_accel(
                v_ego,
                fused_dist_m,
                cfg=eff_cfg,
                cap_nominal_to_comfort=cap_nominal_to_comfort,
              )
              reason = "yellow_dilemma_stop"
            else:
              new_state = AnticipateStateCode.YELLOW_COMMIT
              self._yellow_braking_latched_node_id = None
              self._yellow_commit_node_id = active_anchor.node_id
              self._yellow_commit_until_s = self._clock_s + 5.0
              a_stop_raw = 0.0
              reason = "yellow_dilemma_commit"
          else:
            # Light state UNKNOWN/OFF -> stay in gentle MAP_PRE_COAST (never hard brake blind)
            new_state = AnticipateStateCode.MAP_PRE_COAST
            self._yellow_braking_latched_node_id = None
            a_stop_raw = self._compute_map_pre_coast_accel(
              v_ego,
              active_anchor.d_map_m,
              max_decel_cap=map_only_cap,
              cfg=eff_cfg,
            )
            reason = "osm_signal_state_unknown"
        else:
          # OSM + Vision confirmed STOP_SIGN / RAILWAY_CROSSING
          new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
          self._yellow_braking_latched_node_id = None
          a_stop_raw = self._compute_early_glide_braking_accel(
            v_ego,
            fused_dist_m,
            cfg=eff_cfg,
            cap_nominal_to_comfort=cap_nominal_to_comfort,
          )
          reason = "osm_vision_confirmed_stop"
      else:
        # Close-range static stop sign exited narrow 40-deg telephoto FOV during final feathering
        if (
          self._static_commit_active
          and active_anchor.kind in _STATIC_STOP_KINDS
          and self._static_commit_node_id == active_anchor.node_id
        ):
          d_est = max(0.0, self._static_commit_rem_m)
          if active_anchor.d_map_m >= 0.0:
            d_est = min(active_anchor.d_map_m, d_est)
            self._static_commit_rem_m = d_est
          fused_dist_m = d_est
          confidence = max(active_anchor.confidence, 0.85)
          new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
          self._yellow_braking_latched_node_id = None
          a_stop_raw = self._compute_early_glide_braking_accel(
            v_ego,
            fused_dist_m,
            cfg=eff_cfg,
            cap_nominal_to_comfort=cap_nominal_to_comfort,
          )
          reason = "static_stop_fov_exit_finish"
        else:
          # Map-only pre-coast (<= eff_cfg.map_pre_coast_start_m, strictly capped <= -0.70 m/s^2)
          fused_dist_m = active_anchor.d_map_m
          confidence = active_anchor.confidence * 0.65
          new_state = AnticipateStateCode.MAP_PRE_COAST
          self._yellow_braking_latched_node_id = None
          a_stop_raw = self._compute_map_pre_coast_accel(
            v_ego,
            active_anchor.d_map_m,
            max_decel_cap=map_only_cap,
            cfg=eff_cfg,
          )
          reason = "osm_map_pre_coast"
    else:
      # No active OSM anchor -> check vision-only unmapped stop sign/signal
      unmapped = self._select_unmapped_stop(
        usable_detections,
        ego,
        eff_cfg,
        stop_ahead_primed=stop_ahead_primed,
      )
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
          a_req = compute_yellow_dilemma_decel(
            v_ego,
            fused_dist_m,
            eff_cfg.stop_margin_m,
            actuator_delay_s=eff_cfg.long_actuator_delay_s,
            cur_decel_mps2=max(0.0, -self._a_cmd_prev),
          )
          already_braking_yellow = (
            prev_state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
            and self._yellow_braking_latched_node_id == 0
          )
          commit_thresh = (
            min(eff_cfg.emergency_decel_max_mps2, _HARD_DECEL_FLOOR_MPS2)
            if already_braking_yellow
            else eff_cfg.yellow_commit_decel_mps2
          )
          if a_req > commit_thresh:
            new_state = AnticipateStateCode.YELLOW_COMMIT
            self._yellow_braking_latched_node_id = None
            self._yellow_commit_node_id = 0
            self._yellow_commit_until_s = self._clock_s + 5.0
            a_stop_raw = 0.0
            reason = "unmapped_yellow_commit"
          else:
            new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
            self._yellow_braking_latched_node_id = 0
            a_stop_raw = self._compute_early_glide_braking_accel(
              v_ego,
              fused_dist_m,
              cfg=eff_cfg,
              cap_nominal_to_comfort=cap_nominal_to_comfort,
            )
            reason = "unmapped_yellow_stop"
        else:
          new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
          self._yellow_braking_latched_node_id = None
          a_stop_raw = self._compute_early_glide_braking_accel(
            v_ego,
            fused_dist_m,
            cfg=eff_cfg,
            cap_nominal_to_comfort=cap_nominal_to_comfort,
          )
          if stop_kind == StopKind.TRAFFIC_SIGNAL and light_state == TrafficLightState.RED_LEFT:
            reason = "unmapped_vision_red_left_arrow"
          else:
            reason = "unmapped_vision_confirmed_stop"
      else:
        self._yellow_braking_latched_node_id = None
        if (
          self._static_commit_active
          and self._static_commit_kind in _STATIC_STOP_KINDS
          and self._static_commit_node_id == 0
          and self._static_commit_rem_m >= 0.0
        ):
          # Unmapped static stop sign exited narrow FOV during final 12 m feathering
          stop_kind = self._static_commit_kind
          fused_dist_m = max(0.0, self._static_commit_rem_m)
          confidence = 0.85
          self._active_node_id = 0
          self._active_stop_kind = stop_kind
          new_state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
          a_stop_raw = self._compute_early_glide_braking_accel(
            v_ego,
            fused_dist_m,
            cfg=eff_cfg,
            cap_nominal_to_comfort=cap_nominal_to_comfort,
          )
          reason = "unmapped_static_stop_fov_exit_finish"
        else:
          # Distant stopped-queue / brake-light looming cue (beyond Ford radar)
          looming_veh = self._select_distant_stopped_vehicle(usable_detections, ego, eff_cfg)
          if looming_veh is not None:
            if looming_veh.track_id != 0:
              matched_tracks.add(looming_veh.track_id)
            stop_kind = StopKind.STOPPED_VEHICLE
            vision_dist_m = looming_veh.distance_m
            fused_dist_m = looming_veh.distance_m
            confidence = looming_veh.confidence
            new_state = AnticipateStateCode.MAP_PRE_COAST
            queue_looming_active = True
            looming_cap = min(_QUEUE_LOOM_HARD_CAP_MPS2, eff_cfg.stopped_vehicle_coast_decel_mps2, eff_cfg.comfort_decel_max_mps2)
            a_stop_raw = self._compute_map_pre_coast_accel(
              v_ego,
              looming_veh.distance_m,
              max_decel_cap=looming_cap,
              cfg=eff_cfg,
            )
            reason = "distant_stopped_vehicle_coast"
          elif stop_ahead_primed and not ego.gas_pressed:
            # W3-1 STOP AHEAD warning sign gentle pre-coast (<= 0.65 m/s^2, NEVER full stop)
            if self._stop_ahead_track_id != 0:
              matched_tracks.add(self._stop_ahead_track_id)
            stop_kind = StopKind.STOP_AHEAD
            fused_dist_m = max(0.0, self._stop_ahead_remaining_m)
            confidence = self._stop_ahead_conf
            new_state = AnticipateStateCode.MAP_PRE_COAST
            if v_ego > _STOP_AHEAD_MIN_SPEED_MPS:
              dv2 = max(0.0, v_ego * v_ego - _STOP_AHEAD_MIN_SPEED_MPS * _STOP_AHEAD_MIN_SPEED_MPS)
              a_req = dv2 / (2.0 * max(self._stop_ahead_remaining_m, 25.0))
              sa_cap = min(_STOP_AHEAD_MAX_DECEL_MPS2, eff_cfg.comfort_decel_max_mps2)
              a_stop_raw = -min(sa_cap, max(0.35, a_req))
            else:
              a_stop_raw = 0.0
            reason = "stop_ahead_pre_coast"
          elif self._latchouts and (anchor_suppressed or prev_state == AnticipateStateCode.DRIVER_RELEASED_LATCHOUT):
            new_state = AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
            reason = "latchout_active"
          else:
            new_state = AnticipateStateCode.CLEAR
            reason = "passed_clearance_unconfirmed" if prev_state == AnticipateStateCode.MAP_PRE_COAST else "clear"

    self._active_track_ids = matched_tracks

    # Arm/refresh close-range static-stop FOV-exit latch ONLY when actively braking on confirmed static stop
    if (
      new_state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
      and stop_kind in _STATIC_STOP_KINDS
      and 0.0 <= fused_dist_m <= _STATIC_STOP_COMMIT_MAX_DIST_M
      and v_ego <= _STATIC_STOP_COMMIT_MAX_SPEED_MPS
      and reason not in ("static_stop_fov_exit_finish", "unmapped_static_stop_fov_exit_finish")
    ):
      self._static_commit_active = True
      self._static_commit_kind = stop_kind
      self._static_commit_node_id = active_node_id
      self._static_commit_rem_m = fused_dist_m
      self._static_commit_until_s = self._clock_s + _STATIC_STOP_COMMIT_MAX_S
    elif new_state != AnticipateStateCode.VISION_CONFIRMED_BRAKING:
      self._static_commit_active = False
      self._static_commit_kind = StopKind.NONE
      self._static_commit_node_id = 0
      self._static_commit_rem_m = 0.0
      self._static_commit_until_s = 0.0

    # 6. Standstill hold transition near stop line
    if (
      new_state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
      and fused_dist_m >= 0.0
      and fused_dist_m <= eff_cfg.standstill_dist_m
      and (v_ego < eff_cfg.standstill_speed_mps or (ego.standstill and v_ego < 0.15))
    ):
      new_state = AnticipateStateCode.STOPPED_HOLD
      self._yellow_braking_latched_node_id = None
      self._static_commit_active = False
      self._static_commit_kind = StopKind.NONE
      self._static_commit_node_id = 0
      self._static_commit_rem_m = 0.0
      self._static_commit_until_s = 0.0
      a_stop_raw = -eff_cfg.feather_decel_mps2
      reason = "entered_standstill_hold"
      if self._active_stop_kind == StopKind.TRAFFIC_SIGNAL:
        self._hold_light_state = light_state
        self._hold_saw_red = light_state in (
          TrafficLightState.RED,
          TrafficLightState.RED_LEFT,
          TrafficLightState.YELLOW,
          TrafficLightState.UNKNOWN,
        )
        self._hold_green_frames = 0

    # 7. Combine virtual stop wall with PSCM curve envelope and Speed Limit early-regen
    # Real leads (in long_hook) and stricter stop walls ALWAYS win via min(...)
    sl_regen_applied = False
    if new_state in (AnticipateStateCode.YELLOW_COMMIT, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT):
      a_cmd = 0.0
      self._a_cmd_prev = 0.0
      v_target_mps = -1.0
      x_virtual_stop_m = -1.0
      should_stop_flag = False
      actuate = False
    elif new_state == AnticipateStateCode.CLEAR:
      if (curve_active or sl_regen_active) and not ego.gas_pressed:
        raw_clear = 0.0
        if curve_active:
          raw_clear = min(raw_clear, max(curve_a_des, -_CURVE_REGEN_HARD_CAP_MPS2))
        if sl_regen_active:
          raw_clear = min(raw_clear, max(sl_a_des, -_SPEED_LIMIT_REGEN_MAX_MPS2))
          sl_regen_applied = True
        a_cmd = self._apply_jerk_limit(min(0.0, raw_clear), step_dt, eff_cfg)
        if curve_active:
          a_cmd = max(a_cmd, -_CURVE_REGEN_HARD_CAP_MPS2)
        elif sl_regen_active:
          a_cmd = max(a_cmd, -_SPEED_LIMIT_REGEN_MAX_MPS2)
        self._a_cmd_prev = a_cmd
        if curve_active and sl_regen_active:
          v_target_mps = min(curve_v_target, sl_target_mps)
          reason = "pscm_curve_speed_limit_regen" if reason == "clear" else f"{reason}_curve_sl"
        elif curve_active:
          v_target_mps = curve_v_target
          reason = "pscm_curve_regen" if reason == "clear" else f"{reason}_pscm_curve"
        else:
          stop_kind = StopKind.SPEED_LIMIT
          v_target_mps = sl_target_mps
          reason = "speed_limit_early_regen" if reason == "clear" else f"{reason}_speed_limit_regen"
        x_virtual_stop_m = -1.0
        should_stop_flag = False
        actuate = not effective_shadow_mode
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
        combined_raw = min(combined_raw, max(curve_a_des, -_CURVE_REGEN_HARD_CAP_MPS2))
      if sl_regen_active and not ego.gas_pressed:
        combined_raw = min(combined_raw, max(sl_a_des, -_SPEED_LIMIT_REGEN_MAX_MPS2))
        sl_regen_applied = True

      # Enforce strict per-mode deceleration cap aligned with SafetyInvariantWatchdog & long_hook
      if new_state == AnticipateStateCode.MAP_PRE_COAST:
        if curve_active:
          cap = _CURVE_REGEN_HARD_CAP_MPS2
        elif sl_regen_applied:
          cap = _SPEED_LIMIT_REGEN_MAX_MPS2
        elif stop_kind == StopKind.STOP_AHEAD:
          cap = min(_STOP_AHEAD_MAX_DECEL_MPS2, eff_cfg.comfort_decel_max_mps2)
        elif stop_kind == StopKind.STOPPED_VEHICLE:
          cap = min(_QUEUE_LOOM_HARD_CAP_MPS2, eff_cfg.stopped_vehicle_coast_decel_mps2, eff_cfg.comfort_decel_max_mps2)
        else:
          cap = map_only_cap
        combined_raw = max(combined_raw, -cap)

      allow_emg = new_state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
      a_cmd = self._apply_jerk_limit(combined_raw, step_dt, eff_cfg, allow_emergency_jerk=allow_emg)

      if new_state == AnticipateStateCode.MAP_PRE_COAST:
        if curve_active:
          a_cmd = max(a_cmd, -_CURVE_REGEN_HARD_CAP_MPS2)
        elif sl_regen_applied:
          a_cmd = max(a_cmd, -_SPEED_LIMIT_REGEN_MAX_MPS2)
        elif stop_kind == StopKind.STOP_AHEAD:
          a_cmd = max(a_cmd, -_STOP_AHEAD_MAX_DECEL_MPS2)
        elif stop_kind == StopKind.STOPPED_VEHICLE:
          a_cmd = max(a_cmd, -min(_QUEUE_LOOM_HARD_CAP_MPS2, eff_cfg.stopped_vehicle_coast_decel_mps2))
        else:
          a_cmd = max(a_cmd, -eff_cfg.map_only_hard_cap_mps2)
        self._a_cmd_prev = a_cmd

      if stop_kind == StopKind.STOP_AHEAD and new_state == AnticipateStateCode.MAP_PRE_COAST:
        v_target_mps = min(v_cruise, max(_STOP_AHEAD_MIN_SPEED_MPS, v_ego + a_cmd))
        x_virtual_stop_m = -1.0
        should_stop_flag = False
        actuate = (not effective_shadow_mode) and (not ego.gas_pressed) and (a_cmd < -1e-4)
      else:
        v_target_mps = self._compute_v_target(new_state, v_ego, fused_dist_m, a_cmd, v_cruise, eff_cfg)
        if curve_active and curve_v_target >= 0.0 and v_target_mps >= 0.0:
          v_target_mps = min(v_target_mps, curve_v_target)
        if sl_regen_applied and sl_target_mps >= 0.0 and v_target_mps >= 0.0:
          v_target_mps = min(v_target_mps, sl_target_mps)

        x_virtual_stop_m = (
          0.0
          if new_state == AnticipateStateCode.STOPPED_HOLD
          else max(fused_dist_m - eff_cfg.stop_margin_m, 0.0)
        )
        should_stop_flag = new_state == AnticipateStateCode.STOPPED_HOLD
        actuate = (not effective_shadow_mode) and (not ego.gas_pressed)

    self._state = new_state
    self._prev_curve_active = bool(curve_active and actuate)
    self._prev_sl_regen_active = bool(sl_regen_applied and actuate)
    audio_cue = self._resolve_audio_cue(prev_state, new_state, wd_mode)
    self._prev_watchdog_mode = wd_mode

    return AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=effective_shadow_mode,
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
      weather_tier=weather.tier,
      weather_shadow_latched=weather.shadow_latched,
      regen_headroom=regen_headroom,
      hv_soc_perc=hv_soc_perc,
      speed_limit_mph=sl_mph,
      speed_limit_target_mps=sl_target_mps,
      green_light_ready=False,
      queue_looming_active=queue_looming_active,
      sl_regen_active=sl_regen_applied,
      vision_stale=vision_stale,
      openpilot_longitudinal=op_long,
    )
