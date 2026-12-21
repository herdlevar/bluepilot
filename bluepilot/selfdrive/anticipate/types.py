"""Shared pure-Python types for BluePilot Maverick Anticipatory Pilot.

Kept strictly stdlib-only (no numpy, cereal, or device imports) so every module
runs identically on comma four (aarch64) and Windows/Linux development hosts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
import math
from typing import Any


def _safe_float(value: float, default: float = -1.0) -> float:
  return value if math.isfinite(value) else default


class AnticipateStateCode(IntEnum):
  CLEAR = 0
  MAP_PRE_COAST = 1
  VISION_CONFIRMED_BRAKING = 2
  YELLOW_COMMIT = 3
  STOPPED_HOLD = 4
  DRIVER_RELEASED_LATCHOUT = 5


class StopKind(IntEnum):
  NONE = 0
  STOP_SIGN = 1
  TRAFFIC_SIGNAL = 2
  GIVE_WAY = 3
  RAILWAY_CROSSING = 4
  PEDESTRIAN_CROSSING = 5
  STOPPED_VEHICLE = 6
  STOP_AHEAD = 7
  SPEED_LIMIT = 8


class WeatherTier(IntEnum):
  DRY = 0
  WET = 1
  SNOW_SHADOW = 2


class WeatherMode(IntEnum):
  AUTO = 0
  DRY = 1
  WET = 2
  SNOW_SHADOW = 3


class SpeedLimitMode(IntEnum):
  OFF = 0
  DISPLAY_ONLY = 1
  EARLY_REGEN = 2


class TrafficLightState(IntEnum):
  UNKNOWN = 0
  RED = 1
  YELLOW = 2
  GREEN = 3
  RED_LEFT = 4
  GREEN_LEFT = 5
  OFF = 6


class WatchdogMode(IntEnum):
  FULL_10HZ = 0
  THROTTLED_4HZ = 1
  DISABLED = 2


class AudioCue(IntEnum):
  NONE = 0
  SOFT_LOCK_TICK = 1
  HOLD_CHIME = 2
  YELLOW_COMMIT_WARN = 3
  WATCHDOG_DEGRADED = 4
  GREEN_LIGHT_CHIME = 5


class RegenProfile(IntEnum):
  EARLY_GLIDE_HYBRID = 0
  NORMAL = 1
  ASSERTIVE = 2


# Map OSM highway/railway tag values to StopKind
OSM_TAG_TO_STOP_KIND: dict[str, StopKind] = {
  "stop": StopKind.STOP_SIGN,
  "traffic_signals": StopKind.TRAFFIC_SIGNAL,
  "give_way": StopKind.GIVE_WAY,
  "level_crossing": StopKind.RAILWAY_CROSSING,
  "crossing": StopKind.PEDESTRIAN_CROSSING,
}

STOP_KIND_TO_OSM_TAG: dict[StopKind, str] = {v: k for k, v in OSM_TAG_TO_STOP_KIND.items()}

# Map vision Stage-1 class names to StopKind
VISION_CLASS_TO_STOP_KIND: dict[str, StopKind] = {
  "stop_sign": StopKind.STOP_SIGN,
  "traffic_light": StopKind.TRAFFIC_SIGNAL,
  "vehicle_rear": StopKind.STOPPED_VEHICLE,
  "crosswalk": StopKind.PEDESTRIAN_CROSSING,
  "rr_crossing": StopKind.RAILWAY_CROSSING,
  "stop_ahead_w3_1": StopKind.STOP_AHEAD,
  "speed_limit": StopKind.SPEED_LIMIT,
}


@dataclass(slots=True)
class EgoState:
  """Snapshot of ego kinematics, localization, and driver override inputs."""

  v_ego_mps: float = 0.0
  a_ego_mps2: float = 0.0
  lat: float = 0.0
  lon: float = 0.0
  bearing_deg: float = 0.0
  yaw_rate_rad_s: float = 0.0
  gas_pressed: bool = False
  brake_pressed: bool = False
  resume_pressed: bool = False
  standstill: bool = False
  cruise_enabled: bool = True
  v_cruise_mps: float = 20.0
  gps_valid: bool = True
  timestamp_s: float = 0.0
  left_blinker: bool = False
  right_blinker: bool = False
  esp_active: bool = False
  wheel_slip_mps: float = 0.0
  wipers_on: bool = False
  ambient_temp_c: float | None = None
  cam_snow_glare: bool = False
  cam_wet_glare: bool = False
  hv_soc_perc: float = -1.0
  hv_soc_max_perc: float = 78.0
  hv_volt_actual: float = -1.0
  hv_volt_high_limit: float = -1.0
  hv_amps_actual: float = 0.0
  hv_power_flow_mode: str = ""
  lead_present: bool = False
  lead_d_rel_m: float = -1.0
  lead_v_lead_mps: float = 0.0
  weather_mode: int = 0
  speed_limit_mode: int = 1
  speed_limit_offset_mph: int = 5
  green_chime_enabled: bool = True
  openpilot_longitudinal: bool = True
  vision_frame_ts_s: float = -1.0

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


@dataclass(slots=True)
class MapAnchor:
  """Spatial match to an offline OSM stop sign, signal, or crossing ahead."""

  node_id: int
  lat: float
  lon: float
  kind: StopKind
  bearing_deg: float | None = None
  oneway: bool = False
  way_id: int = 0
  speed_limit_mps: float = 0.0
  along_x_m: float = 0.0
  lateral_y_m: float = 0.0
  d_map_m: float = 0.0
  heading_delta_deg: float = 0.0
  confidence: float = 1.0

  def to_dict(self) -> dict[str, Any]:
    return {
      "node_id": int(self.node_id),
      "lat": _safe_float(self.lat, 0.0),
      "lon": _safe_float(self.lon, 0.0),
      "kind": int(self.kind),
      "kind_name": self.kind.name,
      "bearing_deg": None if self.bearing_deg is None else _safe_float(self.bearing_deg, 0.0),
      "oneway": bool(self.oneway),
      "way_id": int(self.way_id),
      "speed_limit_mps": _safe_float(self.speed_limit_mps, 0.0),
      "along_x_m": _safe_float(self.along_x_m, 0.0),
      "lateral_y_m": _safe_float(self.lateral_y_m, 0.0),
      "d_map_m": _safe_float(self.d_map_m, 0.0),
      "heading_delta_deg": _safe_float(self.heading_delta_deg, 0.0),
      "confidence": _safe_float(self.confidence, 0.0),
    }


@dataclass(slots=True)
class VisionDetection:
  """Tracked perception output from narrow-camera sign/signal pipeline."""

  track_id: int = 0
  cls: str = ""
  stop_kind: StopKind = StopKind.NONE
  light_state: TrafficLightState = TrafficLightState.UNKNOWN
  confidence: float = 0.0
  light_confidence: float = 0.0
  bbox_norm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
  bbox_px: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
  distance_m: float = -1.0
  lateral_offset_m: float = 0.0
  in_forward_cone: bool = True
  right_of_path: bool = False
  hits: int = 1
  closing_rate_mps: float = 0.0
  bbox_growth_rate: float = 0.0
  brake_lights_on: bool = False
  speed_limit_mph: int = 0
  timestamp_s: float = 0.0

  @property
  def resolved_stop_kind(self) -> StopKind:
    if self.stop_kind != StopKind.NONE:
      return self.stop_kind
    return VISION_CLASS_TO_STOP_KIND.get(self.cls, StopKind.NONE)

  def to_dict(self) -> dict[str, Any]:
    return {
      "track_id": int(self.track_id),
      "cls": self.cls,
      "stop_kind": int(self.resolved_stop_kind),
      "stop_kind_name": self.resolved_stop_kind.name,
      "light_state": int(self.light_state),
      "light_state_name": self.light_state.name,
      "confidence": _safe_float(self.confidence, 0.0),
      "light_confidence": _safe_float(self.light_confidence, 0.0),
      "bbox_norm": [round(_safe_float(v, 0.0), 4) for v in self.bbox_norm],
      "bbox_px": [round(_safe_float(v, 0.0), 1) for v in self.bbox_px],
      "distance_m": _safe_float(self.distance_m, -1.0),
      "lateral_offset_m": _safe_float(self.lateral_offset_m, 0.0),
      "in_forward_cone": bool(self.in_forward_cone),
      "right_of_path": bool(self.right_of_path),
      "hits": int(self.hits),
      "closing_rate_mps": _safe_float(self.closing_rate_mps, 0.0),
      "bbox_growth_rate": _safe_float(self.bbox_growth_rate, 0.0),
      "brake_lights_on": bool(self.brake_lights_on),
      "speed_limit_mph": int(self.speed_limit_mph),
      "timestamp_s": _safe_float(self.timestamp_s, 0.0),
    }


@dataclass(slots=True)
class WatchdogStatus:
  """Health, thermal, and inference latency telemetry for CPU vision pipeline."""

  mode: WatchdogMode = WatchdogMode.FULL_10HZ
  target_hz: float = 10.0
  cpu_temp_c: float = 0.0
  infer_ms: float = 0.0
  modeld_dropped_frames: int = 0
  modeld_exec_ms: float = 0.0
  healthy: bool = True
  reason: str = ""
  timestamp_s: float = 0.0
  vision_frame_ts_s: float = -1.0

  def to_dict(self) -> dict[str, Any]:
    return {
      "mode": int(self.mode),
      "mode_name": self.mode.name,
      "target_hz": _safe_float(self.target_hz, 0.0),
      "cpu_temp_c": _safe_float(self.cpu_temp_c, 0.0),
      "infer_ms": _safe_float(self.infer_ms, 0.0),
      "modeld_dropped_frames": int(self.modeld_dropped_frames),
      "modeld_exec_ms": _safe_float(self.modeld_exec_ms, 0.0),
      "healthy": bool(self.healthy),
      "reason": self.reason,
      "timestamp_s": _safe_float(self.timestamp_s, 0.0),
      "vision_frame_ts_s": _safe_float(self.vision_frame_ts_s, -1.0),
    }


@dataclass(slots=True)
class HybridRegenConfig:
  """Kinematics & fusion tuning for Ford Maverick Hybrid regenerative braking."""

  profile: RegenProfile = RegenProfile.EARLY_GLIDE_HYBRID
  map_pre_coast_start_m: float = 180.0
  regen_coast_start_min_m: float = 120.0
  map_only_max_decel_mps2: float = 0.70
  map_only_hard_cap_mps2: float = 0.75
  regen_sweet_min_mps2: float = 0.80
  regen_sweet_max_mps2: float = 1.50
  comfort_decel_max_mps2: float = 2.00
  emergency_decel_max_mps2: float = 3.00
  max_jerk_mps3: float = 0.90
  stop_margin_m: float = 2.80
  feather_speed_mps: float = 2.50
  feather_decel_mps2: float = 0.40
  yellow_commit_decel_mps2: float = 2.20
  stopped_vehicle_coast_decel_mps2: float = 0.80
  unmapped_min_frames: int = 5
  unmapped_min_confidence: float = 0.55
  unmapped_min_closing_mps: float = 0.50
  standstill_speed_mps: float = 0.10
  standstill_dist_m: float = 12.0
  latchout_geofence_m: float = 25.0
  latchout_cooldown_s: float = 15.0
  map_clearance_pass_m: float = 3.0
  green_release_min_conf: float = 0.55
  vision_confirm_min_conf: float = 0.45
  pscm_lat_accel_cap_mps2: float = 1.65
  pscm_kappa_max_inv_m: float = 0.018
  curve_pre_apex_buffer_m: float = 15.0
  curve_min_speed_mps: float = 3.50
  long_actuator_delay_s: float = 0.20

  @classmethod
  def from_profile(cls, profile: int | RegenProfile) -> HybridRegenConfig:
    try:
      resolved = RegenProfile(int(profile))
    except (ValueError, TypeError):
      resolved = RegenProfile.EARLY_GLIDE_HYBRID

    if resolved == RegenProfile.NORMAL:
      return cls(
        profile=RegenProfile.NORMAL,
        map_pre_coast_start_m=150.0,
        regen_coast_start_min_m=95.0,
        map_only_max_decel_mps2=0.70,
        map_only_hard_cap_mps2=0.75,
        regen_sweet_min_mps2=1.00,
        regen_sweet_max_mps2=1.75,
        comfort_decel_max_mps2=2.30,
        emergency_decel_max_mps2=3.00,
        max_jerk_mps3=1.20,
        stop_margin_m=2.40,
        feather_speed_mps=2.00,
        feather_decel_mps2=0.50,
        pscm_lat_accel_cap_mps2=1.85,
      )
    if resolved == RegenProfile.ASSERTIVE:
      return cls(
        profile=RegenProfile.ASSERTIVE,
        map_pre_coast_start_m=120.0,
        regen_coast_start_min_m=75.0,
        map_only_max_decel_mps2=0.70,
        map_only_hard_cap_mps2=0.75,
        regen_sweet_min_mps2=1.20,
        regen_sweet_max_mps2=2.00,
        comfort_decel_max_mps2=2.60,
        emergency_decel_max_mps2=3.20,
        max_jerk_mps3=1.50,
        stop_margin_m=2.00,
        feather_speed_mps=1.60,
        feather_decel_mps2=0.60,
        pscm_lat_accel_cap_mps2=2.05,
      )
    return cls(profile=RegenProfile.EARLY_GLIDE_HYBRID)

  def to_dict(self) -> dict[str, Any]:
    data = asdict(self)
    data["profile"] = int(self.profile)
    data["profile_name"] = self.profile.name
    return data


@dataclass(slots=True)
class AnticipateDecision:
  """Fused longitudinal decision published on `anticipateState` @ 10 Hz."""

  valid: bool = True
  enabled: bool = False
  shadow_mode: bool = True
  actuate: bool = False
  state: AnticipateStateCode = AnticipateStateCode.CLEAR
  stop_kind: StopKind = StopKind.NONE
  light_state: TrafficLightState = TrafficLightState.UNKNOWN
  map_dist_m: float = -1.0
  vision_dist_m: float = -1.0
  fused_dist_m: float = -1.0
  confidence: float = 0.0
  v_target_mps: float = -1.0
  a_target_mps2: float = 0.0
  x_virtual_stop_m: float = -1.0
  should_stop: bool = False
  active_node_id: int = 0
  latchout_active: bool = False
  watchdog_mode: WatchdogMode = WatchdogMode.FULL_10HZ
  cpu_temp_c: float = 0.0
  infer_ms: float = 0.0
  audio_cue: AudioCue = AudioCue.NONE
  curve_v_target_mps: float = -1.0
  curve_active: bool = False
  reason: str = ""
  timestamp_s: float = 0.0
  weather_tier: WeatherTier = WeatherTier.DRY
  weather_shadow_latched: bool = False
  regen_headroom: float = 1.0
  hv_soc_perc: float = -1.0
  speed_limit_mph: int = 0
  speed_limit_target_mps: float = -1.0
  green_light_ready: bool = False
  queue_looming_active: bool = False
  sl_regen_active: bool = False
  vision_stale: bool = False
  openpilot_longitudinal: bool = True

  def to_dict(self) -> dict[str, Any]:
    tier = self.weather_tier if isinstance(self.weather_tier, WeatherTier) else WeatherTier(int(self.weather_tier))
    return {
      "valid": bool(self.valid),
      "enabled": bool(self.enabled),
      "shadow_mode": bool(self.shadow_mode),
      "actuate": bool(self.actuate),
      "state": int(self.state),
      "state_name": self.state.name,
      "stop_kind": int(self.stop_kind),
      "stop_kind_name": self.stop_kind.name,
      "light_state": int(self.light_state),
      "light_state_name": self.light_state.name,
      "map_dist_m": _safe_float(self.map_dist_m, -1.0),
      "vision_dist_m": _safe_float(self.vision_dist_m, -1.0),
      "fused_dist_m": _safe_float(self.fused_dist_m, -1.0),
      "confidence": _safe_float(self.confidence, 0.0),
      "v_target_mps": _safe_float(self.v_target_mps, -1.0),
      "a_target_mps2": _safe_float(self.a_target_mps2, 0.0),
      "x_virtual_stop_m": _safe_float(self.x_virtual_stop_m, -1.0),
      "should_stop": bool(self.should_stop),
      "active_node_id": int(self.active_node_id),
      "latchout_active": bool(self.latchout_active),
      "watchdog_mode": int(self.watchdog_mode),
      "watchdog_mode_name": self.watchdog_mode.name,
      "cpu_temp_c": _safe_float(self.cpu_temp_c, 0.0),
      "infer_ms": _safe_float(self.infer_ms, 0.0),
      "audio_cue": int(self.audio_cue),
      "audio_cue_name": self.audio_cue.name,
      "curve_v_target_mps": _safe_float(self.curve_v_target_mps, -1.0),
      "curve_active": bool(self.curve_active),
      "reason": self.reason,
      "timestamp_s": _safe_float(self.timestamp_s, 0.0),
      "weather_tier": int(tier),
      "weather_tier_name": tier.name,
      "weather_shadow_latched": bool(self.weather_shadow_latched),
      "regen_headroom": _safe_float(self.regen_headroom, 1.0),
      "hv_soc_perc": _safe_float(self.hv_soc_perc, -1.0),
      "speed_limit_mph": int(self.speed_limit_mph),
      "speed_limit_target_mps": _safe_float(self.speed_limit_target_mps, -1.0),
      "green_light_ready": bool(self.green_light_ready),
      "queue_looming_active": bool(self.queue_looming_active),
      "sl_regen_active": bool(self.sl_regen_active),
      "vision_stale": bool(self.vision_stale),
      "openpilot_longitudinal": bool(self.openpilot_longitudinal),
    }
