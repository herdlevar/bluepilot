"""Main openpilot process `anticipated` for BluePilot Maverick Anticipatory Pilot.

Wires together:
- Offline regional OSM spatial anchor (`map_anchor.py`)
- CPU-isolated 2-stage narrow-camera sign & signal vision (`vision_daemon.py`)
- Anticipatory fusion state machine + Early-Glide Hybrid Regen + PSCM curve envelope (`planner.py`)
- Optional zero-idle-overhead Wi-Fi Debug HUD server on port 8090 (`hud_server.py`)

Publishes `anticipateState` (capnp `CustomReserved19` slot) at 10 Hz via `messaging.PubMaster`.
Degrades cleanly when `cereal`, `msgq`, `visionipc`, `Params` native libs, or `onnxruntime`
are unavailable so Windows/Linux PC unit tests and offline replay work without hardware.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import logging
import math
from pathlib import Path
import time
from typing import Any

from bluepilot.selfdrive.anticipate.hud_server import AnticipateHudServer, DEFAULT_HUD_PORT
from bluepilot.selfdrive.anticipate.map_anchor import (
  MapAnchorTracker,
  OsmSpatialIndex,
  latlon_to_local_enu,
)
from bluepilot.selfdrive.anticipate.planner import AnticipatePlanner
from bluepilot.selfdrive.anticipate.safety_watchdog import SafetyInvariantWatchdog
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
)
from bluepilot.selfdrive.anticipate.weather_guard import decode_ford_weather_can_frames

try:
  from bluepilot.selfdrive.anticipate.vision_daemon import (
    DEFAULT_STAGE2_MODELS_DIR,
    HealthSnapshot,
    SignVisionPipeline,
    Stage1Config,
    Stage1Detector,
    Stage2Config,
    Stage2CropClassifier,
    VisionIpcRunner,
    discover_stage2_models,
    render_annotated_frame,
  )
except Exception:  # pragma: no cover - optional when numpy/vision deps absent
  DEFAULT_STAGE2_MODELS_DIR = "/data/media/0/models"
  HealthSnapshot = None  # type: ignore[assignment,misc]
  SignVisionPipeline = None  # type: ignore[assignment,misc]
  Stage1Config = None  # type: ignore[assignment,misc]
  Stage1Detector = None  # type: ignore[assignment,misc]
  Stage2Config = None  # type: ignore[assignment,misc]
  Stage2CropClassifier = None  # type: ignore[assignment,misc]
  VisionIpcRunner = None  # type: ignore[assignment,misc]
  discover_stage2_models = None  # type: ignore[assignment]
  render_annotated_frame = None  # type: ignore[assignment]

logger = logging.getLogger("anticipated")

ANTICIPATE_HZ = 10.0
ANTICIPATE_DT_S = 1.0 / ANTICIPATE_HZ
PARAM_REFRESH_INTERVAL_S = 1.0
DEFAULT_OSM_INDEX_PATH = "/data/media/0/osm/maverick_stops.sqlite"
DEFAULT_STAGE1_MODEL_CANDIDATES: tuple[tuple[str, tuple[int, int]], ...] = (
  ("/data/media/0/models/yolo11n_192x384_fp32.onnx", (192, 384)),
  ("/data/media/0/models/yolo11n_160x320_fp32.onnx", (160, 320)),
  ("/data/media/0/models/yolo11n_384x640_fp32.onnx", (384, 640)),
)
V_CRUISE_UNSET_KPH = 250.0
KPH_TO_MPS = 1.0 / 3.6

# Cap'n Proto camelCase enumerant names matching openpilot/cereal/custom.capnp AnticipateState
_STATE_TO_CAPNP: dict[AnticipateStateCode, str] = {
  AnticipateStateCode.CLEAR: "clear",
  AnticipateStateCode.MAP_PRE_COAST: "mapPreCoast",
  AnticipateStateCode.VISION_CONFIRMED_BRAKING: "visionConfirmedBraking",
  AnticipateStateCode.YELLOW_COMMIT: "yellowCommit",
  AnticipateStateCode.STOPPED_HOLD: "stoppedHold",
  AnticipateStateCode.DRIVER_RELEASED_LATCHOUT: "driverReleasedLatchout",
}

_STOP_KIND_TO_CAPNP: dict[StopKind, str] = {
  StopKind.NONE: "none",
  StopKind.STOP_SIGN: "stopSign",
  StopKind.TRAFFIC_SIGNAL: "trafficSignal",
  StopKind.GIVE_WAY: "giveWay",
  StopKind.RAILWAY_CROSSING: "railwayCrossing",
  StopKind.PEDESTRIAN_CROSSING: "pedestrianCrossing",
  StopKind.STOPPED_VEHICLE: "stoppedVehicle",
  StopKind.STOP_AHEAD: "stopAhead",
  StopKind.SPEED_LIMIT: "speedLimit",
}

_LIGHT_STATE_TO_CAPNP: dict[TrafficLightState, str] = {
  TrafficLightState.UNKNOWN: "unknown",
  TrafficLightState.RED: "red",
  TrafficLightState.YELLOW: "yellow",
  TrafficLightState.GREEN: "green",
  TrafficLightState.RED_LEFT: "redLeft",
  TrafficLightState.GREEN_LEFT: "greenLeft",
  TrafficLightState.OFF: "off",
}

_WATCHDOG_MODE_TO_CAPNP: dict[WatchdogMode, str] = {
  WatchdogMode.FULL_10HZ: "full10Hz",
  WatchdogMode.THROTTLED_4HZ: "throttled4Hz",
  WatchdogMode.DISABLED: "disabled",
}

_AUDIO_CUE_TO_CAPNP: dict[AudioCue, str] = {
  AudioCue.NONE: "none",
  AudioCue.SOFT_LOCK_TICK: "softLockTick",
  AudioCue.HOLD_CHIME: "holdChime",
  AudioCue.YELLOW_COMMIT_WARN: "yellowCommitWarn",
  AudioCue.WATCHDOG_DEGRADED: "watchdogDegraded",
  AudioCue.GREEN_LIGHT_CHIME: "greenLightChime",
}

_CORE_SUB_SERVICES: tuple[str, ...] = (
  "carState",
  "modelV2",
  "radarState",
  "deviceState",
  "selfdriveState",
)

_OPTIONAL_SUB_SERVICES: tuple[str, ...] = (
  "liveLocationKalman",
  "gpsLocationSP",
  "gpsLocationExternal",
  "gpsLocation",
  "liveMapDataSP",
  "carStateBP",
  "can",
)

CAN_WEATHER_STALE_S = 15.0


class _DictParamsFallback:
  """In-memory Params shim used when openpilot native `libparams_c` is unavailable."""

  def __init__(self, initial: Mapping[str, Any] | None = None) -> None:
    self._store: dict[str, Any] = dict(initial or {})

  def get_bool(self, key: str, block: bool = False) -> bool:
    del block
    val = self._store.get(key)
    if isinstance(val, bool):
      return val
    if isinstance(val, (int, float)):
      return bool(val)
    if isinstance(val, (bytes, bytearray)):
      return val == b"1"
    if isinstance(val, str):
      return val.strip().lower() in ("1", "true", "yes")
    return False

  def get(self, key: str, block: bool = False, return_default: bool = False) -> Any:
    del block, return_default
    return self._store.get(key)

  def put(self, key: str, value: Any, block: bool = False) -> None:
    del block
    self._store[key] = value

  def put_bool(self, key: str, value: bool, block: bool = False) -> None:
    del block
    self._store[key] = bool(value)


def _try_load_messaging() -> Any:
  try:
    import openpilot.cereal.messaging as messaging
    return messaging
  except Exception:
    return None


def _try_create_params(params: Any | None = None) -> Any:
  if params is not None:
    return params
  try:
    from openpilot.common.params import Params
    return Params()
  except Exception:
    return _DictParamsFallback(
      {
        "AnticipateEnabled": False,
        "AnticipateShadowMode": True,
        "AnticipateHudEnabled": False,
        "AnticipateRegenProfile": 0,
        "AnticipateVisionPhase": 1,
        "AnticipateOsmIndexPath": DEFAULT_OSM_INDEX_PATH,
        "AnticipateWeatherMode": int(WeatherMode.AUTO),
        "AnticipateSpeedLimitMode": int(SpeedLimitMode.DISPLAY_ONLY),
        "AnticipateSpeedLimitOffsetMph": 5,
        "AnticipateGreenChimeEnabled": True,
      }
    )


def _sm_has(sm: Any, service: str) -> bool:
  if sm is None:
    return False
  data = getattr(sm, "data", None)
  if isinstance(data, Mapping):
    return service in data
  try:
    _ = sm[service]
    return True
  except (KeyError, IndexError, TypeError):
    return False


def _sm_alive(sm: Any, service: str) -> bool:
  if not _sm_has(sm, service):
    return False
  alive = getattr(sm, "alive", None)
  if isinstance(alive, Mapping) and service in alive:
    return bool(alive[service])
  return True


def _sm_get(sm: Any, service: str) -> Any:
  if not _sm_has(sm, service):
    return None
  try:
    return sm[service]
  except (KeyError, IndexError, TypeError):
    return None


def _safe_float(val: Any, default: float = 0.0) -> float:
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


def _safe_int(val: Any, default: int = 0) -> int:
  try:
    return int(val)
  except (TypeError, ValueError):
    return default


def _read_param_bool(params: Any, key: str, default: bool) -> bool:
  if params is None:
    return default
  try:
    raw = params.get(key)
    if raw is None:
      return default
    if isinstance(raw, bool):
      return raw
    if isinstance(raw, (int, float)):
      return bool(raw)
    if isinstance(raw, (bytes, bytearray)):
      return raw.strip() == b"1"
    if isinstance(raw, str):
      return raw.strip().lower() in ("1", "true", "yes")
    return bool(params.get_bool(key))
  except Exception:
    try:
      return bool(params.get_bool(key))
    except Exception:
      return default


def _read_param_int(params: Any, key: str, default: int) -> int:
  if params is None:
    return default
  try:
    val = params.get(key)
    if val is None or val == "":
      return default
    if isinstance(val, (bytes, bytearray)):
      val = val.decode("utf-8", errors="ignore").strip()
    return int(float(val))
  except Exception:
    return default


def _read_param_str(params: Any, key: str, default: str) -> str:
  if params is None:
    return default
  try:
    val = params.get(key)
    if val is None or val == "":
      return default
    if isinstance(val, (bytes, bytearray)):
      val = val.decode("utf-8", errors="ignore")
    s = str(val).strip("\x00").strip()
    return s if s else default
  except Exception:
    return default


def _is_resume_button_pressed(car_state: Any) -> bool:
  events = getattr(car_state, "buttonEvents", None) or ()
  for ev in events:
    if not getattr(ev, "pressed", False):
      continue
    btype = getattr(ev, "type", "")
    bname = str(btype).lower()
    if "resume" in bname:
      return True
  return False


def extract_ego_state(
  sm: Any,
  now_s: float,
  *,
  cam_snow_glare: bool = False,
  cam_wet_glare: bool = False,
  weather_mode: int = 0,
  speed_limit_mode: int = 1,
  speed_limit_offset_mph: int = 5,
  green_chime_enabled: bool = True,
  cached_ambient_temp_c: float | None = None,
  cached_wipers_on: bool = False,
) -> EgoState:
  """Extract normalized `EgoState` from a cereal `SubMaster` or test mock."""
  cs = _sm_get(sm, "carState")
  ss = _sm_get(sm, "selfdriveState")
  mv2 = _sm_get(sm, "modelV2")
  rs = _sm_get(sm, "radarState")
  cs_bp = _sm_get(sm, "carStateBP") if _sm_alive(sm, "carStateBP") else None
  can_frames = _sm_get(sm, "can")

  v_ego = _safe_float(getattr(cs, "vEgo", 0.0), 0.0) if cs is not None else 0.0
  a_ego = _safe_float(getattr(cs, "aEgo", 0.0), 0.0) if cs is not None else 0.0
  gas_pressed = bool(getattr(cs, "gasPressed", False)) if cs is not None else False
  brake_pressed = bool(getattr(cs, "brakePressed", False)) if cs is not None else False
  standstill = bool(getattr(cs, "standstill", v_ego < 0.1)) if cs is not None else (v_ego < 0.1)
  resume_pressed = _is_resume_button_pressed(cs) if cs is not None else False
  left_blinker = bool(getattr(cs, "leftBlinker", False)) if cs is not None else False
  right_blinker = bool(getattr(cs, "rightBlinker", False)) if cs is not None else False
  esp_active = bool(getattr(cs, "espActive", False)) if cs is not None else False

  wheel_slip_mps = 0.0
  if cs is not None:
    ws = getattr(cs, "wheelSpeeds", None)
    if ws is not None:
      fl = _safe_float(getattr(ws, "fl", math.nan), math.nan)
      fr = _safe_float(getattr(ws, "fr", math.nan), math.nan)
      rl = _safe_float(getattr(ws, "rl", math.nan), math.nan)
      rr = _safe_float(getattr(ws, "rr", math.nan), math.nan)
      if math.isfinite(fl) and math.isfinite(fr) and math.isfinite(rl) and math.isfinite(rr):
        wheel_slip_mps = abs(0.5 * (fl + fr) - 0.5 * (rl + rr))

  # Maverick Hybrid live HV telemetry from BluePilot carStateBP (100 Hz)
  hv_soc_perc = -1.0
  hv_soc_max_perc = 78.0
  hv_volt_actual = -1.0
  hv_volt_high_limit = -1.0
  hv_amps_actual = 0.0
  hv_power_flow_mode = ""
  if cs_bp is not None:
    hb = getattr(cs_bp, "hybridBattery", None)
    if hb is not None and bool(getattr(hb, "dataAvailable", True)):
      raw_soc = _safe_float(getattr(hb, "socActual", -1.0), -1.0)
      if raw_soc >= 0.0:
        hv_soc_perc = raw_soc
      raw_soc_max = _safe_float(getattr(hb, "socMaxPerc", 0.0), 0.0)
      if raw_soc_max > 0.0:
        hv_soc_max_perc = raw_soc_max
      raw_v_act = _safe_float(getattr(hb, "voltActual", -1.0), -1.0)
      if raw_v_act > 0.0:
        hv_volt_actual = raw_v_act
      raw_v_hi = _safe_float(getattr(hb, "voltHighLimit", -1.0), -1.0)
      if raw_v_hi > 0.0:
        hv_volt_high_limit = raw_v_hi
      hv_amps_actual = _safe_float(getattr(hb, "ampsActual", 0.0), 0.0)
    hd = getattr(cs_bp, "hybridDrive", None)
    if hd is not None and bool(getattr(hd, "dataAvailable", True)):
      pf_raw = getattr(hd, "powerFlowMode", "")
      hv_power_flow_mode = str(pf_raw) if pf_raw is not None else ""

  # Lead vehicle telemetry from radarState.leadOne (Smart Green Chime + Queue Looming handoff)
  lead_present = False
  lead_d_rel_m = -1.0
  lead_v_lead_mps = 0.0
  if rs is not None:
    lead = getattr(rs, "leadOne", None)
    if lead is not None:
      lead_present = bool(getattr(lead, "status", False))
      if lead_present:
        lead_d_rel_m = _safe_float(getattr(lead, "dRel", -1.0), -1.0)
        lead_v_lead_mps = _safe_float(getattr(lead, "vLead", 0.0), 0.0)

  # Passive bus-0 Ford CAN weather signals (BodyInfo_3_FD1 wipers + Exterior_Environment temp)
  wipers_on = bool(cached_wipers_on)
  ambient_temp_c = cached_ambient_temp_c
  if can_frames is not None:
    can_reading = decode_ford_weather_can_frames(can_frames)
    if can_reading.seen_wiper_frame and can_reading.wipers_on is not None:
      wipers_on = bool(can_reading.wipers_on)
    if can_reading.seen_temp_frame and can_reading.ambient_temp_c is not None:
      ambient_temp_c = can_reading.ambient_temp_c

  v_cruise_kph = _safe_float(getattr(cs, "vCruise", 0.0), 0.0) if cs is not None else 0.0
  if v_cruise_kph <= 0.0 or v_cruise_kph >= V_CRUISE_UNSET_KPH:
    v_cruise_mps = max(v_ego, 15.0)
  else:
    v_cruise_mps = v_cruise_kph * KPH_TO_MPS

  if ss is not None and hasattr(ss, "enabled"):
    cruise_enabled = bool(getattr(ss, "enabled", False))
  elif cs is not None and hasattr(cs, "cruiseState"):
    cruise_enabled = bool(getattr(cs.cruiseState, "enabled", False))
  else:
    cruise_enabled = False

  yaw_rate = _safe_float(getattr(cs, "yawRate", 0.0), 0.0) if cs is not None else 0.0
  if abs(yaw_rate) < 1e-9 and mv2 is not None:
    orient_rate = getattr(mv2, "orientationRate", None)
    oz = getattr(orient_rate, "z", None) if orient_rate is not None else None
    if oz and len(oz) > 0:
      yaw_rate = _safe_float(oz[0], 0.0)

  lat = 0.0
  lon = 0.0
  bearing_deg = 0.0
  gps_valid = False

  # 1. Support liveLocationKalman (unit tests, mocks, legacy logs)
  llk = _sm_get(sm, "liveLocationKalman")
  if llk is not None and _sm_alive(sm, "liveLocationKalman"):
    pos_geo = getattr(llk, "positionGeodetic", None)
    pos_vals = getattr(pos_geo, "value", None) if pos_geo is not None else None
    if pos_vals and len(pos_vals) >= 2:
      lat = _safe_float(pos_vals[0], 0.0)
      lon = _safe_float(pos_vals[1], 0.0)
      gps_valid = bool(getattr(pos_geo, "valid", True)) and (abs(lat) > 1e-5 or abs(lon) > 1e-5)
    orient_ned = getattr(llk, "calibratedOrientationNED", None)
    ned_vals = getattr(orient_ned, "value", None) if orient_ned is not None else None
    if ned_vals and len(ned_vals) >= 3:
      bearing_deg = math.degrees(_safe_float(ned_vals[2], 0.0)) % 360.0
    ang_vel = getattr(llk, "angularVelocityCalibrated", None)
    av_vals = getattr(ang_vel, "value", None) if ang_vel is not None else None
    if abs(yaw_rate) < 1e-9 and av_vals and len(av_vals) >= 3:
      yaw_rate = _safe_float(av_vals[2], 0.0)

  # 2. Live BluePilot / sunnypilot GPS services (gpsLocationSP -> gpsLocationExternal -> gpsLocation)
  if not gps_valid:
    for gps_svc in ("gpsLocationSP", "gpsLocationExternal", "gpsLocation"):
      gps = _sm_get(sm, gps_svc)
      if gps is None or not _sm_alive(sm, gps_svc):
        continue
      g_lat = _safe_float(getattr(gps, "latitude", 0.0), 0.0)
      g_lon = _safe_float(getattr(gps, "longitude", 0.0), 0.0)
      has_fix = bool(getattr(gps, "hasFix", getattr(gps, "gpsOK", True)))
      if has_fix and (abs(g_lat) > 1e-5 or abs(g_lon) > 1e-5):
        lat = g_lat
        lon = g_lon
        bearing_deg = _safe_float(getattr(gps, "bearingDeg", 0.0), 0.0) % 360.0
        gps_valid = True
        break

  return EgoState(
    v_ego_mps=v_ego,
    a_ego_mps2=a_ego,
    lat=lat,
    lon=lon,
    bearing_deg=bearing_deg,
    yaw_rate_rad_s=yaw_rate,
    gas_pressed=gas_pressed,
    brake_pressed=brake_pressed,
    resume_pressed=resume_pressed,
    standstill=standstill,
    cruise_enabled=cruise_enabled,
    v_cruise_mps=v_cruise_mps,
    gps_valid=gps_valid,
    timestamp_s=now_s,
    left_blinker=left_blinker,
    right_blinker=right_blinker,
    esp_active=esp_active,
    wheel_slip_mps=wheel_slip_mps,
    wipers_on=wipers_on,
    ambient_temp_c=ambient_temp_c,
    cam_snow_glare=bool(cam_snow_glare),
    cam_wet_glare=bool(cam_wet_glare),
    hv_soc_perc=hv_soc_perc,
    hv_soc_max_perc=hv_soc_max_perc,
    hv_volt_actual=hv_volt_actual,
    hv_volt_high_limit=hv_volt_high_limit,
    hv_amps_actual=hv_amps_actual,
    hv_power_flow_mode=hv_power_flow_mode,
    lead_present=lead_present,
    lead_d_rel_m=lead_d_rel_m,
    lead_v_lead_mps=lead_v_lead_mps,
    weather_mode=int(weather_mode),
    speed_limit_mode=int(speed_limit_mode),
    speed_limit_offset_mph=max(0, min(10, int(speed_limit_offset_mph))),
    green_chime_enabled=bool(green_chime_enabled),
  )


def extract_model_path(sm: Any) -> tuple[list[float] | None, list[float] | None]:
  """Extract predicted ego path `(path_x, path_y)` from `modelV2.position`."""
  mv2 = _sm_get(sm, "modelV2")
  if mv2 is None:
    return None, None
  pos = getattr(mv2, "position", None)
  if pos is None:
    return None, None
  px = getattr(pos, "x", None)
  py = getattr(pos, "y", None)
  if not px or not py:
    return None, None
  n = min(len(px), len(py))
  if n < 2:
    return None, None
  return [_safe_float(px[i], 0.0) for i in range(n)], [_safe_float(py[i], 0.0) for i in range(n)]


def _menger_curvature(x0: float, y0: float, x1: float, y1: float, x2: float, y2: float) -> float:
  """Unsigned Menger curvature (1/m) through three 2D points."""
  ab = math.hypot(x1 - x0, y1 - y0)
  bc = math.hypot(x2 - x1, y2 - y1)
  ac = math.hypot(x2 - x0, y2 - y0)
  denom = ab * bc * ac
  if denom < 1e-6:
    return 0.0
  twice_area = abs((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))
  return (2.0 * twice_area) / denom


def extract_upcoming_curves(
  sm: Any,
  ego: EgoState,
  *,
  map_target_velocities: Sequence[Mapping[str, Any]] | None = None,
  max_lookahead_m: float = 220.0,
) -> list[tuple[float, float]]:
  """Build `(distance_m, abs_curvature_inv_m)` curve lookahead from `modelV2` and `mapd`.

  Used by `AnticipatePlanner` to enforce the Maverick PSCM-aware early curve speed envelope.
  """
  samples: list[tuple[float, float]] = []

  # 1. modelV2 predicted curvature lookahead (yaw-rate / velocity, with geometric fallback)
  mv2 = _sm_get(sm, "modelV2")
  if mv2 is not None:
    pos = getattr(mv2, "position", None)
    px = getattr(pos, "x", None) if pos is not None else None
    py = getattr(pos, "y", None) if pos is not None else None
    orient_rate = getattr(mv2, "orientationRate", None)
    oz = getattr(orient_rate, "z", None) if orient_rate is not None else None
    vel = getattr(mv2, "velocity", None)
    vx = getattr(vel, "x", None) if vel is not None else None

    if px and oz:
      n = min(len(px), len(oz))
      for i in range(n):
        dist = _safe_float(px[i], -1.0)
        if dist < 1.0 or dist > max_lookahead_m:
          continue
        v_i = _safe_float(vx[i], ego.v_ego_mps) if (vx and i < len(vx)) else ego.v_ego_mps
        v_denom = max(abs(v_i), ego.v_ego_mps, 1.5)
        kappa = abs(_safe_float(oz[i], 0.0)) / v_denom
        if math.isfinite(kappa) and kappa >= 1e-4:
          samples.append((dist, kappa))
    elif px and py and min(len(px), len(py)) >= 3:
      n = min(len(px), len(py))
      for i in range(1, n - 1):
        dist = _safe_float(px[i], -1.0)
        if dist < 1.0 or dist > max_lookahead_m:
          continue
        kappa = _menger_curvature(
          _safe_float(px[i - 1], 0.0),
          _safe_float(py[i - 1], 0.0),
          _safe_float(px[i], 0.0),
          _safe_float(py[i], 0.0),
          _safe_float(px[i + 1], 0.0),
          _safe_float(py[i + 1], 0.0),
        )
        if math.isfinite(kappa) and kappa >= 1e-4:
          samples.append((dist, kappa))

  # 2. Optional mapd MapTargetVelocities lookahead (JSON points with latitude, longitude, velocity)
  if ego.gps_valid and map_target_velocities:
    enu_pts: list[tuple[float, float, float, float]] = []
    min_dist = math.inf
    min_idx = 0
    for idx, pt in enumerate(map_target_velocities):
      if not isinstance(pt, Mapping):
        continue
      tlat = _safe_float(pt.get("latitude"), math.nan)
      tlon = _safe_float(pt.get("longitude"), math.nan)
      tv = _safe_float(pt.get("velocity"), 0.0)
      if not (math.isfinite(tlat) and math.isfinite(tlon)):
        continue
      east, north = latlon_to_local_enu(tlat, tlon, ego.lat, ego.lon)
      d = math.hypot(east, north)
      enu_pts.append((east, north, d, tv))
      if d < min_dist:
        min_dist = d
        min_idx = len(enu_pts) - 1

    fwd = enu_pts[min_idx:]
    if len(fwd) >= 3:
      cum_s = 0.0
      for i in range(1, len(fwd) - 1):
        cum_s += math.hypot(fwd[i][0] - fwd[i - 1][0], fwd[i][1] - fwd[i - 1][1])
        if cum_s > max_lookahead_m:
          break
        kappa = _menger_curvature(
          fwd[i - 1][0], fwd[i - 1][1],
          fwd[i][0], fwd[i][1],
          fwd[i + 1][0], fwd[i + 1][1],
        )
        if math.isfinite(kappa) and kappa >= 1e-4:
          samples.append((cum_s, kappa))
    elif fwd:
      for _, _, dist, tv in fwd:
        if 1.0 <= dist <= max_lookahead_m and tv > 1.0:
          # Infer curvature from mapd target velocity using standard 1.8 m/s^2 lateral reference
          kappa = 1.8 / (tv * tv)
          if kappa >= 1e-4:
            samples.append((dist, kappa))

  return samples


def extract_health_snapshot(sm: Any, now_s: float) -> Any:
  """Extract thermal and `modeld` health telemetry for `ComputeWatchdog`."""
  if HealthSnapshot is None:
    return None

  ds = _sm_get(sm, "deviceState")
  mv2 = _sm_get(sm, "modelV2")

  cpu_temp_c = 55.0
  if ds is not None:
    temps = getattr(ds, "cpuTempC", None)
    if isinstance(temps, (int, float)):
      cpu_temp_c = _safe_float(temps, 55.0)
    elif temps:
      finite = [_safe_float(t, math.nan) for t in temps]
      finite = [t for t in finite if math.isfinite(t)]
      if finite:
        cpu_temp_c = max(finite)

  frame_drop_perc = 0.0
  exec_ms = 18.0
  dropped_frames = 0
  if mv2 is not None:
    frame_drop_perc = _safe_float(getattr(mv2, "frameDropPerc", 0.0), 0.0)
    exec_s = _safe_float(getattr(mv2, "modelExecutionTime", 0.0), 0.0)
    if exec_s > 0.0:
      exec_ms = exec_s * 1000.0 if exec_s < 2.0 else exec_s
    dropped_frames = _safe_int(getattr(mv2, "frameDrops", 0), 0)

  return HealthSnapshot(
    cpu_temp_c=cpu_temp_c,
    modeld_dropped_frames=dropped_frames,
    modeld_frame_drop_perc=frame_drop_perc,
    modeld_exec_ms=exec_ms,
    timestamp_s=now_s,
  )


def _is_capnp_builder(target: Any) -> bool:
  return hasattr(target, "schema") or type(target).__module__.startswith("capnp")


def _set_enum_field(target: Any, attr: str, enum_val: Any, capnp_map: Mapping[Any, str]) -> None:
  """Assign a Cap'n Proto enum field (camelCase name on real capnp builders, int ordinal on mocks)."""
  if _is_capnp_builder(target):
    name = capnp_map.get(enum_val)
    if name is not None:
      try:
        setattr(target, attr, name)
        return
      except Exception:
        pass
  setattr(target, attr, int(enum_val))


def populate_anticipate_state_msg(msg_struct: Any, decision: AnticipateDecision) -> Any:
  """Populate an `AnticipateState` capnp builder (or mock object) from `AnticipateDecision`."""
  msg_struct.valid = bool(decision.valid)
  msg_struct.enabled = bool(decision.enabled)
  msg_struct.shadowMode = bool(decision.shadow_mode)
  msg_struct.actuate = bool(decision.actuate)
  _set_enum_field(msg_struct, "state", decision.state, _STATE_TO_CAPNP)
  _set_enum_field(msg_struct, "stopKind", decision.stop_kind, _STOP_KIND_TO_CAPNP)
  _set_enum_field(msg_struct, "lightState", decision.light_state, _LIGHT_STATE_TO_CAPNP)
  msg_struct.mapDistM = float(decision.map_dist_m)
  msg_struct.visionDistM = float(decision.vision_dist_m)
  msg_struct.fusedDistM = float(decision.fused_dist_m)
  msg_struct.confidence = float(decision.confidence)
  msg_struct.vTargetMps = float(decision.v_target_mps)
  msg_struct.aTargetMps2 = float(decision.a_target_mps2)
  msg_struct.xVirtualStopM = float(decision.x_virtual_stop_m)
  msg_struct.shouldStop = bool(decision.should_stop)
  msg_struct.activeNodeId = int(decision.active_node_id)
  msg_struct.latchoutActive = bool(decision.latchout_active)
  _set_enum_field(msg_struct, "watchdogMode", decision.watchdog_mode, _WATCHDOG_MODE_TO_CAPNP)
  msg_struct.cpuTempC = float(decision.cpu_temp_c)
  msg_struct.inferMs = float(decision.infer_ms)
  _set_enum_field(msg_struct, "audioCue", decision.audio_cue, _AUDIO_CUE_TO_CAPNP)
  msg_struct.reason = str(decision.reason)
  msg_struct.curveVTargetMps = float(decision.curve_v_target_mps)
  msg_struct.curveActive = bool(decision.curve_active)
  msg_struct.weatherTier = int(decision.weather_tier)
  msg_struct.weatherShadowLatched = bool(decision.weather_shadow_latched)
  msg_struct.regenHeadroom = float(decision.regen_headroom)
  msg_struct.hvSocPerc = float(decision.hv_soc_perc)
  msg_struct.speedLimitMph = max(0, int(decision.speed_limit_mph))
  msg_struct.speedLimitTargetMps = float(decision.speed_limit_target_mps)
  msg_struct.greenLightReady = bool(decision.green_light_ready)
  msg_struct.queueLoomingActive = bool(decision.queue_looming_active)
  return msg_struct


def discover_stage2_config(
  models_dir: str | Path = DEFAULT_STAGE2_MODELS_DIR,
  *,
  preferred_backend: str = "auto",
) -> Any:
  """Auto-discover on-device Stage-2 TL & Speed Limit FP32 ONNX models safely."""
  if Stage2Config is None or discover_stage2_models is None:
    return None
  found = discover_stage2_models(models_dir)
  tl_path = found.get("tl")
  sl_path = found.get("sl")
  if tl_path is not None:
    logger.info("Auto-discovered Stage-2 TL ONNX model: %s", tl_path)
  if sl_path is not None:
    logger.info("Auto-discovered Stage-2 SL ONNX model: %s", sl_path)
  return Stage2Config(
    tl_model_path=tl_path,
    sl_model_path=sl_path,
    models_dir=models_dir,
    auto_discover=False,
    preferred_backend=preferred_backend,
  )


def discover_stage1_config(
  candidates: Sequence[tuple[str | Path, tuple[int, int]]] = DEFAULT_STAGE1_MODEL_CANDIDATES,
  *,
  phase: int = 2,
  conf_threshold: float = 0.30,
  preferred_backend: str = "auto",
) -> Any:
  """Auto-discover an on-device Stage-1 ONNX model, preferring fast SD845 192x384 first."""
  if Stage1Config is None:
    return None
  clamped_phase = max(1, min(3, int(phase)))
  for raw_path, input_hw in candidates:
    path = Path(raw_path)
    if path.is_file():
      logger.info("Auto-discovered Stage-1 ONNX model: %s (input_hw=%s, phase=%d)", path, input_hw, clamped_phase)
      return Stage1Config(
        model_path=str(path),
        input_hw=(int(input_hw[0]), int(input_hw[1])),
        phase=clamped_phase,
        conf_threshold=float(conf_threshold),
        preferred_backend=preferred_backend,
      )
  return Stage1Config(model_path=None, phase=clamped_phase)


class AnticipateDaemon:
  """Main 10 Hz coordinator wiring OSM map anchor, CPU vision, planner, cereal, and optional HUD."""

  def __init__(
    self,
    *,
    params: Any | None = None,
    sm: Any | None = None,
    pm: Any | None = None,
    map_tracker: MapAnchorTracker | None = None,
    vision_pipeline: Any | None = None,
    vision_runner: Any | None = None,
    planner: AnticipatePlanner | None = None,
    hud_server: AnticipateHudServer | None = None,
    hud_port: int = DEFAULT_HUD_PORT,
    enable_cereal: bool = True,
    enable_visionipc: bool = True,
    apply_cpu_isolation: bool = False,
  ) -> None:
    self.params = _try_create_params(params)
    self._messaging = _try_load_messaging() if enable_cereal else None
    self.sm = sm
    self.pm = pm
    self._owns_hud = hud_server is None
    self.hud_server = hud_server
    self._hud_port = int(hud_port)

    # Cached param values (refreshed on timer, never per-tick hot-loop disk thrash)
    self.enabled: bool = _read_param_bool(self.params, "AnticipateEnabled", False)
    self.shadow_mode: bool = _read_param_bool(self.params, "AnticipateShadowMode", True)
    self.hud_enabled: bool = _read_param_bool(self.params, "AnticipateHudEnabled", False)
    self.regen_profile: int = _read_param_int(self.params, "AnticipateRegenProfile", int(RegenProfile.EARLY_GLIDE_HYBRID))
    self.vision_phase_idx: int = _read_param_int(self.params, "AnticipateVisionPhase", 1)
    self.osm_index_path: str = _read_param_str(self.params, "AnticipateOsmIndexPath", DEFAULT_OSM_INDEX_PATH)
    self.weather_mode: int = _read_param_int(self.params, "AnticipateWeatherMode", int(WeatherMode.AUTO))
    self.speed_limit_mode: int = _read_param_int(self.params, "AnticipateSpeedLimitMode", int(SpeedLimitMode.DISPLAY_ONLY))
    self.speed_limit_offset_mph: int = max(0, min(10, _read_param_int(self.params, "AnticipateSpeedLimitOffsetMph", 5)))
    self.green_chime_enabled: bool = _read_param_bool(self.params, "AnticipateGreenChimeEnabled", True)
    self._last_param_refresh_s: float = -1e9
    self._last_tick_s: float | None = None
    self._cached_map_velocities: list[dict[str, Any]] = []
    self._cached_ambient_temp_c: float | None = None
    self._cached_ambient_temp_ts: float = -1e9
    self._cached_wipers_on: bool = False
    self._cached_wipers_ts: float = -1e9
    self.safety_watchdog = SafetyInvariantWatchdog()

    # Map anchor tracker
    if map_tracker is not None:
      self.map_tracker = map_tracker
      self._osm_index = map_tracker.index
    else:
      self._osm_index = self._open_osm_index(self.osm_index_path)
      self.map_tracker = MapAnchorTracker(self._osm_index)

    # Planner
    self.planner = planner or AnticipatePlanner(HybridRegenConfig.from_profile(self.regen_profile))

    # Vision pipeline + optional VisionIPC runner
    if vision_pipeline is not None:
      self.vision_pipeline = vision_pipeline
    elif SignVisionPipeline is not None:
      stage1_cfg = discover_stage1_config(phase=max(1, min(3, self.vision_phase_idx + 1)))
      stage1 = Stage1Detector(config=stage1_cfg) if (Stage1Detector is not None and stage1_cfg is not None) else None
      stage2_cfg = discover_stage2_config()
      stage2 = (
        Stage2CropClassifier(config=stage2_cfg)
        if (Stage2CropClassifier is not None and stage2_cfg is not None)
        else None
      )
      self.vision_pipeline = SignVisionPipeline(stage1=stage1, stage2=stage2, apply_isolation=apply_cpu_isolation)
    else:
      self.vision_pipeline = None

    self.vision_runner = vision_runner
    if self.vision_runner is None and enable_visionipc and VisionIpcRunner is not None and self.vision_pipeline is not None:
      if VisionIpcRunner.is_visionipc_available():
        self.vision_runner = VisionIpcRunner(pipeline=self.vision_pipeline)

    # Cereal SubMaster / PubMaster if available and not injected
    if self.sm is None and self._messaging is not None:
      self.sm = self._create_submaster()
    if self.pm is None and self._messaging is not None:
      try:
        self.pm = self._messaging.PubMaster(["anticipateState"])
      except Exception as exc:
        logger.warning("PubMaster unavailable (%s); running without cereal publish", exc)
        self.pm = None

    # Latest telemetry snapshots
    self.last_decision: AnticipateDecision = AnticipateDecision(enabled=self.enabled, shadow_mode=self.shadow_mode)
    self.last_watchdog: WatchdogStatus = WatchdogStatus()
    self.last_detections: list[VisionDetection] = []
    self.last_anchor: MapAnchor | None = None
    self.last_ego: EgoState = EgoState()
    self._published_count: int = 0

    if self.hud_enabled:
      self._ensure_hud_running()

  @property
  def published_count(self) -> int:
    return self._published_count

  @staticmethod
  def _open_osm_index(path: str) -> OsmSpatialIndex | None:
    try:
      idx = OsmSpatialIndex(path)
      return idx if idx.is_available else None
    except Exception as exc:
      logger.warning("OSM index unavailable at %s (%s); continuing without map anchors", path, exc)
      return None

  def _create_submaster(self) -> Any:
    if self._messaging is None:
      return None
    try:
      from openpilot.cereal.services import SERVICE_LIST
      services = [s for s in _CORE_SUB_SERVICES if s in SERVICE_LIST]
      optional = [s for s in _OPTIONAL_SUB_SERVICES if s in SERVICE_LIST]
      all_services = services + optional
      return self._messaging.SubMaster(
        all_services,
        ignore_alive=optional,
        ignore_avg_freq=optional,
        ignore_valid=optional,
      )
    except Exception as exc:
      logger.warning("SubMaster unavailable (%s); running headless", exc)
      return None

  def _ensure_hud_running(self) -> None:
    if self.hud_server is None:
      self.hud_server = AnticipateHudServer(port=self._hud_port)
      self._owns_hud = True
    if not self.hud_server.is_running:
      try:
        self.hud_server.start()
      except OSError as exc:
        logger.warning("Failed to start HUD server on port %d: %s", self._hud_port, exc)

  def _stop_hud_if_owned(self) -> None:
    if self.hud_server is not None and self._owns_hud and self.hud_server.is_running:
      try:
        self.hud_server.stop()
      except Exception:
        pass

  def refresh_params(self, now_s: float, *, force: bool = False) -> None:
    """Refresh configurable BluePilot params at `PARAM_REFRESH_INTERVAL_S`."""
    if not force and (now_s - self._last_param_refresh_s) < PARAM_REFRESH_INTERVAL_S:
      return
    self._last_param_refresh_s = now_s

    self.enabled = _read_param_bool(self.params, "AnticipateEnabled", self.enabled)
    self.shadow_mode = _read_param_bool(self.params, "AnticipateShadowMode", self.shadow_mode)
    new_hud = _read_param_bool(self.params, "AnticipateHudEnabled", self.hud_enabled)
    new_profile = _read_param_int(self.params, "AnticipateRegenProfile", self.regen_profile)
    new_phase_idx = _read_param_int(self.params, "AnticipateVisionPhase", self.vision_phase_idx)
    new_osm_path = _read_param_str(self.params, "AnticipateOsmIndexPath", self.osm_index_path)
    self.weather_mode = _read_param_int(self.params, "AnticipateWeatherMode", self.weather_mode)
    self.speed_limit_mode = _read_param_int(self.params, "AnticipateSpeedLimitMode", self.speed_limit_mode)
    self.speed_limit_offset_mph = max(
      0,
      min(10, _read_param_int(self.params, "AnticipateSpeedLimitOffsetMph", self.speed_limit_offset_mph)),
    )
    self.green_chime_enabled = _read_param_bool(self.params, "AnticipateGreenChimeEnabled", self.green_chime_enabled)

    if new_profile != self.regen_profile:
      self.regen_profile = new_profile
      self.planner.set_profile(new_profile)

    if new_phase_idx != self.vision_phase_idx:
      self.vision_phase_idx = new_phase_idx
      new_phase = max(1, min(3, self.vision_phase_idx + 1))
      if self.vision_pipeline is not None and getattr(self.vision_pipeline, "stage1", None) is not None:
        self.vision_pipeline.stage1.config.phase = new_phase

    if new_osm_path != self.osm_index_path:
      self.osm_index_path = new_osm_path
      if self._osm_index is not None:
        try:
          self._osm_index.close()
        except Exception:
          pass
      self._osm_index = self._open_osm_index(new_osm_path)
      self.map_tracker.index = self._osm_index

    if new_hud != self.hud_enabled:
      self.hud_enabled = new_hud
      if self.hud_enabled:
        self._ensure_hud_running()
      else:
        self._stop_hud_if_owned()

    # Opportunistically read mapd MapTargetVelocities JSON if present
    raw_map_vel = None
    try:
      raw_map_vel = self.params.get("MapTargetVelocities")
    except Exception:
      raw_map_vel = None
    if isinstance(raw_map_vel, (bytes, bytearray)):
      raw_map_vel = raw_map_vel.decode("utf-8", errors="ignore")
    if isinstance(raw_map_vel, str) and raw_map_vel.strip():
      try:
        parsed = json.loads(raw_map_vel)
        if isinstance(parsed, list):
          self._cached_map_velocities = parsed
      except (ValueError, TypeError):
        pass
    elif isinstance(raw_map_vel, list):
      self._cached_map_velocities = raw_map_vel

  def _publish_decision(self, decision: AnticipateDecision) -> bool:
    if self.pm is None:
      return False
    try:
      if self._messaging is not None:
        msg = self._messaging.new_message("anticipateState")
        msg.valid = bool(decision.valid)
        populate_anticipate_state_msg(msg.anticipateState, decision)
        self.pm.send("anticipateState", msg)
      else:
        # Support mock PubMaster in unit/integration tests without compiled cereal
        self.pm.send("anticipateState", decision)
      self._published_count += 1
      return True
    except Exception as exc:
      logger.warning("Failed to publish anticipateState: %s", exc)
      return False

  def _build_power_status_snapshot(self) -> dict[str, Any]:
    return {
      "enabled": _read_param_bool(self.params, "MaverickSmartPower", False),
      "state": "ONROAD",
      "dev_stay_awake": _read_param_bool(self.params, "MaverickDevStayAwake", False),
      "voltage_lpf_v": 0.0,
      "offroad_s": 0.0,
      "energy_wh": 0.0,
      "home_wifi": False,
      "shutdown_reason": "",
    }

  def tick(
    self,
    *,
    now_s: float | None = None,
    rgb_frame: Any | None = None,
    detections_override: Sequence[VisionDetection] | None = None,
    watchdog_override: WatchdogStatus | None = None,
    upcoming_curves_override: Sequence[tuple[float, float]] | None = None,
    power_status: Mapping[str, Any] | None = None,
    force_param_refresh: bool = False,
  ) -> AnticipateDecision:
    """Execute one 10 Hz perceive -> anchor -> fuse -> publish -> HUD cycle."""
    ts = float(now_s) if now_s is not None else time.monotonic()
    dt = ANTICIPATE_DT_S if self._last_tick_s is None else max(0.02, min(0.5, ts - self._last_tick_s))
    self._last_tick_s = ts

    if self.sm is not None and hasattr(self.sm, "update"):
      try:
        self.sm.update(0)
      except TypeError:
        self.sm.update()

    self.refresh_params(ts, force=force_param_refresh)

    # Refresh cached passive Ford CAN weather state (1-2 Hz frames, expire after CAN_WEATHER_STALE_S)
    can_frames = _sm_get(self.sm, "can")
    if can_frames is not None:
      can_reading = decode_ford_weather_can_frames(can_frames)
      if can_reading.seen_temp_frame and can_reading.ambient_temp_c is not None:
        self._cached_ambient_temp_c = can_reading.ambient_temp_c
        self._cached_ambient_temp_ts = ts
      if can_reading.seen_wiper_frame and can_reading.wipers_on is not None:
        self._cached_wipers_on = bool(can_reading.wipers_on)
        self._cached_wipers_ts = ts

    cached_temp = self._cached_ambient_temp_c if (ts - self._cached_ambient_temp_ts) <= CAN_WEATHER_STALE_S else None
    cached_wipers = self._cached_wipers_on if (ts - self._cached_wipers_ts) <= CAN_WEATHER_STALE_S else False

    prev_vis_flags = getattr(self.vision_pipeline, "last_visibility_flags", None) or {}
    ego = extract_ego_state(
      self.sm,
      ts,
      cam_snow_glare=bool(prev_vis_flags.get("snow_glare", False)),
      cam_wet_glare=bool(prev_vis_flags.get("wet_glare", False)),
      weather_mode=self.weather_mode,
      speed_limit_mode=self.speed_limit_mode,
      speed_limit_offset_mph=self.speed_limit_offset_mph,
      green_chime_enabled=self.green_chime_enabled,
      cached_ambient_temp_c=cached_temp,
      cached_wipers_on=cached_wipers,
    )
    path_x, path_y = extract_model_path(self.sm)
    health = extract_health_snapshot(self.sm, ts)
    self.last_ego = ego

    # 1. Map spatial anchor lookup
    map_anchor: MapAnchor | None = None
    if ego.gps_valid and self.map_tracker is not None:
      map_anchor = self.map_tracker.update(
        ego.lat,
        ego.lon,
        ego.bearing_deg,
        ego.v_ego_mps,
        path_x=path_x,
        path_y=path_y,
      )
    self.last_anchor = map_anchor

    # 2. Vision perception (override -> injected frame -> live VisionIPC -> last/empty)
    detections: list[VisionDetection]
    watchdog_status: WatchdogStatus
    frame_for_hud = rgb_frame

    if detections_override is not None:
      detections = list(detections_override)
      watchdog_status = watchdog_override or WatchdogStatus(timestamp_s=ts)
    elif rgb_frame is not None and self.vision_pipeline is not None:
      detections, watchdog_status = self.vision_pipeline.process_frame(
        rgb_frame,
        v_ego=ego.v_ego_mps,
        yaw_rate=ego.yaw_rate_rad_s,
        timestamp=ts,
        health=health,
      )
      if watchdog_override is not None:
        watchdog_status = watchdog_override
    elif self.vision_runner is not None:
      if not self.vision_runner.connected:
        self.vision_runner.connect(timeout_s=0.1)
      want_frame = self.hud_server is not None and self.hud_server.has_clients()
      detections, watchdog_status, frame_for_hud = self.vision_runner.step(
        v_ego=ego.v_ego_mps,
        yaw_rate=ego.yaw_rate_rad_s,
        health=health,
        return_frame=want_frame,
      )
      if watchdog_override is not None:
        watchdog_status = watchdog_override
    else:
      detections = []
      if watchdog_override is not None:
        watchdog_status = watchdog_override
      elif self.vision_pipeline is not None:
        watchdog_status = self.vision_pipeline.watchdog.update(health=health, timestamp_s=ts)
      else:
        watchdog_status = WatchdogStatus(timestamp_s=ts)

    self.last_detections = detections
    self.last_watchdog = watchdog_status

    # Propagate freshly-computed narrow-cam visibility flags from this frame into EgoState
    cur_vis_flags = getattr(self.vision_pipeline, "last_visibility_flags", None)
    if isinstance(cur_vis_flags, Mapping):
      ego.cam_snow_glare = bool(cur_vis_flags.get("snow_glare", False))
      ego.cam_wet_glare = bool(cur_vis_flags.get("wet_glare", False))
      self.last_ego = ego

    # 3. Upcoming road curvature lookahead for Maverick PSCM envelope
    if upcoming_curves_override is not None:
      upcoming_curves = list(upcoming_curves_override)
    else:
      upcoming_curves = extract_upcoming_curves(
        self.sm,
        ego,
        map_target_velocities=self._cached_map_velocities,
      )

    # 4. Anticipatory fusion & Early-Glide Hybrid Regen decision
    decision = self.planner.update(
      ego,
      map_anchor=map_anchor,
      detections=detections,
      watchdog=watchdog_status,
      enabled=self.enabled,
      shadow_mode=self.shadow_mode,
      dt=dt,
      upcoming_curves=upcoming_curves,
    )
    # Belt-and-suspenders runtime safety-invariant self-check (auto fails open to Chill/ACC)
    safety_audit = self.safety_watchdog.enforce_decision(
      decision,
      gas_pressed=bool(ego.gas_pressed),
      now_s=ts,
    )
    if not safety_audit.ok:
      logger.warning("SafetyInvariantWatchdog tripped (fail-open): %s", safety_audit.reason)
    self.last_decision = decision

    # 5. Publish `anticipateState` over cereal
    self._publish_decision(decision)

    # 6. Update optional Wi-Fi Debug HUD (zero-overhead JPEG skip when 0 stream clients)
    if self.hud_server is not None:
      pwr = dict(power_status) if power_status is not None else self._build_power_status_snapshot()
      self.hud_server.update_state(
        decision=decision,
        watchdog=watchdog_status,
        power=pwr,
        detections=detections,
        map_anchor=map_anchor,
        ego=ego,
      )
      if frame_for_hud is not None and self.hud_server.has_clients():
        annotated = frame_for_hud
        if render_annotated_frame is not None:
          try:
            annotated = render_annotated_frame(frame_for_hud, detections, watchdog_status)
          except Exception:
            annotated = frame_for_hud
        self.hud_server.push_rgb_frame(annotated)

    return decision

  def close(self) -> None:
    self._stop_hud_if_owned()
    if self._osm_index is not None:
      try:
        self._osm_index.close()
      except Exception:
        pass

  def run(self, *, max_ticks: int | None = None) -> None:
    """Run the 10 Hz daemon loop until interrupted or `max_ticks` reached."""
    ticks = 0
    try:
      while max_ticks is None or ticks < max_ticks:
        t_start = time.monotonic()
        self.tick(now_s=t_start)
        ticks += 1
        if max_ticks is not None and ticks >= max_ticks:
          break
        elapsed = time.monotonic() - t_start
        sleep_s = ANTICIPATE_DT_S - elapsed
        if sleep_s > 0.0:
          time.sleep(sleep_s)
    except KeyboardInterrupt:
      pass
    finally:
      self.close()


def main() -> None:
  daemon = AnticipateDaemon(apply_cpu_isolation=True)
  daemon.run()


if __name__ == "__main__":
  main()
