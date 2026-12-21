"""Comma four (MICI) 1.9-inch OLED glanceable indicator & audio cue mapper for Anticipatory Pilot.

Follows BluePilot UI performance rules strictly:
- Zero per-frame param, file, or USB reads inside `_render()`.
- Cached params refresh only every `PARAM_REFRESH_FRAMES` (~1s at 60 FPS) inside `_update_state()`.
- Ultra-glanceable vector icon + distance countdown + compact progress bar tailored to MICI's
  536x240 OLED (476x240 onroad content rect, or narrower beside navigation).
- Unmistakable visual separation between SHADOW (cool slate/indigo) and ACTIVE (red/amber/green).
- Explicit degradation & daemon-offline badges (`VIS OFF`, `WD 4Hz`, `VIS STALE`, `ANT DEAD`).
- Supports 1-tap kill/pause via `check_tap()` + `handle_tap()` wired from `MiciHudRendererBP`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import TYPE_CHECKING, Any

from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  AudioCue,
  StopKind,
  TrafficLightState,
  WatchdogMode,
  WeatherTier,
)

if TYPE_CHECKING:
  import pyray as rl
  from openpilot.common.params import Params
  from openpilot.selfdrive.ui.ui_state import ui_state
  from openpilot.system.ui.lib.application import FontWeight, gui_app
  from openpilot.system.ui.lib.text_measure import measure_text_cached
  from openpilot.system.ui.widgets import Widget
else:
  try:
    import pyray as rl
    from openpilot.common.params import Params
    from openpilot.selfdrive.ui.ui_state import ui_state
    from openpilot.system.ui.lib.application import FontWeight, gui_app
    from openpilot.system.ui.lib.text_measure import measure_text_cached
    from openpilot.system.ui.widgets import Widget
  except (ImportError, OSError):
    rl = None
    Params = None
    ui_state = None
    FontWeight = None
    gui_app = None
    measure_text_cached = None

    class Widget:  # pragma: no cover - allows pure-Python imports on PC without raylib
      def __init__(self) -> None:
        self._rect = None

      @property
      def _hit_rect(self):
        return self._rect


PARAM_REFRESH_FRAMES = 60
MAX_PROGRESS_DIST_M = 180.0
METERS_TO_FEET = 3.28084
MPS_TO_MPH = 2.23694
MPS_TO_KPH = 3.6
DAEMON_STARTUP_GRACE_S = 5.0
DAEMON_STALE_TIMEOUT_S = 2.0
TAP_FEEDBACK_DURATION_S = 2.0
MIN_TAP_TARGET_W = 72.0
MIN_TAP_TARGET_H = 48.0

# RGBA color tuples (pure Python so visual math is testable without raylib)
COLOR_CARD_BG = (12, 16, 22, 212)
COLOR_CARD_BORDER = (55, 68, 84, 210)
COLOR_BAR_TRACK = (32, 40, 52, 220)
COLOR_AMBER = (255, 179, 0, 255)
COLOR_YELLOW_FLASH = (250, 204, 21, 255)
COLOR_RED = (239, 68, 68, 255)
COLOR_GREEN = (34, 197, 94, 255)
COLOR_TEAL = (20, 184, 166, 255)
COLOR_WHITE = (255, 255, 255, 245)
COLOR_DARK = (15, 20, 28, 240)
# Distinct cool slate/indigo palette for Shadow Mode (unmistakable vs Active red/amber/green)
COLOR_SHADOW_CARD_BG = (20, 22, 46, 224)
COLOR_SHADOW_BORDER = (129, 140, 248, 238)
COLOR_SHADOW_ACCENT = (129, 140, 248, 255)
COLOR_SHADOW_BG = (67, 56, 202, 235)
COLOR_SHADOW_TEXT = (238, 242, 255, 255)
# Ambient & health badge colors
COLOR_ACTIVE_AMBIENT_BG = (16, 130, 80, 218)
COLOR_DEGRADED_BG = (180, 83, 9, 240)
COLOR_DEGRADED_TEXT = (254, 243, 199, 255)
COLOR_DEAD_BG = (185, 28, 28, 245)
COLOR_TOAST_BG = (30, 41, 59, 242)
COLOR_WET_BG = (2, 132, 199, 232)
COLOR_WET_TEXT = (224, 242, 254, 255)
COLOR_SNOW_BG = (194, 65, 12, 240)
COLOR_SNOW_TEXT = (254, 226, 226, 255)
COLOR_SL_BG = (248, 250, 252, 240)
COLOR_SL_TEXT = (15, 23, 42, 255)
COLOR_GO_BG = (22, 163, 74, 242)
COLOR_GO_TEXT = (240, 253, 244, 255)
COLOR_QUEUE_BG = (234, 88, 12, 236)
COLOR_QUEUE_TEXT = (255, 247, 237, 255)

MAX_MICRO_BADGES = 2

OCTAGON_STOP_KINDS = frozenset({
  StopKind.STOP_SIGN,
  StopKind.GIVE_WAY,
  StopKind.RAILWAY_CROSSING,
})


@dataclass(frozen=True, slots=True)
class AudioCueSpec:
  """Mapping from an Anticipate AudioCue to a single-shot openpilot/BluePilot AudibleAlert.

  Note: Never map Anticipate cues to looping alerts like `warningSoft` (`critical.wav`,
  infinite loop in `soundd.py`). All cues MUST use finite 1-shot sounds.
  """

  cue: AudioCue
  audible_alert: str
  description: str
  min_cooldown_s: float
  volume_scale: float = 1.0


AUDIO_CUE_SPECS: dict[AudioCue, AudioCueSpec] = {
  AudioCue.NONE: AudioCueSpec(AudioCue.NONE, "none", "Silent", 0.0, 0.0),
  AudioCue.SOFT_LOCK_TICK: AudioCueSpec(
    AudioCue.SOFT_LOCK_TICK, "promptSingleLow", "Soft lock/coast tick", 2.5, 0.55,
  ),
  AudioCue.HOLD_CHIME: AudioCueSpec(
    AudioCue.HOLD_CHIME, "prompt", "Gentle standstill hold chime", 4.0, 0.70,
  ),
  AudioCue.YELLOW_COMMIT_WARN: AudioCueSpec(
    AudioCue.YELLOW_COMMIT_WARN, "preAlert", "Single-shot yellow commit point-of-no-return tone", 3.0, 0.80,
  ),
  AudioCue.WATCHDOG_DEGRADED: AudioCueSpec(
    AudioCue.WATCHDOG_DEGRADED, "prompt", "Single-shot vision watchdog degraded/disabled tone", 10.0, 0.75,
  ),
  AudioCue.GREEN_LIGHT_CHIME: AudioCueSpec(
    AudioCue.GREEN_LIGHT_CHIME, "promptSingleHigh", "Smart green-light ready chime", 8.0, 0.80,
  ),
}


class AnticipateAudioCueMapper:
  """Pure-Python state-transition audio cue mapper with per-cue cooldown debouncing."""

  def __init__(self, *, emit_in_shadow: bool = False) -> None:
    self._emit_in_shadow = bool(emit_in_shadow)
    self._prev_state: AnticipateStateCode = AnticipateStateCode.CLEAR
    self._prev_watchdog: WatchdogMode = WatchdogMode.FULL_10HZ
    self._prev_green_ready: bool = False
    self._prev_weather_shadow_latched: bool = False
    self._last_cue_time: dict[AudioCue, float] = {}
    self._initialized = False

  def reset(self) -> None:
    self._prev_state = AnticipateStateCode.CLEAR
    self._prev_watchdog = WatchdogMode.FULL_10HZ
    self._prev_green_ready = False
    self._prev_weather_shadow_latched = False
    self._last_cue_time.clear()
    self._initialized = False

  @staticmethod
  def cue_spec(cue: AudioCue) -> AudioCueSpec:
    return AUDIO_CUE_SPECS.get(cue, AUDIO_CUE_SPECS[AudioCue.NONE])

  @staticmethod
  def to_audible_alert_name(cue: AudioCue) -> str:
    return AUDIO_CUE_SPECS.get(cue, AUDIO_CUE_SPECS[AudioCue.NONE]).audible_alert

  def _allow_cue(self, cue: AudioCue, now_s: float) -> bool:
    if cue == AudioCue.NONE:
      return False
    spec = self.cue_spec(cue)
    last_t = self._last_cue_time.get(cue)
    if last_t is not None and (now_s - last_t) < spec.min_cooldown_s:
      return False
    self._last_cue_time[cue] = now_s
    return True

  def update(
    self,
    state: AnticipateStateCode | int,
    *,
    watchdog_mode: WatchdogMode | int = WatchdogMode.FULL_10HZ,
    enabled: bool = True,
    shadow_mode: bool = False,
    timestamp_s: float | None = None,
    green_light_ready: bool = False,
    weather_shadow_latched: bool = False,
    audio_cue: AudioCue | int = AudioCue.NONE,
  ) -> AudioCue:
    """Return the AudioCue to emit for this transition, or AudioCue.NONE."""
    if not enabled:
      self.reset()
      return AudioCue.NONE

    now_s = time.monotonic() if timestamp_s is None else float(timestamp_s)
    cur_state = _coerce_state(state)
    cur_watchdog = _coerce_watchdog(watchdog_mode)
    cur_green_ready = bool(green_light_ready)
    cur_snow_latched = bool(weather_shadow_latched)
    cur_explicit_cue = _coerce_audio_cue(audio_cue)

    if not self._initialized:
      self._initialized = True
      prev_state = AnticipateStateCode.CLEAR
      prev_watchdog = WatchdogMode.FULL_10HZ
      prev_green_ready = False
      prev_snow_latched = False
    else:
      prev_state = self._prev_state
      prev_watchdog = self._prev_watchdog
      prev_green_ready = self._prev_green_ready
      prev_snow_latched = self._prev_weather_shadow_latched

    self._prev_state = cur_state
    self._prev_watchdog = cur_watchdog
    self._prev_green_ready = cur_green_ready
    self._prev_weather_shadow_latched = cur_snow_latched

    if shadow_mode and not self._emit_in_shadow:
      return AudioCue.NONE

    candidate = AudioCue.NONE
    # Highest priority: vision watchdog dropped to DISABLED or weather SNOW_SHADOW latched.
    if cur_watchdog == WatchdogMode.DISABLED and prev_watchdog != WatchdogMode.DISABLED:
      candidate = AudioCue.WATCHDOG_DEGRADED
    elif cur_snow_latched and not prev_snow_latched:
      candidate = AudioCue.WATCHDOG_DEGRADED
    elif (cur_green_ready and not prev_green_ready) or cur_explicit_cue == AudioCue.GREEN_LIGHT_CHIME:
      candidate = AudioCue.GREEN_LIGHT_CHIME
    elif cur_state != prev_state:
      if cur_state == AnticipateStateCode.YELLOW_COMMIT:
        candidate = AudioCue.YELLOW_COMMIT_WARN
      elif cur_state == AnticipateStateCode.STOPPED_HOLD:
        candidate = AudioCue.HOLD_CHIME
      elif cur_state == AnticipateStateCode.MAP_PRE_COAST and prev_state in (
        AnticipateStateCode.CLEAR,
        AnticipateStateCode.DRIVER_RELEASED_LATCHOUT,
      ):
        candidate = AudioCue.SOFT_LOCK_TICK
      elif cur_state == AnticipateStateCode.VISION_CONFIRMED_BRAKING and prev_state in (
        AnticipateStateCode.CLEAR,
        AnticipateStateCode.MAP_PRE_COAST,
        AnticipateStateCode.DRIVER_RELEASED_LATCHOUT,
      ):
        candidate = AudioCue.SOFT_LOCK_TICK

    if self._allow_cue(candidate, now_s):
      return candidate
    return AudioCue.NONE

  def update_from_decision(
    self,
    decision: AnticipateDecision | Any,
    timestamp_s: float | None = None,
  ) -> AudioCue:
    snap = _extract_snapshot(decision)
    ts = timestamp_s if timestamp_s is not None else snap.timestamp_s
    return self.update(
      snap.state,
      watchdog_mode=snap.watchdog_mode,
      enabled=snap.enabled,
      shadow_mode=snap.shadow_mode,
      timestamp_s=ts if ts > 0.0 else None,
      green_light_ready=snap.green_light_ready,
      weather_shadow_latched=snap.weather_shadow_latched,
      audio_cue=snap.audio_cue,
    )


@dataclass(frozen=True, slots=True)
class AnticipateSnapshot:
  """Normalized snapshot parsed from either cereal camelCase or Python snake_case."""

  valid: bool = False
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
  a_target_mps2: float = 0.0
  watchdog_mode: WatchdogMode = WatchdogMode.FULL_10HZ
  audio_cue: AudioCue = AudioCue.NONE
  curve_active: bool = False
  curve_v_target_mps: float = -1.0
  timestamp_s: float = 0.0
  weather_tier: WeatherTier = WeatherTier.DRY
  weather_shadow_latched: bool = False
  regen_headroom: float = 1.0
  hv_soc_perc: float = -1.0
  speed_limit_mph: int = 0
  speed_limit_target_mps: float = -1.0
  green_light_ready: bool = False
  queue_looming_active: bool = False
  vision_stale: bool = False
  openpilot_longitudinal: bool = True
  reason: str = ""


@dataclass(frozen=True, slots=True)
class MicroBadge:
  """Compact high-contrast micro-badge pill for the 1.9-inch 300 PPI OLED."""

  kind: str  # "safety_fallback", "daemon_offline", "watchdog_disabled", "watchdog_throttled", "vision_stale", "no_op_long", "go", "snow_shadow", "queue", "wet", "speed_limit", "ambient_shadow", "ambient_active", "tap_feedback"
  text: str
  bg_rgba: tuple[int, int, int, int]
  text_rgba: tuple[int, int, int, int]
  pulse_hz: float = 0.0


@dataclass(frozen=True, slots=True)
class MicroBadgeRect:
  """Pixel rectangle for a rendered micro-badge pill."""

  badge: MicroBadge
  x: float
  y: float
  w: float
  h: float
  font_size: int


@dataclass(frozen=True, slots=True)
class AnticipateVisualState:
  """Pure-Python visual representation rendered by AnticipateIndicatorMici."""

  visible: bool = False
  mode_tag: str = "HIDDEN"
  icon_shape: str = "none"  # "octagon", "circle", "diamond", "speed_limit", "proceed_arrow", "yellow_pass", "curve"
  accent_rgba: tuple[int, int, int, int] = COLOR_AMBER
  card_bg_rgba: tuple[int, int, int, int] = COLOR_CARD_BG
  border_rgba: tuple[int, int, int, int] | None = None
  primary_text: str = ""
  progress_ratio: float = 0.0
  pulse_hz: float = 0.0
  show_shadow_badge: bool = False
  shadow_label: str = "SHADOW"
  distance_m: float = -1.0
  state: AnticipateStateCode = AnticipateStateCode.CLEAR
  show_card: bool = False
  micro_badges: tuple[MicroBadge, ...] = ()


@dataclass(frozen=True, slots=True)
class IndicatorLayout:
  """Exact pixel geometry for the MICI 1.9-inch OLED indicator card."""

  card_x: float
  card_y: float
  card_w: float
  card_h: float
  icon_cx: float
  icon_cy: float
  icon_radius: float
  text_x: float
  text_cy: float
  text_max_w: float
  font_size: int
  bar_x: float
  bar_y: float
  bar_w: float
  bar_h: float
  shadow_pill_x: float
  shadow_pill_y: float
  shadow_pill_w: float
  shadow_pill_h: float
  shadow_font_size: int
  compact: bool


def _normalize_enum_key(name: str) -> str:
  """Normalize snake_case or capnp camelCase enum names to alphanumeric uppercase."""
  return "".join(ch for ch in name if ch.isalnum()).upper()


_STATE_BY_KEY = {_normalize_enum_key(m.name): m for m in AnticipateStateCode}
_STOP_KIND_BY_KEY = {_normalize_enum_key(m.name): m for m in StopKind}
_LIGHT_BY_KEY = {_normalize_enum_key(m.name): m for m in TrafficLightState}
_WATCHDOG_BY_KEY = {_normalize_enum_key(m.name): m for m in WatchdogMode}
_AUDIO_CUE_BY_KEY = {_normalize_enum_key(m.name): m for m in AudioCue}
_WEATHER_TIER_BY_KEY = {_normalize_enum_key(m.name): m for m in WeatherTier}


def _coerce_enum(value: Any, enum_cls: Any, by_key: dict[str, Any], default: Any) -> Any:
  if hasattr(value, "raw"):
    value = value.raw
  try:
    return enum_cls(int(value))
  except (ValueError, TypeError):
    if isinstance(value, str):
      return by_key.get(_normalize_enum_key(value), default)
    return default


def _coerce_state(value: Any) -> AnticipateStateCode:
  return _coerce_enum(value, AnticipateStateCode, _STATE_BY_KEY, AnticipateStateCode.CLEAR)


def _coerce_stop_kind(value: Any) -> StopKind:
  return _coerce_enum(value, StopKind, _STOP_KIND_BY_KEY, StopKind.NONE)


def _coerce_light_state(value: Any) -> TrafficLightState:
  return _coerce_enum(value, TrafficLightState, _LIGHT_BY_KEY, TrafficLightState.UNKNOWN)


def _coerce_watchdog(value: Any) -> WatchdogMode:
  return _coerce_enum(value, WatchdogMode, _WATCHDOG_BY_KEY, WatchdogMode.FULL_10HZ)


def _coerce_audio_cue(value: Any) -> AudioCue:
  return _coerce_enum(value, AudioCue, _AUDIO_CUE_BY_KEY, AudioCue.NONE)


def _coerce_weather_tier(value: Any) -> WeatherTier:
  return _coerce_enum(value, WeatherTier, _WEATHER_TIER_BY_KEY, WeatherTier.DRY)


def _get_field(obj: Any, snake: str, camel: str, default: Any) -> Any:
  if isinstance(obj, dict):
    if snake in obj:
      return obj[snake]
    if camel in obj:
      return obj[camel]
    return default
  if hasattr(obj, snake):
    return getattr(obj, snake)
  if hasattr(obj, camel):
    return getattr(obj, camel)
  return default


def _extract_snapshot(msg: Any) -> AnticipateSnapshot:
  if msg is None:
    return AnticipateSnapshot()
  if isinstance(msg, AnticipateSnapshot):
    return msg
  return AnticipateSnapshot(
    valid=bool(_get_field(msg, "valid", "valid", True)),
    enabled=bool(_get_field(msg, "enabled", "enabled", False)),
    shadow_mode=bool(_get_field(msg, "shadow_mode", "shadowMode", True)),
    actuate=bool(_get_field(msg, "actuate", "actuate", False)),
    state=_coerce_state(_get_field(msg, "state", "state", AnticipateStateCode.CLEAR)),
    stop_kind=_coerce_stop_kind(_get_field(msg, "stop_kind", "stopKind", StopKind.NONE)),
    light_state=_coerce_light_state(_get_field(msg, "light_state", "lightState", TrafficLightState.UNKNOWN)),
    map_dist_m=float(_get_field(msg, "map_dist_m", "mapDistM", -1.0)),
    vision_dist_m=float(_get_field(msg, "vision_dist_m", "visionDistM", -1.0)),
    fused_dist_m=float(_get_field(msg, "fused_dist_m", "fusedDistM", -1.0)),
    confidence=float(_get_field(msg, "confidence", "confidence", 0.0)),
    a_target_mps2=float(_get_field(msg, "a_target_mps2", "aTargetMps2", 0.0)),
    watchdog_mode=_coerce_watchdog(_get_field(msg, "watchdog_mode", "watchdogMode", WatchdogMode.FULL_10HZ)),
    audio_cue=_coerce_audio_cue(_get_field(msg, "audio_cue", "audioCue", AudioCue.NONE)),
    curve_active=bool(_get_field(msg, "curve_active", "curveActive", False)),
    curve_v_target_mps=float(_get_field(msg, "curve_v_target_mps", "curveVTargetMps", -1.0)),
    timestamp_s=float(_get_field(msg, "timestamp_s", "timestampS", 0.0)),
    weather_tier=_coerce_weather_tier(_get_field(msg, "weather_tier", "weatherTier", WeatherTier.DRY)),
    weather_shadow_latched=bool(_get_field(msg, "weather_shadow_latched", "weatherShadowLatched", False)),
    regen_headroom=float(_get_field(msg, "regen_headroom", "regenHeadroom", 1.0)),
    hv_soc_perc=float(_get_field(msg, "hv_soc_perc", "hvSocPerc", -1.0)),
    speed_limit_mph=int(_get_field(msg, "speed_limit_mph", "speedLimitMph", 0) or 0),
    speed_limit_target_mps=float(_get_field(msg, "speed_limit_target_mps", "speedLimitTargetMps", -1.0)),
    green_light_ready=bool(_get_field(msg, "green_light_ready", "greenLightReady", False)),
    queue_looming_active=bool(_get_field(msg, "queue_looming_active", "queueLoomingActive", False)),
    vision_stale=bool(_get_field(msg, "vision_stale", "visionStale", False)),
    openpilot_longitudinal=bool(_get_field(msg, "openpilot_longitudinal", "openpilotLongitudinal", True)),
    reason=str(_get_field(msg, "reason", "reason", "") or ""),
  )


def format_distance_label(distance_m: float, *, metric: bool = True) -> str:
  """Format compact distance string for the 1.9-inch OLED (`145m`, `62m`, or `ft`)."""
  if not math.isfinite(distance_m) or distance_m < 0.0:
    return "--"
  if metric:
    return f"{max(0, round(distance_m))}m"
  feet = max(0, round(distance_m * METERS_TO_FEET))
  return f"{feet}ft"


def format_curve_speed_label(v_target_mps: float, *, metric: bool = True) -> str:
  if not math.isfinite(v_target_mps) or v_target_mps < 0.0:
    return "CRV"
  if metric:
    return f"{max(0, round(v_target_mps * MPS_TO_KPH))}"
  return f"{max(0, round(v_target_mps * MPS_TO_MPH))}"


def _resolve_distance_m(snap: AnticipateSnapshot) -> float:
  for d in (snap.fused_dist_m, snap.vision_dist_m, snap.map_dist_m):
    if math.isfinite(d) and d >= 0.0:
      return d
  return -1.0


def _distance_progress(distance_m: float) -> float:
  if not math.isfinite(distance_m) or distance_m < 0.0:
    return 0.0
  return max(0.0, min(1.0, 1.0 - (distance_m / MAX_PROGRESS_DIST_M)))


def _build_micro_badges(
  snapshot: AnticipateSnapshot,
  *,
  effective_shadow: bool = False,
  exclude_kinds: frozenset[str] = frozenset(),
  max_badges: int = MAX_MICRO_BADGES,
) -> tuple[MicroBadge, ...]:
  """Select up to `max_badges` compact priority-ordered OLED micro-badges (zero clutter)."""
  badges: list[MicroBadge] = []
  if "safety_invariant_trip" in snapshot.reason and "safety_fallback" not in exclude_kinds:
    badges.append(MicroBadge("safety_fallback", "SAFE FB", COLOR_DEAD_BG, COLOR_WHITE, pulse_hz=2.0))
  if snapshot.watchdog_mode == WatchdogMode.DISABLED and "watchdog_disabled" not in exclude_kinds:
    badges.append(MicroBadge("watchdog_disabled", "VIS OFF", COLOR_DEAD_BG, COLOR_WHITE, pulse_hz=1.5))
  elif snapshot.vision_stale and "vision_stale" not in exclude_kinds:
    badges.append(MicroBadge("vision_stale", "VIS STALE", COLOR_DEGRADED_BG, COLOR_DEGRADED_TEXT))
  if (not effective_shadow) and (not snapshot.openpilot_longitudinal) and "no_op_long" not in exclude_kinds:
    badges.append(MicroBadge("no_op_long", "NO LONG", COLOR_DEGRADED_BG, COLOR_DEGRADED_TEXT))
  if snapshot.green_light_ready and "go" not in exclude_kinds:
    badges.append(MicroBadge("go", "GO!", COLOR_GO_BG, COLOR_GO_TEXT, pulse_hz=3.0))
  if (snapshot.weather_shadow_latched or snapshot.weather_tier == WeatherTier.SNOW_SHADOW) and "snow_shadow" not in exclude_kinds:
    badges.append(MicroBadge("snow_shadow", "SNOW SHADOW", COLOR_SNOW_BG, COLOR_SNOW_TEXT))
  if snapshot.watchdog_mode == WatchdogMode.THROTTLED_4HZ and "watchdog_throttled" not in exclude_kinds:
    badges.append(MicroBadge("watchdog_throttled", "WD 4Hz", COLOR_DEGRADED_BG, COLOR_DEGRADED_TEXT))
  if snapshot.queue_looming_active and "queue" not in exclude_kinds:
    badges.append(MicroBadge("queue", "QUEUE", COLOR_QUEUE_BG, COLOR_QUEUE_TEXT))
  if (
    not snapshot.weather_shadow_latched
    and snapshot.weather_tier == WeatherTier.WET
    and "wet" not in exclude_kinds
  ):
    badges.append(MicroBadge("wet", "WET", COLOR_WET_BG, COLOR_WET_TEXT))
  if snapshot.speed_limit_mph > 0 and "speed_limit" not in exclude_kinds:
    badges.append(MicroBadge("speed_limit", f"SL {int(snapshot.speed_limit_mph)}", COLOR_SL_BG, COLOR_SL_TEXT))
  return tuple(badges[:max(0, int(max_badges))])


def _resolve_stop_icon_shape(stop_kind: StopKind) -> str:
  if stop_kind == StopKind.STOP_AHEAD:
    return "diamond"
  if stop_kind == StopKind.SPEED_LIMIT:
    return "speed_limit"
  if stop_kind in OCTAGON_STOP_KINDS:
    return "octagon"
  return "circle"


def compute_indicator_visual(
  snapshot: AnticipateSnapshot,
  *,
  enabled_override: bool | None = None,
  shadow_override: bool | None = None,
  metric: bool = True,
  daemon_alive: bool = True,
  show_ambient_pill: bool = True,
) -> AnticipateVisualState:
  """Pure state -> visual mapping for the comma four 1.9-inch OLED indicator."""
  if enabled_override is False:
    return AnticipateVisualState(visible=False, show_card=False, mode_tag="HIDDEN", state=AnticipateStateCode.CLEAR)

  # Explicit offline warning when feature is enabled but `anticipated` is dead/stale.
  if enabled_override is True and (not daemon_alive or not snapshot.valid):
    dead_badge = MicroBadge("daemon_offline", "ANT DEAD", COLOR_DEAD_BG, COLOR_WHITE, pulse_hz=1.5)
    return AnticipateVisualState(
      visible=True,
      show_card=False,
      mode_tag="DAEMON_OFFLINE",
      icon_shape="none",
      accent_rgba=COLOR_DEAD_BG,
      primary_text="ANT DEAD",
      pulse_hz=1.5,
      show_shadow_badge=False,
      state=AnticipateStateCode.CLEAR,
      micro_badges=(dead_badge,),
    )

  enabled = snapshot.enabled if enabled_override is None else (enabled_override and snapshot.enabled)
  shadow = snapshot.shadow_mode if shadow_override is None else (shadow_override or snapshot.shadow_mode)

  if not enabled or not snapshot.valid:
    return AnticipateVisualState(visible=False, show_card=False, mode_tag="HIDDEN", state=AnticipateStateCode.CLEAR)

  state = snapshot.state
  dist_m = _resolve_distance_m(snapshot)
  effective_shadow = bool(shadow or snapshot.weather_shadow_latched)
  card_bg = COLOR_SHADOW_CARD_BG if effective_shadow else COLOR_CARD_BG
  border_rgba = COLOR_SHADOW_BORDER if effective_shadow else None
  badges = _build_micro_badges(snapshot, effective_shadow=effective_shadow)

  if state == AnticipateStateCode.MAP_PRE_COAST:
    shape = _resolve_stop_icon_shape(snapshot.stop_kind)
    primary = (
      f"SL {int(snapshot.speed_limit_mph)}"
      if snapshot.stop_kind == StopKind.SPEED_LIMIT and snapshot.speed_limit_mph > 0
      else format_distance_label(dist_m, metric=metric)
    )
    exclude = frozenset({"speed_limit"}) if snapshot.stop_kind == StopKind.SPEED_LIMIT else frozenset()
    return AnticipateVisualState(
      visible=True,
      show_card=True,
      mode_tag="MAP_PRE_COAST",
      icon_shape=shape,
      accent_rgba=COLOR_SHADOW_ACCENT if effective_shadow else COLOR_AMBER,
      card_bg_rgba=card_bg,
      border_rgba=border_rgba,
      primary_text=primary,
      progress_ratio=_distance_progress(dist_m) if dist_m >= 0.0 else max(0.15, min(1.0, abs(snapshot.a_target_mps2) / 1.2)),
      pulse_hz=0.0,
      show_shadow_badge=effective_shadow,
      distance_m=dist_m,
      state=state,
      micro_badges=_build_micro_badges(snapshot, effective_shadow=effective_shadow, exclude_kinds=exclude),
    )

  if state == AnticipateStateCode.VISION_CONFIRMED_BRAKING:
    shape = _resolve_stop_icon_shape(snapshot.stop_kind)
    return AnticipateVisualState(
      visible=True,
      show_card=True,
      mode_tag="VISION_CONFIRMED_BRAKING",
      icon_shape=shape,
      accent_rgba=COLOR_SHADOW_ACCENT if effective_shadow else COLOR_RED,
      card_bg_rgba=card_bg,
      border_rgba=border_rgba,
      primary_text=format_distance_label(dist_m, metric=metric),
      progress_ratio=_distance_progress(dist_m),
      pulse_hz=0.0,
      show_shadow_badge=effective_shadow,
      distance_m=dist_m,
      state=state,
      micro_badges=badges,
    )

  if state == AnticipateStateCode.STOPPED_HOLD:
    if snapshot.green_light_ready:
      return AnticipateVisualState(
        visible=True,
        show_card=True,
        mode_tag="GREEN_LIGHT_READY",
        icon_shape="proceed_arrow",
        accent_rgba=COLOR_SHADOW_ACCENT if effective_shadow else COLOR_GREEN,
        card_bg_rgba=card_bg,
        border_rgba=border_rgba,
        primary_text="GO!",
        progress_ratio=1.0,
        pulse_hz=2.0 if effective_shadow else 3.0,
        show_shadow_badge=effective_shadow,
        distance_m=0.0,
        state=state,
        micro_badges=_build_micro_badges(snapshot, effective_shadow=effective_shadow, exclude_kinds=frozenset({"go"})),
      )
    # In Shadow Mode, NEVER flash "GO / RES" because Shadow is NOT holding the truck's brakes.
    if effective_shadow:
      return AnticipateVisualState(
        visible=True,
        show_card=True,
        mode_tag="STOPPED_HOLD",
        icon_shape="proceed_arrow",
        accent_rgba=COLOR_SHADOW_ACCENT,
        card_bg_rgba=card_bg,
        border_rgba=border_rgba,
        primary_text="HOLD",
        progress_ratio=1.0,
        pulse_hz=0.0,
        show_shadow_badge=True,
        distance_m=0.0,
        state=state,
        micro_badges=badges,
      )
    return AnticipateVisualState(
      visible=True,
      show_card=True,
      mode_tag="STOPPED_HOLD",
      icon_shape="proceed_arrow",
      accent_rgba=COLOR_GREEN,
      card_bg_rgba=card_bg,
      border_rgba=border_rgba,
      primary_text="GO / RES",
      progress_ratio=1.0,
      pulse_hz=1.6,
      show_shadow_badge=False,
      distance_m=0.0,
      state=state,
      micro_badges=badges,
    )

  if state == AnticipateStateCode.YELLOW_COMMIT:
    return AnticipateVisualState(
      visible=True,
      show_card=True,
      mode_tag="YELLOW_COMMIT",
      icon_shape="yellow_pass",
      accent_rgba=COLOR_SHADOW_ACCENT if effective_shadow else COLOR_YELLOW_FLASH,
      card_bg_rgba=card_bg,
      border_rgba=border_rgba,
      primary_text="YEL" if effective_shadow else "PASS",
      progress_ratio=1.0,
      pulse_hz=0.0 if effective_shadow else 4.0,
      show_shadow_badge=effective_shadow,
      distance_m=dist_m,
      state=state,
      micro_badges=badges,
    )

  # Optional compact curve-regen indicator when road is CLEAR of stops/signals
  if state == AnticipateStateCode.CLEAR and snapshot.curve_active:
    return AnticipateVisualState(
      visible=True,
      show_card=True,
      mode_tag="CURVE_REGEN",
      icon_shape="curve",
      accent_rgba=COLOR_SHADOW_ACCENT if effective_shadow else COLOR_TEAL,
      card_bg_rgba=card_bg,
      border_rgba=border_rgba,
      primary_text=format_curve_speed_label(snapshot.curve_v_target_mps, metric=metric),
      progress_ratio=max(0.15, min(1.0, abs(snapshot.a_target_mps2) / 1.5)),
      pulse_hz=0.0,
      show_shadow_badge=effective_shadow,
      distance_m=-1.0,
      state=state,
      micro_badges=badges,
    )

  # Surface compact v2/health micro-badges cleanly without an empty card
  if badges:
    top = badges[0]
    return AnticipateVisualState(
      visible=True,
      show_card=False,
      mode_tag="MICRO_BADGES",
      icon_shape="none",
      accent_rgba=top.bg_rgba,
      primary_text=top.text,
      progress_ratio=0.0,
      pulse_hz=top.pulse_hz,
      show_shadow_badge=False,
      distance_m=-1.0,
      state=state,
      micro_badges=badges,
    )

  # Ambient mode pill in CLEAR so driver always knows ACT vs SHD and has a 1-tap pause target
  if show_ambient_pill and state == AnticipateStateCode.CLEAR:
    if effective_shadow:
      amb = MicroBadge("ambient_shadow", "SHD", COLOR_SHADOW_BG, COLOR_SHADOW_TEXT)
      return AnticipateVisualState(
        visible=True,
        show_card=False,
        mode_tag="AMBIENT_SHADOW",
        icon_shape="none",
        accent_rgba=COLOR_SHADOW_BG,
        primary_text="SHD",
        show_shadow_badge=False,
        state=state,
        micro_badges=(amb,),
      )
    amb = MicroBadge("ambient_active", "ACT", COLOR_ACTIVE_AMBIENT_BG, COLOR_WHITE)
    return AnticipateVisualState(
      visible=True,
      show_card=False,
      mode_tag="AMBIENT_ACTIVE",
      icon_shape="none",
      accent_rgba=COLOR_ACTIVE_AMBIENT_BG,
      primary_text="ACT",
      show_shadow_badge=False,
      state=state,
      micro_badges=(amb,),
    )

  # DRIVER_RELEASED_LATCHOUT (without higher-priority badges) stays hidden
  return AnticipateVisualState(visible=False, show_card=False, mode_tag="HIDDEN", state=state)


def compute_micro_badge_rects(
  layout: IndicatorLayout,
  badges: tuple[MicroBadge, ...],
  *,
  show_card: bool,
) -> tuple[MicroBadgeRect, ...]:
  """Right-align up to 2 legible (>=15px) micro-badges clear of MiciComplication (y < 110)."""
  if not badges:
    return ()
  font_size = 15 if layout.compact else 16
  pill_h = 20.0 if layout.compact else 22.0
  pad_x = 7.0 if layout.compact else 8.0
  gap = 5.0
  y = (layout.card_y + layout.card_h + 4.0) if show_card else layout.card_y
  right_edge = layout.card_x + layout.card_w

  rects: list[MicroBadgeRect] = []
  cursor_right = right_edge
  for badge in badges:
    est_text_w = max(24.0, len(badge.text) * font_size * 0.58)
    pill_w = round(est_text_w + pad_x * 2.0, 1)
    x = round(cursor_right - pill_w, 1)
    rects.append(MicroBadgeRect(badge=badge, x=x, y=y, w=pill_w, h=pill_h, font_size=font_size))
    cursor_right = x - gap
  return tuple(rects)


def compute_indicator_layout(
  rect_x: float,
  rect_y: float,
  rect_w: float,
  rect_h: float,
  *,
  primary_text: str = "",
) -> IndicatorLayout:
  """Compute top-right MICI OLED layout clear of 25px rounded border and MiciComplication (y >= 114)."""
  compact = rect_w < 340.0
  margin_right = 20.0 if compact else 28.0
  margin_top = 16.0 if compact else 18.0
  card_w = min(124.0, max(92.0, rect_w - 36.0)) if compact else 136.0
  card_h = min(58.0, max(52.0, rect_h - 32.0)) if compact else 64.0

  card_x = rect_x + max(4.0, rect_w - card_w - margin_right)
  card_y = rect_y + margin_top

  bar_h = 5.0
  bar_pad_x = 10.0
  bar_x = card_x + bar_pad_x
  bar_y = card_y + card_h - bar_h - 5.0
  bar_w = max(20.0, card_w - bar_pad_x * 2.0)

  body_h = bar_y - card_y
  icon_radius = 13.0 if compact else 15.0
  icon_cx = card_x + 8.0 + icon_radius
  icon_cy = card_y + body_h * 0.52

  text_x = icon_cx + icon_radius + 7.0
  text_max_w = max(24.0, (card_x + card_w - 6.0) - text_x)
  text_cy = card_y + body_h * 0.68

  if len(primary_text) >= 6:
    font_size = 17 if compact else 19
  elif len(primary_text) >= 5:
    font_size = 19 if compact else 22
  else:
    font_size = 22 if compact else 25

  shadow_pill_w = 42.0 if compact else 60.0
  shadow_pill_h = 18.0
  shadow_pill_x = card_x + card_w - shadow_pill_w - 4.0
  shadow_pill_y = card_y + 3.0

  return IndicatorLayout(
    card_x=card_x,
    card_y=card_y,
    card_w=card_w,
    card_h=card_h,
    icon_cx=icon_cx,
    icon_cy=icon_cy,
    icon_radius=icon_radius,
    text_x=text_x,
    text_cy=text_cy,
    text_max_w=text_max_w,
    font_size=font_size,
    bar_x=bar_x,
    bar_y=bar_y,
    bar_w=bar_w,
    bar_h=bar_h,
    shadow_pill_x=shadow_pill_x,
    shadow_pill_y=shadow_pill_y,
    shadow_pill_w=shadow_pill_w,
    shadow_pill_h=shadow_pill_h,
    shadow_font_size=15,
    compact=compact,
  )


def _pulse_alpha(base_alpha: int, pulse_hz: float, now_s: float) -> int:
  if pulse_hz <= 0.0:
    return base_alpha
  wave = 0.55 + 0.45 * math.sin(2.0 * math.pi * pulse_hz * now_s)
  return max(40, min(255, round(base_alpha * wave)))


def _rl_color(rgba: tuple[int, int, int, int], alpha_override: int | None = None):
  r, g, b, a = rgba
  return rl.Color(r, g, b, a if alpha_override is None else alpha_override)


class AnticipateIndicatorMici(Widget):
  """Ultra-glanceable 1.9-inch OLED onroad widget with 1-tap kill/pause for Maverick Anticipate."""

  def __init__(self, params: Any = None, param_refresh_frames: int = PARAM_REFRESH_FRAMES):
    super().__init__()
    self._bp_params = params if params is not None else (Params() if Params is not None else None)
    self._param_refresh_frames = max(1, int(param_refresh_frames))
    self._param_counter = 0
    self._anticipate_enabled = False
    self._shadow_mode_param = True
    self._override_snapshot: AnticipateSnapshot | None = None
    self._snapshot = AnticipateSnapshot()
    self._visual = AnticipateVisualState()
    self._audio_mapper = AnticipateAudioCueMapper()
    self._last_audio_cue: AudioCue = AudioCue.NONE
    self._indicator_hit_rect: tuple[float, float, float, float] | None = None
    self._tap_feedback_text: str = ""
    self._tap_feedback_until: float = 0.0
    self._font_bold = gui_app.font(FontWeight.BOLD) if gui_app is not None and FontWeight is not None else None
    self._font_semi_bold = gui_app.font(FontWeight.SEMI_BOLD) if gui_app is not None and FontWeight is not None else None
    self._read_params()

  @property
  def visual_state(self) -> AnticipateVisualState:
    return self._visual

  @property
  def last_audio_cue(self) -> AudioCue:
    return self._last_audio_cue

  @property
  def hit_rect(self) -> tuple[float, float, float, float] | None:
    return self._indicator_hit_rect

  def clear_hit_rect(self) -> None:
    self._indicator_hit_rect = None

  def check_tap(self, mouse_pos: Any) -> bool:
    """Return True if `mouse_pos` lands inside the active indicator tap target."""
    if self._indicator_hit_rect is None or mouse_pos is None:
      return False
    hx, hy, hw, hh = self._indicator_hit_rect
    if hw <= 0.0 or hh <= 0.0:
      return False
    px = float(getattr(mouse_pos, "x", mouse_pos[0] if isinstance(mouse_pos, (tuple, list)) else -1.0))
    py = float(getattr(mouse_pos, "y", mouse_pos[1] if isinstance(mouse_pos, (tuple, list)) else -1.0))
    return hx <= px <= (hx + hw) and hy <= py <= (hy + hh)

  def handle_tap(self, *, now_s: float | None = None) -> str:
    """1-tap safety escape hatch: Active -> force Shadow; Shadow -> pause/disable Anticipate."""
    if not self._anticipate_enabled or self._bp_params is None:
      return ""
    ts = time.monotonic() if now_s is None else float(now_s)
    if not self._shadow_mode_param:
      self._shadow_mode_param = True
      try:
        self._bp_params.put_bool("AnticipateShadowMode", True, block=False)
      except TypeError:
        self._bp_params.put_bool("AnticipateShadowMode", True)
      self._tap_feedback_text = "-> SHADOW"
      self._tap_feedback_until = ts + TAP_FEEDBACK_DURATION_S
      return "forced_shadow"

    self._anticipate_enabled = False
    try:
      self._bp_params.put_bool("AnticipateEnabled", False, block=False)
    except TypeError:
      self._bp_params.put_bool("AnticipateEnabled", False)
    self._tap_feedback_text = "ANT PAUSED"
    self._tap_feedback_until = ts + TAP_FEEDBACK_DURATION_S
    return "paused"

  def set_decision(self, decision: AnticipateDecision | Any | None, *, metric: bool = True) -> AnticipateVisualState:
    """Inject a decision directly (useful for unit tests, replay, or frame rendering tests)."""
    if decision is None:
      self._override_snapshot = None
      self._snapshot = AnticipateSnapshot()
      self._visual = AnticipateVisualState(visible=False)
      self._indicator_hit_rect = None
      return self._visual
    snap = _extract_snapshot(decision)
    self._override_snapshot = snap
    self._snapshot = snap
    self._visual = compute_indicator_visual(
      snap,
      enabled_override=None,
      shadow_override=None,
      metric=metric,
    )
    self._last_audio_cue = self._audio_mapper.update(
      snap.state,
      watchdog_mode=snap.watchdog_mode,
      enabled=snap.enabled,
      shadow_mode=snap.shadow_mode,
      timestamp_s=snap.timestamp_s if snap.timestamp_s > 0.0 else None,
      green_light_ready=snap.green_light_ready,
      weather_shadow_latched=snap.weather_shadow_latched,
      audio_cue=snap.audio_cue,
    )
    return self._visual

  def _read_params(self) -> None:
    if self._bp_params is None:
      return
    try:
      self._anticipate_enabled = bool(self._bp_params.get_bool("AnticipateEnabled"))
      self._shadow_mode_param = bool(self._bp_params.get_bool("AnticipateShadowMode"))
    except Exception:
      self._anticipate_enabled = False
      self._shadow_mode_param = True

  def _read_cereal_snapshot(self, now_s: float) -> tuple[AnticipateSnapshot, bool]:
    """Return `(snapshot, daemon_alive)` from `ui_state.sm`."""
    if ui_state is None or getattr(ui_state, "sm", None) is None:
      return AnticipateSnapshot(), False
    sm = ui_state.sm
    started_time = float(getattr(ui_state, "started_time", 0.0) or 0.0)
    in_startup_grace = started_time > 0.0 and (now_s - started_time) < DAEMON_STARTUP_GRACE_S
    try:
      if "anticipateState" not in sm.recv_frame:
        return AnticipateSnapshot(), in_startup_grace
      if sm.recv_frame["anticipateState"] < ui_state.started_frame:
        return AnticipateSnapshot(), in_startup_grace
      if "anticipateState" in sm.alive and not sm.alive["anticipateState"]:
        return AnticipateSnapshot(), False
      recv_time = getattr(sm, "recv_time", None)
      if isinstance(recv_time, dict) and "anticipateState" in recv_time:
        rt = float(recv_time["anticipateState"])
        if rt > 0.0 and (now_s - rt) > DAEMON_STALE_TIMEOUT_S:
          return AnticipateSnapshot(), False
      return _extract_snapshot(sm["anticipateState"]), True
    except (KeyError, AttributeError, TypeError):
      return AnticipateSnapshot(), False

  def _update_state(self) -> None:
    now_s = time.monotonic()
    self._param_counter += 1
    if self._param_counter >= self._param_refresh_frames:
      self._param_counter = 0
      self._read_params()

    if self._tap_feedback_text and now_s < self._tap_feedback_until:
      toast = MicroBadge("tap_feedback", self._tap_feedback_text, COLOR_TOAST_BG, COLOR_WHITE)
      self._visual = AnticipateVisualState(
        visible=True,
        show_card=False,
        mode_tag="TAP_FEEDBACK",
        accent_rgba=COLOR_TOAST_BG,
        primary_text=self._tap_feedback_text,
        micro_badges=(toast,),
      )
      return
    self._tap_feedback_text = ""

    if self._override_snapshot is not None:
      snap = self._override_snapshot
      enabled_override = None
      shadow_override = None
      daemon_alive = True
    else:
      if not self._anticipate_enabled:
        self._snapshot = AnticipateSnapshot()
        self._visual = AnticipateVisualState(visible=False)
        self._indicator_hit_rect = None
        self._last_audio_cue = self._audio_mapper.update(
          AnticipateStateCode.CLEAR, enabled=False,
        )
        return
      snap, daemon_alive = self._read_cereal_snapshot(now_s)
      enabled_override = self._anticipate_enabled
      shadow_override = self._shadow_mode_param

    metric = bool(getattr(ui_state, "is_metric", True)) if ui_state is not None else True
    self._snapshot = snap
    self._visual = compute_indicator_visual(
      snap,
      enabled_override=enabled_override,
      shadow_override=shadow_override,
      metric=metric,
      daemon_alive=daemon_alive,
    )
    effective_enabled = snap.enabled if enabled_override is None else (enabled_override and snap.enabled)
    effective_shadow = snap.shadow_mode if shadow_override is None else (shadow_override or snap.shadow_mode)
    self._last_audio_cue = self._audio_mapper.update(
      snap.state,
      watchdog_mode=snap.watchdog_mode,
      enabled=effective_enabled,
      shadow_mode=effective_shadow,
      timestamp_s=snap.timestamp_s if snap.timestamp_s > 0.0 else None,
      green_light_ready=snap.green_light_ready,
      weather_shadow_latched=snap.weather_shadow_latched,
      audio_cue=snap.audio_cue,
    )

  def _draw_icon(self, layout: IndicatorLayout, visual: AnticipateVisualState, accent_alpha: int) -> None:
    cx, cy, r = layout.icon_cx, layout.icon_cy, layout.icon_radius
    accent = _rl_color(visual.accent_rgba, accent_alpha)
    white = _rl_color(COLOR_WHITE, accent_alpha)

    if visual.icon_shape == "octagon":
      # 8-sided stop sign octagon (rotated 22.5 deg so top/bottom edges are horizontal)
      rl.draw_poly(rl.Vector2(cx, cy), 8, r, 22.5, accent)
      rl.draw_poly_lines_ex(rl.Vector2(cx, cy), 8, r - 1.5, 22.5, 2.0, white)
    elif visual.icon_shape == "diamond":
      # US MUTCD W3-1 STOP AHEAD warning diamond
      rl.draw_poly(rl.Vector2(cx, cy), 4, r, 45.0, accent)
      dark = _rl_color(COLOR_DARK, accent_alpha)
      rl.draw_poly_lines_ex(rl.Vector2(cx, cy), 4, r - 1.5, 45.0, 2.0, dark)
      inner_col = COLOR_SHADOW_BG if visual.show_shadow_badge else COLOR_RED
      rl.draw_poly(rl.Vector2(cx, cy), 8, r * 0.42, 22.5, _rl_color(inner_col, accent_alpha))
    elif visual.icon_shape == "speed_limit":
      # Compact US MUTCD white/black speed limit plate
      plate = rl.Rectangle(cx - r * 0.85, cy - r * 0.95, r * 1.7, r * 1.9)
      rl.draw_rectangle_rounded(plate, 0.22, 4, _rl_color(COLOR_SL_BG, accent_alpha))
      rl.draw_rectangle_rounded_lines_ex(plate, 0.22, 4, 2.0, _rl_color(COLOR_SL_TEXT, accent_alpha))
    elif visual.icon_shape == "circle":
      rl.draw_circle(int(cx), int(cy), r, accent)
      rl.draw_circle_lines(int(cx), int(cy), r, white)
    elif visual.icon_shape == "proceed_arrow":
      rl.draw_circle(int(cx), int(cy), r, accent)
      # Crisp white proceed triangle pointing right
      v1 = rl.Vector2(cx - r * 0.32, cy - r * 0.45)
      v2 = rl.Vector2(cx - r * 0.32, cy + r * 0.45)
      v3 = rl.Vector2(cx + r * 0.48, cy)
      rl.draw_triangle(v1, v2, v3, white)
    elif visual.icon_shape == "yellow_pass":
      badge_rect = rl.Rectangle(cx - r, cy - r * 0.85, r * 2.0, r * 1.7)
      rl.draw_rectangle_rounded(badge_rect, 0.35, 6, accent)
      dark = _rl_color(COLOR_DARK, accent_alpha)
      rl.draw_line_ex(rl.Vector2(cx, cy - r * 0.48), rl.Vector2(cx, cy + r * 0.12), 4.0, dark)
      rl.draw_circle(int(cx), int(cy + r * 0.42), 2.5, dark)
    elif visual.icon_shape == "curve":
      rl.draw_circle(int(cx), int(cy), r, accent)
      rl.draw_line_ex(rl.Vector2(cx - r * 0.35, cy + r * 0.45), rl.Vector2(cx - r * 0.10, cy - r * 0.10), 3.0, white)
      rl.draw_line_ex(rl.Vector2(cx - r * 0.10, cy - r * 0.10), rl.Vector2(cx + r * 0.38, cy - r * 0.40), 3.0, white)

  def _draw_micro_badges(
    self,
    layout: IndicatorLayout,
    visual: AnticipateVisualState,
    now_s: float,
  ) -> tuple[MicroBadgeRect, ...]:
    if not visual.micro_badges:
      return ()
    badge_rects = compute_micro_badge_rects(layout, visual.micro_badges, show_card=visual.show_card)
    font = self._font_semi_bold or self._font_bold
    for brect in badge_rects:
      badge = brect.badge
      bg_alpha = _pulse_alpha(badge.bg_rgba[3], badge.pulse_hz, now_s)
      pill_rect = rl.Rectangle(brect.x, brect.y, brect.w, brect.h)
      rl.draw_rectangle_rounded(pill_rect, 0.45, 4, _rl_color(badge.bg_rgba, bg_alpha))
      if font is not None:
        dims = measure_text_cached(font, badge.text, brect.font_size)
        tx = brect.x + (brect.w - dims.x) * 0.5
        ty = brect.y + (brect.h - dims.y) * 0.5
        rl.draw_text_ex(font, badge.text, rl.Vector2(tx, ty), brect.font_size, 0, _rl_color(badge.text_rgba))
    return badge_rects

  def _update_hit_rect(
    self,
    layout: IndicatorLayout,
    visual: AnticipateVisualState,
    badge_rects: tuple[MicroBadgeRect, ...],
  ) -> None:
    if not visual.visible:
      self._indicator_hit_rect = None
      return
    xs: list[float] = []
    ys: list[float] = []
    x2s: list[float] = []
    y2s: list[float] = []
    if visual.show_card:
      xs.append(layout.card_x)
      ys.append(layout.card_y)
      x2s.append(layout.card_x + layout.card_w)
      y2s.append(layout.card_y + layout.card_h)
    for br in badge_rects:
      xs.append(br.x)
      ys.append(br.y)
      x2s.append(br.x + br.w)
      y2s.append(br.y + br.h)
    if not xs:
      self._indicator_hit_rect = None
      return
    min_x, min_y = min(xs), min(ys)
    max_x, max_y = max(x2s), max(y2s)
    w = max(MIN_TAP_TARGET_W, max_x - min_x + 12.0)
    h = max(MIN_TAP_TARGET_H, max_y - min_y + 12.0)
    self._indicator_hit_rect = (max_x + 6.0 - w, max(0.0, min_y - 6.0), w, h)

  def _render(self, rect: rl.Rectangle) -> None:
    """Render the glanceable indicator card & micro-badges (ZERO param/file/USB reads)."""
    visual = self._visual
    if not visual.visible or rl is None:
      self._indicator_hit_rect = None
      return

    layout = compute_indicator_layout(
      float(rect.x),
      float(rect.y),
      float(rect.width),
      float(rect.height),
      primary_text=visual.primary_text,
    )
    now_s = float(rl.get_time()) if hasattr(rl, "get_time") else time.monotonic()

    if visual.show_card:
      accent_alpha = _pulse_alpha(visual.accent_rgba[3], visual.pulse_hz, now_s)
      border_col = visual.border_rgba if visual.border_rgba is not None else visual.accent_rgba

      card_rect = rl.Rectangle(layout.card_x, layout.card_y, layout.card_w, layout.card_h)
      rl.draw_rectangle_rounded(card_rect, 0.28, 8, _rl_color(visual.card_bg_rgba))
      rl.draw_rectangle_rounded_lines_ex(card_rect, 0.28, 8, 2.5, _rl_color(border_col, min(235, accent_alpha)))

      self._draw_icon(layout, visual, accent_alpha)

      if self._font_bold is not None and visual.primary_text:
        text_dims = measure_text_cached(self._font_bold, visual.primary_text, layout.font_size)
        tx = layout.text_x + max(0.0, (layout.text_max_w - text_dims.x) * 0.5)
        ty = layout.text_cy - text_dims.y * 0.5
        text_color = _rl_color(COLOR_WHITE, accent_alpha if visual.pulse_hz > 0.0 else 245)
        rl.draw_text_ex(self._font_bold, visual.primary_text, rl.Vector2(tx, ty), layout.font_size, 0, text_color)

      # Compact distance / progress bar along the bottom edge of the card
      track_rect = rl.Rectangle(layout.bar_x, layout.bar_y, layout.bar_w, layout.bar_h)
      rl.draw_rectangle_rounded(track_rect, 0.5, 4, _rl_color(COLOR_BAR_TRACK))
      fill_w = layout.bar_w * max(0.0, min(1.0, visual.progress_ratio))
      if fill_w >= 2.0:
        fill_rect = rl.Rectangle(layout.bar_x, layout.bar_y, fill_w, layout.bar_h)
        rl.draw_rectangle_rounded(fill_rect, 0.5, 4, _rl_color(visual.accent_rgba, accent_alpha))

      # Prominent `SHADOW` (or compact `SHD`) pill in top-right corner when Shadow Mode is active
      if visual.show_shadow_badge:
        pill_label = "SHD" if layout.compact else visual.shadow_label
        pill_rect = rl.Rectangle(
          layout.shadow_pill_x,
          layout.shadow_pill_y,
          layout.shadow_pill_w,
          layout.shadow_pill_h,
        )
        rl.draw_rectangle_rounded(pill_rect, 0.45, 4, _rl_color(COLOR_SHADOW_BG))
        if self._font_semi_bold is not None:
          shd_dims = measure_text_cached(self._font_semi_bold, pill_label, layout.shadow_font_size)
          sx = layout.shadow_pill_x + (layout.shadow_pill_w - shd_dims.x) * 0.5
          sy = layout.shadow_pill_y + (layout.shadow_pill_h - shd_dims.y) * 0.5
          rl.draw_text_ex(
            self._font_semi_bold,
            pill_label,
            rl.Vector2(sx, sy),
            layout.shadow_font_size,
            0,
            _rl_color(COLOR_SHADOW_TEXT),
          )

    badge_rects = self._draw_micro_badges(layout, visual, now_s)
    self._update_hit_rect(layout, visual, badge_rects)
