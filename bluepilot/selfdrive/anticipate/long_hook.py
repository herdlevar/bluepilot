"""Minimal, safety-hardened longitudinal_planner adapter for Maverick Anticipate.

Designed to be called from a 6-line `# BluePilot:` hook inside
`openpilot/selfdrive/controls/lib/longitudinal_planner.py`.

Safety invariants enforced on every 20 Hz planner tick:
1. Bit-for-bit pass-through when disabled, in Shadow Mode, stale/invalid,
   `not CP.openpilotLongitudinalControl`, `experimentalMode` active, or
   `carState.gasPressed` is True.
2. Real radar/vision leads (`leadOne`) and SCC curves ALWAYS retain top safety
   priority: `final_a = min(output_a_target, a_virtual_stop)`.
3. Anticipate NEVER commands positive acceleration (`a_virtual <= 0.0`).
4. Map-only `MAP_PRE_COAST` is hard-capped at `-0.75 m/s^2` (`-0.65 m/s^2` for
   `STOP_AHEAD`, `-1.00 m/s^2` for distant stopped-queue looming, `-1.20 m/s^2`
   for speed-limit early-regen transitions).
5. `YELLOW_COMMIT`, `DRIVER_RELEASED_LATCHOUT`, and `weatherShadowLatched`
   ALWAYS pass through unchanged.
"""

from __future__ import annotations

import math
import time
from typing import Any

from .safety_watchdog import MAX_STALE_AGE_S, SafetyInvariantWatchdog
from .types import AnticipateDecision, AnticipateStateCode, StopKind

_MAP_ONLY_HARD_CAP_MPS2 = -0.75
_STOP_AHEAD_CAP_MPS2 = -0.65
_STOPPED_VEHICLE_CAP_MPS2 = -1.00
_SPEED_LIMIT_REGEN_CAP_MPS2 = -1.20
_CURVE_REGEN_HARD_CAP_MPS2 = -2.60

_LONG_HOOK_WATCHDOG = SafetyInvariantWatchdog(max_stale_age_s=MAX_STALE_AGE_S)


def get_long_hook_safety_watchdog() -> SafetyInvariantWatchdog:
  """Return the shared 20 Hz longitudinal-hook safety-invariant watchdog."""
  return _LONG_HOOK_WATCHDOG


def _read_attr(obj: Any, camel: str, snake: str, default: Any = None) -> Any:
  if hasattr(obj, camel):
    return getattr(obj, camel)
  if hasattr(obj, snake):
    return getattr(obj, snake)
  return default


def _parse_int_enum(raw: Any, enum_cls: Any, default: Any) -> Any:
  if isinstance(raw, enum_cls):
    return raw
  if hasattr(raw, "raw"):
    raw = raw.raw
  try:
    return enum_cls(int(raw))
  except (ValueError, TypeError):
    if isinstance(raw, str):
      key = raw.strip().upper()
      if key in enum_cls.__members__:
        return enum_cls[key]
    return default


def _sm_has_service(sm: Any, service: str) -> bool:
  if sm is None:
    return False
  data = getattr(sm, "data", None)
  if isinstance(data, dict):
    return service in data
  try:
    _ = sm[service]
    return True
  except (KeyError, IndexError, TypeError):
    return False


def _sm_service_healthy(sm: Any, service: str) -> bool:
  alive_map = getattr(sm, "alive", None)
  if isinstance(alive_map, dict) and service in alive_map and not alive_map[service]:
    return False
  valid_map = getattr(sm, "valid", None)
  if isinstance(valid_map, dict) and service in valid_map and not valid_map[service]:
    return False
  return True


def combine_anticipate_decision(
  decision_msg: Any,
  v_ego: float,
  output_a_target: float,
  output_should_stop: bool,
  accel_min: float = -3.5,
  accel_max: float = 2.0,
  *,
  gas_pressed: bool = False,
  brake_pressed: bool = False,
  openpilot_longitudinal: bool = True,
  experimental_mode: bool = False,
  allow_in_experimental_mode: bool = False,
  msg_age_s: float | None = None,
  require_msg_age: bool = False,
  safety_watchdog: SafetyInvariantWatchdog | None = None,
  now_s: float = 0.0,
) -> tuple[float, bool]:
  """Combine an `anticipateState` capnp message or `AnticipateDecision` with ACC output.

  Returns `(final_a_target, final_should_stop)`. When inactive, stale, gated off,
  or if any runtime safety invariant trips, returns `(output_a_target, output_should_stop)` unchanged.
  """
  wd = safety_watchdog if safety_watchdog is not None else _LONG_HOOK_WATCHDOG
  stale_or_missing = (
    (msg_age_s is None and require_msg_age)
    or (msg_age_s is not None and (not math.isfinite(msg_age_s) or msg_age_s < 0.0 or msg_age_s > wd.max_stale_age_s))
  )
  if stale_or_missing:
    safe_a, safe_stop, _ = wd.check_long_hook_output(
      output_a_target=output_a_target,
      output_should_stop=output_should_stop,
      final_a=output_a_target,
      final_should_stop=output_should_stop,
      gas_pressed=gas_pressed,
      brake_pressed=brake_pressed,
      shadow_or_latched=False,
      msg_age_s=msg_age_s,
      require_msg_age=require_msg_age,
      now_s=now_s,
    )
    return safe_a, safe_stop

  if not openpilot_longitudinal or decision_msg is None or gas_pressed or brake_pressed:
    return output_a_target, output_should_stop
  if experimental_mode and not allow_in_experimental_mode:
    return output_a_target, output_should_stop

  valid = bool(_read_attr(decision_msg, "valid", "valid", False))
  enabled = bool(_read_attr(decision_msg, "enabled", "enabled", False))
  shadow_mode = bool(_read_attr(decision_msg, "shadowMode", "shadow_mode", True))
  weather_shadow_latched = bool(_read_attr(decision_msg, "weatherShadowLatched", "weather_shadow_latched", False))
  actuate = bool(_read_attr(decision_msg, "actuate", "actuate", False))

  if not valid or not enabled or shadow_mode or weather_shadow_latched or not actuate:
    return output_a_target, output_should_stop

  raw_state = _read_attr(decision_msg, "state", "state", int(AnticipateStateCode.CLEAR))
  state = _parse_int_enum(raw_state, AnticipateStateCode, None)
  if state is None:
    return output_a_target, output_should_stop

  curve_active = bool(_read_attr(decision_msg, "curveActive", "curve_active", False))
  raw_kind = _read_attr(decision_msg, "stopKind", "stop_kind", int(StopKind.NONE))
  stop_kind = _parse_int_enum(raw_kind, StopKind, StopKind.NONE)
  sl_target_mps = float(_read_attr(decision_msg, "speedLimitTargetMps", "speed_limit_target_mps", -1.0))
  sl_regen_active = bool(_read_attr(decision_msg, "slRegenActive", "sl_regen_active", False))
  speed_limit_active = sl_regen_active or (
    stop_kind == StopKind.SPEED_LIMIT
    and math.isfinite(sl_target_mps)
    and sl_target_mps > 0.0
  )

  # Never actuate during yellow commit, driver latchout, or clear without active curve/speed-limit regen
  if state in (AnticipateStateCode.YELLOW_COMMIT, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT):
    return output_a_target, output_should_stop
  if state == AnticipateStateCode.CLEAR and not curve_active and not speed_limit_active:
    return output_a_target, output_should_stop

  a_virtual = float(_read_attr(decision_msg, "aTargetMps2", "a_target_mps2", 0.0))
  if not math.isfinite(a_virtual):
    return output_a_target, output_should_stop

  # Anticipate can only decelerate (never accelerate past ACC/cruise)
  a_virtual = min(a_virtual, 0.0)

  # Belt-and-suspenders deceleration floor per state & stop_kind (aligned with SafetyInvariantWatchdog)
  if state == AnticipateStateCode.MAP_PRE_COAST:
    if curve_active:
      floor = _CURVE_REGEN_HARD_CAP_MPS2
    elif stop_kind == StopKind.STOP_AHEAD:
      floor = _STOP_AHEAD_CAP_MPS2
    elif stop_kind == StopKind.STOPPED_VEHICLE:
      floor = _STOPPED_VEHICLE_CAP_MPS2
    elif stop_kind == StopKind.SPEED_LIMIT or sl_regen_active:
      floor = _SPEED_LIMIT_REGEN_CAP_MPS2
    elif math.isfinite(sl_target_mps) and sl_target_mps > 0.0 and v_ego > sl_target_mps + 0.5:
      floor = _SPEED_LIMIT_REGEN_CAP_MPS2
    else:
      floor = _MAP_ONLY_HARD_CAP_MPS2
    a_virtual = max(a_virtual, floor)
  elif state == AnticipateStateCode.CLEAR:
    if curve_active:
      a_virtual = max(a_virtual, _CURVE_REGEN_HARD_CAP_MPS2)
    elif speed_limit_active:
      a_virtual = max(a_virtual, _SPEED_LIMIT_REGEN_CAP_MPS2)
  else:
    a_virtual = max(a_virtual, wd.hard_decel_floor_mps2)

  # Top safety priority: real leadOne / SCC curve / forceDecel always win via min(...)
  final_a = min(float(output_a_target), a_virtual)
  final_a = max(float(accel_min), min(float(accel_max), final_a))

  x_virtual_stop = float(_read_attr(decision_msg, "xVirtualStopM", "x_virtual_stop_m", -1.0))
  msg_should_stop = bool(_read_attr(decision_msg, "shouldStop", "should_stop", False))
  non_stopping_kind = stop_kind in (StopKind.STOP_AHEAD, StopKind.SPEED_LIMIT)
  anticipate_should_stop = (not non_stopping_kind) and (
    state == AnticipateStateCode.STOPPED_HOLD
    or msg_should_stop
    or (
      state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
      and v_ego < 0.3
      and a_virtual < -0.05
      and 0.0 <= x_virtual_stop <= 1.5
    )
  )
  final_should_stop = bool(output_should_stop or anticipate_should_stop)
  safe_a, safe_stop, _ = wd.check_long_hook_output(
    output_a_target=float(output_a_target),
    output_should_stop=bool(output_should_stop),
    final_a=final_a,
    final_should_stop=final_should_stop,
    gas_pressed=bool(gas_pressed),
    brake_pressed=bool(brake_pressed),
    shadow_or_latched=bool(shadow_mode or weather_shadow_latched),
    msg_age_s=msg_age_s,
    require_msg_age=require_msg_age,
    now_s=now_s,
  )
  return safe_a, safe_stop


def _extract_service_age_s(sm: Any, service: str, now_s: float | None = None) -> float | None:
  """Compute `anticipateState` age in seconds from `sm.recv_time` if available."""
  recv_time = getattr(sm, "recv_time", None)
  if isinstance(recv_time, dict) and service in recv_time:
    try:
      rt = float(recv_time[service])
      if rt > 0.0 and math.isfinite(rt):
        ref = time.monotonic() if now_s is None else float(now_s)
        return max(0.0, ref - rt)
    except (TypeError, ValueError):
      return None
  return None


def apply_anticipate_longitudinal(
  sm: Any,
  CP: Any,
  v_ego: float,
  output_a_target: float,
  output_should_stop: bool,
  accel_min: float = -3.5,
  accel_max: float = 2.0,
  *,
  allow_in_experimental_mode: bool = False,
  now_s: float | None = None,
  safety_watchdog: SafetyInvariantWatchdog | None = None,
) -> tuple[float, bool]:
  """Drop-in hook for `openpilot/selfdrive/controls/lib/longitudinal_planner.py`.

  Reads `sm['anticipateState']` (if subscribed, healthy, and fresh <= 0.5 s),
  enforces all override, priority, and runtime watchdog invariants, and returns
  `(output_a_target, output_should_stop)`.
  """
  openpilot_long = bool(getattr(CP, "openpilotLongitudinalControl", False))
  if not openpilot_long:
    return output_a_target, output_should_stop

  if not _sm_has_service(sm, "anticipateState") or not _sm_service_healthy(sm, "anticipateState"):
    return output_a_target, output_should_stop

  gas_pressed = False
  brake_pressed = False
  if _sm_has_service(sm, "carState"):
    cs = sm["carState"]
    gas_pressed = bool(getattr(cs, "gasPressed", False))
    brake_pressed = bool(getattr(cs, "brakePressed", False))

  experimental_mode = False
  if _sm_has_service(sm, "selfdriveState"):
    experimental_mode = bool(getattr(sm["selfdriveState"], "experimentalMode", False))

  decision_msg = sm["anticipateState"]
  ref_now_s = time.monotonic() if now_s is None else float(now_s)
  has_recv_time = isinstance(getattr(sm, "recv_time", None), dict)
  msg_age_s = _extract_service_age_s(sm, "anticipateState", now_s=ref_now_s)

  return combine_anticipate_decision(
    decision_msg,
    float(v_ego),
    output_a_target,
    output_should_stop,
    accel_min,
    accel_max,
    gas_pressed=gas_pressed,
    brake_pressed=brake_pressed,
    openpilot_longitudinal=openpilot_long,
    experimental_mode=experimental_mode,
    allow_in_experimental_mode=allow_in_experimental_mode,
    msg_age_s=msg_age_s,
    require_msg_age=has_recv_time,
    safety_watchdog=safety_watchdog,
    now_s=ref_now_s,
  )
