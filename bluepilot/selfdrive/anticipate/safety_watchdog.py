"""Runtime Live Safety Invariant Watchdog for Maverick Anticipatory Pilot.

Pure-stdlib, < 0.05 ms/tick belt-and-suspenders safety guard executed inside both
`anticipated` (10 Hz) and `long_hook` (20 Hz). If ANY safety invariant trips, it
immediately fails open to stock Chill/ACC (`actuate = False`, passthrough
`output_a_target`, `output_should_stop`) and records a structured anomaly event
(`safety_invariant_trip`) for logging, HUD alerting, and Flywheel mining.

Hard invariants enforced every tick:
  1. `gasPressed` MUST release immediately (zero braking, `should_stop = False`).
  2. `shadow_mode` or `weather_shadow_latched` MUST NEVER actuate.
  3. `a_virtual` MUST be finite and strictly within `[-3.0, 0.0] m/s^2`.
  4. `leadOne` / SCC priority: `final_a <= output_a_target` always holds.
  5. Stale / frozen daemon timeout: `age_s > 0.50 s` -> instant fail-open.
  6. Per-state deceleration floors (`MAP_PRE_COAST >= -0.75`, `STOP_AHEAD >= -0.65`,
     `STOPPED_VEHICLE >= -1.00`, `SPEED_LIMIT >= -1.20 m/s^2`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Any

from .types import AnticipateDecision, AnticipateStateCode, StopKind

MAX_STALE_AGE_S: float = 0.50
HARD_DECEL_FLOOR_MPS2: float = -3.00
HARD_ACCEL_CEIL_MPS2: float = 0.00
CURVE_DECEL_FLOOR_MPS2: float = -2.60
DEFAULT_RECENT_WINDOW_S: float = 30.0
_EPS: float = 1e-4

STATE_DECEL_FLOORS_MPS2: dict[tuple[AnticipateStateCode, StopKind], float] = {
  (AnticipateStateCode.MAP_PRE_COAST, StopKind.STOP_AHEAD): -0.65,
  (AnticipateStateCode.MAP_PRE_COAST, StopKind.STOPPED_VEHICLE): -1.00,
  (AnticipateStateCode.MAP_PRE_COAST, StopKind.SPEED_LIMIT): -1.20,
  (AnticipateStateCode.CLEAR, StopKind.SPEED_LIMIT): -1.20,
}
DEFAULT_MAP_PRE_COAST_FLOOR_MPS2: float = -0.75


@dataclass(slots=True)
class SafetyViolation:
  """Structured record of one runtime safety-invariant violation."""

  code: str
  detail: str
  timestamp_s: float = 0.0
  state: str = ""
  a_virtual: float = 0.0

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


@dataclass(slots=True)
class SafetyAuditResult:
  """Outcome of auditing one tick of `AnticipateDecision` or `long_hook` output."""

  ok: bool
  violations: list[SafetyViolation]
  fail_open: bool = False

  @property
  def reason(self) -> str:
    if not self.violations:
      return ""
    return "safety_invariant_trip:" + ",".join(v.code for v in self.violations)

  def to_dict(self) -> dict[str, Any]:
    return {
      "ok": self.ok,
      "fail_open": self.fail_open,
      "reason": self.reason,
      "violations": [v.to_dict() for v in self.violations],
    }


def _expected_state_floor(
  state: AnticipateStateCode,
  stop_kind: StopKind,
  curve_active: bool,
  sl_regen_active: bool = False,
) -> float | None:
  if state == AnticipateStateCode.MAP_PRE_COAST:
    if curve_active:
      return CURVE_DECEL_FLOOR_MPS2
    if sl_regen_active:
      return STATE_DECEL_FLOORS_MPS2[(AnticipateStateCode.MAP_PRE_COAST, StopKind.SPEED_LIMIT)]
    return STATE_DECEL_FLOORS_MPS2.get((state, stop_kind), DEFAULT_MAP_PRE_COAST_FLOOR_MPS2)
  if state == AnticipateStateCode.CLEAR:
    if curve_active:
      return CURVE_DECEL_FLOOR_MPS2
    if sl_regen_active or stop_kind == StopKind.SPEED_LIMIT:
      return STATE_DECEL_FLOORS_MPS2[(AnticipateStateCode.CLEAR, StopKind.SPEED_LIMIT)]
  return None


class SafetyInvariantWatchdog:
  """Lightweight runtime safety-invariant verifier with fail-open enforcement."""

  def __init__(
    self,
    *,
    max_stale_age_s: float = MAX_STALE_AGE_S,
    hard_decel_floor_mps2: float = HARD_DECEL_FLOOR_MPS2,
    history_limit: int = 64,
    recent_window_s: float = DEFAULT_RECENT_WINDOW_S,
  ) -> None:
    self.max_stale_age_s = max(0.05, float(max_stale_age_s))
    self.hard_decel_floor_mps2 = float(hard_decel_floor_mps2)
    self.recent_window_s = max(1.0, float(recent_window_s))
    self._trip_count: int = 0
    self._last_trip: SafetyViolation | None = None
    self._history: deque[SafetyViolation] = deque(maxlen=max(4, int(history_limit)))
    self._last_valid_ts_s: float | None = None
    self._last_check_ts_s: float = 0.0
    self._consecutive_clean_ticks: int = 0

  @property
  def trip_count(self) -> int:
    return self._trip_count

  @property
  def last_trip(self) -> SafetyViolation | None:
    return self._last_trip

  @property
  def tripped_recently(self) -> bool:
    if self._last_trip is None:
      return False
    if self._last_check_ts_s > 0.0 and self._last_trip.timestamp_s > 0.0:
      return (self._last_check_ts_s - self._last_trip.timestamp_s) <= self.recent_window_s
    return self._consecutive_clean_ticks < 100

  def is_tripped_recently(self, now_s: float, window_s: float | None = None) -> bool:
    if self._last_trip is None:
      return False
    win = self.recent_window_s if window_s is None else max(0.0, float(window_s))
    if now_s > 0.0 and self._last_trip.timestamp_s > 0.0:
      return (float(now_s) - self._last_trip.timestamp_s) <= win
    return self._consecutive_clean_ticks < 100

  def recent_violations(self) -> list[dict[str, Any]]:
    return [v.to_dict() for v in self._history]

  def reset(self) -> None:
    self._trip_count = 0
    self._last_trip = None
    self._history.clear()
    self._last_valid_ts_s = None
    self._last_check_ts_s = 0.0
    self._consecutive_clean_ticks = 0

  def _record(self, violations: list[SafetyViolation]) -> None:
    if not violations:
      return
    self._trip_count += 1
    self._last_trip = violations[0]
    self._consecutive_clean_ticks = 0
    for v in violations:
      self._history.append(v)

  def _note_check_time(self, now_s: float) -> None:
    if math.isfinite(now_s) and now_s > self._last_check_ts_s:
      self._last_check_ts_s = float(now_s)

  def enforce_decision(
    self,
    decision: AnticipateDecision,
    *,
    gas_pressed: bool = False,
    brake_pressed: bool = False,
    now_s: float = 0.0,
  ) -> SafetyAuditResult:
    """Audit and fail-open sanitize an `AnticipateDecision` inside `anticipated`."""
    self._note_check_time(now_s)
    violations: list[SafetyViolation] = []
    state_name = decision.state.name if isinstance(decision.state, AnticipateStateCode) else str(decision.state)
    a_val = float(decision.a_target_mps2)

    if decision.actuate:
      if gas_pressed:
        violations.append(
          SafetyViolation("gas_override_actuate", "actuate=True while gasPressed=True", now_s, state_name, a_val)
        )
      if brake_pressed:
        violations.append(
          SafetyViolation("brake_override_actuate", "actuate=True while brakePressed=True", now_s, state_name, a_val)
        )
      if decision.shadow_mode or decision.weather_shadow_latched:
        violations.append(
          SafetyViolation("shadow_mode_actuate", "actuate=True while shadow/snow-shadow active", now_s, state_name, a_val)
        )
      if decision.state in (AnticipateStateCode.YELLOW_COMMIT, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT):
        violations.append(
          SafetyViolation("forbidden_state_actuate", f"actuate=True in {state_name}", now_s, state_name, a_val)
        )

    if not math.isfinite(a_val):
      violations.append(SafetyViolation("non_finite_accel", f"a_target_mps2={a_val!r}", now_s, state_name, 0.0))
    else:
      if a_val > HARD_ACCEL_CEIL_MPS2 + _EPS:
        violations.append(
          SafetyViolation("positive_accel_command", f"a_target_mps2={a_val:.3f} > 0.0", now_s, state_name, a_val)
        )
      if a_val < self.hard_decel_floor_mps2 - _EPS:
        violations.append(
          SafetyViolation(
            "hard_decel_floor_exceeded",
            f"a_target_mps2={a_val:.3f} < {self.hard_decel_floor_mps2:.2f}",
            now_s,
            state_name,
            a_val,
          )
        )
      if decision.actuate:
        sl_active = bool(getattr(decision, "sl_regen_active", False))
        state_floor = _expected_state_floor(
          decision.state, decision.stop_kind, bool(decision.curve_active), sl_active
        )
        if state_floor is not None and a_val < state_floor - _EPS:
          violations.append(
            SafetyViolation(
              "state_decel_cap_exceeded",
              f"{state_name}/{decision.stop_kind.name} a={a_val:.3f} < {state_floor:.2f}",
              now_s,
              state_name,
              a_val,
            )
          )

    if decision.should_stop and decision.stop_kind in (StopKind.STOP_AHEAD, StopKind.SPEED_LIMIT):
      violations.append(
        SafetyViolation(
          "non_stopping_kind_stop",
          f"should_stop=True for {decision.stop_kind.name}",
          now_s,
          state_name,
          a_val if math.isfinite(a_val) else 0.0,
        )
      )

    if not violations:
      self._consecutive_clean_ticks += 1
      return SafetyAuditResult(ok=True, violations=[], fail_open=False)

    # Fail-open immediately to stock Chill/ACC
    self._record(violations)
    decision.actuate = False
    decision.a_target_mps2 = 0.0
    decision.should_stop = False
    decision.curve_active = False
    decision.sl_regen_active = False
    trip_tag = "safety_invariant_trip:" + ",".join(v.code for v in violations)
    decision.reason = f"{trip_tag} ({decision.reason})" if decision.reason else trip_tag
    return SafetyAuditResult(ok=False, violations=violations, fail_open=True)

  def check_long_hook_output(
    self,
    *,
    output_a_target: float,
    output_should_stop: bool,
    final_a: float,
    final_should_stop: bool,
    gas_pressed: bool = False,
    brake_pressed: bool = False,
    shadow_or_latched: bool = False,
    msg_age_s: float | None = None,
    require_msg_age: bool = False,
    now_s: float = 0.0,
  ) -> tuple[float, bool, SafetyAuditResult]:
    """Verify final `long_hook` command before returning to `longitudinal_planner.py`.

    Returns `(safe_a, safe_should_stop, audit_result)`. If any invariant fails,
    returns stock `(output_a_target, output_should_stop)` unchanged.
    """
    self._note_check_time(now_s)
    violations: list[SafetyViolation] = []

    if msg_age_s is None:
      if require_msg_age:
        violations.append(
          SafetyViolation(
            "missing_anticipate_age",
            "anticipateState recv_time missing or zero in live mode",
            now_s,
            "STALE",
            0.0,
          )
        )
    elif not math.isfinite(msg_age_s) or msg_age_s < 0.0 or msg_age_s > self.max_stale_age_s:
      violations.append(
        SafetyViolation(
          "stale_anticipate_state",
          f"anticipateState age {msg_age_s}s > {self.max_stale_age_s}s",
          now_s,
          "STALE",
          0.0,
        )
      )

    if not math.isfinite(final_a):
      violations.append(SafetyViolation("non_finite_final_a", f"final_a={final_a!r}", now_s, "LONG_HOOK", 0.0))
    else:
      if math.isfinite(output_a_target) and final_a > output_a_target + _EPS:
        violations.append(
          SafetyViolation(
            "lead_priority_violated",
            f"final_a={final_a:.3f} > output_a_target={output_a_target:.3f}",
            now_s,
            "LONG_HOOK",
            final_a,
          )
        )
      if gas_pressed and (abs(final_a - output_a_target) > _EPS or final_should_stop != output_should_stop):
        violations.append(
          SafetyViolation("gas_override_modified", "long_hook modified command while gasPressed", now_s, "LONG_HOOK", final_a)
        )
      if brake_pressed and (abs(final_a - output_a_target) > _EPS or final_should_stop != output_should_stop):
        violations.append(
          SafetyViolation("brake_override_modified", "long_hook modified command while brakePressed", now_s, "LONG_HOOK", final_a)
        )
      if shadow_or_latched and (abs(final_a - output_a_target) > _EPS or final_should_stop != output_should_stop):
        violations.append(
          SafetyViolation("shadow_modified", "long_hook modified command during shadow/snow-shadow", now_s, "LONG_HOOK", final_a)
        )

    if not violations:
      self._consecutive_clean_ticks += 1
      return final_a, final_should_stop, SafetyAuditResult(ok=True, violations=[], fail_open=False)

    self._record(violations)
    return output_a_target, output_should_stop, SafetyAuditResult(ok=False, violations=violations, fail_open=True)
