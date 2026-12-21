"""Two-tier Snow & Rain Weather Safety Auto-Guard for Ford Maverick Hybrid.

Pure stdlib Python (zero opendbc/numpy/cereal dependencies) so it runs identically
on comma four (aarch64) and Windows/Linux development hosts.

Fuses four passive/read-only signal sources:
1. Traction & Slip (highest priority):
   - `carState.espActive` (Ford ESC intervention)
   - Sustained FWD front-vs-rear wheel-slip delta (`wheel_slip_mps > 1.2` for
     `>= 0.3 s` while `v_ego_mps > 5.0`).
2. Passive Read-Only Bus-0 Ford CAN decode (`decode_ford_weather_can_frames`):
   - `BodyInfo_3_FD1` (`0x3B3` / 947): `Wiper_Stat`
   - `Exterior_Environment` (`0x3B4` / 948) or `BodyInfo_3_FD1` variant:
     `AirAmb_Te_Actl` (10-bit unsigned, `0.25 degC/LSB - 128.0 degC`)
   - Silently ignored when absent, malformed, fault-coded, or outside physical bounds.
3. Narrow-cam visibility heuristics (`cam_snow_glare`, `cam_wet_glare`):
   - `cam_snow_glare` reinforces freezing-temp SNOW_SHADOW (never solo-triggers a drop).
   - `cam_wet_glare` triggers Tier-1 WET decel softening.
4. Manual `mici` override (`AnticipateWeatherMode`):
   - `AUTO (0)`, `DRY (1)` (forces DRY & clears ignition latch),
     `WET (2)`, `SNOW_SHADOW (3)` (forces SNOW_SHADOW & latches).

Two-Tier Safety Policy:
- Tier 1 (`WET`): scales comfort decel `-2.0 -> -1.2 m/s^2` (`0.60x`), extends
  pre-coast distance by `1.25x` (`180 -> 225 m`), softens yellow dilemma commit
  threshold `2.2 -> 1.5 m/s^2`.
- Tier 2 (`SNOW_SHADOW`): latches `shadow_latched = True` for the entire ignition
  cycle (forces effective Shadow Mode / `actuate = False`). Never auto-clears on
  patchy black ice; cleared only by `reset_latch()` or manual `WeatherMode.DRY`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import math
from typing import Any

from .types import EgoState, HybridRegenConfig, WeatherMode, WeatherTier

# Passive Ford Bus-0 CAN identifiers (CGEA 1.3 / FD1 Maverick Hybrid)
FORD_CAN_BUS_PT = 0
FORD_BODY_INFO_3_FD1_ADDR = 0x3B3  # 947: BodyInfo_3_FD1 (Wiper_Stat)
FORD_EXTERIOR_ENV_ADDR = 0x3B4  # 948: Exterior_Environment (AirAmb_Te_Actl)

# Signal packing specs (big-endian / Motorola bit numbering unless stated)
# Wiper_Stat: 4-bit unsigned in byte 2 low nibble (0=Off, 1..7=Active, >=8=Fault/SNA)
_WIPER_STAT_BYTE_INDEX = 2
_WIPER_STAT_MASK = 0x0F
_WIPER_STAT_MAX_VALID = 7

# AirAmb_Te_Actl: 10-bit unsigned big-endian starting at byte 0 MSB..byte 1 bits [7:6]
# Standard Ford scaling: temp_c = raw * 0.25 - 128.0 (0x000 and 0x3FF are SNA/Fault)
_AIR_AMB_SCALE_C = 0.25
_AIR_AMB_OFFSET_C = -128.0
_AIR_AMB_RAW_MIN_VALID = 1
_AIR_AMB_RAW_MAX_VALID = 0x3FE
_AIR_AMB_PHYS_MIN_C = -45.0
_AIR_AMB_PHYS_MAX_C = 65.0

# Weather tier thresholds & scaling constants
DEFAULT_WHEEL_SLIP_THRESHOLD_MPS = 1.2
DEFAULT_WHEEL_SLIP_MIN_DURATION_S = 0.3
DEFAULT_WHEEL_SLIP_MIN_SPEED_MPS = 5.0
DEFAULT_FREEZING_TEMP_C = 2.0

WET_COMFORT_DECEL_SCALE = 0.60  # -2.0 -> -1.2 m/s^2
WET_PRE_COAST_SCALE = 1.25  # 180 -> 225 m
WET_YELLOW_COMMIT_DECEL_MPS2 = 1.50  # 2.2 -> 1.5 m/s^2


@dataclass(slots=True)
class FordWeatherCanReading:
  """Result of passively decoding bus-0 Ford weather CAN frames."""

  ambient_temp_c: float | None = None
  wipers_on: bool | None = None
  wiper_stat: int = 0
  seen_temp_frame: bool = False
  seen_wiper_frame: bool = False

  def to_dict(self) -> dict[str, Any]:
    return {
      "ambient_temp_c": self.ambient_temp_c,
      "wipers_on": self.wipers_on,
      "wiper_stat": int(self.wiper_stat),
      "seen_temp_frame": bool(self.seen_temp_frame),
      "seen_wiper_frame": bool(self.seen_wiper_frame),
    }


@dataclass(slots=True)
class WeatherAssessment:
  """Output of `WeatherGuard.update()` consumed by `AnticipatePlanner`."""

  tier: WeatherTier = WeatherTier.DRY
  shadow_latched: bool = False
  reason: str = "dry"
  comfort_decel_scale: float = 1.0
  pre_coast_scale: float = 1.0
  yellow_commit_decel_mps2: float | None = None
  wheel_slip_duration_s: float = 0.0
  ambient_temp_c: float | None = None
  wipers_on: bool = False

  def apply_to_config(self, cfg: HybridRegenConfig) -> HybridRegenConfig:
    """Return an effective `HybridRegenConfig` adjusted for the current weather tier."""
    if self.tier != WeatherTier.WET:
      return cfg
    eff_comfort = max(0.8, cfg.comfort_decel_max_mps2 * self.comfort_decel_scale)
    eff_regen_max = min(cfg.regen_sweet_max_mps2, eff_comfort)
    eff_emergency = max(eff_comfort, cfg.emergency_decel_max_mps2 * self.comfort_decel_scale)
    eff_pre_coast = cfg.map_pre_coast_start_m * self.pre_coast_scale
    eff_yellow = (
      min(cfg.yellow_commit_decel_mps2, self.yellow_commit_decel_mps2)
      if self.yellow_commit_decel_mps2 is not None
      else cfg.yellow_commit_decel_mps2
    )
    return replace(
      cfg,
      map_pre_coast_start_m=eff_pre_coast,
      regen_sweet_max_mps2=eff_regen_max,
      comfort_decel_max_mps2=eff_comfort,
      emergency_decel_max_mps2=eff_emergency,
      yellow_commit_decel_mps2=eff_yellow,
    )

  def to_dict(self) -> dict[str, Any]:
    return {
      "tier": int(self.tier),
      "tier_name": self.tier.name,
      "shadow_latched": bool(self.shadow_latched),
      "reason": self.reason,
      "comfort_decel_scale": float(self.comfort_decel_scale),
      "pre_coast_scale": float(self.pre_coast_scale),
      "yellow_commit_decel_mps2": self.yellow_commit_decel_mps2,
      "wheel_slip_duration_s": float(self.wheel_slip_duration_s),
      "ambient_temp_c": self.ambient_temp_c,
      "wipers_on": bool(self.wipers_on),
    }


def _extract_can_tuple(frame: Any) -> tuple[int, bytes, int] | None:
  """Normalize capnp CanData, dict, or openpilot tuple to `(address, dat, src)`."""
  if frame is None:
    return None
  if isinstance(frame, Mapping):
    addr = frame.get("address")
    dat = frame.get("dat")
    src = frame.get("src", 0)
  elif isinstance(frame, (tuple, list)):
    if len(frame) == 3:
      addr, dat, src = frame
    elif len(frame) >= 4:
      # Standard openpilot tuple: (address, bus_time, dat, src)
      addr, _, dat, src = frame[0], frame[1], frame[2], frame[3]
    else:
      return None
  else:
    addr = getattr(frame, "address", None)
    dat = getattr(frame, "dat", None)
    src = getattr(frame, "src", 0)

  if addr is None or dat is None:
    return None
  try:
    addr_int = int(addr)
    src_int = int(src)
    if isinstance(dat, (bytes, bytearray, memoryview)):
      dat_bytes = bytes(dat)
    else:
      dat_bytes = bytes(dat)
  except (TypeError, ValueError):
    return None
  return addr_int, dat_bytes, src_int


def _decode_air_amb_temp_c(dat: bytes) -> float | None:
  """Decode 10-bit Ford `AirAmb_Te_Actl` (scale 0.25, offset -128.0 degC)."""
  if len(dat) < 2:
    return None
  raw = ((dat[0] << 2) | ((dat[1] >> 6) & 0x03)) & 0x3FF
  if raw < _AIR_AMB_RAW_MIN_VALID or raw > _AIR_AMB_RAW_MAX_VALID:
    return None
  temp_c = raw * _AIR_AMB_SCALE_C + _AIR_AMB_OFFSET_C
  if not (_AIR_AMB_PHYS_MIN_C <= temp_c <= _AIR_AMB_PHYS_MAX_C):
    return None
  return round(temp_c, 2)


def _decode_wiper_stat(dat: bytes) -> int | None:
  """Decode 4-bit Ford `Wiper_Stat` from `BodyInfo_3_FD1` payload."""
  if len(dat) <= _WIPER_STAT_BYTE_INDEX:
    return None
  stat = dat[_WIPER_STAT_BYTE_INDEX] & _WIPER_STAT_MASK
  if stat > _WIPER_STAT_MAX_VALID:
    return None
  return stat


def encode_ford_body_info_3_payload(*, wiper_stat: int = 0) -> bytes:
  """Build an 8-byte `BodyInfo_3_FD1` payload for tests and replay tooling."""
  buf = bytearray(8)
  buf[_WIPER_STAT_BYTE_INDEX] = int(wiper_stat) & _WIPER_STAT_MASK
  return bytes(buf)


def encode_ford_exterior_env_payload(*, ambient_temp_c: float | None = None) -> bytes:
  """Build an 8-byte `Exterior_Environment` payload encoding `AirAmb_Te_Actl`."""
  buf = bytearray(8)
  if ambient_temp_c is None:
    raw = 0x3FF  # Fault / SNA sentinel
  else:
    raw = int(round((float(ambient_temp_c) - _AIR_AMB_OFFSET_C) / _AIR_AMB_SCALE_C))
    raw = max(0, min(0x3FF, raw))
  buf[0] = (raw >> 2) & 0xFF
  buf[1] = (raw & 0x03) << 6
  return bytes(buf)


def decode_ford_weather_can_frames(
  can_frames: Iterable[Any] | None,
  *,
  bus: int = FORD_CAN_BUS_PT,
  body_info_addr: int = FORD_BODY_INFO_3_FD1_ADDR,
  exterior_env_addr: int = FORD_EXTERIOR_ENV_ADDR,
) -> FordWeatherCanReading:
  """Passively decode bus-0 Ford `BodyInfo_3_FD1` and `Exterior_Environment` frames.

  Strictly read-only and resilient to missing, empty, non-bus-0, short, fault-coded,
  or malformed CAN frames. Returns `FordWeatherCanReading` with `None` fields when
  signals are absent or invalid.
  """
  reading = FordWeatherCanReading()
  if can_frames is None:
    return reading

  try:
    iterator = iter(can_frames)
  except TypeError:
    return reading

  for frame in iterator:
    parsed = _extract_can_tuple(frame)
    if parsed is None:
      continue
    addr, dat, src = parsed
    if src != bus or len(dat) < 2:
      continue

    if addr == body_info_addr:
      stat = _decode_wiper_stat(dat)
      if stat is not None:
        reading.seen_wiper_frame = True
        reading.wiper_stat = stat
        reading.wipers_on = stat > 0
    elif addr == exterior_env_addr:
      temp_c = _decode_air_amb_temp_c(dat)
      if temp_c is not None:
        reading.ambient_temp_c = temp_c
        reading.seen_temp_frame = True

  return reading


class WeatherGuard:
  """Two-tier Snow & Rain Weather Auto-Guard with ignition-cycle snow-shadow latch."""

  def __init__(
    self,
    *,
    wheel_slip_threshold_mps: float = DEFAULT_WHEEL_SLIP_THRESHOLD_MPS,
    wheel_slip_min_duration_s: float = DEFAULT_WHEEL_SLIP_MIN_DURATION_S,
    wheel_slip_min_speed_mps: float = DEFAULT_WHEEL_SLIP_MIN_SPEED_MPS,
    freezing_temp_c: float = DEFAULT_FREEZING_TEMP_C,
  ) -> None:
    self.wheel_slip_threshold_mps = float(wheel_slip_threshold_mps)
    self.wheel_slip_min_duration_s = float(wheel_slip_min_duration_s)
    self.wheel_slip_min_speed_mps = float(wheel_slip_min_speed_mps)
    self.freezing_temp_c = float(freezing_temp_c)

    self._shadow_latched: bool = False
    self._latch_reason: str = ""
    self._wheel_slip_duration_s: float = 0.0
    self._last_assessment: WeatherAssessment = WeatherAssessment()

  @property
  def shadow_latched(self) -> bool:
    return self._shadow_latched

  @property
  def last_assessment(self) -> WeatherAssessment:
    return self._last_assessment

  def reset_latch(self) -> None:
    """Clear the ignition-cycle SNOW_SHADOW latch and slip timer."""
    self._shadow_latched = False
    self._latch_reason = ""
    self._wheel_slip_duration_s = 0.0
    self._last_assessment = WeatherAssessment()

  def reset(self) -> None:
    """Alias for `reset_latch()` when resetting offroad/disabled state."""
    self.reset_latch()

  @staticmethod
  def _resolve_mode(raw_mode: int | WeatherMode) -> WeatherMode:
    try:
      return WeatherMode(int(raw_mode))
    except (ValueError, TypeError):
      return WeatherMode.AUTO

  def update(
    self,
    ego: EgoState,
    dt: float = 0.1,
    *,
    can_reading: FordWeatherCanReading | None = None,
  ) -> WeatherAssessment:
    """Evaluate weather safety tier and update ignition-cycle SNOW_SHADOW latch."""
    step_dt = max(0.0, float(dt)) if math.isfinite(float(dt)) else 0.0
    mode = self._resolve_mode(ego.weather_mode)

    wipers_on = bool(ego.wipers_on or (can_reading is not None and bool(can_reading.wipers_on)))
    ambient_temp_c: float | None = ego.ambient_temp_c
    if ambient_temp_c is None and can_reading is not None:
      ambient_temp_c = can_reading.ambient_temp_c
    if ambient_temp_c is not None and not math.isfinite(float(ambient_temp_c)):
      ambient_temp_c = None

    # Explicit manual DRY override forces DRY and clears any active SNOW_SHADOW latch.
    if mode == WeatherMode.DRY:
      self._shadow_latched = False
      self._latch_reason = ""
      self._wheel_slip_duration_s = 0.0
      self._last_assessment = WeatherAssessment(
        tier=WeatherTier.DRY,
        shadow_latched=False,
        reason="manual_dry",
        comfort_decel_scale=1.0,
        pre_coast_scale=1.0,
        yellow_commit_decel_mps2=None,
        wheel_slip_duration_s=0.0,
        ambient_temp_c=ambient_temp_c,
        wipers_on=wipers_on,
      )
      return self._last_assessment

    # Track sustained FWD front-vs-rear wheel-slip delta (> 1.2 m/s for >= 0.3 s at v > 5.0 m/s)
    v_ego = float(ego.v_ego_mps) if math.isfinite(float(ego.v_ego_mps)) else 0.0
    slip = abs(float(ego.wheel_slip_mps)) if math.isfinite(float(ego.wheel_slip_mps)) else 0.0
    if v_ego > self.wheel_slip_min_speed_mps and slip > self.wheel_slip_threshold_mps:
      self._wheel_slip_duration_s += step_dt
    else:
      self._wheel_slip_duration_s = 0.0

    sustained_slip = (self._wheel_slip_duration_s + 1e-9) >= self.wheel_slip_min_duration_s
    freezing_precip = (
      ambient_temp_c is not None
      and float(ambient_temp_c) <= self.freezing_temp_c
      and (wipers_on or bool(ego.cam_snow_glare))
    )

    # Tier 2: SNOW_SHADOW latch triggers
    trigger_reason = ""
    if mode == WeatherMode.SNOW_SHADOW:
      trigger_reason = "manual_snow_shadow"
    elif bool(ego.esp_active):
      trigger_reason = "esp_active"
    elif sustained_slip:
      trigger_reason = "wheel_slip_sustained"
    elif freezing_precip:
      trigger_reason = "freezing_precip_snow"

    if trigger_reason:
      self._shadow_latched = True
      if not self._latch_reason or trigger_reason == "manual_snow_shadow":
        self._latch_reason = trigger_reason

    if self._shadow_latched:
      self._last_assessment = WeatherAssessment(
        tier=WeatherTier.SNOW_SHADOW,
        shadow_latched=True,
        reason=self._latch_reason or "snow_shadow_latched",
        comfort_decel_scale=WET_COMFORT_DECEL_SCALE,
        pre_coast_scale=WET_PRE_COAST_SCALE,
        yellow_commit_decel_mps2=WET_YELLOW_COMMIT_DECEL_MPS2,
        wheel_slip_duration_s=self._wheel_slip_duration_s,
        ambient_temp_c=ambient_temp_c,
        wipers_on=wipers_on,
      )
      return self._last_assessment

    # Tier 1: WET softening
    wet_reason = ""
    if mode == WeatherMode.WET:
      wet_reason = "manual_wet"
    elif wipers_on:
      wet_reason = "wipers_active"
    elif bool(ego.cam_wet_glare):
      wet_reason = "cam_wet_glare"

    if wet_reason:
      self._last_assessment = WeatherAssessment(
        tier=WeatherTier.WET,
        shadow_latched=False,
        reason=wet_reason,
        comfort_decel_scale=WET_COMFORT_DECEL_SCALE,
        pre_coast_scale=WET_PRE_COAST_SCALE,
        yellow_commit_decel_mps2=WET_YELLOW_COMMIT_DECEL_MPS2,
        wheel_slip_duration_s=self._wheel_slip_duration_s,
        ambient_temp_c=ambient_temp_c,
        wipers_on=wipers_on,
      )
      return self._last_assessment

    # Nominal DRY
    self._last_assessment = WeatherAssessment(
      tier=WeatherTier.DRY,
      shadow_latched=False,
      reason="dry",
      comfort_decel_scale=1.0,
      pre_coast_scale=1.0,
      yellow_commit_decel_mps2=None,
      wheel_slip_duration_s=self._wheel_slip_duration_s,
      ambient_temp_c=ambient_temp_c,
      wipers_on=wipers_on,
    )
    return self._last_assessment
