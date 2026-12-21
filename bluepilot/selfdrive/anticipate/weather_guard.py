"""Two-tier Snow & Rain Weather Safety Auto-Guard for Ford Maverick Hybrid.

Pure stdlib Python (zero opendbc/numpy/cereal dependencies) so it runs identically
on comma four (aarch64) and Windows/Linux development hosts.

Fuses four passive/read-only signal sources:
1. Traction & Slip (highest priority where vehicle CAN populates signals; note
   `opendbc/car/ford/carstate.py` does not currently populate `espActive` or
   `wheelSpeeds` on Ford Maverick, so Maverick relies on sources 2-4):
   - `carState.espActive` (ESC intervention)
   - Sustained FWD front-vs-rear wheel-slip delta (`wheel_slip_mps > 1.2` for
     `>= 0.3 s` while `v_ego_mps > 5.0`).
2. Passive Read-Only Bus-0 Ford CAN decode (`decode_ford_weather_can_frames`),
   verified against `ford-op/opendbc` (`ford_lincoln_base_pt.dbc`) and real
   Ford Maverick Hybrid `rlog.zst` captures:
   - `0x083` (`131`): `WiprFront_D_Stat` (`3|4@0+`, byte 0 bits `[3:0]`):
     `0=OFF`, `1=AUTO_OFF`, `2=OFF_MOVING`, `3=MAN_INT_OFF`, `12=AUTO_ADJUST` -> OFF;
     `7=MIST_FLICK`, `8=WASH`, `11=COURTESYWIPE` -> TRANSIENT (ignored so a dry
     windshield-washer spray at `<= 2 C` never false-latches `SNOW_SHADOW`);
     `4=MAN_INT_ON`, `5=MAN_LOW`, `6=MAN_HIGH`, `9=AUTO_LOW`, `10=AUTO_HIGH` -> ACTIVE;
     `13=RESERVED`, `14=STALLED`, `15=NO_DATA_EXISTS` -> invalid/ignored.
   - `0x178` (`376`, `EngineClimateData`): `AirAmbTe_D_Qf` (`35|2@0+`, quality
     factor `>= 2`), `AirAmb_Te_ActlFilt` (`49|10@0+`) with fallback to
     `AirAmb_Te_Actl` (`33|10@0+`), both `0.25 degC/LSB - 128.0 degC`.
   - `0x3B3` (`BodyInfo_3_FD1`) is explicitly NOT decoded for wipers (byte 2
     contains dashboard backlight LED dimming, not wiper state).
   - Silently ignored when absent, malformed, fault-coded, or outside physical bounds.
3. Narrow-cam visibility heuristics (`cam_snow_glare`, `cam_wet_glare`, both
   temporally debounced for `>= 3.0 s` so bright winter concrete or dusk
   headlights never cause single-frame false trips):
   - Sustained `cam_snow_glare` reinforces freezing-temp SNOW_SHADOW (never solo-triggers).
   - Sustained `cam_wet_glare` triggers Tier-1 WET decel softening with exit hysteresis.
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

# Passive Ford Bus-0 CAN identifiers (verified vs ford_lincoln_base_pt.dbc & real Maverick Hybrid rlog.zst)
FORD_CAN_BUS_PT = 0
FORD_WIPER_STATUS_ADDR = 0x083  # 131: WiprFront_D_Stat (3|4@0+, byte 0 low nibble)
FORD_ENGINE_CLIMATE_ADDR = 0x178  # 376: EngineClimateData (AirAmbTe_D_Qf, AirAmb_Te_Actl, AirAmb_Te_ActlFilt)
FORD_BODY_INFO_3_FD1_ADDR = 0x3B3  # 947: BodyInfo_3_FD1 (lamps/doors/dimming ONLY — NOT wipers!)

# VAL_ 131 WiprFront_D_Stat (exact ford_lincoln_base_pt.dbc enumeration)
_WIPER_STAT_BYTE_INDEX = 0
_WIPER_STAT_MASK = 0x0F
FORD_WIPER_OFF_STATES: frozenset[int] = frozenset({0, 1, 2, 3, 12})
FORD_WIPER_TRANSIENT_STATES: frozenset[int] = frozenset({7, 8, 11})
FORD_WIPER_ACTIVE_STATES: frozenset[int] = frozenset({4, 5, 6, 9, 10})
FORD_WIPER_INVALID_STATES: frozenset[int] = frozenset({13, 14, 15})

# EngineClimateData (0x178 / 376):
# - AirAmbTe_D_Qf     : 35|2@0+ -> (dat[4] >> 2) & 0x03 (0=Faulty, 1=NoData, 2=Degraded, 3=OK)
# - AirAmb_Te_Actl    : 33|10@0+ -> ((dat[4] & 0x03) << 8) | dat[5]
# - AirAmb_Te_ActlFilt: 49|10@0+ -> ((dat[6] & 0x03) << 8) | dat[7]
# Standard Ford scaling: temp_c = raw * 0.25 - 128.0 (0x000 and 0x3FF are SNA/Fault)
_AIR_AMB_SCALE_C = 0.25
_AIR_AMB_OFFSET_C = -128.0
_AIR_AMB_RAW_MIN_VALID = 1
_AIR_AMB_RAW_MAX_VALID = 0x3FE
_AIR_AMB_PHYS_MIN_C = -45.0
_AIR_AMB_PHYS_MAX_C = 65.0
_AIR_AMB_QF_MIN_VALID = 2  # Accept Degraded (2) or OK (3); reject Faulty (0) / NoData (1)

# Weather tier thresholds & scaling constants
DEFAULT_WHEEL_SLIP_THRESHOLD_MPS = 1.2
DEFAULT_WHEEL_SLIP_MIN_DURATION_S = 0.3
DEFAULT_WHEEL_SLIP_MIN_SPEED_MPS = 5.0
DEFAULT_FREEZING_TEMP_C = 2.0
DEFAULT_GLARE_MIN_DURATION_S = 3.0
DEFAULT_WET_GLARE_CLEAR_DURATION_S = 3.0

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
    # Wet WA asphalt (mu~0.45 -> ~4.4 m/s^2 tire limit) supports up to 2.5 m/s^2 emergency
    # braking headroom so downhill wet stops never overshoot while comfort remains -1.2 m/s^2.
    eff_emergency = max(eff_comfort, min(cfg.emergency_decel_max_mps2, 2.50))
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


def _decode_raw_10bit_temp_c(raw: int) -> float | None:
  """Convert a 10-bit Ford ambient temperature raw code to degC with bounds/fault checks."""
  raw_10 = int(raw) & 0x3FF
  if raw_10 < _AIR_AMB_RAW_MIN_VALID or raw_10 > _AIR_AMB_RAW_MAX_VALID:
    return None
  temp_c = raw_10 * _AIR_AMB_SCALE_C + _AIR_AMB_OFFSET_C
  if not (_AIR_AMB_PHYS_MIN_C <= temp_c <= _AIR_AMB_PHYS_MAX_C):
    return None
  return round(temp_c, 2)


def _decode_engine_climate_temp_c(dat: bytes) -> float | None:
  """Decode Ford `EngineClimateData` (`0x178`) filtered/raw ambient air temperature.

  Verified bit positions (Motorola / big-endian `@0+`):
    - `AirAmbTe_D_Qf`      : `35|2@0+`  -> `(dat[4] >> 2) & 0x03`
    - `AirAmb_Te_Actl`     : `33|10@0+` -> `((dat[4] & 0x03) << 8) | dat[5]`
    - `AirAmb_Te_ActlFilt` : `49|10@0+` -> `((dat[6] & 0x03) << 8) | dat[7]`
  """
  if len(dat) < 6:
    return None
  qf = (dat[4] >> 2) & 0x03
  if qf < _AIR_AMB_QF_MIN_VALID:
    return None
  # Prefer filtered ambient temperature (`AirAmb_Te_ActlFilt`) when full 8-byte frame is present
  if len(dat) >= 8:
    raw_filt = ((dat[6] & 0x03) << 8) | dat[7]
    temp_filt = _decode_raw_10bit_temp_c(raw_filt)
    if temp_filt is not None:
      return temp_filt
  raw_actl = ((dat[4] & 0x03) << 8) | dat[5]
  return _decode_raw_10bit_temp_c(raw_actl)


def _decode_wiper_stat(dat: bytes) -> tuple[int, bool] | None:
  """Decode 4-bit Ford `WiprFront_D_Stat` (`3|4@0+`) from `0x083` (`131`) payload.

  Returns `(stat, wipers_on)` or `None` when payload is short or fault/SNA (`13..15`).
  """
  if len(dat) <= _WIPER_STAT_BYTE_INDEX:
    return None
  stat = dat[_WIPER_STAT_BYTE_INDEX] & _WIPER_STAT_MASK
  if stat in FORD_WIPER_ACTIVE_STATES:
    return stat, True
  if stat in FORD_WIPER_OFF_STATES or stat in FORD_WIPER_TRANSIENT_STATES:
    return stat, False
  return None


def encode_ford_wiper_payload(*, wiper_stat: int = 0) -> bytes:
  """Build an 8-byte `0x083` (`131`) payload encoding `WiprFront_D_Stat` (`3|4@0+`)."""
  buf = bytearray(8)
  buf[_WIPER_STAT_BYTE_INDEX] = int(wiper_stat) & _WIPER_STAT_MASK
  buf[5] = 0x90  # Match Maverick Hybrid default WiprFrontSwtch_D_Stat=9
  return bytes(buf)


def encode_ford_engine_climate_payload(
  *,
  ambient_temp_c: float | None = None,
  qf: int = 3,
  raw_temp_c: float | None = None,
) -> bytes:
  """Build an 8-byte `0x178` (`EngineClimateData`) payload encoding `AirAmb_Te_Actl` & `ActlFilt`."""
  buf = bytearray(8)
  qf_bits = (int(qf) & 0x03) << 2

  def _pack_10bit(val: float | None) -> int:
    if val is None:
      return 0x3FF
    raw = int(round((float(val) - _AIR_AMB_OFFSET_C) / _AIR_AMB_SCALE_C))
    return max(0, min(0x3FF, raw))

  raw_filt = _pack_10bit(ambient_temp_c)
  raw_actl = _pack_10bit(ambient_temp_c if raw_temp_c is None else raw_temp_c)

  buf[4] = qf_bits | ((raw_actl >> 8) & 0x03)
  buf[5] = raw_actl & 0xFF
  buf[6] = (raw_filt >> 8) & 0x03
  buf[7] = raw_filt & 0xFF
  return bytes(buf)


def decode_ford_weather_can_frames(
  can_frames: Iterable[Any] | None,
  *,
  bus: int = FORD_CAN_BUS_PT,
  wiper_addr: int = FORD_WIPER_STATUS_ADDR,
  climate_addr: int = FORD_ENGINE_CLIMATE_ADDR,
) -> FordWeatherCanReading:
  """Passively decode bus-0 Ford Maverick `0x083` (`WiprFront_D_Stat`) and
  `0x178` (`EngineClimateData` `AirAmb_Te_ActlFilt`/`AirAmb_Te_Actl`) frames.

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
    if src != bus or len(dat) < 1:
      continue

    if addr == wiper_addr:
      decoded_wiper = _decode_wiper_stat(dat)
      if decoded_wiper is not None:
        stat, active = decoded_wiper
        reading.seen_wiper_frame = True
        reading.wiper_stat = stat
        reading.wipers_on = active
    elif addr == climate_addr:
      temp_c = _decode_engine_climate_temp_c(dat)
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
    glare_min_duration_s: float = DEFAULT_GLARE_MIN_DURATION_S,
    wet_glare_clear_duration_s: float = DEFAULT_WET_GLARE_CLEAR_DURATION_S,
  ) -> None:
    self.wheel_slip_threshold_mps = float(wheel_slip_threshold_mps)
    self.wheel_slip_min_duration_s = float(wheel_slip_min_duration_s)
    self.wheel_slip_min_speed_mps = float(wheel_slip_min_speed_mps)
    self.freezing_temp_c = float(freezing_temp_c)
    self.glare_min_duration_s = max(0.0, float(glare_min_duration_s))
    self.wet_glare_clear_duration_s = max(0.0, float(wet_glare_clear_duration_s))

    self._shadow_latched: bool = False
    self._latch_reason: str = ""
    self._wheel_slip_duration_s: float = 0.0
    self._snow_glare_duration_s: float = 0.0
    self._wet_glare_duration_s: float = 0.0
    self._wet_glare_clear_s: float = 0.0
    self._wet_glare_active: bool = False
    self._last_assessment: WeatherAssessment = WeatherAssessment()

  @property
  def shadow_latched(self) -> bool:
    return self._shadow_latched

  @property
  def last_assessment(self) -> WeatherAssessment:
    return self._last_assessment

  def reset_latch(self) -> None:
    """Clear the ignition-cycle SNOW_SHADOW latch, slip timer, and glare debounce timers."""
    self._shadow_latched = False
    self._latch_reason = ""
    self._wheel_slip_duration_s = 0.0
    self._snow_glare_duration_s = 0.0
    self._wet_glare_duration_s = 0.0
    self._wet_glare_clear_s = 0.0
    self._wet_glare_active = False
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
      self._snow_glare_duration_s = 0.0
      self._wet_glare_duration_s = 0.0
      self._wet_glare_clear_s = 0.0
      self._wet_glare_active = False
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

    # Temporal debounce (>= 3.0 s) on camera snow/wet glare to reject bright concrete & dusk headlights
    if bool(ego.cam_snow_glare):
      self._snow_glare_duration_s += step_dt
    else:
      self._snow_glare_duration_s = 0.0
    sustained_snow_glare = (self._snow_glare_duration_s + 1e-9) >= self.glare_min_duration_s

    if bool(ego.cam_wet_glare):
      self._wet_glare_duration_s += step_dt
      self._wet_glare_clear_s = 0.0
      if (self._wet_glare_duration_s + 1e-9) >= self.glare_min_duration_s:
        self._wet_glare_active = True
    else:
      self._wet_glare_duration_s = 0.0
      if self._wet_glare_active:
        self._wet_glare_clear_s += step_dt
        if (self._wet_glare_clear_s + 1e-9) >= self.wet_glare_clear_duration_s:
          self._wet_glare_active = False
          self._wet_glare_clear_s = 0.0

    sustained_slip = (self._wheel_slip_duration_s + 1e-9) >= self.wheel_slip_min_duration_s
    freezing_precip = (
      ambient_temp_c is not None
      and float(ambient_temp_c) <= self.freezing_temp_c
      and (wipers_on or sustained_snow_glare)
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
    elif self._wet_glare_active:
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
