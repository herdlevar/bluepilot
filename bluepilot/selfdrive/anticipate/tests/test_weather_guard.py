"""Unit & real-vehicle CAN ground-truth regression tests for Weather Auto-Guard.

Includes verbatim raw bus-0 CAN hex captures from Jared's 2022-2024 Ford Maverick Hybrid
(`00000379--77effcb47a--20/rlog.zst`, WA December night drive at +5.0 degC / 41 degF)
verified against `ford-op/opendbc/opendbc/dbc/ford_lincoln_base_pt.dbc`.
"""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from bluepilot.selfdrive.anticipate.types import (
  EgoState,
  HybridRegenConfig,
  RegenProfile,
  WeatherMode,
  WeatherTier,
)
from bluepilot.selfdrive.anticipate.weather_guard import (
  FORD_BODY_INFO_3_FD1_ADDR,
  FORD_ENGINE_CLIMATE_ADDR,
  FORD_WIPER_ACTIVE_STATES,
  FORD_WIPER_INVALID_STATES,
  FORD_WIPER_OFF_STATES,
  FORD_WIPER_STATUS_ADDR,
  FORD_WIPER_TRANSIENT_STATES,
  WET_COMFORT_DECEL_SCALE,
  WET_PRE_COAST_SCALE,
  WET_YELLOW_COMMIT_DECEL_MPS2,
  WeatherGuard,
  decode_ford_weather_can_frames,
  encode_ford_engine_climate_payload,
  encode_ford_wiper_payload,
)

# Real verbatim bus-0 CAN captures from Jared's Ford Maverick Hybrid (00000379--77effcb47a--20)
_REAL_MAVERICK_0X083_DRY_NIGHT = bytes.fromhex("00e0000000920000")  # WiprFront_D_Stat=0 (OFF), Swtch=9
_REAL_MAVERICK_0X178_WA_DEC_5C = bytes.fromhex("020d02030e14ca14")  # Qf=3 (OK), Actl=5.0C, ActlFilt=5.0C
_REAL_MAVERICK_0X3B3_DIMMING = bytes.fromhex("4488c20c10000002")    # BodyInfo_3_FD1 (byte 2=0xC2 dimming, NOT wiper!)


class TestFordWeatherCanDecoder(unittest.TestCase):
  def test_real_maverick_hybrid_rlog_captures_decode_exact_ground_truth(self) -> None:
    """Anti-circular regression test pinned to raw Maverick Hybrid CAN hex captures."""
    reading = decode_ford_weather_can_frames(
      [
        SimpleNamespace(address=FORD_WIPER_STATUS_ADDR, dat=_REAL_MAVERICK_0X083_DRY_NIGHT, src=0),
        SimpleNamespace(address=FORD_ENGINE_CLIMATE_ADDR, dat=_REAL_MAVERICK_0X178_WA_DEC_5C, src=0),
        SimpleNamespace(address=FORD_BODY_INFO_3_FD1_ADDR, dat=_REAL_MAVERICK_0X3B3_DIMMING, src=0),
      ]
    )
    self.assertTrue(reading.seen_wiper_frame)
    self.assertFalse(reading.wipers_on)
    self.assertEqual(reading.wiper_stat, 0)
    self.assertTrue(reading.seen_temp_frame)
    self.assertAlmostEqual(reading.ambient_temp_c, 5.0, places=2)

  def test_body_info_3_dimming_frame_alone_never_triggers_wipers(self) -> None:
    """0x3B3 byte 2 carries dashboard LED dimming; must NEVER falsely set wipers_on."""
    reading = decode_ford_weather_can_frames(
      [
        SimpleNamespace(address=FORD_BODY_INFO_3_FD1_ADDR, dat=_REAL_MAVERICK_0X3B3_DIMMING, src=0),
        SimpleNamespace(address=0x3B4, dat=bytes.fromhex("8000000000000000"), src=0),
      ]
    )
    self.assertFalse(reading.seen_wiper_frame)
    self.assertIsNone(reading.wipers_on)
    self.assertFalse(reading.seen_temp_frame)
    self.assertIsNone(reading.ambient_temp_c)

  def test_every_ford_dbc_wiper_enum_value_0_through_15(self) -> None:
    """Verify exact VAL_ 131 WiprFront_D_Stat mapping (0..3,12=OFF; 7,8,11=TRANSIENT/OFF; 4..6,9..10=ACTIVE; 13..15=INVALID)."""
    self.assertEqual(FORD_WIPER_TRANSIENT_STATES, frozenset({7, 8, 11}))
    for stat in range(16):
      payload = bytes([stat | 0xA0, 0xE0, 0x00, 0x00, 0x00, 0x92, 0x00, 0x00])  # upper nibble noise ignored
      reading = decode_ford_weather_can_frames([(FORD_WIPER_STATUS_ADDR, payload, 0)])
      if stat in FORD_WIPER_ACTIVE_STATES:
        self.assertTrue(reading.seen_wiper_frame, f"stat={stat}")
        self.assertTrue(reading.wipers_on, f"stat={stat} should be ACTIVE")
        self.assertEqual(reading.wiper_stat, stat)
      elif stat in FORD_WIPER_OFF_STATES or stat in FORD_WIPER_TRANSIENT_STATES:
        self.assertTrue(reading.seen_wiper_frame, f"stat={stat}")
        self.assertFalse(reading.wipers_on, f"stat={stat} should be OFF/TRANSIENT")
        self.assertEqual(reading.wiper_stat, stat)
      else:
        self.assertIn(stat, FORD_WIPER_INVALID_STATES)
        self.assertFalse(reading.seen_wiper_frame, f"stat={stat} should be INVALID/SNA")
        self.assertIsNone(reading.wipers_on)

  def test_engine_climate_quality_factor_and_fallback_behavior(self) -> None:
    # Qf=0 (Faulty) and Qf=1 (NoData) must be rejected even with valid temperature bits
    for bad_qf in (0, 1):
      bad_dat = encode_ford_engine_climate_payload(ambient_temp_c=1.0, qf=bad_qf)
      r = decode_ford_weather_can_frames([(FORD_ENGINE_CLIMATE_ADDR, bad_dat, 0)])
      self.assertFalse(r.seen_temp_frame)
      self.assertIsNone(r.ambient_temp_c)

    # Qf=2 (Degraded) and Qf=3 (OK) are accepted; ActlFilt preferred over raw Actl
    dat_filt = encode_ford_engine_climate_payload(ambient_temp_c=-1.25, qf=3, raw_temp_c=4.0)
    r_filt = decode_ford_weather_can_frames([(FORD_ENGINE_CLIMATE_ADDR, dat_filt, 0)])
    self.assertTrue(r_filt.seen_temp_frame)
    self.assertAlmostEqual(r_filt.ambient_temp_c, -1.25, places=2)

    # When ActlFilt is 0x3FF (SNA) or frame is 6 bytes, fall back cleanly to raw AirAmb_Te_Actl
    dat_fallback = encode_ford_engine_climate_payload(ambient_temp_c=None, qf=2, raw_temp_c=1.75)
    r_fb = decode_ford_weather_can_frames([(FORD_ENGINE_CLIMATE_ADDR, dat_fallback, 0)])
    self.assertTrue(r_fb.seen_temp_frame)
    self.assertAlmostEqual(r_fb.ambient_temp_c, 1.75, places=2)

  def test_decode_absent_empty_and_malformed_frames_safely(self) -> None:
    empty = decode_ford_weather_can_frames(None)
    self.assertIsNone(empty.ambient_temp_c)
    self.assertIsNone(empty.wipers_on)
    self.assertFalse(empty.seen_temp_frame)
    self.assertFalse(empty.seen_wiper_frame)

    self.assertEqual(decode_ford_weather_can_frames([]).to_dict(), empty.to_dict())
    self.assertIsNone(decode_ford_weather_can_frames(123).ambient_temp_c)  # type: ignore[arg-type]

    junk_frames = [
      None,
      ("bad",),
      {"address": FORD_WIPER_STATUS_ADDR, "dat": b"", "src": 0},  # empty payload
      {"address": FORD_ENGINE_CLIMATE_ADDR, "dat": b"\x01\x02\x03", "src": 0},  # too short for byte 4..5
      {"address": FORD_WIPER_STATUS_ADDR, "dat": encode_ford_wiper_payload(wiper_stat=5), "src": 1},  # bus 1 ignored
      {"address": FORD_ENGINE_CLIMATE_ADDR, "dat": encode_ford_engine_climate_payload(ambient_temp_c=1.0), "src": 2},
      {"address": 0x123, "dat": b"\x55" * 8, "src": 0},
      SimpleNamespace(address=FORD_ENGINE_CLIMATE_ADDR, dat=b"\x00\x00\x00\x00\x0c\x00\x00\x00", src=0),  # 0x000 SNA
      SimpleNamespace(address=FORD_ENGINE_CLIMATE_ADDR, dat=b"\x00\x00\x00\x00\x0f\xff\x03\xff", src=0),  # 0x3FF Fault
      SimpleNamespace(address=FORD_WIPER_STATUS_ADDR, dat=b"\x0f\x00\x00\x00\x00\x00\x00\x00", src=0),  # 15 NO_DATA
    ]
    reading = decode_ford_weather_can_frames(junk_frames)
    self.assertIsNone(reading.ambient_temp_c)
    self.assertIsNone(reading.wipers_on)
    self.assertFalse(reading.seen_temp_frame)
    self.assertFalse(reading.seen_wiper_frame)

  def test_decode_valid_bus0_wiper_and_engine_climate_formats(self) -> None:
    wiper_on_dat = encode_ford_wiper_payload(wiper_stat=9)  # AUTO_LOW
    temp_cold_dat = encode_ford_engine_climate_payload(ambient_temp_c=1.5)

    # Capnp-like object form
    reading_obj = decode_ford_weather_can_frames(
      [
        SimpleNamespace(address=FORD_WIPER_STATUS_ADDR, dat=wiper_on_dat, src=0),
        SimpleNamespace(address=FORD_ENGINE_CLIMATE_ADDR, dat=temp_cold_dat, src=0),
      ]
    )
    self.assertTrue(reading_obj.seen_wiper_frame)
    self.assertTrue(reading_obj.seen_temp_frame)
    self.assertTrue(reading_obj.wipers_on)
    self.assertEqual(reading_obj.wiper_stat, 9)
    self.assertAlmostEqual(reading_obj.ambient_temp_c, 1.5, places=2)

    # Standard openpilot 4-tuple (address, bus_time, dat, src) + wiper AUTO_OFF (1 -> OFF!)
    wiper_auto_off_dat = encode_ford_wiper_payload(wiper_stat=1)
    temp_warm_dat = encode_ford_engine_climate_payload(ambient_temp_c=18.25)
    reading_tuple = decode_ford_weather_can_frames(
      [
        (FORD_WIPER_STATUS_ADDR, 12345, wiper_auto_off_dat, 0),
        (FORD_ENGINE_CLIMATE_ADDR, 12346, temp_warm_dat, 0),
      ]
    )
    self.assertTrue(reading_tuple.seen_wiper_frame)
    self.assertFalse(reading_tuple.wipers_on)
    self.assertEqual(reading_tuple.wiper_stat, 1)
    self.assertAlmostEqual(reading_tuple.ambient_temp_c, 18.25, places=2)


class TestWeatherGuardTwoTierLogic(unittest.TestCase):
  def test_nominal_dry_and_cam_snow_glare_never_solo_triggers_drop(self) -> None:
    guard = WeatherGuard()
    a_dry = guard.update(EgoState(v_ego_mps=18.0), dt=0.1)
    self.assertEqual(a_dry.tier, WeatherTier.DRY)
    self.assertFalse(a_dry.shadow_latched)
    self.assertAlmostEqual(a_dry.comfort_decel_scale, 1.0)
    self.assertAlmostEqual(a_dry.pre_coast_scale, 1.0)

    a_glare_no_temp = guard.update(EgoState(v_ego_mps=18.0, cam_snow_glare=True, ambient_temp_c=None), dt=0.1)
    self.assertEqual(a_glare_no_temp.tier, WeatherTier.DRY)
    self.assertFalse(a_glare_no_temp.shadow_latched)

    a_glare_warm = guard.update(EgoState(v_ego_mps=18.0, cam_snow_glare=True, ambient_temp_c=8.0), dt=0.1)
    self.assertEqual(a_glare_warm.tier, WeatherTier.DRY)
    self.assertFalse(a_glare_warm.shadow_latched)

    a_cold_dry = guard.update(EgoState(v_ego_mps=18.0, ambient_temp_c=-2.0, wipers_on=False, cam_snow_glare=False), dt=0.1)
    self.assertEqual(a_cold_dry.tier, WeatherTier.DRY)
    self.assertFalse(a_cold_dry.shadow_latched)

  def test_tier1_wet_triggers_and_config_scaling(self) -> None:
    guard = WeatherGuard()
    base_cfg = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)

    a_wipers = guard.update(EgoState(v_ego_mps=18.0, wipers_on=True, ambient_temp_c=10.0), dt=0.1)
    self.assertEqual(a_wipers.tier, WeatherTier.WET)
    self.assertFalse(a_wipers.shadow_latched)
    self.assertAlmostEqual(a_wipers.comfort_decel_scale, WET_COMFORT_DECEL_SCALE)
    self.assertAlmostEqual(a_wipers.pre_coast_scale, WET_PRE_COAST_SCALE)
    self.assertAlmostEqual(a_wipers.yellow_commit_decel_mps2, WET_YELLOW_COMMIT_DECEL_MPS2)

    wet_cfg = a_wipers.apply_to_config(base_cfg)
    self.assertAlmostEqual(wet_cfg.comfort_decel_max_mps2, 1.20, places=3)
    self.assertAlmostEqual(wet_cfg.emergency_decel_max_mps2, 2.50, places=3)
    self.assertAlmostEqual(wet_cfg.map_pre_coast_start_m, 225.0, places=3)
    self.assertAlmostEqual(wet_cfg.yellow_commit_decel_mps2, 1.50, places=3)

    a_clear = guard.update(EgoState(v_ego_mps=18.0, wipers_on=False, ambient_temp_c=10.0), dt=0.1)
    self.assertEqual(a_clear.tier, WeatherTier.DRY)

    # Brief (< 3.0s) cam_wet_glare must NOT trigger WET (temporal debounce)
    for _ in range(15):
      a_brief = guard.update(EgoState(v_ego_mps=18.0, cam_wet_glare=True), dt=0.1)
      self.assertEqual(a_brief.tier, WeatherTier.DRY)
    # Sustained (>= 3.0s total) cam_wet_glare triggers WET cleanly
    a_glare = a_brief
    for _ in range(16):
      a_glare = guard.update(EgoState(v_ego_mps=18.0, cam_wet_glare=True), dt=0.1)
    self.assertEqual(a_glare.tier, WeatherTier.WET)
    self.assertFalse(a_glare.shadow_latched)
    # Exit hysteresis keeps WET until clear for >= 3.0s
    a_still_wet = guard.update(EgoState(v_ego_mps=18.0, cam_wet_glare=False), dt=0.1)
    self.assertEqual(a_still_wet.tier, WeatherTier.WET)
    for _ in range(30):
      a_still_wet = guard.update(EgoState(v_ego_mps=18.0, cam_wet_glare=False), dt=0.1)
    self.assertEqual(a_still_wet.tier, WeatherTier.DRY)

    a_manual = guard.update(EgoState(v_ego_mps=18.0, weather_mode=int(WeatherMode.WET)), dt=0.1)
    self.assertEqual(a_manual.tier, WeatherTier.WET)
    self.assertFalse(a_manual.shadow_latched)

  def test_tier2_esp_active_latches_for_ignition_cycle_until_reset_or_manual_dry(self) -> None:
    guard = WeatherGuard()
    a1 = guard.update(EgoState(v_ego_mps=16.0, esp_active=True), dt=0.1)
    self.assertEqual(a1.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a1.shadow_latched)
    self.assertTrue(guard.shadow_latched)

    for mode in (WeatherMode.AUTO, WeatherMode.WET):
      a_stay = guard.update(EgoState(v_ego_mps=16.0, esp_active=False, weather_mode=int(mode)), dt=0.1)
      self.assertEqual(a_stay.tier, WeatherTier.SNOW_SHADOW)
      self.assertTrue(a_stay.shadow_latched)

    a_dry = guard.update(EgoState(v_ego_mps=16.0, weather_mode=int(WeatherMode.DRY)), dt=0.1)
    self.assertEqual(a_dry.tier, WeatherTier.DRY)
    self.assertFalse(a_dry.shadow_latched)
    self.assertFalse(guard.shadow_latched)

    guard.update(EgoState(v_ego_mps=16.0, esp_active=True), dt=0.1)
    self.assertTrue(guard.shadow_latched)
    guard.reset_latch()
    self.assertFalse(guard.shadow_latched)
    self.assertEqual(guard.update(EgoState(v_ego_mps=16.0), dt=0.1).tier, WeatherTier.DRY)

  def test_tier2_sustained_fwd_wheel_slip_threshold_duration_and_speed_gate(self) -> None:
    guard = WeatherGuard()

    for _ in range(10):
      a_low = guard.update(EgoState(v_ego_mps=4.5, wheel_slip_mps=2.5), dt=0.1)
      self.assertEqual(a_low.tier, WeatherTier.DRY)
      self.assertFalse(a_low.shadow_latched)

    for _ in range(2):
      a_brief = guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.6), dt=0.1)
      self.assertEqual(a_brief.tier, WeatherTier.DRY)
    guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=0.2), dt=0.1)
    self.assertFalse(guard.shadow_latched)

    for _ in range(10):
      a_small = guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.2), dt=0.1)
      self.assertEqual(a_small.tier, WeatherTier.DRY)

    self.assertEqual(guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.5), dt=0.1).tier, WeatherTier.DRY)
    self.assertEqual(guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.5), dt=0.1).tier, WeatherTier.DRY)
    a_latch = guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.5), dt=0.1)
    self.assertEqual(a_latch.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a_latch.shadow_latched)
    self.assertEqual(a_latch.reason, "wheel_slip_sustained")

  def test_tier2_freezing_temp_with_wipers_or_snow_glare_and_can_reading(self) -> None:
    guard1 = WeatherGuard()
    can_reading = decode_ford_weather_can_frames(
      [
        (FORD_WIPER_STATUS_ADDR, encode_ford_wiper_payload(wiper_stat=5), 0),  # MAN_LOW
        (FORD_ENGINE_CLIMATE_ADDR, encode_ford_engine_climate_payload(ambient_temp_c=1.0), 0),
      ]
    )
    a1 = guard1.update(EgoState(v_ego_mps=15.0), dt=0.1, can_reading=can_reading)
    self.assertEqual(a1.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a1.shadow_latched)

    guard2 = WeatherGuard()
    # Brief freezing snow glare (< 3.0s) must NOT latch SNOW_SHADOW
    for _ in range(15):
      a2_brief = guard2.update(EgoState(v_ego_mps=15.0, ambient_temp_c=2.0, cam_snow_glare=True), dt=0.1)
      self.assertFalse(a2_brief.shadow_latched)
    # Sustained (>= 3.0s) freezing snow glare latches SNOW_SHADOW
    a2 = a2_brief
    for _ in range(16):
      a2 = guard2.update(EgoState(v_ego_mps=15.0, ambient_temp_c=2.0, cam_snow_glare=True), dt=0.1)
    self.assertEqual(a2.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a2.shadow_latched)

    guard3 = WeatherGuard()
    a3 = guard3.update(EgoState(v_ego_mps=15.0, weather_mode=int(WeatherMode.SNOW_SHADOW)), dt=0.1)
    self.assertEqual(a3.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a3.shadow_latched)


if __name__ == "__main__":
  unittest.main()
