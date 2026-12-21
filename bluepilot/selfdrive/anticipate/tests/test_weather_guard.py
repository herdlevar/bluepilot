"""Unit tests for Two-Tier Snow & Rain Weather Auto-Guard and passive Ford CAN decode."""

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
  FORD_EXTERIOR_ENV_ADDR,
  WET_COMFORT_DECEL_SCALE,
  WET_PRE_COAST_SCALE,
  WET_YELLOW_COMMIT_DECEL_MPS2,
  WeatherGuard,
  decode_ford_weather_can_frames,
  encode_ford_body_info_3_payload,
  encode_ford_exterior_env_payload,
)


class TestFordWeatherCanDecoder(unittest.TestCase):
  def test_decode_absent_empty_and_malformed_frames_safely(self) -> None:
    empty = decode_ford_weather_can_frames(None)
    self.assertIsNone(empty.ambient_temp_c)
    self.assertIsNone(empty.wipers_on)
    self.assertFalse(empty.seen_temp_frame)
    self.assertFalse(empty.seen_wiper_frame)

    self.assertEqual(decode_ford_weather_can_frames([]).to_dict(), empty.to_dict())
    self.assertIsNone(decode_ford_weather_can_frames(123).ambient_temp_c)  # type: ignore[arg-type]

    # Malformed entries, short payloads, wrong buses, unknown addresses must never raise
    junk_frames = [
      None,
      ("bad",),
      {"address": FORD_BODY_INFO_3_FD1_ADDR, "dat": b"\x01", "src": 0},  # too short for byte 2
      {"address": FORD_BODY_INFO_3_FD1_ADDR, "dat": encode_ford_body_info_3_payload(wiper_stat=2), "src": 1},  # bus 1 ignored
      {"address": FORD_EXTERIOR_ENV_ADDR, "dat": encode_ford_exterior_env_payload(ambient_temp_c=1.0), "src": 2},  # bus 2 ignored
      {"address": 0x123, "dat": b"\x55" * 8, "src": 0},  # unrelated CAN ID
      SimpleNamespace(address=FORD_EXTERIOR_ENV_ADDR, dat=b"\x00\x00\x00\x00\x00\x00\x00\x00", src=0),  # raw 0x000 SNA
      SimpleNamespace(address=FORD_EXTERIOR_ENV_ADDR, dat=b"\xff\xc0\x00\x00\x00\x00\x00\x00", src=0),  # raw 0x3FF Fault
      SimpleNamespace(address=FORD_BODY_INFO_3_FD1_ADDR, dat=b"\x00\x00\x0f\x00\x00\x00\x00\x00", src=0),  # 0x0F Fault wiper
    ]
    reading = decode_ford_weather_can_frames(junk_frames)
    self.assertIsNone(reading.ambient_temp_c)
    self.assertIsNone(reading.wipers_on)
    self.assertFalse(reading.seen_temp_frame)
    self.assertFalse(reading.seen_wiper_frame)

  def test_decode_valid_bus0_body_info_and_exterior_env_formats(self) -> None:
    wiper_on_dat = encode_ford_body_info_3_payload(wiper_stat=2)
    temp_cold_dat = encode_ford_exterior_env_payload(ambient_temp_c=1.5)

    # Capnp-like object form
    reading_obj = decode_ford_weather_can_frames(
      [
        SimpleNamespace(address=FORD_BODY_INFO_3_FD1_ADDR, dat=wiper_on_dat, src=0),
        SimpleNamespace(address=FORD_EXTERIOR_ENV_ADDR, dat=temp_cold_dat, src=0),
      ]
    )
    self.assertTrue(reading_obj.seen_wiper_frame)
    self.assertTrue(reading_obj.seen_temp_frame)
    self.assertTrue(reading_obj.wipers_on)
    self.assertEqual(reading_obj.wiper_stat, 2)
    self.assertAlmostEqual(reading_obj.ambient_temp_c, 1.5, places=2)

    # Standard openpilot 4-tuple (address, bus_time, dat, src) + wiper OFF
    wiper_off_dat = encode_ford_body_info_3_payload(wiper_stat=0)
    temp_warm_dat = encode_ford_exterior_env_payload(ambient_temp_c=18.25)
    reading_tuple = decode_ford_weather_can_frames(
      [
        (FORD_BODY_INFO_3_FD1_ADDR, 12345, wiper_off_dat, 0),
        (FORD_EXTERIOR_ENV_ADDR, 12346, temp_warm_dat, 0),
      ]
    )
    self.assertTrue(reading_tuple.seen_wiper_frame)
    self.assertFalse(reading_tuple.wipers_on)
    self.assertEqual(reading_tuple.wiper_stat, 0)
    self.assertAlmostEqual(reading_tuple.ambient_temp_c, 18.25, places=2)

    # BodyInfo_3_FD1 door/lamp bits in bytes 0..1 MUST NOT be misinterpreted as ambient temperature
    noisy_body = bytearray(encode_ford_body_info_3_payload(wiper_stat=1))
    noisy_body[0] = 0x80
    noisy_body[1] = 0x00
    reading_body_only = decode_ford_weather_can_frames(
      [{"address": FORD_BODY_INFO_3_FD1_ADDR, "dat": bytes(noisy_body), "src": 0}]
    )
    self.assertTrue(reading_body_only.wipers_on)
    self.assertIsNone(reading_body_only.ambient_temp_c)
    self.assertFalse(reading_body_only.seen_temp_frame)


class TestWeatherGuardTwoTierLogic(unittest.TestCase):
  def test_nominal_dry_and_cam_snow_glare_never_solo_triggers_drop(self) -> None:
    guard = WeatherGuard()
    a_dry = guard.update(EgoState(v_ego_mps=18.0), dt=0.1)
    self.assertEqual(a_dry.tier, WeatherTier.DRY)
    self.assertFalse(a_dry.shadow_latched)
    self.assertAlmostEqual(a_dry.comfort_decel_scale, 1.0)
    self.assertAlmostEqual(a_dry.pre_coast_scale, 1.0)

    # Snow glare without freezing temp (None or > 2.0 C) must NOT solo-trigger SNOW_SHADOW
    a_glare_no_temp = guard.update(EgoState(v_ego_mps=18.0, cam_snow_glare=True, ambient_temp_c=None), dt=0.1)
    self.assertEqual(a_glare_no_temp.tier, WeatherTier.DRY)
    self.assertFalse(a_glare_no_temp.shadow_latched)

    a_glare_warm = guard.update(EgoState(v_ego_mps=18.0, cam_snow_glare=True, ambient_temp_c=8.0), dt=0.1)
    self.assertEqual(a_glare_warm.tier, WeatherTier.DRY)
    self.assertFalse(a_glare_warm.shadow_latched)

    # Freezing dry road (temp <= 2 C, no wipers, no snow glare) remains DRY
    a_cold_dry = guard.update(EgoState(v_ego_mps=18.0, ambient_temp_c=-2.0, wipers_on=False, cam_snow_glare=False), dt=0.1)
    self.assertEqual(a_cold_dry.tier, WeatherTier.DRY)
    self.assertFalse(a_cold_dry.shadow_latched)

  def test_tier1_wet_triggers_and_config_scaling(self) -> None:
    guard = WeatherGuard()
    base_cfg = HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)

    # Wipers ON -> WET
    a_wipers = guard.update(EgoState(v_ego_mps=18.0, wipers_on=True, ambient_temp_c=10.0), dt=0.1)
    self.assertEqual(a_wipers.tier, WeatherTier.WET)
    self.assertFalse(a_wipers.shadow_latched)
    self.assertAlmostEqual(a_wipers.comfort_decel_scale, WET_COMFORT_DECEL_SCALE)
    self.assertAlmostEqual(a_wipers.pre_coast_scale, WET_PRE_COAST_SCALE)
    self.assertAlmostEqual(a_wipers.yellow_commit_decel_mps2, WET_YELLOW_COMMIT_DECEL_MPS2)

    wet_cfg = a_wipers.apply_to_config(base_cfg)
    self.assertAlmostEqual(wet_cfg.comfort_decel_max_mps2, 1.20, places=3)
    self.assertAlmostEqual(wet_cfg.map_pre_coast_start_m, 225.0, places=3)
    self.assertAlmostEqual(wet_cfg.yellow_commit_decel_mps2, 1.50, places=3)

    # Wipers OFF -> returns to DRY (Tier 1 is not latched)
    a_clear = guard.update(EgoState(v_ego_mps=18.0, wipers_on=False, ambient_temp_c=10.0), dt=0.1)
    self.assertEqual(a_clear.tier, WeatherTier.DRY)

    # Specular wet glare -> WET
    a_glare = guard.update(EgoState(v_ego_mps=18.0, cam_wet_glare=True), dt=0.1)
    self.assertEqual(a_glare.tier, WeatherTier.WET)
    self.assertFalse(a_glare.shadow_latched)

    # Manual WET override -> WET even when dry sensors
    a_manual = guard.update(EgoState(v_ego_mps=18.0, weather_mode=int(WeatherMode.WET)), dt=0.1)
    self.assertEqual(a_manual.tier, WeatherTier.WET)
    self.assertFalse(a_manual.shadow_latched)

  def test_tier2_esp_active_latches_for_ignition_cycle_until_reset_or_manual_dry(self) -> None:
    guard = WeatherGuard()
    a1 = guard.update(EgoState(v_ego_mps=16.0, esp_active=True), dt=0.1)
    self.assertEqual(a1.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a1.shadow_latched)
    self.assertTrue(guard.shadow_latched)

    # Even after ESP clears and road appears dry or mode set to WET, latch persists!
    for mode in (WeatherMode.AUTO, WeatherMode.WET):
      a_stay = guard.update(EgoState(v_ego_mps=16.0, esp_active=False, weather_mode=int(mode)), dt=0.1)
      self.assertEqual(a_stay.tier, WeatherTier.SNOW_SHADOW)
      self.assertTrue(a_stay.shadow_latched)

    # Explicit manual DRY clears latch
    a_dry = guard.update(EgoState(v_ego_mps=16.0, weather_mode=int(WeatherMode.DRY)), dt=0.1)
    self.assertEqual(a_dry.tier, WeatherTier.DRY)
    self.assertFalse(a_dry.shadow_latched)
    self.assertFalse(guard.shadow_latched)

    # Re-latch and verify reset_latch() clears it cleanly
    guard.update(EgoState(v_ego_mps=16.0, esp_active=True), dt=0.1)
    self.assertTrue(guard.shadow_latched)
    guard.reset_latch()
    self.assertFalse(guard.shadow_latched)
    self.assertEqual(guard.update(EgoState(v_ego_mps=16.0), dt=0.1).tier, WeatherTier.DRY)

  def test_tier2_sustained_fwd_wheel_slip_threshold_duration_and_speed_gate(self) -> None:
    guard = WeatherGuard()

    # Low speed (<= 5.0 m/s): slip must NOT latch
    for _ in range(10):
      a_low = guard.update(EgoState(v_ego_mps=4.5, wheel_slip_mps=2.5), dt=0.1)
      self.assertEqual(a_low.tier, WeatherTier.DRY)
      self.assertFalse(a_low.shadow_latched)

    # High speed (> 5.0 m/s) brief transient slip (0.2 s < 0.3 s) then clears -> must NOT latch
    for _ in range(2):
      a_brief = guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.6), dt=0.1)
      self.assertEqual(a_brief.tier, WeatherTier.DRY)
    guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=0.2), dt=0.1)
    self.assertFalse(guard.shadow_latched)

    # Slip <= 1.2 m/s sustained -> must NOT latch
    for _ in range(10):
      a_small = guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.2), dt=0.1)
      self.assertEqual(a_small.tier, WeatherTier.DRY)

    # Sustained slip > 1.2 m/s at v_ego > 5.0 m/s for >= 0.3 s -> latches SNOW_SHADOW on 3rd 0.1 s tick!
    self.assertEqual(guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.5), dt=0.1).tier, WeatherTier.DRY)
    self.assertEqual(guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.5), dt=0.1).tier, WeatherTier.DRY)
    a_latch = guard.update(EgoState(v_ego_mps=12.0, wheel_slip_mps=1.5), dt=0.1)
    self.assertEqual(a_latch.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a_latch.shadow_latched)
    self.assertEqual(a_latch.reason, "wheel_slip_sustained")

  def test_tier2_freezing_temp_with_wipers_or_snow_glare_and_can_reading(self) -> None:
    # Freezing temp + wipers via CAN reading -> SNOW_SHADOW latch
    guard1 = WeatherGuard()
    can_reading = decode_ford_weather_can_frames(
      [
        (FORD_BODY_INFO_3_FD1_ADDR, encode_ford_body_info_3_payload(wiper_stat=1), 0),
        (FORD_EXTERIOR_ENV_ADDR, encode_ford_exterior_env_payload(ambient_temp_c=1.0), 0),
      ]
    )
    a1 = guard1.update(EgoState(v_ego_mps=15.0), dt=0.1, can_reading=can_reading)
    self.assertEqual(a1.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a1.shadow_latched)

    # Freezing temp (2.0 C boundary) + cam_snow_glare -> SNOW_SHADOW latch
    guard2 = WeatherGuard()
    a2 = guard2.update(EgoState(v_ego_mps=15.0, ambient_temp_c=2.0, cam_snow_glare=True), dt=0.1)
    self.assertEqual(a2.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a2.shadow_latched)

    # Manual SNOW_SHADOW mode -> SNOW_SHADOW latch
    guard3 = WeatherGuard()
    a3 = guard3.update(EgoState(v_ego_mps=15.0, weather_mode=int(WeatherMode.SNOW_SHADOW)), dt=0.1)
    self.assertEqual(a3.tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(a3.shadow_latched)


if __name__ == "__main__":
  unittest.main()
