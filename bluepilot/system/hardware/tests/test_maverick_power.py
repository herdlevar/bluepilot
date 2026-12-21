"""Unit tests for the Maverick Hybrid Smart OBD Power Manager."""
from __future__ import annotations

import errno
import importlib
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from bluepilot.system.hardware.maverick_power import (
  DEFAULT_AWAY_WINDOW_SEC,
  DEFAULT_HOME_WINDOW_MIN,
  DEFAULT_MAX_OFFROAD_WH,
  DEFAULT_MIN_VOLTAGE_V,
  DEV_STAY_AWAKE_MAX_S,
  HARD_VOLTAGE_MIN_OFFROAD_S,
  HOME_EARLY_IDLE_MIN_OFFROAD_S,
  MaverickPowerPolicy,
  PARAM_AWAY_WINDOW_SEC,
  PARAM_DEV_STAY_AWAKE,
  PARAM_DISABLE_POWER_DOWN,
  PARAM_ENABLED,
  PARAM_FAVORITE_SSID,
  PARAM_FORCE_POWER_DOWN,
  PARAM_HOME_WINDOW_MIN,
  PARAM_MAX_OFFROAD_WH,
  PARAM_MIN_VOLTAGE,
  PARAM_VBATT_PAUSE_CHARGING,
  PARKED_WAKE_AWAY_WINDOW_S,
  UPLOAD_ATTR_VALUE,
  VoltageMovingAverage,
  get_current_wifi_ssid,
  is_ssh_session_active,
  is_sync_lease_active,
  is_upload_queue_idle,
  normalize_ssid,
)


class FakeParams:
  """Minimal in-memory Params double matching openpilot Params API."""

  def __init__(self, initial: dict | None = None):
    self._store: dict = dict(initial or {})

  def get(self, key: str, block: bool = False, return_default: bool = False):
    return self._store.get(key)

  def get_bool(self, key: str, block: bool = False) -> bool:
    val = self._store.get(key, False)
    if isinstance(val, bytes):
      return val == b"1"
    if isinstance(val, str):
      return val.strip().lower() in ("1", "true")
    return bool(val)

  def put(self, key: str, val, block: bool = False) -> None:
    self._store[key] = val

  def put_bool(self, key: str, val: bool, block: bool = False) -> None:
    self._store[key] = bool(val)


class FakeClock:
  def __init__(self, start: float = 100.0):
    self.now = float(start)

  def __call__(self) -> float:
    return self.now

  def advance(self, dt: float) -> float:
    self.now += dt
    return self.now


class TestVoltageMovingAverage(unittest.TestCase):
  def test_ten_second_window_rejects_transient_dip(self):
    filt = VoltageMovingAverage(window_s=10.0)
    # 10 seconds of steady 12.60 V at 1 Hz
    for t in range(10):
      avg = filt.update(12.60, float(t))
    self.assertAlmostEqual(avg, 12.60, places=5)

    # Brief 2-second door-lock / relay dip to 11.80 V
    avg1 = filt.update(11.80, 10.0)
    avg2 = filt.update(11.80, 11.0)
    self.assertGreater(avg1, DEFAULT_MIN_VOLTAGE_V)
    self.assertGreater(avg2, DEFAULT_MIN_VOLTAGE_V)
    self.assertAlmostEqual(avg2, 12.44, places=3)

    # Recovers to 12.60 V
    avg3 = filt.update(12.60, 12.0)
    self.assertAlmostEqual(avg3, 12.44, places=3)

  def test_sustained_drop_settles_within_ten_seconds(self):
    filt = VoltageMovingAverage(window_s=10.0)
    # 10s steady at 12.60 V at 2 Hz (matching hardwared DT_HW=0.5s)
    for i in range(20):
      filt.update(12.60, i * 0.5)
    self.assertAlmostEqual(filt.value, 12.60, places=5)

    # Sustained drop to 12.20 V for 10 seconds
    for i in range(20, 40):
      filt.update(12.20, i * 0.5)
    self.assertAlmostEqual(filt.value, 12.20, places=5)

  def test_non_monotonic_clock_resets_window(self):
    filt = VoltageMovingAverage(window_s=10.0)
    filt.update(12.60, 50.0)
    avg = filt.update(12.10, 10.0)
    self.assertAlmostEqual(avg, 12.10, places=5)
    self.assertEqual(filt.sample_count, 1)


class TestMaverickPowerPolicy(unittest.TestCase):
  def _make_policy(
    self,
    params_init: dict | None = None,
    current_ssid: str | None = "HomeWiFi",
    upload_idle: bool = False,
    start_time: float = 100.0,
  ) -> tuple[MaverickPowerPolicy, FakeParams, FakeClock, dict]:
    base = {
      PARAM_ENABLED: True,
      PARAM_FAVORITE_SSID: "HomeWiFi",
      PARAM_HOME_WINDOW_MIN: DEFAULT_HOME_WINDOW_MIN,
      PARAM_AWAY_WINDOW_SEC: DEFAULT_AWAY_WINDOW_SEC,
      PARAM_MIN_VOLTAGE: DEFAULT_MIN_VOLTAGE_V,
      PARAM_MAX_OFFROAD_WH: DEFAULT_MAX_OFFROAD_WH,
      PARAM_VBATT_PAUSE_CHARGING: 11.8,
      PARAM_DEV_STAY_AWAKE: False,
    }
    if params_init:
      base.update(params_init)
    params = FakeParams(base)
    clock = FakeClock(start_time)
    state = {"ssid": current_ssid, "upload_idle": upload_idle}
    policy = MaverickPowerPolicy(
      params=params,
      wifi_ssid_getter=lambda: state["ssid"],
      upload_idle_checker=lambda: state["upload_idle"],
      clock=clock,
    )
    return policy, params, clock, state

  def test_disabled_by_default_reports_disabled(self):
    params = FakeParams({})
    policy = MaverickPowerPolicy(params=params, wifi_ssid_getter=lambda: "HomeWiFi", upload_idle_checker=lambda: True)
    self.assertFalse(policy.is_enabled())
    self.assertFalse(policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=0.0, started_seen=True, now=5000.0))
    status = policy.get_power_status()
    self.assertEqual(status["state"], "disabled")
    self.assertIsNone(status["shutdown_reason"])

  def test_home_wifi_window_full_12_minutes_when_uploads_pending(self):
    policy, _, clock, _ = self._make_policy(current_ssid="HomeWiFi", upload_idle=False, start_time=100.0)
    offroad_ts = clock.now
    policy.update(12600.0, ignition=False, now=clock.now)

    # Stay awake through 120s and up to 719s while uploads are pending
    for elapsed in (30.0, 120.0, 300.0, 719.0):
      t = offroad_ts + elapsed
      policy.update(12600.0, ignition=False, now=t)
      self.assertFalse(
        policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=t, power_used_uwh=0.5e6),
        f"Should stay awake on home Wi-Fi at {elapsed}s while uploads pending",
      )
      status = policy.get_power_status()
      self.assertEqual(status["state"], "home_wifi_window")
      self.assertTrue(status["home_wifi"])
      self.assertIsNone(status["shutdown_reason"])

    # Shut down at 12 minutes (720s)
    t_end = offroad_ts + DEFAULT_HOME_WINDOW_MIN * 60.0
    policy.update(12600.0, ignition=False, now=t_end)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=t_end, power_used_uwh=0.8e6),
    )
    status = policy.get_power_status()
    self.assertEqual(status["state"], "shutting_down")
    self.assertEqual(status["shutdown_reason"], "home_window_timeout")
    self.assertEqual(status["offroad_s"], 720.0)

  def test_home_wifi_early_idle_shutdown_after_120s(self):
    policy, _, clock, env = self._make_policy(current_ssid="HomeWiFi", upload_idle=True, start_time=200.0)
    offroad_ts = clock.now
    policy.update(12650.0, ignition=False, now=offroad_ts)

    # Before 120s offroad, do not shut down early even if upload queue is already idle
    t_before = offroad_ts + HOME_EARLY_IDLE_MIN_OFFROAD_S - 1.0
    policy.update(12650.0, ignition=False, now=t_before)
    self.assertFalse(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=t_before, power_used_uwh=0.1e6),
    )

    # At 120s offroad with upload queue idle -> early shutdown
    t_idle = offroad_ts + HOME_EARLY_IDLE_MIN_OFFROAD_S
    policy.update(12650.0, ignition=False, now=t_idle)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=t_idle, power_used_uwh=0.1e6),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "home_uploads_idle")

    # Verify late idle transition (busy at 120s, idle at 240s)
    env["upload_idle"] = False
    self.assertFalse(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 180.0, power_used_uwh=0.2e6),
    )
    env["upload_idle"] = True
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 240.0, power_used_uwh=0.2e6),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "home_uploads_idle")

  def test_home_wifi_marginal_voltage_uses_away_window(self):
    # Voltage at 12.37V: above 12.35V hard floor, but below max(12.35 + 0.05, 12.40) = 12.40V home healthy margin
    policy, _, clock, _ = self._make_policy(current_ssid="HomeWiFi", upload_idle=False, start_time=100.0)
    offroad_ts = clock.now
    policy.update(12370.0, ignition=False, now=offroad_ts + 30.0)
    self.assertFalse(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 30.0),
    )
    policy.update(12370.0, ignition=False, now=offroad_ts + DEFAULT_AWAY_WINDOW_SEC)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + DEFAULT_AWAY_WINDOW_SEC),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "voltage_margin_timeout")

  def test_home_healthy_voltage_honors_custom_obd_min_voltage(self):
    # With OBD-calibrated MaverickPowerMinVoltage=11.95V, home_healthy_v = 12.00V (0.05V margin)
    policy, _, clock, _ = self._make_policy(
      params_init={PARAM_MIN_VOLTAGE: 11.95},
      current_ssid="HomeWiFi",
      upload_idle=False,
      start_time=100.0,
    )
    offroad_ts = clock.now
    policy.update(12080.0, ignition=False, now=offroad_ts + DEFAULT_AWAY_WINDOW_SEC)
    self.assertFalse(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + DEFAULT_AWAY_WINDOW_SEC),
    )
    self.assertEqual(policy.get_power_status()["state"], "home_wifi_window")

    # Below 12.00V (11.98V) still falls back to away_window due to the 0.05V margin
    policy_low, _, clock_low, _ = self._make_policy(
      params_init={PARAM_MIN_VOLTAGE: 11.95},
      current_ssid="HomeWiFi",
      upload_idle=False,
      start_time=100.0,
    )
    offroad_ts_low = clock_low.now
    policy_low.update(11980.0, ignition=False, now=offroad_ts_low + DEFAULT_AWAY_WINDOW_SEC)
    self.assertTrue(
      policy_low.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts_low, started_seen=True, now=offroad_ts_low + DEFAULT_AWAY_WINDOW_SEC),
    )
    self.assertEqual(policy_low.get_power_status()["shutdown_reason"], "voltage_margin_timeout")

  def test_away_from_home_wifi_shuts_down_at_120s(self):
    for ssid_case in ("CoffeeShopWiFi", None, ""):
      with self.subTest(current_ssid=ssid_case):
        policy, _, clock, _ = self._make_policy(current_ssid=ssid_case, upload_idle=False, start_time=500.0)
        offroad_ts = clock.now
        policy.update(12700.0, ignition=False, now=offroad_ts)

        t_before = offroad_ts + DEFAULT_AWAY_WINDOW_SEC - 1.0
        policy.update(12700.0, ignition=False, now=t_before)
        self.assertFalse(
          policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=t_before),
        )
        self.assertEqual(policy.get_power_status()["state"], "away_window")
        self.assertFalse(policy.get_power_status()["home_wifi"])

        # Shuts down at 120s (bypassing stock DELAY_SHUTDOWN_TIME_S = 300s)
        t_away = offroad_ts + DEFAULT_AWAY_WINDOW_SEC
        policy.update(12700.0, ignition=False, now=t_away)
        self.assertTrue(
          policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=t_away),
        )
        self.assertEqual(policy.get_power_status()["shutdown_reason"], "away_window")

  def test_unset_favorite_ssid_treated_as_away(self):
    policy, _, clock, _ = self._make_policy(params_init={PARAM_FAVORITE_SSID: ""}, current_ssid="SomeWiFi", start_time=100.0)
    offroad_ts = clock.now
    policy.update(12700.0, ignition=False, now=offroad_ts + DEFAULT_AWAY_WINDOW_SEC)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + DEFAULT_AWAY_WINDOW_SEC),
    )
    self.assertFalse(policy.get_power_status()["home_wifi"])
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "away_window")

  def test_hard_voltage_floor_30s_cutoff_and_transient_dip_rejection(self):
    policy, _, clock, _ = self._make_policy(current_ssid="HomeWiFi", upload_idle=False, start_time=100.0)
    offroad_ts = clock.now

    # 30s steady healthy 12.60 V
    for t in range(30):
      policy.update(12600.0, ignition=False, now=offroad_ts + t)

    # Brief 2s dip to 11.80 V at t=30..31s -> 10s moving average stays > 12.35V -> rejected!
    policy.update(11800.0, ignition=False, now=offroad_ts + 30.0)
    self.assertFalse(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 30.0),
    )
    policy.update(11800.0, ignition=False, now=offroad_ts + 31.0)
    self.assertFalse(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 31.0),
    )
    self.assertGreater(policy.filtered_voltage_v, DEFAULT_MIN_VOLTAGE_V)

    # Now sustained drop to 12.20 V for 10s -> 10s moving average falls below 12.35V -> triggers shutdown!
    for step in range(32, 42):
      policy.update(12200.0, ignition=False, now=offroad_ts + step)
    self.assertLess(policy.filtered_voltage_v, DEFAULT_MIN_VOLTAGE_V)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 41.0),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "low_voltage")

  def test_hard_voltage_floor_respects_30s_minimum_and_bypasses_min_on_time(self):
    policy, _, clock, _ = self._make_policy(current_ssid="HomeWiFi", upload_idle=False, start_time=10.0)
    offroad_ts = clock.now

    # Sustained low voltage 12.10V from start, with started_seen=False and now < 3600s
    for step in range(int(HARD_VOLTAGE_MIN_OFFROAD_S)):
      policy.update(12100.0, ignition=False, now=offroad_ts + step)

    # At 29s offroad: not yet
    self.assertFalse(
      policy.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts,
        started_seen=False,
        now=offroad_ts + HARD_VOLTAGE_MIN_OFFROAD_S - 1.0,
      ),
    )

    # At 30s offroad: triggers immediately (bypassing 5-min DELAY_SHUTDOWN_TIME_S and 1-hour MIN_ON_TIME_S)
    policy.update(12100.0, ignition=False, now=offroad_ts + HARD_VOLTAGE_MIN_OFFROAD_S)
    self.assertTrue(
      policy.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts,
        started_seen=False,
        now=offroad_ts + HARD_VOLTAGE_MIN_OFFROAD_S,
      ),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "low_voltage")

  def test_hard_voltage_floor_respects_higher_vbatt_pause_charging(self):
    # User raised vbatt_pause_charging to 12.50 V (> default MaverickPowerMinVoltage 12.35 V)
    policy, _, clock, _ = self._make_policy(
      params_init={PARAM_MIN_VOLTAGE: 12.35, PARAM_VBATT_PAUSE_CHARGING: 12.50},
      current_ssid="HomeWiFi",
      start_time=100.0,
    )
    offroad_ts = clock.now
    policy.update(12450.0, ignition=False, now=offroad_ts + HARD_VOLTAGE_MIN_OFFROAD_S)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + HARD_VOLTAGE_MIN_OFFROAD_S),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "low_voltage")

  def test_offroad_energy_cap_immediate_shutdown(self):
    policy, _, clock, _ = self._make_policy(current_ssid="HomeWiFi", upload_idle=False, start_time=100.0)
    offroad_ts = clock.now
    policy.update(12700.0, ignition=False, now=offroad_ts + 10.0, power_used_uwh=1.99e6)

    # Below 2.0 Wh -> stay awake
    self.assertFalse(
      policy.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts,
        started_seen=True,
        now=offroad_ts + 10.0,
        power_used_uwh=1.99e6,
      ),
    )

    # At 2.0 Wh (2e6 uWh) -> immediate shutdown even at 10s offroad
    self.assertTrue(
      policy.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts,
        started_seen=True,
        now=offroad_ts + 10.0,
        power_used_uwh=2.0e6,
      ),
    )
    status = policy.get_power_status()
    self.assertEqual(status["shutdown_reason"], "energy_cap")
    self.assertAlmostEqual(status["energy_wh"], 2.0, places=3)

  def test_dev_stay_awake_60m_override_voltage_safety_and_ignition_reset(self):
    policy, params, clock, _ = self._make_policy(
      params_init={PARAM_DEV_STAY_AWAKE: True},
      current_ssid="HomeWiFi",
      upload_idle=True,
      start_time=100.0,
    )
    offroad_ts = clock.now
    policy.update(12650.0, ignition=False, now=offroad_ts)

    # Stays awake past away window (120s), idle upload window (120s), home window (12m), and 2.0 Wh cap up to 59m59s
    for elapsed in (120.0, 720.0, DEV_STAY_AWAKE_MAX_S - 1.0):
      t = offroad_ts + elapsed
      policy.update(12650.0, ignition=False, now=t)
      self.assertFalse(
        policy.should_shutdown(
          ignition=False,
          in_car=True,
          offroad_timestamp=offroad_ts,
          started_seen=False,
          now=t,
          power_used_uwh=3.5e6,
        ),
        f"DevStayAwake should keep device awake at {elapsed}s when voltage is healthy",
      )
      self.assertEqual(policy.get_power_status()["state"], "dev_stay_awake")

    # At 60 minutes (3600s) -> shuts down
    t_60m = offroad_ts + DEV_STAY_AWAKE_MAX_S
    policy.update(12650.0, ignition=False, now=t_60m)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=False, now=t_60m),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "dev_stay_awake_timeout")

    # Voltage safety override: if voltage drops below 12.35V during DevStayAwake, MUST still shut down after 30s!
    policy2, params2, clock2, _ = self._make_policy(
      params_init={PARAM_DEV_STAY_AWAKE: True},
      current_ssid="HomeWiFi",
      upload_idle=False,
      start_time=100.0,
    )
    offroad_ts2 = clock2.now
    for step in range(int(HARD_VOLTAGE_MIN_OFFROAD_S) + 1):
      policy2.update(12200.0, ignition=False, now=offroad_ts2 + step)
    self.assertTrue(
      policy2.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts2,
        started_seen=True,
        now=offroad_ts2 + HARD_VOLTAGE_MIN_OFFROAD_S,
      ),
    )
    self.assertEqual(policy2.get_power_status()["shutdown_reason"], "low_voltage")

    # Ignition=True auto-resets MaverickDevStayAwake param
    self.assertTrue(params.get_bool(PARAM_DEV_STAY_AWAKE))
    policy.update(14200.0, ignition=True, now=t_60m + 5.0)
    self.assertFalse(params.get_bool(PARAM_DEV_STAY_AWAKE))

    # Also auto-resets via should_shutdown(ignition=True) directly
    params2.put_bool(PARAM_DEV_STAY_AWAKE, True)
    self.assertFalse(policy2.should_shutdown(ignition=True, in_car=True, offroad_timestamp=None, started_seen=True))
    self.assertFalse(params2.get_bool(PARAM_DEV_STAY_AWAKE))

  def test_parked_wakeup_protection_bypasses_one_hour_min_on_time(self):
    # Away parked CAN/FordPass wake (started_seen=False, now=100s << 3600s): shuts down at 90s
    policy_away, _, clock_away, _ = self._make_policy(current_ssid=None, start_time=10.0)
    offroad_ts = clock_away.now
    policy_away.update(12650.0, ignition=False, now=offroad_ts + PARKED_WAKE_AWAY_WINDOW_S - 1.0)
    self.assertFalse(
      policy_away.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts,
        started_seen=False,
        now=offroad_ts + PARKED_WAKE_AWAY_WINDOW_S - 1.0,
      ),
    )
    self.assertEqual(policy_away.get_power_status()["state"], "parked_wakeup")

    policy_away.update(12650.0, ignition=False, now=offroad_ts + PARKED_WAKE_AWAY_WINDOW_S)
    self.assertTrue(
      policy_away.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts,
        started_seen=False,
        now=offroad_ts + PARKED_WAKE_AWAY_WINDOW_S,
      ),
    )
    self.assertEqual(policy_away.get_power_status()["shutdown_reason"], "parked_wakeup")

    # Home Wi-Fi parked wake (started_seen=False): shuts down at MaverickPowerAwayWindowSec (120s), not 12m or 1h
    policy_home, _, clock_home, _ = self._make_policy(current_ssid="HomeWiFi", upload_idle=False, start_time=10.0)
    offroad_ts_h = clock_home.now
    policy_home.update(12650.0, ignition=False, now=offroad_ts_h + DEFAULT_AWAY_WINDOW_SEC - 1.0)
    self.assertFalse(
      policy_home.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts_h,
        started_seen=False,
        now=offroad_ts_h + DEFAULT_AWAY_WINDOW_SEC - 1.0,
      ),
    )
    policy_home.update(12650.0, ignition=False, now=offroad_ts_h + DEFAULT_AWAY_WINDOW_SEC)
    self.assertTrue(
      policy_home.should_shutdown(
        ignition=False,
        in_car=True,
        offroad_timestamp=offroad_ts_h,
        started_seen=False,
        now=offroad_ts_h + DEFAULT_AWAY_WINDOW_SEC,
      ),
    )
    self.assertEqual(policy_home.get_power_status()["shutdown_reason"], "parked_wakeup")

  def test_disable_power_down_force_power_down_and_not_in_car(self):
    # Not in car (bench) -> never shuts down automatically
    policy, params, clock, _ = self._make_policy(current_ssid=None, start_time=100.0)
    offroad_ts = clock.now
    policy.update(11900.0, ignition=False, now=offroad_ts + 500.0)
    self.assertFalse(
      policy.should_shutdown(ignition=False, in_car=False, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 500.0, power_used_uwh=5e6),
    )
    self.assertEqual(policy.get_power_status()["state"], "not_in_car")

    # DisablePowerDown -> prevents automatic shutdown
    params.put_bool(PARAM_DISABLE_POWER_DOWN, True)
    self.assertFalse(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 500.0, power_used_uwh=5e6),
    )
    self.assertEqual(policy.get_power_status()["state"], "power_down_disabled")

    # ForcePowerDown -> overrides DisablePowerDown and not_in_car
    params.put_bool(PARAM_FORCE_POWER_DOWN, True)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=False, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 5.0),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "force_power_down")

  def test_custom_params_and_invalid_param_fallbacks(self):
    # Custom values honored
    policy, _, clock, _ = self._make_policy(
      params_init={
        PARAM_HOME_WINDOW_MIN: 5,
        PARAM_AWAY_WINDOW_SEC: 60,
        PARAM_MIN_VOLTAGE: 12.45,
        PARAM_MAX_OFFROAD_WH: 1.5,
      },
      current_ssid="HomeWiFi",
      upload_idle=False,
      start_time=100.0,
    )
    offroad_ts = clock.now
    policy.update(12600.0, ignition=False, now=offroad_ts + 300.0)
    self.assertTrue(
      policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=True, now=offroad_ts + 300.0),
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "home_window_timeout")

    # Malformed / negative values safely fall back to Maverick defaults
    bad_policy, _, _, _ = self._make_policy(
      params_init={
        PARAM_HOME_WINDOW_MIN: -5,
        PARAM_AWAY_WINDOW_SEC: "bad",
        PARAM_MIN_VOLTAGE: float("nan"),
        PARAM_MAX_OFFROAD_WH: 0.0,
      },
      current_ssid=None,
      start_time=100.0,
    )
    bad_policy.update(12650.0, ignition=False, now=219.0)
    self.assertFalse(bad_policy.should_shutdown(False, True, 100.0, True, now=219.0))
    bad_policy.update(12650.0, ignition=False, now=220.0)
    self.assertTrue(bad_policy.should_shutdown(False, True, 100.0, True, now=220.0))

  def test_wifi_checker_injection_and_cache_ttl(self):
    calls = [0]

    def checker(fav_ssid: str) -> bool:
      calls[0] += 1
      return fav_ssid == "GarageNet"

    params = FakeParams({PARAM_ENABLED: True, PARAM_FAVORITE_SSID: "GarageNet"})
    policy = MaverickPowerPolicy(params=params, wifi_checker=checker, upload_idle_checker=lambda: False, check_interval_s=5.0)
    policy.update(12650.0, ignition=False, now=100.0)

    self.assertFalse(policy.should_shutdown(False, True, 100.0, True, now=101.0))
    self.assertEqual(calls[0], 1)
    # Within 5s TTL -> uses cached result
    self.assertFalse(policy.should_shutdown(False, True, 100.0, True, now=104.0))
    self.assertEqual(calls[0], 1)
    # Past 5s TTL -> probes again
    self.assertFalse(policy.should_shutdown(False, True, 100.0, True, now=106.5))
    self.assertEqual(calls[0], 2)

  def test_get_power_status_schema_and_helpers(self):
    policy, _, _, _ = self._make_policy(current_ssid="HomeWiFi", upload_idle=False, start_time=100.0)
    policy.update(12550.0, ignition=False, now=110.0, power_used_uwh=750_000.0)
    policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=100.0, started_seen=True, now=150.0, power_used_uwh=750_000.0)
    status = policy.get_power_status()
    self.assertEqual(set(status.keys()), {"state", "voltage_lpf_v", "offroad_s", "energy_wh", "home_wifi", "shutdown_reason"})
    self.assertEqual(status["state"], "home_wifi_window")
    self.assertAlmostEqual(status["voltage_lpf_v"], 12.55, places=3)
    self.assertAlmostEqual(status["offroad_s"], 50.0, places=1)
    self.assertAlmostEqual(status["energy_wh"], 0.75, places=4)
    self.assertTrue(status["home_wifi"])
    self.assertIsNone(status["shutdown_reason"])

    # Disconnect resets voltage filter cleanly
    self.assertIsNone(policy.update(None, ignition=False, now=155.0))
    self.assertIsNone(policy.filtered_voltage_v)

    # SSID normalization (bytes, NUL padding, iPhone curly apostrophe)
    self.assertEqual(normalize_ssid(b"Jared\xe2\x80\x99s WiFi\x00\x00"), "Jared's WiFi")
    self.assertEqual(normalize_ssid(None), "")

    # Non-Linux graceful fallback for get_current_wifi_ssid
    with mock.patch("bluepilot.system.hardware.maverick_power.sys.platform", "win32"):
      self.assertIsNone(get_current_wifi_ssid())

  def test_upload_queue_idle_filesystem_scan(self):
    # AthenadUploadQueue non-empty makes upload queue non-idle immediately
    self.assertFalse(is_upload_queue_idle(params=FakeParams({"AthenadUploadQueue": [{"id": "1"}]})))

    with tempfile.TemporaryDirectory() as tmpdir:
      seg_dir = os.path.join(tmpdir, "00000001--abc--0")
      locked_dir = os.path.join(tmpdir, "00000002--def--0")
      os.makedirs(seg_dir)
      os.makedirs(locked_dir)
      qlog_path = os.path.join(seg_dir, "qlog.zst")
      with open(qlog_path, "wb") as f:
        f.write(b"data")
      with open(os.path.join(locked_dir, "qlog.zst"), "wb") as f:
        f.write(b"data")
      with open(os.path.join(locked_dir, "qlog.zst.lock"), "wb") as f:
        f.write(b"")

      uploaded_paths: set[str] = set()

      def fake_getxattr(path: str, attr: str) -> bytes:
        if path in uploaded_paths:
          return UPLOAD_ATTR_VALUE
        raise OSError(errno.ENODATA, "no xattr")

      with mock.patch.object(os, "getxattr", fake_getxattr, create=True):
        # Pending qlog.zst -> NOT idle
        self.assertFalse(is_upload_queue_idle(params=FakeParams({}), log_root=tmpdir))
        # Once qlog.zst is marked uploaded (locked_dir skipped like uploader.py) -> idle!
        uploaded_paths.add(qlog_path)
        self.assertTrue(is_upload_queue_idle(params=FakeParams({}), log_root=tmpdir))


class TestPowerMonitoringHookIntegration(unittest.TestCase):
  """Verify surgical hook in openpilot/system/hardware/power_monitoring.py.

  Exercises stock parity (MaverickSmartPower=False), non-BluePilot fallback
  (is_bluepilot()=False), and Maverick policy delegation (MaverickSmartPower=True),
  working cleanly on both Linux and Windows.
  """

  def _make_module_stubs(self, fake_params: FakeParams):
    class _StubHardware:
      power_draw = 4.0

      def get_current_power_draw(self):
        return self.power_draw

    class _StubCloudlog:
      def exception(self, *args, **kwargs):
        pass

    class _StubStatlog:
      def gauge(self, *args, **kwargs):
        pass

    stub_hw = _StubHardware()

    params_mod = types.ModuleType("openpilot.common.params")
    params_mod.Params = lambda: fake_params

    hw_mod = types.ModuleType("openpilot.common.hardware")
    hw_mod.HARDWARE = stub_hw

    swag_mod = types.ModuleType("openpilot.common.swaglog")
    swag_mod.cloudlog = _StubCloudlog()

    statsd_mod = types.ModuleType("openpilot.sunnypilot.system.statsd")
    statsd_mod.statlog = _StubStatlog()

    patches = {
      "openpilot.common.params": params_mod,
      "openpilot.common.hardware": hw_mod,
      "openpilot.common.swaglog": swag_mod,
      "openpilot.sunnypilot.system.statsd": statsd_mod,
    }
    return patches, stub_hw

  def test_disabled_preserves_exact_stock_behavior_and_clock_calls(self):
    fake_params = FakeParams({"MaverickSmartPower": False})
    patches, stub_hw = self._make_module_stubs(fake_params)
    stub_hw.power_draw = 4.0

    ticks = [0.0]

    def monotonic_tick():
      ticks[0] += 1.0
      return ticks[0]

    with mock.patch.dict(sys.modules, patches):
      sys.modules.pop("openpilot.system.hardware.power_monitoring", None)
      pm_mod = importlib.import_module("openpilot.system.hardware.power_monitoring")
      with mock.patch.object(pm_mod.time, "monotonic", side_effect=monotonic_tick):
        pm = pm_mod.PowerMonitoring()
        # Stock integration parity: 51 ticks -> exactly 50 seconds of integration (NO extra monotonic() calls!)
        for _ in range(51):
          pm.calculate(12000.0, False)
        expected_uwh = (50.0 / 3600.0) * 4.0 * 1e6
        self.assertAlmostEqual(pm.get_power_used(), expected_uwh, delta=10.0)

        # Stock DELAY_SHUTDOWN_TIME_S (300s) still enforced when MaverickSmartPower is False
        pm.car_battery_capacity_uWh = 0
        offroad_ts = ticks[0]
        ticks[0] = offroad_ts + pm_mod.DELAY_SHUTDOWN_TIME_S - 1.0
        self.assertFalse(pm.should_shutdown(False, True, offroad_ts, True))
        ticks[0] = offroad_ts + pm_mod.DELAY_SHUTDOWN_TIME_S
        self.assertTrue(pm.should_shutdown(False, True, offroad_ts, True))

        # Stock MIN_ON_TIME_S (3600s) still enforced when started_seen=False and MaverickSmartPower=False
        ticks[0] = offroad_ts + 400.0
        self.assertFalse(pm.should_shutdown(False, True, offroad_ts, False))

  def test_non_bluepilot_disables_hook_cleanly(self):
    fake_params = FakeParams({PARAM_ENABLED: True})
    patches, _ = self._make_module_stubs(fake_params)

    with mock.patch.dict(sys.modules, patches):
      sys.modules.pop("openpilot.system.hardware.power_monitoring", None)
      pm_mod = importlib.import_module("openpilot.system.hardware.power_monitoring")
      with mock.patch.object(pm_mod, "is_bluepilot", return_value=False):
        pm = pm_mod.PowerMonitoring()
        self.assertIsNone(pm._maverick_policy)
        self.assertIsNone(pm.get_power_status())

  def test_enabled_delegates_parked_wake_energy_cap_and_ignition_reset(self):
    fake_params = FakeParams({
      PARAM_ENABLED: True,
      PARAM_FAVORITE_SSID: "HomeWiFi",
      PARAM_AWAY_WINDOW_SEC: 120,
      PARAM_MIN_VOLTAGE: 12.35,
      PARAM_MAX_OFFROAD_WH: 2.0,
      PARAM_DEV_STAY_AWAKE: False,
    })
    patches, stub_hw = self._make_module_stubs(fake_params)
    stub_hw.power_draw = 0.0
    clock = FakeClock(100.0)

    with mock.patch.dict(sys.modules, patches):
      sys.modules.pop("openpilot.system.hardware.power_monitoring", None)
      pm_mod = importlib.import_module("openpilot.system.hardware.power_monitoring")
      with mock.patch.object(pm_mod.time, "monotonic", side_effect=clock):
        pm = pm_mod.PowerMonitoring()
        self.assertIsNotNone(pm._maverick_policy)
        pm._maverick_policy._wifi_ssid_getter = lambda: None
        pm._maverick_policy._wifi_cache_s = 0.0

        # 1. Parked wake (started_seen=False) away from home shuts down at 90s instead of 3600s
        offroad_ts = clock.now
        for _ in range(int(PARKED_WAKE_AWAY_WINDOW_S)):
          pm.calculate(12650.0, False)
          clock.advance(1.0)
        self.assertTrue(pm.should_shutdown(False, True, offroad_ts, False))
        self.assertEqual(pm.get_power_status()["shutdown_reason"], "parked_wakeup")

        # 2. Disconnect resets voltage filter cleanly
        pm.calculate(None, False)
        self.assertIsNone(pm._maverick_policy.filtered_voltage_v)

        # 3. Real integrated energy reaches 2.0 Wh cap -> immediate shutdown even on home Wi-Fi
        pm._maverick_policy._wifi_ssid_getter = lambda: "HomeWiFi"
        pm._maverick_policy._upload_idle_checker = lambda: False
        pm._maverick_policy._upload_cache_s = 0.0
        stub_hw.power_draw = 3600.0  # 1 Wh per second for fast deterministic test
        offroad_ts2 = clock.now
        pm.calculate(12700.0, False)
        clock.advance(1.0)
        pm.calculate(12700.0, False)
        self.assertFalse(pm.should_shutdown(False, True, offroad_ts2, True))
        clock.advance(1.0)
        pm.calculate(12700.0, False)
        self.assertTrue(pm.should_shutdown(False, True, offroad_ts2, True))
        self.assertEqual(pm.get_power_status()["shutdown_reason"], "energy_cap")

        # 4. Ignition=True resets MaverickDevStayAwake even when offroad_timestamp is None
        fake_params.put_bool(PARAM_DEV_STAY_AWAKE, True)
        self.assertFalse(pm.should_shutdown(True, True, None, True))
        self.assertFalse(fake_params.get_bool(PARAM_DEV_STAY_AWAKE))


class TestMaverickPowerPhase2SshAndSyncLease(unittest.TestCase):
  def test_is_ssh_session_active_parses_proc_net_tcp_port_22(self):
    with tempfile.TemporaryDirectory() as tmp:
      tcp_file = os.path.join(tmp, "tcp")
      # Only LISTEN (0A) on port 22 (0016) + ESTABLISHED (01) on port 80 (0050) -> False
      with open(tcp_file, "w", encoding="utf-8") as fh:
        fh.write("  sl  local_address rem_address   st\n")
        fh.write("   0: 00000000:0016 00000000:0000 0A\n")
        fh.write("   1: 8056A8C0:0050 3A56A8C0:C001 01\n")
      self.assertFalse(is_ssh_session_active(proc_net_paths=(tcp_file,), port=22))

      # Add ESTABLISHED (01) on port 22 (0016) -> True
      with open(tcp_file, "a", encoding="utf-8") as fh:
        fh.write("   2: 8056A8C0:0016 3A56A8C0:D123 01\n")
      self.assertTrue(is_ssh_session_active(proc_net_paths=(tcp_file,), port=22))

  def test_is_sync_lease_active_respects_expiry_and_ttl(self):
    with tempfile.TemporaryDirectory() as tmp:
      lease = os.path.join(tmp, "maverick_sync_lease")
      self.assertFalse(is_sync_lease_active(lease_path=lease, now_wall=1000.0))

      # Future explicit unix expiry timestamp -> True
      with open(lease, "w", encoding="utf-8") as fh:
        fh.write("1300.0\n")
      self.assertTrue(is_sync_lease_active(lease_path=lease, max_age_s=600.0, now_wall=1000.0))

      # Past explicit expiry timestamp -> False
      with open(lease, "w", encoding="utf-8") as fh:
        fh.write("900.0\n")
      self.assertFalse(is_sync_lease_active(lease_path=lease, max_age_s=600.0, now_wall=1000.0))

      # Non-numeric text falls back to mtime TTL
      with open(lease, "w", encoding="utf-8") as fh:
        fh.write("hil_soak pid=123\n")
      os.utime(lease, (1000.0, 1000.0))
      self.assertTrue(is_sync_lease_active(lease_path=lease, max_age_s=600.0, now_wall=1200.0))
      self.assertFalse(is_sync_lease_active(lease_path=lease, max_age_s=600.0, now_wall=1700.0))

  def test_ssh_and_sync_lease_prevent_95s_cutoff_while_1235v_and_2wh_always_win(self):
    params = FakeParams({
      PARAM_ENABLED: True,
      PARAM_FAVORITE_SSID: "HomeWiFi",
      PARAM_HOME_WINDOW_MIN: DEFAULT_HOME_WINDOW_MIN,
      PARAM_AWAY_WINDOW_SEC: DEFAULT_AWAY_WINDOW_SEC,
      PARAM_MIN_VOLTAGE: DEFAULT_MIN_VOLTAGE_V,
      PARAM_MAX_OFFROAD_WH: DEFAULT_MAX_OFFROAD_WH,
      PARAM_DEV_STAY_AWAKE: False,
    })
    clock = FakeClock(100.0)
    env = {"ssh": True, "lease": False, "ssid": "HomeWiFi"}
    policy = MaverickPowerPolicy(
      params=params,
      wifi_ssid_getter=lambda: env["ssid"],
      upload_idle_checker=lambda: True,
      ssh_active_checker=lambda: env["ssh"],
      sync_lease_checker=lambda: env["lease"],
      clock=clock,
    )
    offroad_ts = clock.now
    # Simulate parked wake (started_seen=False) past 95s with active SSH & healthy 12.60V -> MUST STAY AWAKE!
    for elapsed in (30.0, 95.0, 150.0, 300.0):
      t = offroad_ts + elapsed
      policy.update(12600.0, ignition=False, now=t)
      self.assertFalse(
        policy.should_shutdown(
          ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=False, now=t, power_used_uwh=0.4e6,
        ),
        f"Active SSH session killed prematurely at {elapsed}s!",
      )
    st = policy.get_power_status_payload()
    self.assertTrue(st["ssh_active"])
    self.assertEqual(st["state"], "ssh_sync_active")
    self.assertIn("voltage_lpf_v", st)
    self.assertIn("sync_lease_active", st)
    self.assertIn("shutdown_in_s", st)

    # Also test sync_lease keeping awake when SSH is False
    env["ssh"] = False
    env["lease"] = True
    t_lease = offroad_ts + 320.0
    policy.update(12600.0, ignition=False, now=t_lease)
    self.assertFalse(
      policy.should_shutdown(
        ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=False, now=t_lease, power_used_uwh=0.5e6,
      )
    )
    self.assertTrue(policy.get_power_status_payload()["sync_lease_active"])

    # Hard 12.35V voltage floor MUST override BOTH SSH and sync_lease immediately!
    env["ssh"] = True
    env["lease"] = True
    for i in range(15):
      t_low = t_lease + 10.0 + i
      policy.update(12280.0, ignition=False, now=t_low)
    self.assertTrue(
      policy.should_shutdown(
        ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=False, now=t_lease + 25.0, power_used_uwh=0.5e6,
      )
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "low_voltage")

    # Hard 2.0 Wh energy cap MUST override BOTH SSH and sync_lease immediately!
    for i in range(15):
      policy.update(12650.0, ignition=False, now=t_lease + 40.0 + i)
    self.assertTrue(
      policy.should_shutdown(
        ignition=False, in_car=True, offroad_timestamp=offroad_ts, started_seen=False, now=t_lease + 55.0, power_used_uwh=2.1e6,
      )
    )
    self.assertEqual(policy.get_power_status()["shutdown_reason"], "energy_cap")


if __name__ == "__main__":
  unittest.main()
