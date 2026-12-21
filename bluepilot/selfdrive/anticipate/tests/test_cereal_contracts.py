"""Real Cap'n Proto schema contract & upstream process-supervision tests.

Constructs genuine `pycapnp` messages directly from `openpilot/cereal/log.capnp` and
`openpilot/cereal/custom.capnp` (NEVER `SimpleNamespace` mocks!) to permanently eliminate
mock-schema drift bugs like `leadOne.status` vs `leadOne.present` and `ModelDataV2.frameDrops`
vs `frameDropPerc`/`frameAge`.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
import time
import unittest

from bluepilot.selfdrive.anticipate.daemon import (
  extract_ego_state,
  extract_health_snapshot,
  populate_anticipate_state_msg,
)
from bluepilot.selfdrive.anticipate.long_hook import apply_anticipate_longitudinal
from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  AudioCue,
  StopKind,
  TrafficLightState,
  WatchdogMode,
  WeatherTier,
)
from openpilot.selfdrive.ui.bp.mici.onroad.anticipate_indicator_mici import _extract_snapshot

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_real_schemas():
  from flywheel.hard_case_miner import CapnpRlogDecoder
  dec = CapnpRlogDecoder()
  return dec.load_schemas()


def _has_capnp() -> bool:
  try:
    import capnp  # noqa: F401
    return True
  except ImportError:
    return False


class _CapnpSubMaster:
  """Minimal SubMaster wrapper holding REAL deserialized Cap'n Proto struct readers."""

  def __init__(self, readers: dict[str, object], *, recv_time_s: float | None = None) -> None:
    now = time.monotonic() if recv_time_s is None else recv_time_s
    self._data = dict(readers)
    self.alive = {k: True for k in readers}
    self.valid = {k: True for k in readers}
    self.updated = {k: True for k in readers}
    self.recv_frame = {k: 10 for k in readers}
    self.recv_time = {k: now for k in readers}
    self.frame = 10

  def __getitem__(self, key: str):
    return self._data[key]

  def __contains__(self, key: str) -> bool:
    return key in self._data


@unittest.skipUnless(_has_capnp(), "pycapnp required for real cereal schema contract tests")
class TestRealCerealCapnpContracts(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    cls.log_capnp, cls.custom_capnp = _load_real_schemas()

  def _roundtrip_event(self, builder):
    raw = builder.to_bytes()
    with self.log_capnp.Event.from_bytes(raw) as reader:
      return reader.as_builder().as_reader()

  def test_radar_state_lead_one_uses_present_not_status(self) -> None:
    ev = self.log_capnp.Event.new_message()
    rs = ev.init("radarState")
    rs.leadOne.present = True
    rs.leadOne.dRel = 24.5
    rs.leadOne.vLead = 11.2
    reader = self._roundtrip_event(ev)

    # Confirm real schema has `present` and does NOT have `status`
    self.assertTrue(reader.radarState.leadOne.present)
    with self.assertRaises(AttributeError):
      _ = reader.radarState.leadOne.status

    sm = _CapnpSubMaster({"radarState": reader.radarState})
    ego = extract_ego_state(sm, 10.0)
    self.assertTrue(ego.lead_present)
    self.assertAlmostEqual(ego.lead_d_rel_m, 24.5, places=2)
    self.assertAlmostEqual(ego.lead_v_lead_mps, 11.2, places=2)

    # Non-finite dRel or present=False must NEVER report lead_present=True
    ev_nan = self.log_capnp.Event.new_message()
    rs_nan = ev_nan.init("radarState")
    rs_nan.leadOne.present = True
    rs_nan.leadOne.dRel = float("nan")
    reader_nan = self._roundtrip_event(ev_nan)
    ego_nan = extract_ego_state(_CapnpSubMaster({"radarState": reader_nan.radarState}), 10.1)
    self.assertFalse(ego_nan.lead_present)

    ev_off = self.log_capnp.Event.new_message()
    rs_off = ev_off.init("radarState")
    rs_off.leadOne.present = False
    rs_off.leadOne.dRel = 15.0
    reader_off = self._roundtrip_event(ev_off)
    ego_off = extract_ego_state(_CapnpSubMaster({"radarState": reader_off.radarState}), 10.2)
    self.assertFalse(ego_off.lead_present)

  def test_model_data_v2_uses_frame_drop_perc_and_frame_age_not_frame_drops(self) -> None:
    ev_mv2 = self.log_capnp.Event.new_message()
    mv2 = ev_mv2.init("modelV2")
    mv2.frameDropPerc = 2.5
    mv2.frameAge = 3
    mv2.modelExecutionTime = 0.027
    mv2_reader = self._roundtrip_event(ev_mv2).modelV2

    # Real ModelDataV2 does NOT have `frameDrops`
    with self.assertRaises(AttributeError):
      _ = mv2_reader.frameDrops

    ev_ds = self.log_capnp.Event.new_message()
    ds = ev_ds.init("deviceState")
    ds.cpuTempC = [59.0, 64.5]
    ds.cpuUsagePercent = [25, 20, 45, 30, 86, 40, 35, 50]
    ds_reader = self._roundtrip_event(ev_ds).deviceState

    ev_oe = self.log_capnp.Event.new_message()
    oe = ev_oe.init("onroadEvents", 1)
    oe[0].name = "selfdrivedLagging"
    oe_reader = self._roundtrip_event(ev_oe).onroadEvents

    ev_sd = self.log_capnp.Event.new_message()
    sd = ev_sd.init("selfdriveState")
    sd.alertText1 = "System Lagging"
    sd.alertType = "selfdrivedLagging/softDisable"
    sd_reader = self._roundtrip_event(ev_sd).selfdriveState

    sm = _CapnpSubMaster({
      "modelV2": mv2_reader,
      "deviceState": ds_reader,
      "onroadEvents": oe_reader,
      "selfdriveState": sd_reader,
    })
    health = extract_health_snapshot(sm, 100.0)
    self.assertAlmostEqual(health.cpu_temp_c, 64.5, places=1)
    self.assertAlmostEqual(health.modeld_frame_drop_perc, 2.5, places=2)
    self.assertAlmostEqual(health.modeld_exec_ms, 27.0, places=1)
    self.assertTrue(health.selfdrived_lagging)
    self.assertGreaterEqual(health.core4_usage_perc, 86.0)

  def test_anticipate_state_real_capnp_roundtrip_into_long_hook_and_mici_ui(self) -> None:
    decision = AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=False,
      actuate=True,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      stop_kind=StopKind.TRAFFIC_SIGNAL,
      light_state=TrafficLightState.RED,
      map_dist_m=64.0,
      vision_dist_m=58.5,
      fused_dist_m=59.2,
      confidence=0.92,
      v_target_mps=11.0,
      a_target_mps2=-1.45,
      x_virtual_stop_m=55.0,
      should_stop=True,
      active_node_id=123456789,
      latchout_active=False,
      watchdog_mode=WatchdogMode.THROTTLED_4HZ,
      cpu_temp_c=68.5,
      infer_ms=112.0,
      audio_cue=AudioCue.SOFT_LOCK_TICK,
      reason="red_light_stop",
      curve_v_target_mps=16.0,
      curve_active=False,
      weather_tier=WeatherTier.WET,
      weather_shadow_latched=False,
      regen_headroom=0.75,
      hv_soc_perc=61.5,
      speed_limit_mph=35,
      speed_limit_target_mps=17.88,
      green_light_ready=False,
      queue_looming_active=True,
      timestamp_s=50.0,
    )

    ev = self.log_capnp.Event.new_message()
    ant_builder = ev.init("anticipateState")
    populate_anticipate_state_msg(ant_builder, decision)
    ant_reader = self._roundtrip_event(ev).anticipateState

    # 1. Verify exact Cap'n Proto field values survive binary round-trip
    self.assertTrue(ant_reader.valid)
    self.assertTrue(ant_reader.enabled)
    self.assertFalse(ant_reader.shadowMode)
    self.assertTrue(ant_reader.actuate)
    self.assertEqual(str(ant_reader.state), "visionConfirmedBraking")
    self.assertEqual(str(ant_reader.stopKind), "trafficSignal")
    self.assertEqual(str(ant_reader.lightState), "red")
    self.assertEqual(str(ant_reader.watchdogMode), "throttled4Hz")
    self.assertEqual(str(ant_reader.audioCue), "softLockTick")
    self.assertAlmostEqual(float(ant_reader.fusedDistM), 59.2, places=2)
    self.assertAlmostEqual(float(ant_reader.aTargetMps2), -1.45, places=2)
    self.assertEqual(int(ant_reader.activeNodeId), 123456789)
    self.assertEqual(int(ant_reader.weatherTier), int(WeatherTier.WET))
    self.assertEqual(int(ant_reader.speedLimitMph), 35)
    self.assertTrue(ant_reader.queueLoomingActive)

    # 2. Feed REAL deserialized Cap'n Proto message into long_hook.apply_anticipate_longitudinal
    now = time.monotonic()
    sm = _CapnpSubMaster({"anticipateState": ant_reader}, recv_time_s=now - 0.05)
    cp = type("CP", (), {"openpilotLongitudinalControl": True})()
    out_a, out_stop = apply_anticipate_longitudinal(
      sm,
      cp,
      14.0,
      0.25,
      False,
      now_s=now,
    )
    self.assertAlmostEqual(out_a, -1.45, places=2)
    self.assertTrue(out_stop)

    # 3. Feed the EXACT SAME Cap'n Proto message into MICI UI _extract_snapshot
    snap = _extract_snapshot(ant_reader)
    self.assertTrue(snap.valid)
    self.assertEqual(snap.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertEqual(snap.stop_kind, StopKind.TRAFFIC_SIGNAL)
    self.assertEqual(snap.light_state, TrafficLightState.RED)
    self.assertEqual(snap.watchdog_mode, WatchdogMode.THROTTLED_4HZ)
    self.assertEqual(snap.weather_tier, WeatherTier.WET)
    self.assertEqual(snap.speed_limit_mph, 35)
    self.assertTrue(snap.queue_looming_active)


class TestProcessSupervisionAndHookContracts(unittest.TestCase):
  def test_services_py_registers_anticipate_state_with_1hz_qlog(self) -> None:
    src = (REPO_ROOT / "openpilot" / "cereal" / "services.py").read_text(encoding="utf-8")
    self.assertIn('"anticipateState": (True, 10., 10),', src)

  def test_car_events_exempts_ford_from_button_cancel_and_is_listed_in_hooks(self) -> None:
    ce_path = REPO_ROOT / "openpilot" / "selfdrive" / "car" / "car_events.py"
    src = ce_path.read_text(encoding="utf-8")
    ast.parse(src)
    self.assertIn("# BluePilot:", src)
    self.assertIn("# End BluePilot", src)
    self.assertIn("'ford'", src)
    self.assertIn("allow_button_cancel", src)

    hooks = (REPO_ROOT / ".github" / "bluepilot-hooks.txt").read_text(encoding="utf-8")
    listed = {ln.split("#", 1)[0].strip() for ln in hooks.splitlines()} - {""}
    self.assertIn("openpilot/selfdrive/car/car_events.py", listed)

  def test_longitudinal_planner_passes_monotonic_time_and_clamps_a_cruise(self) -> None:
    lp_src = (REPO_ROOT / "openpilot" / "selfdrive" / "controls" / "lib" / "longitudinal_planner.py").read_text(encoding="utf-8")
    ast.parse(lp_src)
    self.assertIn("now_s=time.monotonic()", lp_src)
    self.assertIn("min(self.a_cruise, float(self.output_a_target))", lp_src)

  def test_plannerd_and_ui_state_keep_anticipate_state_optional(self) -> None:
    plannerd_src = (REPO_ROOT / "openpilot" / "selfdrive" / "controls" / "plannerd.py").read_text(encoding="utf-8")
    self.assertIn("anticipateState", plannerd_src)
    self.assertIn("ignore_alive", plannerd_src)

    ui_state_src = (REPO_ROOT / "openpilot" / "selfdrive" / "ui" / "ui_state.py").read_text(encoding="utf-8")
    self.assertIn("anticipateState", ui_state_src)
    self.assertIn("is_bluepilot()", ui_state_src)

  def test_selfdrived_ignores_anticipated_and_hardwared_publishes_power_status(self) -> None:
    sd_src = (REPO_ROOT / "openpilot" / "selfdrive" / "selfdrived" / "selfdrived.py").read_text(encoding="utf-8")
    ast.parse(sd_src)
    self.assertIn("'anticipated'", sd_src)
    self.assertIn("self.ignored_processes", sd_src)

    hw_src = (REPO_ROOT / "openpilot" / "system" / "hardware" / "hardwared.py").read_text(encoding="utf-8")
    ast.parse(hw_src)
    self.assertIn("MaverickPowerStatus", hw_src)


if __name__ == "__main__":
  unittest.main()
