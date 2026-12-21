"""End-to-end integration tests for BluePilot Maverick Anticipatory Pilot & Smart Power.

Verifies:
- `AnticipateDaemon` -> `MapAnchorTracker` -> `SignVisionPipeline` -> `AnticipatePlanner`
  -> `apply_anticipate_longitudinal` -> `AnticipateHudServer` end-to-end data flow
- Shadow Mode bit-for-bit pass-through vs Active Mode virtual stop wall & leadOne priority
- Maverick PSCM-aware curve speed envelope lookahead from `modelV2` and `mapd`
- `MaverickPowerPolicy` integration with `AnticipateHudServer` power status
- `openpilot/common/params_keys.h` declarations, flags, types, and safe defaults
- `openpilot/cereal/custom.capnp`, `log.capnp`, and `services.py` `CustomReserved19` slot integrity
- `.github/bluepilot-hooks.txt` consistency and `# BluePilot:` hook markers
- `process_config.py`, `longitudinal_planner.py`, `plannerd.py`, `hud_renderer_bp.py`, `bluepilot.py` wiring
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from urllib.request import urlopen

from bluepilot.selfdrive.anticipate.daemon import (
  AnticipateDaemon,
  _AUDIO_CUE_TO_CAPNP,
  _OPTIONAL_SUB_SERVICES,
  _STOP_KIND_TO_CAPNP,
  _DictParamsFallback,
  compute_adaptive_vision_hz,
  discover_stage1_config,
  discover_stage2_config,
  extract_ego_state,
  extract_health_snapshot,
  extract_upcoming_curves,
  populate_anticipate_state_msg,
)
from bluepilot.selfdrive.anticipate.hud_server import AnticipateHudServer
from bluepilot.selfdrive.anticipate.long_hook import apply_anticipate_longitudinal
from bluepilot.selfdrive.anticipate.map_anchor import MapAnchorTracker, OsmNodeRecord, OsmSpatialIndex
from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  AudioCue,
  SpeedLimitMode,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogStatus,
  WeatherMode,
  WeatherTier,
)
from bluepilot.selfdrive.anticipate.vision_daemon import RawDetection, SignVisionPipeline, Stage1Detector
from bluepilot.selfdrive.anticipate.weather_guard import (
  FORD_ENGINE_CLIMATE_ADDR,
  FORD_WIPER_STATUS_ADDR,
  encode_ford_engine_climate_payload,
  encode_ford_wiper_payload,
)
from bluepilot.system.hardware.maverick_power import MaverickPowerPolicy
from openpilot.selfdrive.ui.bp.mici.onroad.anticipate_indicator_mici import (
  AnticipateAudioCueMapper,
  _extract_snapshot,
  compute_indicator_visual,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


def _north_lat_offset(base_lat: float, meters_north: float) -> float:
  return base_lat + (meters_north / 111_132.0)


class _MockSubMaster:
  """Minimal `messaging.SubMaster` stand-in supporting dict/index access and alive/valid maps."""

  def __init__(self, initial: dict[str, object]) -> None:
    self.data: dict[str, object] = dict(initial)
    self.alive: dict[str, bool] = {k: True for k in initial}
    self.valid: dict[str, bool] = {k: True for k in initial}
    self.update_count: int = 0

  def __getitem__(self, key: str) -> object:
    return self.data[key]

  def update(self, timeout: int = 0) -> None:
    del timeout
    self.update_count += 1


class _MockPubMaster:
  """Minimal `messaging.PubMaster` stand-in capturing published messages."""

  def __init__(self) -> None:
    self.sent: list[tuple[str, object]] = []

  def send(self, service: str, msg: object) -> None:
    self.sent.append((service, msg))


class _MockCP:
  def __init__(self, openpilot_long: bool = True) -> None:
    self.openpilotLongitudinalControl = openpilot_long


def _build_base_sm(
  *,
  lat: float = 37.5000,
  lon: float = -122.0000,
  bearing_deg: float = 0.0,
  v_ego: float = 18.0,
  v_cruise_kph: float = 72.0,
  gas_pressed: bool = False,
  standstill: bool = False,
  resume_pressed: bool = False,
  cpu_temp_c: float = 62.0,
  curve_omega_z: float = 0.0,
) -> _MockSubMaster:
  btn_events = []
  if resume_pressed:
    btn_events.append(SimpleNamespace(type="resumeCruise", pressed=True))

  xs = [float(i * 5.0) for i in range(33)]
  ys = [0.0 for _ in xs]
  oz = [curve_omega_z if x >= 35.0 else 0.0 for x in xs]
  vx = [max(v_ego, 1.0) for _ in xs]

  return _MockSubMaster(
    {
      "carState": SimpleNamespace(
        vEgo=v_ego,
        aEgo=0.0,
        vCruise=v_cruise_kph,
        gasPressed=gas_pressed,
        brakePressed=False,
        standstill=standstill,
        yawRate=0.0,
        buttonEvents=btn_events,
        cruiseState=SimpleNamespace(enabled=True),
      ),
      "selfdriveState": SimpleNamespace(enabled=True, experimentalMode=False),
      "liveLocationKalman": SimpleNamespace(
        positionGeodetic=SimpleNamespace(value=[lat, lon, 10.0], valid=True),
        calibratedOrientationNED=SimpleNamespace(value=[0.0, 0.0, math.radians(bearing_deg)], valid=True),
        angularVelocityCalibrated=SimpleNamespace(value=[0.0, 0.0, 0.0], valid=True),
      ),
      "modelV2": SimpleNamespace(
        position=SimpleNamespace(x=xs, y=ys),
        orientationRate=SimpleNamespace(z=oz),
        velocity=SimpleNamespace(x=vx),
        frameDropPerc=0.0,
        modelExecutionTime=0.016,
      ),
      "radarState": SimpleNamespace(leadOne=SimpleNamespace(present=False, dRel=100.0)),
      "deviceState": SimpleNamespace(cpuTempC=[cpu_temp_c - 2.0, cpu_temp_c]),
    }
  )


class TestEndToEndDaemonPipeline(unittest.TestCase):
  def setUp(self) -> None:
    self.base_lat = 37.5000
    self.base_lon = -122.0000
    stop_lat = _north_lat_offset(self.base_lat, 140.0)
    self.osm_index = OsmSpatialIndex.create_in_memory(
      [
        OsmNodeRecord(
          node_id=9001001,
          lat=stop_lat,
          lon=self.base_lon,
          kind=StopKind.STOP_SIGN,
          bearing_deg=0.0,
          oneway=False,
          way_id=501,
          speed_limit_mps=20.0,
        )
      ]
    )
    self.tracker = MapAnchorTracker(self.osm_index)

  def tearDown(self) -> None:
    self.osm_index.close()

  def test_shadow_mode_publishes_full_telemetry_with_zero_actuation(self) -> None:
    params = _DictParamsFallback(
      {
        "AnticipateEnabled": True,
        "AnticipateShadowMode": True,
        "AnticipateHudEnabled": False,
        "AnticipateRegenProfile": 0,
      }
    )
    sm = _build_base_sm(lat=self.base_lat, lon=self.base_lon, v_ego=18.0)
    pm = _MockPubMaster()
    hud = AnticipateHudServer(host="127.0.0.1", port=0)
    hud.start()
    self.addCleanup(hud.stop)

    daemon = AnticipateDaemon(
      params=params,
      sm=sm,
      pm=pm,
      map_tracker=self.tracker,
      hud_server=hud,
      enable_cereal=False,
      enable_visionipc=False,
    )
    self.addCleanup(daemon.close)

    # Tick 1: OSM anchor 140m ahead -> MAP_PRE_COAST in Shadow Mode
    dec = daemon.tick(now_s=100.0, detections_override=[])
    self.assertTrue(dec.enabled)
    self.assertTrue(dec.shadow_mode)
    self.assertFalse(dec.actuate)
    self.assertEqual(dec.state, AnticipateStateCode.MAP_PRE_COAST)
    self.assertAlmostEqual(dec.map_dist_m, 140.0, delta=2.0)
    self.assertEqual(dec.active_node_id, 9001001)
    self.assertEqual(daemon.published_count, 1)
    self.assertEqual(pm.sent[-1][0], "anticipateState")

    # Populate capnp-shaped mock message & feed to long_hook -> bit-for-bit unchanged
    capnp_msg = populate_anticipate_state_msg(SimpleNamespace(), dec)
    sm.data["anticipateState"] = capnp_msg
    sm.alive["anticipateState"] = True
    sm.valid["anticipateState"] = True

    a_out, stop_out = apply_anticipate_longitudinal(sm, _MockCP(True), 18.0, 0.35, False)
    self.assertEqual(a_out, 0.35)
    self.assertFalse(stop_out)

    # Verify HUD `/api/state` reflects live telemetry and zero-client idle gate is intact
    self.assertFalse(hud.has_clients())
    with urlopen(f"http://127.0.0.1:{hud.port}/api/state", timeout=3.0) as resp:
      payload = json.loads(resp.read().decode("utf-8"))
    self.assertEqual(payload["anticipate"]["state_name"], "MAP_PRE_COAST")
    self.assertTrue(payload["anticipate"]["shadow_mode"])
    self.assertFalse(payload["anticipate"]["actuate"])
    self.assertEqual(payload["anticipate"]["active_node_id"], 9001001)

  def test_active_mode_full_lifecycle_lead_priority_and_override(self) -> None:
    params = _DictParamsFallback(
      {
        "AnticipateEnabled": True,
        "AnticipateShadowMode": False,
        "AnticipateHudEnabled": False,
        "AnticipateRegenProfile": 0,
      }
    )
    pm = _MockPubMaster()
    sm = _build_base_sm(lat=self.base_lat, lon=self.base_lon, v_ego=18.0)
    daemon = AnticipateDaemon(
      params=params,
      sm=sm,
      pm=pm,
      map_tracker=self.tracker,
      enable_cereal=False,
      enable_visionipc=False,
    )
    self.addCleanup(daemon.close)

    # 1. Map pre-coast at 140m
    dec_coast = daemon.tick(now_s=10.0, detections_override=[])
    self.assertEqual(dec_coast.state, AnticipateStateCode.MAP_PRE_COAST)
    self.assertTrue(dec_coast.actuate)
    self.assertLess(dec_coast.a_target_mps2, 0.0)
    self.assertGreaterEqual(dec_coast.a_target_mps2, -0.75)

    # 2. Vision confirms stop sign at 75m -> VISION_CONFIRMED_BRAKING
    sm.data["liveLocationKalman"] = SimpleNamespace(
      positionGeodetic=SimpleNamespace(value=[_north_lat_offset(self.base_lat, 65.0), self.base_lon, 10.0], valid=True),
      calibratedOrientationNED=SimpleNamespace(value=[0.0, 0.0, 0.0], valid=True),
      angularVelocityCalibrated=SimpleNamespace(value=[0.0, 0.0, 0.0], valid=True),
    )
    det = VisionDetection(
      track_id=1,
      cls="stop_sign",
      stop_kind=StopKind.STOP_SIGN,
      confidence=0.91,
      distance_m=75.0,
      in_forward_cone=True,
      right_of_path=True,
      hits=6,
      closing_rate_mps=15.0,
    )
    dec_brake = daemon.tick(now_s=10.1, detections_override=[det])
    for t_step in range(2, 18):
      dec_brake = daemon.tick(now_s=10.0 + t_step * 0.1, detections_override=[det])
    self.assertEqual(dec_brake.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertTrue(dec_brake.actuate)
    self.assertLess(dec_brake.a_target_mps2, -0.5)

    # Feed into long_hook: ACC cruise wants +0.4 -> anticipate pulls it down to dec_brake.a_target_mps2
    sm.data["anticipateState"] = populate_anticipate_state_msg(SimpleNamespace(), dec_brake)
    sm.alive["anticipateState"] = True
    sm.valid["anticipateState"] = True
    a_cmd, _ = apply_anticipate_longitudinal(sm, _MockCP(True), 18.0, 0.4, False)
    self.assertAlmostEqual(a_cmd, dec_brake.a_target_mps2, places=3)

    # Top safety priority: real leadOne braking at -2.9 m/s^2 ALWAYS wins over anticipate
    a_lead_wins, _ = apply_anticipate_longitudinal(sm, _MockCP(True), 18.0, -2.9, False)
    self.assertEqual(a_lead_wins, -2.9)

    # 3. Arrive at stop line with v_ego < 0.1 -> STOPPED_HOLD
    sm.data["carState"].vEgo = 0.03
    sm.data["carState"].standstill = True
    sm.data["liveLocationKalman"].positionGeodetic.value = [_north_lat_offset(self.base_lat, 137.5), self.base_lon, 10.0]
    det_near = VisionDetection(
      track_id=1,
      cls="stop_sign",
      stop_kind=StopKind.STOP_SIGN,
      confidence=0.92,
      distance_m=2.5,
      in_forward_cone=True,
      right_of_path=True,
      hits=20,
      closing_rate_mps=0.0,
    )
    dec_hold = daemon.tick(now_s=15.0, detections_override=[det_near])
    self.assertEqual(dec_hold.state, AnticipateStateCode.STOPPED_HOLD)
    self.assertTrue(dec_hold.should_stop)

    # 4. Driver taps gas -> DRIVER_RELEASED_LATCHOUT, then lifts gas -> stays latched out (no re-slam)
    sm.data["carState"].gasPressed = True
    dec_rel = daemon.tick(now_s=15.1, detections_override=[det_near])
    self.assertEqual(dec_rel.state, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT)
    self.assertTrue(dec_rel.latchout_active)
    self.assertFalse(dec_rel.actuate)

    sm.data["carState"].gasPressed = False
    sm.data["carState"].vEgo = 2.5
    sm.data["carState"].standstill = False
    dec_after_lift = daemon.tick(now_s=15.5, detections_override=[det_near])
    self.assertEqual(dec_after_lift.state, AnticipateStateCode.DRIVER_RELEASED_LATCHOUT)
    self.assertFalse(dec_after_lift.actuate)

  def test_pscm_curve_envelope_wired_from_modelv2_to_hud_and_long_hook(self) -> None:
    params = _DictParamsFallback(
      {
        "AnticipateEnabled": True,
        "AnticipateShadowMode": False,
        "AnticipateHudEnabled": False,
        "AnticipateRegenProfile": 0,
      }
    )
    # 22 m/s approaching sharp curve kappa = 0.22 / 22 = 0.010 m^-1 (~100m radius) at 40m ahead
    # PSCM cap 1.65 m/s^2 -> v_curve = sqrt(1.65 / 0.010) = 12.85 m/s
    sm = _build_base_sm(lat=38.0, lon=-120.0, v_ego=22.0, v_cruise_kph=90.0, curve_omega_z=0.22)
    curves = extract_upcoming_curves(sm, daemon_ego := _build_ego_for_curve(22.0))
    self.assertTrue(len(curves) > 0)
    self.assertGreater(max(k for _, k in curves), 0.008)
    del daemon_ego

    hud = AnticipateHudServer(host="127.0.0.1", port=0)
    hud.start()
    self.addCleanup(hud.stop)

    daemon = AnticipateDaemon(
      params=params,
      sm=sm,
      pm=_MockPubMaster(),
      map_tracker=MapAnchorTracker(None),
      hud_server=hud,
      enable_cereal=False,
      enable_visionipc=False,
    )
    self.addCleanup(daemon.close)

    dec = daemon.tick(now_s=20.0, detections_override=[])
    for step in range(1, 12):
      dec = daemon.tick(now_s=20.0 + step * 0.1, detections_override=[])
    self.assertEqual(dec.state, AnticipateStateCode.CLEAR)
    self.assertTrue(dec.curve_active)
    self.assertGreater(dec.curve_v_target_mps, 0.0)
    self.assertLess(dec.curve_v_target_mps, 16.0)
    self.assertTrue(dec.actuate)
    self.assertLess(dec.a_target_mps2, -0.3)

    capnp_msg = populate_anticipate_state_msg(SimpleNamespace(), dec)
    self.assertTrue(capnp_msg.curveActive)
    self.assertAlmostEqual(capnp_msg.curveVTargetMps, dec.curve_v_target_mps, places=3)

    sm.data["anticipateState"] = capnp_msg
    sm.alive["anticipateState"] = True
    sm.valid["anticipateState"] = True
    a_cmd, stop_out = apply_anticipate_longitudinal(sm, _MockCP(True), 22.0, 0.2, False)
    self.assertLess(a_cmd, -0.3)
    self.assertFalse(stop_out)

    snap = hud.get_state_snapshot()
    self.assertTrue(snap["anticipate"]["curve_active"])
    self.assertAlmostEqual(snap["anticipate"]["curve_v_target_mps"], dec.curve_v_target_mps, places=3)

  def test_maverick_power_status_integrates_with_hud(self) -> None:
    params = _DictParamsFallback(
      {
        "MaverickSmartPower": True,
        "MaverickPowerHomeWindowMin": 12,
        "MaverickPowerAwayWindowSec": 120,
        "MaverickPowerMinVoltage": 12.35,
        "MaverickPowerMaxOffroadWh": 2.0,
        "MaverickDevStayAwake": False,
        "WifiFavoriteSSID": "MaverickHomeWiFi",
        "vbatt_pause_charging": 11.8,
      }
    )
    policy = MaverickPowerPolicy(
      params=params,
      wifi_ssid_getter=lambda: "MaverickHomeWiFi",
      upload_idle_checker=lambda: False,
    )
    policy.update(12_550.0, ignition=False, now=100.0, power_used_uwh=250_000.0)
    should_shut = policy.should_shutdown(ignition=False, in_car=True, offroad_timestamp=50.0, started_seen=True, now=100.0)
    self.assertFalse(should_shut)
    status = policy.get_power_status()
    self.assertTrue(status["home_wifi"])
    self.assertAlmostEqual(status["voltage_lpf_v"], 12.55, places=2)

    hud = AnticipateHudServer(host="127.0.0.1", port=0)
    hud.update_state(decision=AnticipateDecision(), watchdog=WatchdogStatus(), power=status)
    snap = hud.get_state_snapshot()
    self.assertEqual(snap["power"]["state"], status["state"])
    self.assertTrue(snap["power"]["home_wifi"])

  def test_vision_pipeline_to_daemon_to_mici_indicator_and_audio_cues(self) -> None:
    import numpy as np

    # Mock Stage1 backend returning a stop sign ~60m ahead (bh = 0.75 * 2648 / 60 ~= 33 px) on right of path
    def fake_stage1(_crop_rgb, crop_meta):
      cx = crop_meta.frame_w * 0.56
      cy = crop_meta.frame_h * 0.44
      return [
        RawDetection(
          cls="stop_sign",
          confidence=0.90,
          bbox_px=(cx - 16.5, cy - 16.5, cx + 16.5, cy + 16.5),
          bbox_norm=((cx - 16.5) / crop_meta.frame_w, (cy - 16.5) / crop_meta.frame_h,
                     (cx + 16.5) / crop_meta.frame_w, (cy + 16.5) / crop_meta.frame_h),
        )
      ]

    pipeline = SignVisionPipeline(stage1=Stage1Detector(backend=fake_stage1), apply_isolation=False)
    params = _DictParamsFallback(
      {
        "AnticipateEnabled": True,
        "AnticipateShadowMode": True,
        "AnticipateHudEnabled": False,
        "AnticipateRegenProfile": 0,
      }
    )
    sm = _build_base_sm(lat=_north_lat_offset(self.base_lat, 80.0), lon=self.base_lon, v_ego=15.0)
    daemon = AnticipateDaemon(
      params=params,
      sm=sm,
      pm=_MockPubMaster(),
      map_tracker=self.tracker,
      vision_pipeline=pipeline,
      enable_cereal=False,
      enable_visionipc=False,
    )
    self.addCleanup(daemon.close)

    rgb = np.zeros((1208, 1928, 3), dtype=np.uint8)
    dec = daemon.tick(now_s=50.0, rgb_frame=rgb)
    self.assertEqual(dec.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertGreater(dec.vision_dist_m, 40.0)
    self.assertLess(dec.vision_dist_m, 80.0)

    # Convert published capnp-shaped message through MICI indicator snapshot & visual state
    capnp_msg = populate_anticipate_state_msg(SimpleNamespace(), dec)
    ui_snap = _extract_snapshot(capnp_msg)
    visual = compute_indicator_visual(ui_snap, metric=True)
    self.assertTrue(visual.visible)
    self.assertEqual(visual.mode_tag, "VISION_CONFIRMED_BRAKING")
    self.assertEqual(visual.icon_shape, "octagon")
    self.assertTrue(visual.show_shadow_badge)

    # Verify audio cue transition mapper stays silent in shadow by default and fires soft tick when emit_in_shadow=True
    quiet_mapper = AnticipateAudioCueMapper()
    self.assertEqual(
      quiet_mapper.update(
        ui_snap.state,
        watchdog_mode=ui_snap.watchdog_mode,
        enabled=ui_snap.enabled,
        shadow_mode=ui_snap.shadow_mode,
        timestamp_s=50.0,
      ),
      AudioCue.NONE,
    )
    cue_mapper = AnticipateAudioCueMapper(emit_in_shadow=True)
    cue = cue_mapper.update(
      ui_snap.state,
      watchdog_mode=ui_snap.watchdog_mode,
      enabled=ui_snap.enabled,
      shadow_mode=ui_snap.shadow_mode,
      timestamp_s=50.0,
    )
    self.assertEqual(cue, AudioCue.SOFT_LOCK_TICK)

  def test_stage1_onnx_auto_discovery_priority_and_noop_fallback(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      fast_path = Path(tmpdir) / "yolo11n_192x384_fp32.onnx"
      wide_path = Path(tmpdir) / "yolo11n_384x640_fp32.onnx"
      candidates = (
        (fast_path, (192, 384)),
        (wide_path, (384, 640)),
      )

      # Neither exists -> graceful no-op config
      cfg_none = discover_stage1_config(candidates)
      self.assertIsNotNone(cfg_none)
      self.assertIsNone(cfg_none.model_path)

      # Only 384x640 exists -> fallback selected
      wide_path.write_bytes(b"fake-onnx-wide")
      cfg_wide = discover_stage1_config(candidates)
      self.assertEqual(Path(cfg_wide.model_path), wide_path)
      self.assertEqual(cfg_wide.input_hw, (384, 640))
      self.assertEqual(cfg_wide.phase, 2)
      self.assertAlmostEqual(cfg_wide.conf_threshold, 0.30)
      self.assertEqual(cfg_wide.preferred_backend, "auto")

      # Both exist -> fast 192x384 preferred first
      fast_path.write_bytes(b"fake-onnx-fast")
      cfg_fast = discover_stage1_config(candidates)
      self.assertEqual(Path(cfg_fast.model_path), fast_path)
      self.assertEqual(cfg_fast.input_hw, (192, 384))
      self.assertEqual(cfg_fast.phase, 2)
      self.assertAlmostEqual(cfg_fast.conf_threshold, 0.30)
      self.assertEqual(cfg_fast.preferred_backend, "auto")

      # Explicit phase override still respected
      cfg_p1 = discover_stage1_config(candidates, phase=1)
      self.assertEqual(cfg_p1.phase, 1)

  def test_stage2_onnx_auto_discovery_and_missing_fallback(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      root = Path(tmpdir)
      # Neither model exists -> clean None paths without crash
      cfg_empty = discover_stage2_config(root)
      self.assertIsNotNone(cfg_empty)
      self.assertIsNone(cfg_empty.tl_model_path)
      self.assertIsNone(cfg_empty.sl_model_path)

      tl_path = root / "stage2_tl_32x64_fp32.onnx"
      sl_path = root / "stage2_sl_48x48_fp32.onnx"
      tl_path.write_bytes(b"fake-stage2-tl")
      sl_path.write_bytes(b"fake-stage2-sl")

      cfg_found = discover_stage2_config(root)
      self.assertEqual(Path(cfg_found.tl_model_path), tl_path)
      self.assertEqual(Path(cfg_found.sl_model_path), sl_path)

  def test_v2_daemon_wiring_carstatebp_can_weather_wheel_slip_blinker_lead_and_mici_hud(self) -> None:
    import numpy as np

    self.assertIn("carStateBP", _OPTIONAL_SUB_SERVICES)
    self.assertIn("can", _OPTIONAL_SUB_SERVICES)
    self.assertEqual(_STOP_KIND_TO_CAPNP[StopKind.STOP_AHEAD], "stopAhead")
    self.assertEqual(_STOP_KIND_TO_CAPNP[StopKind.SPEED_LIMIT], "speedLimit")
    self.assertEqual(_AUDIO_CUE_TO_CAPNP[AudioCue.GREEN_LIGHT_CHIME], "greenLightChime")

    sm = _build_base_sm(lat=self.base_lat, lon=self.base_lon, v_ego=22.0, v_cruise_kph=90.0)
    sm.data["carState"].espActive = False
    sm.data["carState"].leftBlinker = True
    sm.data["carState"].rightBlinker = False
    sm.data["carState"].wheelSpeeds = SimpleNamespace(fl=23.5, fr=23.5, rl=21.5, rr=21.5)  # 2.0 m/s FWD slip
    sm.data["radarState"] = SimpleNamespace(
      leadOne=SimpleNamespace(present=True, dRel=18.5, vLead=2.2),
    )
    sm.data["carStateBP"] = SimpleNamespace(
      hybridBattery=SimpleNamespace(
        dataAvailable=True,
        socActual=75.0,
        socMaxPerc=78.0,
        voltActual=218.5,
        voltHighLimit=224.0,
        ampsActual=-22.0,
      ),
      hybridDrive=SimpleNamespace(dataAvailable=True, powerFlowMode="REGEN"),
    )
    sm.data["can"] = [
      SimpleNamespace(address=FORD_WIPER_STATUS_ADDR, dat=encode_ford_wiper_payload(wiper_stat=5), src=0),
      SimpleNamespace(address=FORD_ENGINE_CLIMATE_ADDR, dat=encode_ford_engine_climate_payload(ambient_temp_c=1.0), src=0),
    ]
    sm.alive["carStateBP"] = True
    sm.alive["can"] = True

    ego_check = extract_ego_state(sm, 10.0)
    self.assertTrue(ego_check.left_blinker)
    self.assertFalse(ego_check.right_blinker)
    self.assertAlmostEqual(ego_check.wheel_slip_mps, 2.0, places=2)
    self.assertAlmostEqual(ego_check.hv_soc_perc, 75.0, places=1)
    self.assertAlmostEqual(ego_check.hv_soc_max_perc, 78.0, places=1)
    self.assertAlmostEqual(ego_check.hv_volt_actual, 218.5, places=1)
    self.assertAlmostEqual(ego_check.hv_volt_high_limit, 224.0, places=1)
    self.assertAlmostEqual(ego_check.hv_amps_actual, -22.0, places=1)
    self.assertEqual(ego_check.hv_power_flow_mode, "REGEN")
    self.assertTrue(ego_check.lead_present)
    self.assertAlmostEqual(ego_check.lead_d_rel_m, 18.5, places=1)
    self.assertAlmostEqual(ego_check.lead_v_lead_mps, 2.2, places=1)
    self.assertTrue(ego_check.wipers_on)
    self.assertAlmostEqual(ego_check.ambient_temp_c, 1.0, places=2)

    # Full daemon tick: freezing CAN temp (1.0 C) + active wipers -> SNOW_SHADOW latches!
    params = _DictParamsFallback(
      {
        "AnticipateEnabled": True,
        "AnticipateShadowMode": False,
        "AnticipateHudEnabled": False,
        "AnticipateRegenProfile": 0,
        "AnticipateWeatherMode": int(WeatherMode.AUTO),
        "AnticipateSpeedLimitMode": int(SpeedLimitMode.EARLY_REGEN),
        "AnticipateSpeedLimitOffsetMph": 5,
        "AnticipateGreenChimeEnabled": True,
      }
    )
    hud = AnticipateHudServer(host="127.0.0.1", port=0)
    hud.start()
    self.addCleanup(hud.stop)

    # Bright white snow-glare lower-road synthetic frame verifies pipeline.last_visibility_flags wiring
    snow_frame = np.full((120, 160, 3), 215, dtype=np.uint8)
    snow_frame[:50, :] = 180
    pipeline = SignVisionPipeline(stage1=Stage1Detector(backend=lambda _c, _m: []), apply_isolation=False)

    daemon = AnticipateDaemon(
      params=params,
      sm=sm,
      pm=_MockPubMaster(),
      map_tracker=self.tracker,
      vision_pipeline=pipeline,
      hud_server=hud,
      enable_cereal=False,
      enable_visionipc=False,
    )
    self.addCleanup(daemon.close)

    dec = daemon.tick(now_s=100.0, rgb_frame=snow_frame)
    self.assertTrue(daemon.last_ego.cam_snow_glare)
    self.assertEqual(dec.weather_tier, WeatherTier.SNOW_SHADOW)
    self.assertTrue(dec.weather_shadow_latched)
    self.assertTrue(dec.shadow_mode)
    self.assertFalse(dec.actuate)
    self.assertLess(dec.regen_headroom, 0.75)
    self.assertAlmostEqual(dec.hv_soc_perc, 75.0, places=1)

    # Populated capnp message passes through long_hook unchanged (SNOW_SHADOW safety) and renders on MICI
    capnp_msg = populate_anticipate_state_msg(SimpleNamespace(), dec)
    self.assertEqual(capnp_msg.weatherTier, int(WeatherTier.SNOW_SHADOW))
    self.assertTrue(capnp_msg.weatherShadowLatched)
    self.assertAlmostEqual(capnp_msg.hvSocPerc, 75.0, places=1)
    sm.data["anticipateState"] = capnp_msg
    sm.alive["anticipateState"] = True
    sm.valid["anticipateState"] = True
    a_out, stop_out = apply_anticipate_longitudinal(sm, _MockCP(True), 22.0, 0.25, False)
    self.assertEqual(a_out, 0.25)
    self.assertFalse(stop_out)

    ui_snap = _extract_snapshot(capnp_msg)
    visual = compute_indicator_visual(ui_snap, metric=True)
    self.assertTrue(visual.visible)
    self.assertIn("SNOW SHADOW", [b.text for b in visual.micro_badges])

    hud_snap = hud.get_state_snapshot()
    self.assertEqual(hud_snap["anticipate"]["weather_tier_name"], "SNOW_SHADOW")
    self.assertTrue(hud_snap["anticipate"]["weather_shadow_latched"])
    self.assertAlmostEqual(hud_snap["anticipate"]["hv_soc_perc"], 75.0, places=1)

    # Verify 1 Hz cached param refresh picks up manual WeatherMode.DRY override cleanly
    params.put("AnticipateWeatherMode", int(WeatherMode.DRY))
    params.put("AnticipateSpeedLimitOffsetMph", 7)
    daemon.tick(now_s=100.2, detections_override=[])  # within 1s -> still cached
    self.assertEqual(daemon.weather_mode, int(WeatherMode.AUTO))
    dec_dry = daemon.tick(now_s=101.5, detections_override=[])  # >1s -> refreshed!
    self.assertEqual(daemon.weather_mode, int(WeatherMode.DRY))
    self.assertEqual(daemon.speed_limit_offset_mph, 7)
    self.assertEqual(dec_dry.weather_tier, WeatherTier.DRY)
    self.assertFalse(dec_dry.weather_shadow_latched)


def _build_ego_for_curve(v_ego: float):
  from bluepilot.selfdrive.anticipate.types import EgoState
  return EgoState(v_ego_mps=v_ego, gps_valid=False)


class TestSchemaParamsAndHooksIntegrity(unittest.TestCase):
  def test_params_keys_h_declares_all_maverick_and_anticipate_params_safely(self) -> None:
    text = (REPO_ROOT / "openpilot" / "common" / "params_keys.h").read_text(encoding="utf-8")
    bp_marker = "// BluePilot Ford lateral control"
    bp_idx = text.find(bp_marker)
    self.assertGreater(bp_idx, 0, "BluePilot params block marker missing in params_keys.h")
    bp_section = text[bp_idx:]

    expected_params = {
      "MaverickSmartPower": ("PERSISTENT | BACKUP", "BOOL", '"0"'),
      "MaverickPowerHomeWindowMin": ("PERSISTENT | BACKUP", "INT", '"12"'),
      "MaverickPowerAwayWindowSec": ("PERSISTENT | BACKUP", "INT", '"120"'),
      "MaverickPowerMinVoltage": ("PERSISTENT | BACKUP", "FLOAT", '"12.35"'),
      "MaverickPowerMaxOffroadWh": ("PERSISTENT | BACKUP", "FLOAT", '"2.0"'),
      "MaverickDevStayAwake": ("CLEAR_ON_IGNITION_ON", "BOOL", '"0"'),
      "AnticipateEnabled": ("PERSISTENT | BACKUP", "BOOL", '"0"'),
      "AnticipateShadowMode": ("PERSISTENT | BACKUP", "BOOL", '"1"'),
      "AnticipateHudEnabled": ("PERSISTENT | BACKUP", "BOOL", '"0"'),
      "AnticipateRegenProfile": ("PERSISTENT | BACKUP", "INT", '"0"'),
      "AnticipateVisionPhase": ("PERSISTENT | BACKUP", "INT", '"1"'),
      "AnticipateOsmIndexPath": ("PERSISTENT | BACKUP", "STRING", '"/data/media/0/osm/maverick_stops.sqlite"'),
      "AnticipateWeatherMode": ("PERSISTENT | BACKUP", "INT", '"0"'),
      "AnticipateSpeedLimitMode": ("PERSISTENT | BACKUP", "INT", '"1"'),
      "AnticipateSpeedLimitOffsetMph": ("PERSISTENT | BACKUP", "INT", '"5"'),
      "AnticipateGreenChimeEnabled": ("PERSISTENT | BACKUP", "BOOL", '"1"'),
    }

    compact_section = re.sub(r"\s+", " ", bp_section)
    for key, (flags, ptype, default_val) in expected_params.items():
      with self.subTest(param=key):
        expected_entry = f'{{"{key}", {{{flags}, {ptype}, {default_val}}}}}'
        self.assertIn(expected_entry, compact_section, f"Param {key} missing or mismatched in params_keys.h")

  def test_capnp_custom_reserved19_and_services_match_exactly(self) -> None:
    custom_text = (REPO_ROOT / "openpilot" / "cereal" / "custom.capnp").read_text(encoding="utf-8")
    log_text = (REPO_ROOT / "openpilot" / "cereal" / "log.capnp").read_text(encoding="utf-8")
    services_text = (REPO_ROOT / "openpilot" / "cereal" / "services.py").read_text(encoding="utf-8")

    # CustomReserved19 ID untouched, CustomReserved15..18 still free
    self.assertIn("struct AnticipateState @0xa4f1eb3323f5f582 {", custom_text)
    self.assertNotIn("struct CustomReserved19", custom_text)
    for slot in (15, 16, 17, 18):
      self.assertIn(f"struct CustomReserved{slot}", custom_text)

    # log.capnp union slot @145 preserved
    self.assertIn("anticipateState @145 :Custom.AnticipateState;", log_text)
    self.assertNotIn("customReserved19 @145", log_text)

    # services.py registers anticipateState @ 10 Hz with 1 Hz qlog decimation
    self.assertIn('"anticipateState": (True, 10., 10),', services_text)

    # Every field populated by populate_anticipate_state_msg is declared in AnticipateState struct
    struct_body = custom_text.split("struct AnticipateState @0xa4f1eb3323f5f582 {", 1)[1]
    mock_struct = populate_anticipate_state_msg(SimpleNamespace(), AnticipateDecision())
    for field_name in vars(mock_struct):
      with self.subTest(capnp_field=field_name):
        self.assertRegex(struct_body, rf"\b{re.escape(field_name)}\s+@\d+\s+:")
    for enum_name in ("stopAhead", "speedLimit", "greenLightChime"):
      with self.subTest(capnp_enum=enum_name):
        self.assertRegex(struct_body, rf"\b{re.escape(enum_name)}\s+@\d+;")

  def test_bluepilot_hooks_txt_lists_every_modified_upstream_file_with_markers(self) -> None:
    hooks_text = (REPO_ROOT / ".github" / "bluepilot-hooks.txt").read_text(encoding="utf-8")
    listed = {line.split("#", 1)[0].strip() for line in hooks_text.splitlines()} - {""}

    required_upstream_hooks = (
      "openpilot/common/params_keys.h",
      "openpilot/cereal/custom.capnp",
      "openpilot/cereal/log.capnp",
      "openpilot/cereal/services.py",
      "openpilot/system/hardware/power_monitoring.py",
      "openpilot/system/hardware/hardwared.py",
      "openpilot/system/manager/process_config.py",
      "openpilot/selfdrive/car/car_events.py",
      "openpilot/selfdrive/selfdrived/selfdrived.py",
      "openpilot/selfdrive/controls/lib/longitudinal_planner.py",
      "openpilot/selfdrive/controls/plannerd.py",
      "openpilot/selfdrive/ui/ui_state.py",
    )
    for rel_path in required_upstream_hooks:
      with self.subTest(hook_file=rel_path):
        self.assertIn(rel_path, listed, f"{rel_path} missing from .github/bluepilot-hooks.txt")
        content = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        if rel_path.endswith(".h"):
          self.assertIn("// BluePilot:", content)
          self.assertIn("// End BluePilot", content)
        else:
          self.assertIn("# BluePilot:", content)

  def test_process_config_long_planner_and_mici_ui_hooks_are_wired(self) -> None:
    proc_src = (REPO_ROOT / "openpilot" / "system" / "manager" / "process_config.py").read_text(encoding="utf-8")
    ast.parse(proc_src)
    self.assertIn('PythonProcess("anticipated", "bluepilot.selfdrive.anticipate.daemon"', proc_src)
    self.assertIn('params.get_bool("AnticipateEnabled")', proc_src)

    lp_src = (REPO_ROOT / "openpilot" / "selfdrive" / "controls" / "lib" / "longitudinal_planner.py").read_text(encoding="utf-8")
    ast.parse(lp_src)
    self.assertIn("apply_anticipate_longitudinal", lp_src)
    self.assertIn("if is_bluepilot():", lp_src)

    plannerd_src = (REPO_ROOT / "openpilot" / "selfdrive" / "controls" / "plannerd.py").read_text(encoding="utf-8")
    ast.parse(plannerd_src)
    self.assertIn("anticipateState", plannerd_src)

    hud_bp_src = (REPO_ROOT / "openpilot" / "selfdrive" / "ui" / "bp" / "mici" / "onroad" / "hud_renderer_bp.py").read_text(encoding="utf-8")
    ast.parse(hud_bp_src)
    self.assertIn("AnticipateIndicatorMici", hud_bp_src)
    self.assertIn("self._anticipate_indicator.render(rect)", hud_bp_src)

    settings_src = (REPO_ROOT / "openpilot" / "selfdrive" / "ui" / "bp" / "mici" / "layouts" / "settings" / "bluepilot.py").read_text(encoding="utf-8")
    ast.parse(settings_src)
    self.assertIn("AnticipateSettingsMici", settings_src)

  def test_daemon_isolation_runs_before_stage1_and_extracts_lag_and_adaptive_hz(self) -> None:
    from bluepilot.selfdrive.anticipate.types import EgoState, MapAnchor
    from bluepilot.selfdrive.anticipate.vision_daemon import ComputeWatchdog

    order: list[str] = []
    orig_apply = ComputeWatchdog.apply_cpu_isolation

    def _tracked_apply(self_wd):
      order.append("apply_cpu_isolation")
      return orig_apply(self_wd)

    with (
      mock.patch.object(ComputeWatchdog, "apply_cpu_isolation", _tracked_apply),
      mock.patch("bluepilot.selfdrive.anticipate.daemon.Stage1Detector", side_effect=lambda *a, **kw: (order.append("Stage1Detector"), Stage1Detector(*a, **kw))[1]),
    ):
      d = AnticipateDaemon(
        params=_DictParamsFallback({"AnticipateEnabled": True, "AnticipateShadowMode": True}),
        sm=_build_base_sm(lat=47.38, lon=-122.61, v_ego=0.0),
        pm=_MockPubMaster(),
        enable_cereal=False,
        enable_visionipc=False,
        apply_cpu_isolation=True,
      )
      self.addCleanup(d.close)
    self.assertGreaterEqual(len(order), 2)
    self.assertEqual(order[0], "apply_cpu_isolation")
    self.assertIn("Stage1Detector", order[1:])

    # extract_health_snapshot detects selfdrivedLagging & per-core CPU usage
    sm_lag = _MockSubMaster(
      {
        "deviceState": SimpleNamespace(cpuTempC=[60.0, 62.0], cpuUsagePercent=[20, 25, 30, 35, 88, 40, 45, 50]),
        "modelV2": SimpleNamespace(frameDropPerc=0.5, frameAge=0, modelExecutionTime=0.017),
        "selfdriveState": SimpleNamespace(alertText1="System Lagging", alertType="selfdrivedLagging/softDisable"),
        "onroadEvents": [SimpleNamespace(name="selfdrivedLagging")],
      }
    )
    h = extract_health_snapshot(sm_lag, 10.0)
    self.assertTrue(h.selfdrived_lagging)
    self.assertAlmostEqual(h.core4_usage_perc, 88.0)
    self.assertAlmostEqual(h.cpu_usage_perc, (20 + 25 + 30 + 35 + 88 + 40 + 45 + 50) / 8.0)

    # Adaptive vision cadence scales cleanly by driving context
    self.assertAlmostEqual(compute_adaptive_vision_hz(EgoState(v_ego_mps=0.0)), 0.5)
    self.assertAlmostEqual(
      compute_adaptive_vision_hz(EgoState(v_ego_mps=0.0), last_decision=AnticipateDecision(state=AnticipateStateCode.STOPPED_HOLD)),
      2.0,
    )
    self.assertAlmostEqual(compute_adaptive_vision_hz(EgoState(v_ego_mps=28.0)), 1.0)
    self.assertAlmostEqual(
      compute_adaptive_vision_hz(
        EgoState(v_ego_mps=28.0),
        map_anchor=MapAnchor(node_id=1, lat=47.38, lon=-122.61, kind=StopKind.STOP_SIGN, d_map_m=180.0),
      ),
      3.0,
    )
    self.assertAlmostEqual(compute_adaptive_vision_hz(EgoState(v_ego_mps=12.0)), 3.0)


if __name__ == "__main__":
  unittest.main()
