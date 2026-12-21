"""Unit tests for comma four (MICI) Anticipate OLED indicator, audio cue mapper, and settings panel.

Runs cleanly both on comma four / Linux CI (with pyray & openpilot libs) and on
Windows development hosts (using lightweight raylib/widget test doubles).
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  AudioCue,
  StopKind,
  TrafficLightState,
  WatchdogMode,
  WeatherTier,
)
from openpilot.selfdrive.ui.bp.mici.onroad.anticipate_indicator_mici import (
  AnticipateAudioCueMapper,
  AnticipateSnapshot,
  COLOR_AMBER,
  COLOR_GREEN,
  COLOR_RED,
  COLOR_SHADOW_ACCENT,
  COLOR_TEAL,
  COLOR_YELLOW_FLASH,
  MAX_MICRO_BADGES,
  compute_indicator_layout,
  compute_indicator_visual,
  compute_micro_badge_rects,
  format_distance_label,
)


class _FakeParams:
  """In-memory Params double that counts every read/write."""

  DEFAULTS: dict[str, object] = {
    "AnticipateEnabled": False,
    "AnticipateShadowMode": True,
    "AnticipateRegenProfile": 0,
    "AnticipateVisionPhase": 1,
    "AnticipateWeatherMode": 0,
    "AnticipateSpeedLimitMode": 1,
    "AnticipateSpeedLimitOffsetMph": 5,
    "AnticipateGreenChimeEnabled": True,
    "AnticipateHudEnabled": False,
    "AlphaLongitudinalEnabled": True,
    "WifiFavoriteSSID": "MaverickHomeWiFi",
    "MaverickPowerStatus": "",
    "MaverickSmartPower": False,
    "MaverickPowerHomeWindowMin": 12,
    "MaverickPowerAwayWindowSec": 120,
    "MaverickPowerMinVoltage": 12.35,
    "MaverickDevStayAwake": False,
  }

  def __init__(self, initial: dict[str, object] | None = None) -> None:
    self.store: dict[str, object] = dict(self.DEFAULTS)
    if initial:
      self.store.update(initial)
    self.read_count = 0
    self.read_keys: list[str] = []
    self.writes: list[tuple[str, object]] = []

  def get_bool(self, key: str, block: bool = False) -> bool:
    self.read_count += 1
    self.read_keys.append(key)
    return bool(self.store.get(key, False))

  def get(self, key: str, return_default: bool = False):
    self.read_count += 1
    self.read_keys.append(key)
    return self.store.get(key)

  def put_bool(self, key: str, value: bool, block: bool = True) -> None:
    self.store[key] = bool(value)
    self.writes.append((key, bool(value)))

  def put(self, key: str, value: object, block: bool = True) -> None:
    self.store[key] = value
    self.writes.append((key, value))


class _FakeVector2:
  def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
    self.x = float(x)
    self.y = float(y)


class _FakeRectangle:
  def __init__(self, x: float = 0.0, y: float = 0.0, width: float = 0.0, height: float = 0.0) -> None:
    self.x = float(x)
    self.y = float(y)
    self.width = float(width)
    self.height = float(height)


class _FakeColor:
  def __init__(self, r: int = 255, g: int = 255, b: int = 255, a: int = 255) -> None:
    self.r, self.g, self.b, self.a = int(r), int(g), int(b), int(a)


class _FakeRaylib:
  """Minimal raylib recorder for verifying draw calls without a GPU/display."""

  Vector2 = _FakeVector2
  Rectangle = _FakeRectangle
  Color = _FakeColor
  WHITE = _FakeColor(255, 255, 255, 255)

  def __init__(self) -> None:
    self.calls: list[tuple[str, tuple]] = []
    self.now = 1.0

  def get_time(self) -> float:
    return self.now

  def _rec(self, name: str, *args) -> None:
    self.calls.append((name, args))

  def draw_rectangle_rounded(self, *args) -> None:
    self._rec("draw_rectangle_rounded", *args)

  def draw_rectangle_rounded_lines_ex(self, *args) -> None:
    self._rec("draw_rectangle_rounded_lines_ex", *args)

  def draw_poly(self, *args) -> None:
    self._rec("draw_poly", *args)

  def draw_poly_lines_ex(self, *args) -> None:
    self._rec("draw_poly_lines_ex", *args)

  def draw_circle(self, *args) -> None:
    self._rec("draw_circle", *args)

  def draw_circle_lines(self, *args) -> None:
    self._rec("draw_circle_lines", *args)

  def draw_triangle(self, *args) -> None:
    self._rec("draw_triangle", *args)

  def draw_line_ex(self, *args) -> None:
    self._rec("draw_line_ex", *args)

  def draw_text_ex(self, *args) -> None:
    self._rec("draw_text_ex", *args)


class _FakeSubMaster:
  def __init__(self) -> None:
    self.recv_frame: dict[str, int] = {}
    self.alive: dict[str, bool] = {}
    self._data: dict[str, object] = {}

  def set_message(self, service: str, msg: object, frame: int = 10, alive: bool = True) -> None:
    self._data[service] = msg
    self.recv_frame[service] = frame
    self.alive[service] = alive

  def __getitem__(self, service: str):
    return self._data[service]


class _FakeUIState:
  def __init__(self, params: _FakeParams) -> None:
    self.params = params
    self.sm = _FakeSubMaster()
    self.started_frame = 1
    self.is_metric = True
    self.offroad_callbacks: list = []
    self.update_params_calls = 0

  def add_offroad_transition_callback(self, cb) -> None:
    self.offroad_callbacks.append(cb)

  def update_params(self) -> None:
    self.update_params_calls += 1


class TestAnticipateVisualState(unittest.TestCase):
  def test_clear_ambient_pill_and_disabled_hidden(self) -> None:
    clear = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=True,
      state=AnticipateStateCode.CLEAR,
    )
    # Phase 2 UX: CLEAR displays compact ambient SHD pill unless show_ambient_pill=False
    vis_ambient = compute_indicator_visual(clear)
    self.assertTrue(vis_ambient.visible)
    self.assertFalse(vis_ambient.show_card)
    self.assertEqual([b.text for b in vis_ambient.micro_badges], ["SHD"])
    self.assertFalse(compute_indicator_visual(clear, show_ambient_pill=False).visible)

    clear_active = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.CLEAR,
    )
    vis_act = compute_indicator_visual(clear_active)
    self.assertTrue(vis_act.visible)
    self.assertFalse(vis_act.show_card)
    self.assertEqual([b.text for b in vis_act.micro_badges], ["ACT"])

    disabled_braking = AnticipateSnapshot(
      valid=True,
      enabled=False,
      shadow_mode=False,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      stop_kind=StopKind.STOP_SIGN,
      fused_dist_m=40.0,
    )
    self.assertFalse(compute_indicator_visual(disabled_braking).visible)

    latchout = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.DRIVER_RELEASED_LATCHOUT,
      fused_dist_m=20.0,
    )
    self.assertFalse(compute_indicator_visual(latchout).visible)

  def test_degraded_and_offline_badges(self) -> None:
    # Daemon offline (ANT DEAD) when Anticipate is enabled
    dead = compute_indicator_visual(AnticipateSnapshot(valid=False), enabled_override=True, daemon_alive=False)
    self.assertTrue(dead.visible)
    self.assertEqual(dead.mode_tag, "DAEMON_OFFLINE")
    self.assertEqual([b.text for b in dead.micro_badges], ["ANT DEAD"])

    # Watchdog DISABLED -> VIS OFF
    vis_off = compute_indicator_visual(
      AnticipateSnapshot(valid=True, enabled=True, shadow_mode=True, watchdog_mode=WatchdogMode.DISABLED),
    )
    self.assertIn("VIS OFF", [b.text for b in vis_off.micro_badges])

    # Watchdog THROTTLED_4HZ is normal on SD845 -> keep ambient SHD pill, do not show WD 4Hz
    wd_4hz = compute_indicator_visual(
      AnticipateSnapshot(valid=True, enabled=True, shadow_mode=True, watchdog_mode=WatchdogMode.THROTTLED_4HZ),
    )
    self.assertNotIn("WD 4Hz", [b.text for b in wd_4hz.micro_badges])
    self.assertEqual(wd_4hz.mode_tag, "AMBIENT_SHADOW")
    self.assertEqual([b.text for b in wd_4hz.micro_badges], ["SHD"])

    # Vision stale -> VIS STALE
    stale = compute_indicator_visual(
      AnticipateSnapshot(valid=True, enabled=True, shadow_mode=True, vision_stale=True),
    )
    self.assertIn("VIS STALE", [b.text for b in stale.micro_badges])

    # Active without OP Longitudinal -> NO LONG
    no_long = compute_indicator_visual(
      AnticipateSnapshot(valid=True, enabled=True, shadow_mode=False, openpilot_longitudinal=False),
    )
    self.assertIn("NO LONG", [b.text for b in no_long.micro_badges])

  def test_map_pre_coast_stop_sign_and_signal(self) -> None:
    stop_snap = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=True,
      state=AnticipateStateCode.MAP_PRE_COAST,
      stop_kind=StopKind.STOP_SIGN,
      map_dist_m=145.0,
      fused_dist_m=145.0,
    )
    vis = compute_indicator_visual(stop_snap, metric=True)
    self.assertTrue(vis.visible)
    self.assertEqual(vis.mode_tag, "MAP_PRE_COAST")
    self.assertEqual(vis.icon_shape, "octagon")
    self.assertEqual(vis.accent_rgba, COLOR_SHADOW_ACCENT)
    self.assertEqual(vis.primary_text, "145m")
    self.assertTrue(vis.show_shadow_badge)
    self.assertGreater(vis.progress_ratio, 0.0)
    self.assertLess(vis.progress_ratio, 0.5)

    sig_snap = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.MAP_PRE_COAST,
      stop_kind=StopKind.TRAFFIC_SIGNAL,
      map_dist_m=120.0,
    )
    sig_vis = compute_indicator_visual(sig_snap, metric=True)
    self.assertEqual(sig_vis.icon_shape, "circle")
    self.assertEqual(sig_vis.accent_rgba, COLOR_AMBER)
    self.assertEqual(sig_vis.primary_text, "120m")
    self.assertFalse(sig_vis.show_shadow_badge)

  def test_vision_confirmed_braking_stop_and_light(self) -> None:
    stop_snap = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      stop_kind=StopKind.STOP_SIGN,
      fused_dist_m=62.0,
    )
    vis = compute_indicator_visual(stop_snap, metric=True)
    self.assertTrue(vis.visible)
    self.assertEqual(vis.icon_shape, "octagon")
    self.assertEqual(vis.accent_rgba, COLOR_RED)
    self.assertEqual(vis.primary_text, "62m")
    self.assertGreater(vis.progress_ratio, 0.6)
    self.assertFalse(vis.show_shadow_badge)

    light_snap = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=True,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      stop_kind=StopKind.TRAFFIC_SIGNAL,
      light_state=TrafficLightState.RED,
      fused_dist_m=48.0,
    )
    lvis = compute_indicator_visual(light_snap, metric=True)
    self.assertEqual(lvis.icon_shape, "circle")
    self.assertEqual(lvis.accent_rgba, COLOR_SHADOW_ACCENT)
    self.assertEqual(lvis.primary_text, "48m")
    self.assertTrue(lvis.show_shadow_badge)

  def test_stopped_hold_and_yellow_commit_active_vs_shadow(self) -> None:
    hold = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.STOPPED_HOLD,
      stop_kind=StopKind.STOP_SIGN,
      fused_dist_m=2.0,
    )
    hvis = compute_indicator_visual(hold)
    self.assertTrue(hvis.visible)
    self.assertEqual(hvis.icon_shape, "proceed_arrow")
    self.assertEqual(hvis.accent_rgba, COLOR_GREEN)
    self.assertEqual(hvis.primary_text, "GO / RES")
    self.assertGreater(hvis.pulse_hz, 0.0)
    self.assertAlmostEqual(hvis.progress_ratio, 1.0)

    # Shadow STOPPED_HOLD must suppress misleading GO / RES and show calm HOLD
    hold_shd = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=True,
      state=AnticipateStateCode.STOPPED_HOLD,
      stop_kind=StopKind.STOP_SIGN,
      fused_dist_m=2.0,
    )
    hsvis = compute_indicator_visual(hold_shd)
    self.assertEqual(hsvis.primary_text, "HOLD")
    self.assertEqual(hsvis.pulse_hz, 0.0)
    self.assertEqual(hsvis.accent_rgba, COLOR_SHADOW_ACCENT)

    # Shadow YELLOW_COMMIT suppresses flashing PASS -> calm YEL
    yellow_shd = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=True,
      state=AnticipateStateCode.YELLOW_COMMIT,
      stop_kind=StopKind.TRAFFIC_SIGNAL,
      light_state=TrafficLightState.YELLOW,
      fused_dist_m=18.0,
    )
    yvis_shd = compute_indicator_visual(yellow_shd)
    self.assertTrue(yvis_shd.visible)
    self.assertEqual(yvis_shd.icon_shape, "yellow_pass")
    self.assertEqual(yvis_shd.accent_rgba, COLOR_SHADOW_ACCENT)
    self.assertEqual(yvis_shd.primary_text, "YEL")
    self.assertEqual(yvis_shd.pulse_hz, 0.0)
    self.assertTrue(yvis_shd.show_shadow_badge)

    # Active YELLOW_COMMIT flashes PASS in bright yellow
    yellow_act = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.YELLOW_COMMIT,
      stop_kind=StopKind.TRAFFIC_SIGNAL,
      light_state=TrafficLightState.YELLOW,
      fused_dist_m=18.0,
    )
    yvis = compute_indicator_visual(yellow_act)
    self.assertEqual(yvis.accent_rgba, COLOR_YELLOW_FLASH)
    self.assertEqual(yvis.primary_text, "PASS")
    self.assertGreater(yvis.pulse_hz, 2.0)

  def test_curve_regen_badge_when_clear(self) -> None:
    curve = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.CLEAR,
      curve_active=True,
      curve_v_target_mps=14.3,
      a_target_mps2=-1.1,
    )
    cvis = compute_indicator_visual(curve, metric=False)
    self.assertTrue(cvis.visible)
    self.assertEqual(cvis.mode_tag, "CURVE_REGEN")
    self.assertEqual(cvis.icon_shape, "curve")
    self.assertEqual(cvis.accent_rgba, COLOR_TEAL)
    self.assertEqual(cvis.primary_text, "32")
    self.assertFalse(cvis.show_shadow_badge)

  def test_distance_formatting_metric_and_imperial(self) -> None:
    self.assertEqual(format_distance_label(145.4, metric=True), "145m")
    self.assertEqual(format_distance_label(62.0, metric=True), "62m")
    self.assertEqual(format_distance_label(100.0, metric=False), "328ft")
    self.assertEqual(format_distance_label(-1.0, metric=True), "--")

  def test_pycapnp_dynamic_enum_and_camelcase_parsing(self) -> None:
    import openpilot.selfdrive.ui.bp.mici.onroad.anticipate_indicator_mici as mod

    class _DynamicEnum:
      def __init__(self, raw: int, label: str) -> None:
        self.raw = raw
        self._label = label

      def __str__(self) -> str:
        return self._label

    msg = types.SimpleNamespace(
      valid=True,
      enabled=True,
      shadowMode=True,
      actuate=False,
      state=_DynamicEnum(2, "visionConfirmedBraking"),
      stopKind=_DynamicEnum(1, "stopSign"),
      lightState=_DynamicEnum(4, "redLeft"),
      watchdogMode=_DynamicEnum(1, "throttled4Hz"),
      fusedDistM=55.0,
      curveActive=False,
      curveVTargetMps=-1.0,
    )
    snap = mod._extract_snapshot(msg)
    self.assertEqual(snap.state, AnticipateStateCode.VISION_CONFIRMED_BRAKING)
    self.assertEqual(snap.stop_kind, StopKind.STOP_SIGN)
    self.assertEqual(snap.light_state, TrafficLightState.RED_LEFT)
    self.assertEqual(snap.watchdog_mode, WatchdogMode.THROTTLED_4HZ)

    # Also handle raw capnp camelCase strings directly.
    str_msg = {
      "valid": True,
      "enabled": True,
      "state": "mapPreCoast",
      "stopKind": "trafficSignal",
      "lightState": "greenLeft",
      "watchdogMode": "full10Hz",
      "mapDistM": 130.0,
    }
    str_snap = mod._extract_snapshot(str_msg)
    self.assertEqual(str_snap.state, AnticipateStateCode.MAP_PRE_COAST)
    self.assertEqual(str_snap.stop_kind, StopKind.TRAFFIC_SIGNAL)
    self.assertEqual(str_snap.light_state, TrafficLightState.GREEN_LEFT)
    self.assertEqual(str_snap.watchdog_mode, WatchdogMode.FULL_10HZ)

  def test_v2_micro_badges_weather_speed_limit_go_queue_and_clutter_cap(self) -> None:
    # WET micro-badge in CLEAR renders without a bulky card
    wet = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.CLEAR,
      weather_tier=WeatherTier.WET,
    )
    wvis = compute_indicator_visual(wet)
    self.assertTrue(wvis.visible)
    self.assertFalse(wvis.show_card)
    self.assertEqual([b.text for b in wvis.micro_badges], ["WET"])

    # SNOW SHADOW overrides WET and forces shadow badge when card is active
    snow = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.MAP_PRE_COAST,
      stop_kind=StopKind.STOP_AHEAD,
      map_dist_m=140.0,
      weather_tier=WeatherTier.SNOW_SHADOW,
      weather_shadow_latched=True,
      speed_limit_mph=35,
    )
    svis = compute_indicator_visual(snow)
    self.assertTrue(svis.visible)
    self.assertTrue(svis.show_card)
    self.assertEqual(svis.icon_shape, "diamond")
    self.assertTrue(svis.show_shadow_badge)
    self.assertEqual([b.text for b in svis.micro_badges], ["SNOW SHADOW", "SL 35"])

    # GO! green-light ready during STOPPED_HOLD switches primary text to GO!
    go_hold = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.STOPPED_HOLD,
      stop_kind=StopKind.TRAFFIC_SIGNAL,
      green_light_ready=True,
    )
    gvis = compute_indicator_visual(go_hold)
    self.assertEqual(gvis.mode_tag, "GREEN_LIGHT_READY")
    self.assertEqual(gvis.primary_text, "GO!")
    self.assertGreaterEqual(gvis.pulse_hz, 2.5)

    # QUEUE + SL + WET + SNOW + GO capped strictly to MAX_MICRO_BADGES (2) to avoid OLED clutter
    crowded = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.CLEAR,
      weather_tier=WeatherTier.SNOW_SHADOW,
      weather_shadow_latched=True,
      speed_limit_mph=45,
      green_light_ready=True,
      queue_looming_active=True,
    )
    cvis = compute_indicator_visual(crowded)
    self.assertEqual(len(cvis.micro_badges), MAX_MICRO_BADGES)
    self.assertEqual([b.text for b in cvis.micro_badges], ["GO!", "SNOW SHADOW"])

    # QUEUE standalone micro-badge in CLEAR
    qsnap = AnticipateSnapshot(
      valid=True,
      enabled=True,
      shadow_mode=False,
      state=AnticipateStateCode.CLEAR,
      queue_looming_active=True,
      speed_limit_mph=55,
    )
    qvis = compute_indicator_visual(qsnap)
    self.assertEqual([b.text for b in qvis.micro_badges], ["QUEUE", "SL 55"])

    # Micro-badge pixel layout stays inside 476x240 bounds and below card when card shown
    layout = compute_indicator_layout(0.0, 0.0, 476.0, 240.0, primary_text="140m")
    rects = compute_micro_badge_rects(layout, svis.micro_badges, show_card=True)
    self.assertEqual(len(rects), 2)
    for r in rects:
      self.assertGreaterEqual(r.y, layout.card_y + layout.card_h)
      self.assertLessEqual(r.x + r.w, 476.0)
      self.assertLess(r.y + r.h, 130.0)


class TestAnticipateLayoutMath(unittest.TestCase):
  def test_standard_mici_onroad_rect_geometry(self) -> None:
    # Comma four 536x240 minus 60px side panel = 476x240 content rect.
    layout = compute_indicator_layout(0.0, 0.0, 476.0, 240.0, primary_text="145m")
    self.assertFalse(layout.compact)
    # Contained strictly inside top-right quadrant and clear of 24px border & complication.
    self.assertGreater(layout.card_x, 250.0)
    self.assertLessEqual(layout.card_x + layout.card_w, 476.0 - 20.0)
    self.assertGreaterEqual(layout.card_y, 14.0)
    self.assertLess(layout.card_y + layout.card_h, 120.0)

    # Icon, text, bar, and shadow pill must not overlap.
    self.assertLess(layout.icon_cx + layout.icon_radius, layout.text_x)
    self.assertLess(layout.icon_cy + layout.icon_radius, layout.bar_y)
    self.assertGreater(layout.bar_w, 40.0)
    self.assertGreater(layout.shadow_pill_x, layout.card_x + layout.card_w / 2.0)

  def test_narrow_nav_mici_rect_adapts_compactly(self) -> None:
    layout = compute_indicator_layout(0.0, 0.0, 280.0, 240.0, primary_text="GO / RES")
    self.assertTrue(layout.compact)
    self.assertGreater(layout.card_x, 120.0)
    self.assertLessEqual(layout.card_x + layout.card_w, 280.0 - 10.0)
    self.assertGreater(layout.text_max_w, 20.0)
    self.assertLessEqual(layout.font_size, 20)


class TestAnticipateAudioCueMapper(unittest.TestCase):
  def test_state_transition_audio_cues_and_cooldown(self) -> None:
    mapper = AnticipateAudioCueMapper(emit_in_shadow=True)

    # Initial CLEAR is silent.
    self.assertEqual(mapper.update(AnticipateStateCode.CLEAR, timestamp_s=1.0), AudioCue.NONE)

    # CLEAR -> MAP_PRE_COAST triggers soft tick.
    cue1 = mapper.update(AnticipateStateCode.MAP_PRE_COAST, timestamp_s=2.0)
    self.assertEqual(cue1, AudioCue.SOFT_LOCK_TICK)
    self.assertEqual(mapper.to_audible_alert_name(cue1), "promptSingleLow")

    # Staying in MAP_PRE_COAST stays silent.
    self.assertEqual(mapper.update(AnticipateStateCode.MAP_PRE_COAST, timestamp_s=2.5), AudioCue.NONE)

    # Rapid transition into VISION_CONFIRMED_BRAKING within 2.5s cooldown is debounced.
    self.assertEqual(mapper.update(AnticipateStateCode.VISION_CONFIRMED_BRAKING, timestamp_s=3.0), AudioCue.NONE)

    # Transition to STOPPED_HOLD triggers gentle double-chime ("prompt").
    cue_hold = mapper.update(AnticipateStateCode.STOPPED_HOLD, timestamp_s=6.0)
    self.assertEqual(cue_hold, AudioCue.HOLD_CHIME)
    self.assertEqual(mapper.to_audible_alert_name(cue_hold), "prompt")

    # Driver override to LATCHOUT and CLEAR is completely silent.
    self.assertEqual(mapper.update(AnticipateStateCode.DRIVER_RELEASED_LATCHOUT, timestamp_s=7.0), AudioCue.NONE)
    self.assertEqual(mapper.update(AnticipateStateCode.CLEAR, timestamp_s=8.0), AudioCue.NONE)

    # Next approach to YELLOW_COMMIT triggers non-looping preAlert (NEVER infinite warningSoft!).
    self.assertEqual(mapper.update(AnticipateStateCode.MAP_PRE_COAST, timestamp_s=12.0), AudioCue.SOFT_LOCK_TICK)
    cue_yellow = mapper.update(AnticipateStateCode.YELLOW_COMMIT, timestamp_s=13.0)
    self.assertEqual(cue_yellow, AudioCue.YELLOW_COMMIT_WARN)
    self.assertEqual(mapper.to_audible_alert_name(cue_yellow), "preAlert")
    self.assertNotEqual(mapper.to_audible_alert_name(cue_yellow), "warningSoft")

    # Watchdog drop to DISABLED triggers WATCHDOG_DEGRADED -> finite 1-shot "prompt".
    cue_wd = mapper.update(
      AnticipateStateCode.CLEAR,
      watchdog_mode=WatchdogMode.DISABLED,
      timestamp_s=14.0,
    )
    self.assertEqual(cue_wd, AudioCue.WATCHDOG_DEGRADED)
    self.assertEqual(mapper.to_audible_alert_name(cue_wd), "prompt")
    self.assertNotEqual(mapper.to_audible_alert_name(cue_wd), "warningSoft")

  def test_disabled_resets_and_shadow_suppression_option(self) -> None:
    quiet_shadow = AnticipateAudioCueMapper(emit_in_shadow=False)
    self.assertEqual(
      quiet_shadow.update(AnticipateStateCode.MAP_PRE_COAST, shadow_mode=True, timestamp_s=1.0),
      AudioCue.NONE,
    )
    self.assertEqual(
      quiet_shadow.update(AnticipateStateCode.STOPPED_HOLD, shadow_mode=False, timestamp_s=2.0),
      AudioCue.HOLD_CHIME,
    )
    # Disabling resets internal state so re-enabling fires cleanly.
    self.assertEqual(quiet_shadow.update(AnticipateStateCode.STOPPED_HOLD, enabled=False, timestamp_s=3.0), AudioCue.NONE)
    self.assertEqual(
      quiet_shadow.update(AnticipateStateCode.MAP_PRE_COAST, enabled=True, shadow_mode=False, timestamp_s=10.0),
      AudioCue.SOFT_LOCK_TICK,
    )

  def test_green_light_chime_and_snow_shadow_audio_cues(self) -> None:
    mapper = AnticipateAudioCueMapper(emit_in_shadow=True)
    self.assertEqual(mapper.update(AnticipateStateCode.STOPPED_HOLD, timestamp_s=1.0), AudioCue.HOLD_CHIME)
    cue_go = mapper.update(
      AnticipateStateCode.STOPPED_HOLD,
      green_light_ready=True,
      audio_cue=AudioCue.GREEN_LIGHT_CHIME,
      timestamp_s=2.0,
    )
    self.assertEqual(cue_go, AudioCue.GREEN_LIGHT_CHIME)
    self.assertEqual(mapper.to_audible_alert_name(cue_go), "promptSingleHigh")
    # 8s cooldown prevents chatter
    self.assertEqual(
      mapper.update(
        AnticipateStateCode.STOPPED_HOLD,
        green_light_ready=True,
        audio_cue=AudioCue.GREEN_LIGHT_CHIME,
        timestamp_s=5.0,
      ),
      AudioCue.NONE,
    )
    # Snow-shadow latch emits finite 1-shot prompt (never infinite warningSoft)
    cue_snow = mapper.update(
      AnticipateStateCode.CLEAR,
      weather_shadow_latched=True,
      timestamp_s=15.0,
    )
    self.assertEqual(cue_snow, AudioCue.WATCHDOG_DEGRADED)
    self.assertEqual(mapper.to_audible_alert_name(cue_snow), "prompt")


class TestAnticipateIndicatorMiciWidget(unittest.TestCase):
  def test_zero_per_frame_param_reads_and_rendering_all_states(self) -> None:
    import openpilot.selfdrive.ui.bp.mici.onroad.anticipate_indicator_mici as mod

    fake_rl = _FakeRaylib()
    fake_params = _FakeParams({"AnticipateEnabled": True, "AnticipateShadowMode": True})
    fake_ui = _FakeUIState(fake_params)

    # Simulate cereal camelCase message on `anticipateState`
    msg = types.SimpleNamespace(
      valid=True,
      enabled=True,
      shadowMode=True,
      actuate=False,
      state=int(AnticipateStateCode.MAP_PRE_COAST),
      stopKind=int(StopKind.STOP_SIGN),
      lightState=int(TrafficLightState.UNKNOWN),
      mapDistM=145.0,
      visionDistM=-1.0,
      fusedDistM=145.0,
      confidence=0.8,
      aTargetMps2=-0.7,
      watchdogMode=int(WatchdogMode.FULL_10HZ),
      curveActive=False,
      curveVTargetMps=-1.0,
      timestampS=10.0,
    )
    fake_ui.sm.set_message("anticipateState", msg, frame=5, alive=True)

    with (
      mock.patch.object(mod, "rl", fake_rl),
      mock.patch.object(mod, "ui_state", fake_ui),
      mock.patch.object(mod, "measure_text_cached", side_effect=lambda _f, text, size: _FakeVector2(len(text) * size * 0.55, size)),
    ):
      widget = mod.AnticipateIndicatorMici(params=fake_params, param_refresh_frames=60)
      widget._font_bold = object()
      widget._font_semi_bold = object()

      reads_after_init = fake_params.read_count
      self.assertEqual(reads_after_init, 2)  # AnticipateEnabled + AnticipateShadowMode

      rect = _FakeRectangle(0, 0, 476, 240)

      # 1) 180 consecutive _render() calls MUST perform ZERO param reads!
      widget._update_state()
      reads_before_renders = fake_params.read_count
      for _ in range(180):
        widget._render(rect)
      self.assertEqual(fake_params.read_count, reads_before_renders)

      # Verify octagon + "145m" + "SHADOW" pill were drawn (full width uses "SHADOW")
      drawn_texts = [args[1] for name, args in fake_rl.calls if name == "draw_text_ex"]
      self.assertIn("145m", drawn_texts)
      self.assertIn("SHADOW", drawn_texts)
      self.assertTrue(any(name == "draw_poly" for name, _ in fake_rl.calls))

      # 2) Across 120 _update_state() calls, params refresh ONLY every 60 frames (2 refreshes = 4 reads).
      reads_start = fake_params.read_count
      for _ in range(120):
        widget._update_state()
      self.assertEqual(fake_params.read_count - reads_start, 4)

      # 3) CLEAR draws compact ambient pill ("SHD"), and DISABLED draws zero primitives!
      fake_rl.calls.clear()
      widget.set_decision(AnticipateDecision(valid=True, enabled=True, shadow_mode=True, state=AnticipateStateCode.CLEAR))
      widget._render(rect)
      clear_texts = [args[1] for name, args in fake_rl.calls if name == "draw_text_ex"]
      self.assertEqual(clear_texts, ["SHD"])

      fake_rl.calls.clear()
      widget.set_decision(AnticipateDecision(valid=True, enabled=False, state=AnticipateStateCode.CLEAR))
      widget._render(rect)
      self.assertEqual(fake_rl.calls, [])

      # 3b) 1-tap kill/pause: Active -> Shadow, then Shadow -> Paused!
      fake_params.store["AnticipateEnabled"] = True
      fake_params.store["AnticipateShadowMode"] = False
      widget._anticipate_enabled = True
      widget._shadow_mode_param = False
      widget.set_decision(
        AnticipateDecision(
          valid=True, enabled=True, shadow_mode=False,
          state=AnticipateStateCode.MAP_PRE_COAST, stop_kind=StopKind.STOP_SIGN, fused_dist_m=80.0,
        ),
      )
      widget._render(rect)
      action1 = widget.handle_tap()
      self.assertEqual(action1, "forced_shadow")
      self.assertTrue(fake_params.store["AnticipateShadowMode"])
      action2 = widget.handle_tap()
      self.assertEqual(action2, "paused")
      self.assertFalse(fake_params.store["AnticipateEnabled"])
      # Restore enabled for remaining render checks
      fake_params.store["AnticipateEnabled"] = True
      widget._anticipate_enabled = True

      # 4) VISION_CONFIRMED_BRAKING (light), STOPPED_HOLD, YELLOW_COMMIT, CURVE_REGEN all render cleanly.
      for dec, expected_text in (
        (
          AnticipateDecision(
            valid=True, enabled=True, shadow_mode=False,
            state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
            stop_kind=StopKind.TRAFFIC_SIGNAL, light_state=TrafficLightState.RED, fused_dist_m=62.0,
          ),
          "62m",
        ),
        (
          AnticipateDecision(
            valid=True, enabled=True, shadow_mode=False,
            state=AnticipateStateCode.STOPPED_HOLD,
            stop_kind=StopKind.STOP_SIGN, fused_dist_m=1.5,
          ),
          "GO / RES",
        ),
        (
          AnticipateDecision(
            valid=True, enabled=True, shadow_mode=True,
            state=AnticipateStateCode.YELLOW_COMMIT,
            stop_kind=StopKind.TRAFFIC_SIGNAL, light_state=TrafficLightState.YELLOW, fused_dist_m=15.0,
          ),
          "YEL",
        ),
        (
          AnticipateDecision(
            valid=True, enabled=True, shadow_mode=True,
            state=AnticipateStateCode.CLEAR,
            curve_active=True, curve_v_target_mps=15.0, a_target_mps2=-1.0,
          ),
          "54",
        ),
      ):
        fake_rl.calls.clear()
        widget.set_decision(dec, metric=True)
        widget._render(rect)
        texts = [args[1] for name, args in fake_rl.calls if name == "draw_text_ex"]
        self.assertIn(expected_text, texts)
        if dec.shadow_mode:
          self.assertIn("SHADOW", texts)
        else:
          self.assertNotIn("SHADOW", texts)

      # 5) V2 micro-badges (WET, SNOW SHADOW, SL <mph>, GO!, QUEUE) render strictly from anticipateState with 0 param reads
      reads_before_v2 = fake_params.read_count
      for dec, expected_badges in (
        (
          AnticipateDecision(
            valid=True, enabled=True, shadow_mode=False,
            state=AnticipateStateCode.CLEAR, weather_tier=WeatherTier.WET, speed_limit_mph=35,
          ),
          ("WET", "SL 35"),
        ),
        (
          AnticipateDecision(
            valid=True, enabled=True, shadow_mode=False,
            state=AnticipateStateCode.CLEAR, weather_tier=WeatherTier.SNOW_SHADOW,
            weather_shadow_latched=True, queue_looming_active=True,
          ),
          ("SNOW SHADOW", "QUEUE"),
        ),
        (
          AnticipateDecision(
            valid=True, enabled=True, shadow_mode=False,
            state=AnticipateStateCode.STOPPED_HOLD, stop_kind=StopKind.TRAFFIC_SIGNAL,
            green_light_ready=True,
          ),
          ("GO!",),
        ),
      ):
        fake_rl.calls.clear()
        widget.set_decision(dec, metric=True)
        widget._render(rect)
        texts = [args[1] for name, args in fake_rl.calls if name == "draw_text_ex"]
        for badge_txt in expected_badges:
          self.assertIn(badge_txt, texts)
      self.assertEqual(fake_params.read_count, reads_before_v2)

  def test_readonly_widget_hit_rect_property_never_shadowed(self) -> None:
    """Real openpilot Widget defines a read-only @property def _hit_rect(self).

    Verify AnticipateIndicatorMici NEVER assigns self._hit_rect = ... so comma four
    UI startup can never crash with AttributeError: property '_hit_rect' has no setter.
    """
    import openpilot.selfdrive.ui.bp.mici.onroad.anticipate_indicator_mici as mod

    class _StrictWidgetBase:
      def __init__(self) -> None:
        self._rect = _FakeRectangle(0, 0, 476, 240)

      @property
      def _hit_rect(self):
        return self._rect

    class _GuardedIndicator(mod.AnticipateIndicatorMici, _StrictWidgetBase):
      pass

    fake_rl = _FakeRaylib()
    fake_params = _FakeParams({"AnticipateEnabled": True, "AnticipateShadowMode": False})
    fake_ui = _FakeUIState(fake_params)

    with (
      mock.patch.object(mod, "rl", fake_rl),
      mock.patch.object(mod, "ui_state", fake_ui),
      mock.patch.object(mod, "measure_text_cached", side_effect=lambda _f, text, size: _FakeVector2(len(text) * size * 0.55, size)),
    ):
      w = _GuardedIndicator(params=fake_params)
      w._font_bold = object()
      w._font_semi_bold = object()
      w.set_decision(
        AnticipateDecision(
          valid=True, enabled=True, shadow_mode=False,
          state=AnticipateStateCode.MAP_PRE_COAST, stop_kind=StopKind.STOP_SIGN, fused_dist_m=75.0,
        ),
      )
      w._render(_FakeRectangle(0, 0, 476, 240))
      self.assertIsNotNone(w.hit_rect)
      hx, hy, hw, hh = w.hit_rect
      self.assertTrue(w.check_tap(_FakeVector2(hx + hw * 0.5, hy + hh * 0.5)))
      self.assertEqual(w.handle_tap(), "forced_shadow")
      w.clear_hit_rect()
      self.assertIsNone(w.hit_rect)


def _build_mici_settings_stubs(fake_params: _FakeParams, fake_ui: _FakeUIState) -> dict[str, types.ModuleType]:
  """Build faithful in-memory MICI widget stubs when pyray/openpilot UI isn't built on PC."""
  pushed_dialogs: list = []

  class _Scroller:
    def __init__(self) -> None:
      self.items: list = []

    def add_widgets(self, widgets) -> None:
      self.items.extend(widgets)

  class _NavScroller:
    def __init__(self) -> None:
      self._scroller = _Scroller()
      self._back_callback = None

    def set_back_callback(self, cb) -> None:
      self._back_callback = cb

    def show_event(self) -> None:
      return

    def _update_state(self) -> None:
      return

  class _BaseWidget:
    def __init__(self, text: str) -> None:
      self.text = text
      self.value = ""
      self.enabled = True
      self._long_press_callback = None

    def set_value(self, value: str) -> None:
      self.value = value

    def set_enabled(self, enabled: bool) -> None:
      self.enabled = bool(enabled)

    def set_long_press_callback(self, cb) -> None:
      self._long_press_callback = cb

  class _BigParamControlBP(_BaseWidget):
    def __init__(self, text: str, param: str, is_active_param=None, toggle_callback=None, tint=None) -> None:
      super().__init__(text)
      self.param = param
      self.params = fake_params
      self._toggle_callback = toggle_callback
      self._checked = self.params.get_bool(param)

    def set_checked(self, checked: bool) -> None:
      self._checked = bool(checked)

    def _handle_mouse_release(self, _pos=None) -> None:
      self._checked = not self._checked
      self.params.put_bool(self.param, self._checked, block=True)
      if self._toggle_callback:
        self._toggle_callback(self._checked)

  class _BigMultiParamToggleBP(_BaseWidget):
    def __init__(self, text: str, param: str, options: list[str], toggle_callback=None, select_callback=None, value_size=30, is_active=None) -> None:
      super().__init__(text)
      self._param = param
      self._options = list(options)
      self._params = fake_params
      self._load_value()

    def _load_value(self) -> None:
      idx = int(self._params.get(self._param) or 0)
      self.set_value(self._options[idx])

    def _handle_mouse_release(self, _pos=None) -> None:
      idx = (self._options.index(self.value) + 1) % len(self._options)
      self.set_value(self._options[idx])
      self._params.put(self._param, idx)

  class _BigParamIntControl(_BaseWidget):
    def __init__(self, text: str, param: str, is_active_param=None, min=None, max=None, step=1, tint=None) -> None:  # noqa: A002
      super().__init__(text)
      self.param = param
      self.min = min
      self.max = max
      self.step = step
      self.params = fake_params
      self.set_value(str(self.get_param()))

    def get_param(self) -> int:
      return int(self.params.get(self.param, return_default=True))

    def set_param(self, value: int) -> None:
      val = int(value)
      if self.min is not None:
        val = max(self.min, val)
      if self.max is not None:
        val = min(self.max, val)
      self.params.put(self.param, val, block=False)
      self.set_value(str(val))

    def minus_clicked(self) -> None:
      val = self.get_param() - self.step
      val -= val % self.step
      self.set_param(val)

    def plus_clicked(self) -> None:
      val = self.get_param() + self.step
      val -= val % self.step
      self.set_param(val)

  class _BigParamFloatControl(_BaseWidget):
    def __init__(self, text: str, param: str, is_active_param=None, is_active=None, min=None, max=None, step=0.05, tint=None) -> None:  # noqa: A002
      super().__init__(text)
      self.param = param
      self.min = min
      self.max = max
      self.step = step
      self.params = fake_params
      self.set_value(f"{self.get_param():.2f}")

    def get_param(self) -> float:
      return float(self.params.get(self.param, return_default=True))

    def set_param(self, value: float) -> None:
      val = round(float(value), 2)
      if self.min is not None:
        val = max(self.min, val)
      if self.max is not None:
        val = min(self.max, val)
      self.params.put(self.param, val, block=False)
      self.set_value(f"{val:.2f}")

    def minus_clicked(self) -> None:
      self.set_param(self.get_param() - self.step)

    def plus_clicked(self) -> None:
      self.set_param(self.get_param() + self.step)

  class _SettingDescriptionDialog:
    def __init__(self, title: str, description: str) -> None:
      self.title = title
      self.description = description

  class _BigConfirmationDialog:
    def __init__(self, prompt: str, icon=None, confirm_callback=None, red: bool = False) -> None:
      self.prompt = prompt
      self.icon = icon
      self.confirm_callback = confirm_callback
      self.red = red

  gui_app_stub = types.SimpleNamespace(
    push_widget=pushed_dialogs.append,
    pushed=pushed_dialogs,
    texture=lambda *_a, **_kw: object(),
  )

  def _mod(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    for k, v in attrs.items():
      setattr(m, k, v)
    return m

  return {
    "openpilot.selfdrive.ui.bp.mici.widgets.button_bp": _mod(
      "openpilot.selfdrive.ui.bp.mici.widgets.button_bp",
      BigParamControlBP=_BigParamControlBP,
      BigMultiParamToggleBP=_BigMultiParamToggleBP,
    ),
    "openpilot.selfdrive.ui.bp.mici.widgets.floatbutton": _mod(
      "openpilot.selfdrive.ui.bp.mici.widgets.floatbutton",
      BigParamIntControl=_BigParamIntControl,
      BigParamFloatControl=_BigParamFloatControl,
    ),
    "openpilot.selfdrive.ui.mici.widgets.dialog": _mod(
      "openpilot.selfdrive.ui.mici.widgets.dialog",
      SettingDescriptionDialog=_SettingDescriptionDialog,
      BigConfirmationDialog=_BigConfirmationDialog,
    ),
    "openpilot.selfdrive.ui.ui_state": _mod("openpilot.selfdrive.ui.ui_state", ui_state=fake_ui),
    "openpilot.system.ui.lib.application": _mod("openpilot.system.ui.lib.application", gui_app=gui_app_stub),
    "openpilot.system.ui.lib.multilang": _mod("openpilot.system.ui.lib.multilang", tr=lambda s: s),
    "openpilot.system.ui.widgets.scroller": _mod("openpilot.system.ui.widgets.scroller", NavScroller=_NavScroller),
  }


class TestAnticipateSettingsMici(unittest.TestCase):
  def test_settings_panel_controls_defaults_clamping_and_callbacks(self) -> None:
    fake_params = _FakeParams()
    fake_ui = _FakeUIState(fake_params)
    stubs = _build_mici_settings_stubs(fake_params, fake_ui)

    mod_name = "openpilot.selfdrive.ui.bp.mici.layouts.settings.anticipate_mici"
    prev_mod = sys.modules.pop(mod_name, None)
    try:
      with mock.patch.dict(sys.modules, stubs):
        settings_mod = importlib.import_module(mod_name)
        back_cb = mock.Mock()
        panel = settings_mod.AnticipateSettingsMici(back_callback=back_cb)

        # Verify all 14 controls mounted on the scroller (10 v1 + 4 v2 controls).
        self.assertEqual(len(panel._scroller.items), 14)
        self.assertEqual(panel._back_callback, back_cb)
        self.assertIn(panel._update_toggles, fake_ui.offroad_callbacks)

        # Verify safe defaults: Anticipate OFF, Shadow Mode ON with clear label, Smart Power OFF, Phase 2 default.
        self.assertFalse(panel.anticipate_enabled._checked)
        self.assertTrue(panel.shadow_mode._checked)
        self.assertEqual(panel.shadow_mode.value, "Log & HUD only, no braking")
        self.assertEqual(panel.regen_profile.value, "Early Glide Hybrid")
        self.assertEqual(panel.vision_phase.value, "P2: + Traffic Lights")
        self.assertEqual(panel.weather_mode.value, "Auto")
        self.assertEqual(panel.speed_limit_mode.value, "Display Only")
        self.assertEqual(panel.speed_limit_offset_mph.value, "5")
        self.assertTrue(panel.green_chime_enabled._checked)
        self.assertFalse(panel.hud_enabled._checked)
        self.assertFalse(panel.smart_power._checked)
        self.assertFalse(panel.home_window_min.enabled)
        self.assertFalse(panel.away_window_sec.enabled)
        self.assertFalse(panel.min_voltage.enabled)
        self.assertFalse(panel.dev_stay_awake.enabled)

        # Cycle Weather Auto-Guard through all 4 options
        for expected_opt in ("Dry", "Wet", "Snow-Shadow", "Auto"):
          panel.weather_mode._handle_mouse_release()
          self.assertEqual(panel.weather_mode.value, expected_opt)

        # Cycle Speed Limit Assist through all 3 options
        for expected_opt in ("Early Regen", "Off", "Display Only"):
          panel.speed_limit_mode._handle_mouse_release()
          self.assertEqual(panel.speed_limit_mode.value, expected_opt)

        # Verify Speed Limit Offset (+mph) clamping 0..10
        panel.speed_limit_offset_mph.set_param(-3)
        self.assertEqual(fake_params.store["AnticipateSpeedLimitOffsetMph"], 0)
        panel.speed_limit_offset_mph.set_param(25)
        self.assertEqual(fake_params.store["AnticipateSpeedLimitOffsetMph"], 10)
        panel.speed_limit_offset_mph.set_param(5)
        self.assertEqual(fake_params.store["AnticipateSpeedLimitOffsetMph"], 5)

        # Toggle Green-Light Chime
        panel.green_chime_enabled._handle_mouse_release()
        self.assertFalse(panel.green_chime_enabled._checked)
        self.assertFalse(fake_params.store["AnticipateGreenChimeEnabled"])

        # Toggle Anticipate ON + attempt to turn Shadow Mode OFF -> requires red slide-to-confirm dialog!
        panel.anticipate_enabled._handle_mouse_release()
        self.assertIn("Shadow", panel.anticipate_enabled.value)
        gui_app_stub = stubs["openpilot.system.ui.lib.application"].gui_app
        gui_app_stub.pushed.clear()
        panel.shadow_mode._handle_mouse_release()
        # Shadow Mode must stay ON until user explicitly slides to confirm!
        self.assertTrue(panel.shadow_mode._checked)
        self.assertTrue(fake_params.store["AnticipateShadowMode"])
        self.assertEqual(len(gui_app_stub.pushed), 1)
        confirm_dlg = gui_app_stub.pushed[0]
        self.assertTrue(confirm_dlg.red)
        # Confirm dialog -> now Shadow Mode turns OFF
        confirm_dlg.confirm_callback()
        self.assertFalse(panel.shadow_mode._checked)
        self.assertEqual(panel.shadow_mode.value, "Active longitudinal braking")
        self.assertIn("Active", panel.anticipate_enabled.value)

        # Smart Power with empty WifiFavoriteSSID must warn loudly ("Set Pref. WiFi Net! (90s)")
        fake_params.store["WifiFavoriteSSID"] = ""
        panel.smart_power._handle_mouse_release()
        self.assertIn("90s", panel.smart_power.value)
        # With WifiFavoriteSSID + live MaverickPowerStatus -> shows 12V & SSH/Sync readout
        fake_params.store["WifiFavoriteSSID"] = "MaverickHomeWiFi"
        fake_params.store["MaverickPowerStatus"] = '{"voltage_lpf_v": 12.48, "home_wifi": true, "ssh_active": true, "shutdown_in_s": 600}'
        panel.show_event()
        self.assertIn("12.48V", panel.smart_power.value)
        self.assertIn("SSH/Sync", panel.smart_power.value)
        self.assertTrue(panel.home_window_min.enabled)
        self.assertTrue(panel.away_window_sec.enabled)
        self.assertTrue(panel.min_voltage.enabled)
        self.assertTrue(panel.dev_stay_awake.enabled)

        # Verify numeric clamping bounds.
        panel.home_window_min.set_param(1)
        self.assertEqual(fake_params.store["MaverickPowerHomeWindowMin"], 5)
        panel.home_window_min.set_param(99)
        self.assertEqual(fake_params.store["MaverickPowerHomeWindowMin"], 30)

        panel.away_window_sec.set_param(10)
        self.assertEqual(fake_params.store["MaverickPowerAwayWindowSec"], 60)
        panel.away_window_sec.set_param(900)
        self.assertEqual(fake_params.store["MaverickPowerAwayWindowSec"], 300)

        panel.min_voltage.set_param(11.0)
        self.assertAlmostEqual(fake_params.store["MaverickPowerMinVoltage"], 12.1, places=2)
        panel.min_voltage.set_param(13.5)
        self.assertAlmostEqual(fake_params.store["MaverickPowerMinVoltage"], 12.6, places=2)

        # Verify show_event() syncs external param changes.
        fake_params.store["AnticipateShadowMode"] = True
        fake_params.store["AnticipateWeatherMode"] = 3
        fake_params.store["AnticipateSpeedLimitMode"] = 2
        fake_params.store["AnticipateGreenChimeEnabled"] = True
        fake_params.store["MaverickSmartPower"] = False
        panel.show_event()
        self.assertTrue(panel.shadow_mode._checked)
        self.assertEqual(panel.shadow_mode.value, "Log & HUD only, no braking")
        self.assertEqual(panel.weather_mode.value, "Snow-Shadow")
        self.assertEqual(panel.speed_limit_mode.value, "Early Regen")
        self.assertTrue(panel.green_chime_enabled._checked)
        self.assertFalse(panel.home_window_min.enabled)
    finally:
      sys.modules.pop(mod_name, None)
      if prev_mod is not None:
        sys.modules[mod_name] = prev_mod

  def test_hud_renderer_bp_gates_indicator_on_can_draw_top_icons(self) -> None:
    """Critical alerts (System Lagging / TAKE CONTROL) must ALWAYS win Z-order over Anticipate indicator."""
    root = Path(__file__).resolve().parents[1]
    hud_path = root / "mici" / "onroad" / "hud_renderer_bp.py"
    src = hud_path.read_text(encoding="utf-8")
    self.assertIn("if self._can_draw_top_icons:", src)
    self.assertIn("self._anticipate_indicator.render(rect)", src)
    self.assertIn("self._anticipate_indicator.clear_hit_rect()", src)

  def test_no_param_reads_in_render_methods(self) -> None:
    """Static AST audit guaranteeing zero param reads inside _render of both MICI UI modules."""
    root = Path(__file__).resolve().parents[1]
    targets = [
      root / "mici" / "onroad" / "anticipate_indicator_mici.py",
      root / "mici" / "layouts" / "settings" / "anticipate_mici.py",
    ]
    for path in targets:
      tree = ast.parse(path.read_text(encoding="utf-8"))
      for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_render":
          for sub in ast.walk(node):
            if isinstance(sub, ast.Attribute) and sub.attr in ("get", "get_bool", "put", "put_bool"):
              self.fail(f"{path.name}: forbidden param call .{sub.attr}() inside _render()")


if __name__ == "__main__":
  unittest.main()
