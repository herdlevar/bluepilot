"""BluePilot MICI: Maverick Anticipatory Pilot & Smart 12V Power settings panel."""

from __future__ import annotations

from collections.abc import Callable

from openpilot.selfdrive.ui.bp.mici.widgets.button_bp import (
  BigMultiParamToggleBP,
  BigParamControlBP,
)
from openpilot.selfdrive.ui.bp.mici.widgets.floatbutton import (
  BigParamFloatControl,
  BigParamIntControl,
)
from openpilot.selfdrive.ui.mici.widgets.dialog import SettingDescriptionDialog
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets.scroller import NavScroller

REGEN_PROFILE_OPTIONS: list[str] = [
  "Early Glide Hybrid",
  "Normal",
  "Assertive",
]

VISION_PHASE_OPTIONS: list[str] = [
  "P1: Stop Signs",
  "P2: + Traffic Lights",
  "P3: + Speed & Alerts",
]

WEATHER_MODE_OPTIONS: list[str] = [
  "Auto",
  "Dry",
  "Wet",
  "Snow-Shadow",
]

SPEED_LIMIT_MODE_OPTIONS: list[str] = [
  "Off",
  "Display Only",
  "Early Regen",
]

SHADOW_MODE_ON_SUBTITLE = "Log & HUD only, no braking"
SHADOW_MODE_OFF_SUBTITLE = "Active longitudinal braking"
SHADOW_MODE_DETAILS = (
  "When Shadow Mode is ON, Anticipatory Pilot runs vision, map anchoring, "
  "logging, and HUD indicators without sending braking commands to the truck. "
  "Turn OFF only after validating routes in Shadow Mode."
)
WEATHER_GUARD_DETAILS = (
  "Auto monitors Ford ESC/wheel slip, wipers, ambient temp, and narrow-cam glare. "
  "WET softens regen decel and starts coasting earlier. SNOW-SHADOW latches "
  "Shadow Mode for the rest of the drive on traction loss or freezing precipitation."
)
SMART_POWER_DETAILS = (
  "Protects the Ford Maverick Hybrid 12V battery and preserves FordPass "
  "Scheduled Starts by enforcing a 12V floor, a 2.0 Wh offroad energy cap, "
  "and short away/home Wi-Fi offroad windows."
)

ANTICIPATE_PARAM_SPECS: tuple[tuple[str, str], ...] = (
  ("AnticipateEnabled", "bool"),
  ("AnticipateShadowMode", "bool"),
  ("AnticipateRegenProfile", "int"),
  ("AnticipateVisionPhase", "int"),
  ("AnticipateWeatherMode", "int"),
  ("AnticipateSpeedLimitMode", "int"),
  ("AnticipateSpeedLimitOffsetMph", "int"),
  ("AnticipateGreenChimeEnabled", "bool"),
  ("AnticipateHudEnabled", "bool"),
  ("MaverickSmartPower", "bool"),
  ("MaverickPowerHomeWindowMin", "int"),
  ("MaverickPowerAwayWindowSec", "int"),
  ("MaverickPowerMinVoltage", "float"),
  ("MaverickDevStayAwake", "bool"),
)


class AnticipateSettingsMici(NavScroller):
  """Comma four settings panel for Maverick Anticipatory Pilot and Smart OBD Power."""

  def __init__(self, back_callback: Callable[[], None] | None = None):
    super().__init__()
    if back_callback is not None:
      self.set_back_callback(back_callback)

    # --- Anticipatory Pilot controls ---
    self.anticipate_enabled = BigParamControlBP(
      tr("Anticipatory Pilot"),
      "AnticipateEnabled",
      toggle_callback=self._on_anticipate_toggled,
    )
    self.shadow_mode = BigParamControlBP(
      tr("Shadow Mode"),
      "AnticipateShadowMode",
      toggle_callback=self._on_shadow_toggled,
    )
    self.shadow_mode.set_long_press_callback(
      lambda: gui_app.push_widget(SettingDescriptionDialog(tr("Shadow Mode"), tr(SHADOW_MODE_DETAILS))),
    )
    self.regen_profile = BigMultiParamToggleBP(
      tr("Hybrid Regen Profile"),
      "AnticipateRegenProfile",
      list(REGEN_PROFILE_OPTIONS),
      value_size=26,
    )
    self.vision_phase = BigMultiParamToggleBP(
      tr("Vision Detection Phase"),
      "AnticipateVisionPhase",
      list(VISION_PHASE_OPTIONS),
      value_size=24,
    )
    self.weather_mode = BigMultiParamToggleBP(
      tr("Weather Auto-Guard"),
      "AnticipateWeatherMode",
      list(WEATHER_MODE_OPTIONS),
      value_size=24,
    )
    self.weather_mode.set_long_press_callback(
      lambda: gui_app.push_widget(SettingDescriptionDialog(tr("Weather Auto-Guard"), tr(WEATHER_GUARD_DETAILS))),
    )
    self.speed_limit_mode = BigMultiParamToggleBP(
      tr("Speed Limit Assist"),
      "AnticipateSpeedLimitMode",
      list(SPEED_LIMIT_MODE_OPTIONS),
      value_size=24,
    )
    self.speed_limit_offset_mph = BigParamIntControl(
      tr("Speed Limit Offset (+mph)"),
      "AnticipateSpeedLimitOffsetMph",
      min=0,
      max=10,
      step=1,
    )
    self.green_chime_enabled = BigParamControlBP(
      tr("Green-Light Chime"),
      "AnticipateGreenChimeEnabled",
    )
    self.green_chime_enabled.set_value(tr("Chime on green if lead clear"))
    self.hud_enabled = BigParamControlBP(
      tr("Wi-Fi Debug HUD"),
      "AnticipateHudEnabled",
    )
    self.hud_enabled.set_value(tr("Port :8090 live browser HUD"))

    # --- Maverick 12V Smart Power Manager controls ---
    self.smart_power = BigParamControlBP(
      tr("Maverick Smart Power"),
      "MaverickSmartPower",
      toggle_callback=self._on_smart_power_toggled,
    )
    self.smart_power.set_value(tr("Preserves FordPass starts"))
    self.smart_power.set_long_press_callback(
      lambda: gui_app.push_widget(SettingDescriptionDialog(tr("Maverick Smart Power"), tr(SMART_POWER_DETAILS))),
    )
    self.home_window_min = BigParamIntControl(
      tr("Home Wi-Fi Window (min)"),
      "MaverickPowerHomeWindowMin",
      min=5,
      max=30,
      step=1,
    )
    self.away_window_sec = BigParamIntControl(
      tr("Away Shutdown Delay (s)"),
      "MaverickPowerAwayWindowSec",
      min=60,
      max=300,
      step=15,
    )
    self.min_voltage = BigParamFloatControl(
      tr("Min 12V Floor (V)"),
      "MaverickPowerMinVoltage",
      min=12.1,
      max=12.6,
      step=0.05,
    )
    self.dev_stay_awake = BigParamControlBP(
      tr("Driveway Dev Stay-Awake"),
      "MaverickDevStayAwake",
    )
    self.dev_stay_awake.set_value(tr("60m offroad (12V guarded)"))

    self._scroller.add_widgets([
      self.anticipate_enabled,
      self.shadow_mode,
      self.regen_profile,
      self.vision_phase,
      self.weather_mode,
      self.speed_limit_mode,
      self.speed_limit_offset_mph,
      self.green_chime_enabled,
      self.hud_enabled,
      self.smart_power,
      self.home_window_min,
      self.away_window_sec,
      self.min_voltage,
      self.dev_stay_awake,
    ])

    self._refresh_toggles = (
      ("AnticipateEnabled", self.anticipate_enabled),
      ("AnticipateShadowMode", self.shadow_mode),
      ("AnticipateGreenChimeEnabled", self.green_chime_enabled),
      ("AnticipateHudEnabled", self.hud_enabled),
      ("MaverickSmartPower", self.smart_power),
      ("MaverickDevStayAwake", self.dev_stay_awake),
    )

    self._power_sub_controls = (
      self.home_window_min,
      self.away_window_sec,
      self.min_voltage,
      self.dev_stay_awake,
    )

    self._sync_ui_states(
      anticipate_on=bool(getattr(self.anticipate_enabled, "_checked", False)),
      shadow_on=bool(getattr(self.shadow_mode, "_checked", True)),
      smart_power_on=bool(getattr(self.smart_power, "_checked", False)),
    )

    ui_state.add_offroad_transition_callback(self._update_toggles)

  def _sync_ui_states(self, *, anticipate_on: bool, shadow_on: bool, smart_power_on: bool) -> None:
    if not anticipate_on:
      self.anticipate_enabled.set_value(tr("OFF (Chill/ACC only)"))
    elif shadow_on:
      self.anticipate_enabled.set_value(tr("ON (Shadow HUD/log)"))
    else:
      self.anticipate_enabled.set_value(tr("ON (Active braking)"))

    self.shadow_mode.set_value(tr(SHADOW_MODE_ON_SUBTITLE) if shadow_on else tr(SHADOW_MODE_OFF_SUBTITLE))
    for item in self._power_sub_controls:
      item.set_enabled(smart_power_on)

  def _on_anticipate_toggled(self, enabled: bool) -> None:
    shadow_on = bool(getattr(self.shadow_mode, "_checked", True))
    smart_power_on = bool(getattr(self.smart_power, "_checked", False))
    self._sync_ui_states(anticipate_on=enabled, shadow_on=shadow_on, smart_power_on=smart_power_on)

  def _on_shadow_toggled(self, shadow_on: bool) -> None:
    anticipate_on = bool(getattr(self.anticipate_enabled, "_checked", False))
    smart_power_on = bool(getattr(self.smart_power, "_checked", False))
    self._sync_ui_states(anticipate_on=anticipate_on, shadow_on=shadow_on, smart_power_on=smart_power_on)

  def _on_smart_power_toggled(self, smart_power_on: bool) -> None:
    anticipate_on = bool(getattr(self.anticipate_enabled, "_checked", False))
    shadow_on = bool(getattr(self.shadow_mode, "_checked", True))
    self._sync_ui_states(anticipate_on=anticipate_on, shadow_on=shadow_on, smart_power_on=smart_power_on)

  def show_event(self) -> None:
    super().show_event()
    self._update_toggles()

  def _update_toggles(self) -> None:
    ui_state.update_params()
    values: dict[str, bool] = {}
    for key, item in self._refresh_toggles:
      checked = ui_state.params.get_bool(key)
      values[key] = checked
      item.set_checked(checked)
    self.regen_profile._load_value()
    self.vision_phase._load_value()
    self.weather_mode._load_value()
    self.speed_limit_mode._load_value()
    if hasattr(self.speed_limit_offset_mph, "update_label"):
      self.speed_limit_offset_mph.update_label()
    self._sync_ui_states(
      anticipate_on=values["AnticipateEnabled"],
      shadow_on=values["AnticipateShadowMode"],
      smart_power_on=values["MaverickSmartPower"],
    )
