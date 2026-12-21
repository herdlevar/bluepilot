"""BluePilot MICI: Maverick Anticipatory Pilot & Smart 12V Power settings panel."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

from openpilot.selfdrive.ui.bp.mici.widgets.button_bp import (
  BigMultiParamToggleBP,
  BigParamControlBP,
)
from openpilot.selfdrive.ui.bp.mici.widgets.floatbutton import (
  BigParamFloatControl,
  BigParamIntControl,
)
try:
  from openpilot.selfdrive.ui.mici.widgets.dialog import (
    BigConfirmationDialog,
    SettingDescriptionDialog,
  )
except ImportError:
  from openpilot.selfdrive.ui.mici.widgets.dialog import SettingDescriptionDialog
  BigConfirmationDialog = None  # type: ignore[assignment,misc]
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets.scroller import NavScroller

DEFAULT_MODELS_DIR = "/data/media/0/models"
DEFAULT_OSM_INDEX_PATH = "/data/media/0/osm/maverick_stops.sqlite"
STAGE1_MODEL_CANDIDATES: tuple[str, ...] = (
  "yolo11n_160x320_int8.onnx",
  "yolo11n_160x320_fp32.onnx",
  "yolo11n_192x384_int8.onnx",
  "yolo11n_192x384_fp32.onnx",
  "yolo11n_384x640_fp32.onnx",
)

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
SHADOW_MODE_INERT_SUBTITLE = "INERT: Enable Alpha Long"
ANTICIPATE_DETAILS = (
  "Maverick Anticipatory Pilot fuses offline WA OSM maps with Core-2 isolated "
  "narrow-cam vision for early hybrid regen braking. Tap the top-right OLED "
  "indicator onroad for 1-tap Shadow/Pause."
)
SHADOW_MODE_DETAILS = (
  "When Shadow Mode is ON, Anticipatory Pilot runs vision, map anchoring, "
  "logging, and slate/indigo HUD indicators without sending braking commands. "
  "Active braking requires Alpha Longitudinal Enabled and passing the 100-mile "
  "Shadow graduation gate in Flywheel Control Center."
)
REGEN_PROFILE_DETAILS = (
  "Early Glide Hybrid starts smooth regen braking early (-0.8 to -1.5 m/s^2) "
  "to maximize Maverick Hybrid battery capture and avoid friction brakes."
)
VISION_PHASE_DETAILS = (
  "Selects which Stage-1/Stage-2 sign classes are active on narrow-cam vision. "
  "Requires an ONNX model under /data/media/0/models/."
)
WEATHER_GUARD_DETAILS = (
  "Auto monitors Maverick wipers (filtering brief mist/wash wipes), ambient "
  "temperature, and 3s-debounced narrow-cam glare. WET softens regen decel. "
  "SNOW-SHADOW latches Shadow Mode for the drive on freezing rain or snow glare."
)
SMART_POWER_DETAILS = (
  "Protects the Ford Maverick Hybrid 12V battery and preserves FordPass "
  "Scheduled Starts via a hard 12V floor, 2.0 Wh offroad cap, and short "
  "away/home Wi-Fi windows. Set Preferred Wi-Fi Network in BluePilot settings "
  "so Home Wi-Fi Window activates."
)
DEV_STAY_AWAKE_DETAILS = (
  "Holds the comma four awake for up to 60 minutes in the driveway for SSH, "
  "deploys, and route pulls. Still protected by the hard 12V voltage floor "
  "and auto-resets on ignition ON."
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
  ("MaverickDevStayAwake", "bool"),
  ("MaverickPowerHomeWindowMin", "int"),
  ("MaverickPowerAwayWindowSec", "int"),
  ("MaverickPowerMinVoltage", "float"),
)


def _decode_param_str(raw: Any) -> str:
  if raw is None:
    return ""
  if isinstance(raw, (bytes, bytearray)):
    return raw.decode("utf-8", errors="replace").strip("\x00\r\n ")
  return str(raw).strip("\x00\r\n ")


def _parse_power_status(raw: Any) -> dict[str, Any]:
  if isinstance(raw, dict):
    return raw
  text = _decode_param_str(raw)
  if not text:
    return {}
  try:
    parsed = json.loads(text)
    return parsed if isinstance(parsed, dict) else {}
  except Exception:
    return {}


def _has_stage1_model(models_dir: str = DEFAULT_MODELS_DIR) -> bool:
  base = Path(models_dir)
  if not base.is_dir():
    return False
  for name in STAGE1_MODEL_CANDIDATES:
    if (base / name).is_file():
      return True
  return any(base.glob("yolo11n_*.onnx"))


def _has_osm_index(params: Any) -> bool:
  raw_path = ""
  if params is not None:
    try:
      raw_path = _decode_param_str(params.get("AnticipateOsmIndexPath"))
    except Exception:
      raw_path = ""
  path_str = raw_path or DEFAULT_OSM_INDEX_PATH
  try:
    return Path(path_str).is_file()
  except OSError:
    return False


def _format_power_subtitle(
  *,
  smart_power_on: bool,
  favorite_ssid: str,
  power_status: dict[str, Any],
) -> str:
  if not smart_power_on:
    return tr("Preserves FordPass starts")
  if not favorite_ssid:
    return tr("Set Pref. WiFi Net! (90s)")
  volt = power_status.get("voltage_lpf_v")
  home_wifi = bool(power_status.get("home_wifi", False))
  ssh_active = bool(power_status.get("ssh_active", False))
  sync_active = bool(power_status.get("sync_lease_active", False))
  shutdown_in = power_status.get("shutdown_in_s")
  parts: list[str] = []
  if isinstance(volt, (int, float)) and volt > 0.0:
    parts.append(f"{float(volt):.2f}V")
  if ssh_active or sync_active:
    parts.append("SSH/Sync")
  elif home_wifi:
    parts.append("Home")
  elif parts:
    parts.append("Away")
  if isinstance(shutdown_in, (int, float)) and shutdown_in > 0.0:
    if shutdown_in >= 120.0:
      parts.append(f"{round(shutdown_in / 60.0)}m")
    else:
      parts.append(f"{round(shutdown_in)}s")
  if parts:
    return " · ".join(parts)
  short_ssid = favorite_ssid[:13] + "..." if len(favorite_ssid) > 16 else favorite_ssid
  return f"Home: {short_ssid}"


class AnticipateSettingsMici(NavScroller):
  """Comma four settings panel for Maverick Anticipatory Pilot and Smart OBD Power."""

  def __init__(
    self,
    back_callback: Callable[[], None] | None = None,
    *,
    models_dir: str = DEFAULT_MODELS_DIR,
  ):
    super().__init__()
    self._models_dir = models_dir
    if back_callback is not None:
      self.set_back_callback(back_callback)

    # --- Anticipatory Pilot controls ---
    self.anticipate_enabled = BigParamControlBP(
      tr("Anticipatory Pilot"),
      "AnticipateEnabled",
      toggle_callback=self._on_anticipate_toggled,
    )
    self.anticipate_enabled.set_long_press_callback(
      lambda: gui_app.push_widget(SettingDescriptionDialog(tr("Anticipatory Pilot"), tr(ANTICIPATE_DETAILS))),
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
    self.regen_profile.set_long_press_callback(
      lambda: gui_app.push_widget(SettingDescriptionDialog(tr("Hybrid Regen Profile"), tr(REGEN_PROFILE_DETAILS))),
    )
    self.vision_phase = BigMultiParamToggleBP(
      tr("Vision Detection Phase"),
      "AnticipateVisionPhase",
      list(VISION_PHASE_OPTIONS),
      value_size=24,
    )
    self.vision_phase.set_long_press_callback(
      lambda: gui_app.push_widget(SettingDescriptionDialog(tr("Vision Detection Phase"), tr(VISION_PHASE_DETAILS))),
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
      tr("Green-Light Cue"),
      "AnticipateGreenChimeEnabled",
    )
    self.green_chime_enabled.set_value(tr("Visual GO! cue (audio pending)"))
    self.hud_enabled = BigParamControlBP(
      tr("Wi-Fi Debug HUD"),
      "AnticipateHudEnabled",
    )
    self.hud_enabled.set_value(tr("Port :8090 live browser HUD"))

    # --- Maverick 12V Smart Power Manager controls (Dev Stay-Awake surfaced at top!) ---
    self.smart_power = BigParamControlBP(
      tr("Maverick Smart Power"),
      "MaverickSmartPower",
      toggle_callback=self._on_smart_power_toggled,
    )
    self.smart_power.set_value(tr("Preserves FordPass starts"))
    self.smart_power.set_long_press_callback(
      lambda: gui_app.push_widget(SettingDescriptionDialog(tr("Maverick Smart Power"), tr(SMART_POWER_DETAILS))),
    )
    self.dev_stay_awake = BigParamControlBP(
      tr("Driveway Dev Stay-Awake"),
      "MaverickDevStayAwake",
      toggle_callback=self._on_dev_stay_awake_toggled,
    )
    self.dev_stay_awake.set_value(tr("60m SSH/sync window (12V)"))
    self.dev_stay_awake.set_long_press_callback(
      lambda: gui_app.push_widget(SettingDescriptionDialog(tr("Driveway Dev Stay-Awake"), tr(DEV_STAY_AWAKE_DETAILS))),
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
      self.dev_stay_awake,
      self.home_window_min,
      self.away_window_sec,
      self.min_voltage,
    ])

    self._refresh_toggles = (
      ("AnticipateEnabled", self.anticipate_enabled),
      ("AnticipateShadowMode", self.shadow_mode),
      ("AnticipateGreenChimeEnabled", self.green_chime_enabled),
      ("AnticipateHudEnabled", self.hud_enabled),
      ("MaverickSmartPower", self.smart_power),
      ("MaverickDevStayAwake", self.dev_stay_awake),
    )

    self._anticipate_sub_controls = (
      self.shadow_mode,
      self.regen_profile,
      self.vision_phase,
      self.weather_mode,
      self.speed_limit_mode,
      self.speed_limit_offset_mph,
      self.green_chime_enabled,
      self.hud_enabled,
    )

    self._power_sub_controls = (
      self.dev_stay_awake,
      self.home_window_min,
      self.away_window_sec,
      self.min_voltage,
    )

    self._step_controls = (
      self.speed_limit_offset_mph,
      self.home_window_min,
      self.away_window_sec,
      self.min_voltage,
    )

    self._op_long_enabled: bool = False
    self._stage1_model_present: bool = False
    self._osm_index_present: bool = False
    self._favorite_ssid: str = ""
    self._power_status: dict[str, Any] = {}
    self._refresh_environment_status()

    self._sync_ui_states(
      anticipate_on=bool(getattr(self.anticipate_enabled, "_checked", False)),
      shadow_on=bool(getattr(self.shadow_mode, "_checked", True)),
      smart_power_on=bool(getattr(self.smart_power, "_checked", False)),
      dev_stay_awake_on=bool(getattr(self.dev_stay_awake, "_checked", False)),
    )

    ui_state.add_offroad_transition_callback(self._update_toggles)

  def _refresh_environment_status(self) -> None:
    """Read OP-long, model/OSM presence, favorite SSID, and live 12V status (off-render only)."""
    params = getattr(ui_state, "params", None)
    alpha_long = False
    if params is not None:
      try:
        alpha_long = bool(params.get_bool("AlphaLongitudinalEnabled"))
      except Exception:
        alpha_long = False
      try:
        self._favorite_ssid = _decode_param_str(params.get("WifiFavoriteSSID"))
      except Exception:
        self._favorite_ssid = ""
      try:
        self._power_status = _parse_power_status(params.get("MaverickPowerStatus"))
      except Exception:
        self._power_status = {}
    else:
      self._favorite_ssid = ""
      self._power_status = {}

    has_long = bool(getattr(ui_state, "has_longitudinal_control", False))
    self._op_long_enabled = alpha_long or has_long
    self._stage1_model_present = _has_stage1_model(self._models_dir)
    self._osm_index_present = _has_osm_index(params)

  def _sync_ui_states(
    self,
    *,
    anticipate_on: bool,
    shadow_on: bool,
    smart_power_on: bool,
    dev_stay_awake_on: bool | None = None,
  ) -> None:
    if not anticipate_on:
      self.anticipate_enabled.set_value(tr("OFF (Chill/ACC only)"))
    elif shadow_on:
      if not self._stage1_model_present and not self._osm_index_present:
        self.anticipate_enabled.set_value(tr("ON (Shadow · no model/OSM!)"))
      elif not self._stage1_model_present:
        self.anticipate_enabled.set_value(tr("ON (Shadow · no model!)"))
      else:
        self.anticipate_enabled.set_value(tr("ON (Shadow HUD/log)"))
    elif not self._op_long_enabled:
      self.anticipate_enabled.set_value(tr("NO OP LONG (Stock ACC!)"))
    elif not self._stage1_model_present or not self._osm_index_present:
      self.anticipate_enabled.set_value(tr("ON (Active · missing data!)"))
    else:
      self.anticipate_enabled.set_value(tr("ON (Active braking)"))

    if shadow_on:
      self.shadow_mode.set_value(tr(SHADOW_MODE_ON_SUBTITLE))
    elif not self._op_long_enabled:
      self.shadow_mode.set_value(tr(SHADOW_MODE_INERT_SUBTITLE))
    else:
      self.shadow_mode.set_value(tr(SHADOW_MODE_OFF_SUBTITLE))

    for item in self._anticipate_sub_controls:
      item.set_enabled(anticipate_on)

    self.smart_power.set_value(
      _format_power_subtitle(
        smart_power_on=smart_power_on,
        favorite_ssid=self._favorite_ssid,
        power_status=self._power_status,
      ),
    )

    dev_on = (
      bool(getattr(self.dev_stay_awake, "_checked", False))
      if dev_stay_awake_on is None
      else bool(dev_stay_awake_on)
    )
    self.dev_stay_awake.set_value(
      tr("ACTIVE: 60m stay-awake (12V)") if dev_on else tr("60m SSH/sync window (12V)"),
    )

    for item in self._power_sub_controls:
      item.set_enabled(smart_power_on)

  def _on_anticipate_toggled(self, enabled: bool) -> None:
    self._refresh_environment_status()
    shadow_on = bool(getattr(self.shadow_mode, "_checked", True))
    smart_power_on = bool(getattr(self.smart_power, "_checked", False))
    self._sync_ui_states(anticipate_on=enabled, shadow_on=shadow_on, smart_power_on=smart_power_on)

  def _build_disable_shadow_prompt(self) -> str:
    if not self._op_long_enabled:
      return tr("OP Long OFF! Active won't brake.\nDisable Shadow anyway?")
    if not self._stage1_model_present or not self._osm_index_present:
      return tr("Model/OSM missing! Braking limited.\nDisable Shadow anyway?")
    return tr("Enable Active Braking?\nConfirm 100mi Shadow gate passed.")

  def _on_shadow_toggled(self, shadow_on: bool) -> None:
    self._refresh_environment_status()
    anticipate_on = bool(getattr(self.anticipate_enabled, "_checked", False))
    smart_power_on = bool(getattr(self.smart_power, "_checked", False))

    if shadow_on:
      self._sync_ui_states(anticipate_on=anticipate_on, shadow_on=True, smart_power_on=smart_power_on)
      return

    # Arming Active Longitudinal Braking MUST require explicit red slide-to-confirm!
    if BigConfirmationDialog is not None:
      params = getattr(ui_state, "params", None)
      if params is not None:
        params.put_bool("AnticipateShadowMode", True)
      self.shadow_mode.set_checked(True)
      self._sync_ui_states(anticipate_on=anticipate_on, shadow_on=True, smart_power_on=smart_power_on)

      def _confirm_disable_shadow() -> None:
        if params is not None:
          params.put_bool("AnticipateShadowMode", False)
        self.shadow_mode.set_checked(False)
        self._refresh_environment_status()
        self._sync_ui_states(
          anticipate_on=bool(getattr(self.anticipate_enabled, "_checked", False)),
          shadow_on=False,
          smart_power_on=bool(getattr(self.smart_power, "_checked", False)),
        )

      icon = gui_app.texture("icons_mici/offroad_alerts/red_warning.png", 64, 64) if hasattr(gui_app, "texture") else None
      dialog = BigConfirmationDialog(
        self._build_disable_shadow_prompt(),
        icon,
        confirm_callback=_confirm_disable_shadow,
        red=True,
      )
      gui_app.push_widget(dialog)
      return

    self._sync_ui_states(anticipate_on=anticipate_on, shadow_on=False, smart_power_on=smart_power_on)

  def _on_smart_power_toggled(self, smart_power_on: bool) -> None:
    self._refresh_environment_status()
    anticipate_on = bool(getattr(self.anticipate_enabled, "_checked", False))
    shadow_on = bool(getattr(self.shadow_mode, "_checked", True))
    self._sync_ui_states(anticipate_on=anticipate_on, shadow_on=shadow_on, smart_power_on=smart_power_on)

  def _on_dev_stay_awake_toggled(self, dev_on: bool) -> None:
    anticipate_on = bool(getattr(self.anticipate_enabled, "_checked", False))
    shadow_on = bool(getattr(self.shadow_mode, "_checked", True))
    smart_power_on = bool(getattr(self.smart_power, "_checked", False))
    self._sync_ui_states(
      anticipate_on=anticipate_on,
      shadow_on=shadow_on,
      smart_power_on=smart_power_on,
      dev_stay_awake_on=dev_on,
    )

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
    for step_ctrl in self._step_controls:
      if hasattr(step_ctrl, "update_label"):
        step_ctrl.update_label()
    self._refresh_environment_status()
    self._sync_ui_states(
      anticipate_on=values["AnticipateEnabled"],
      shadow_on=values["AnticipateShadowMode"],
      smart_power_on=values["MaverickSmartPower"],
      dev_stay_awake_on=values["MaverickDevStayAwake"],
    )
