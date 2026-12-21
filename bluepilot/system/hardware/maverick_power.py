"""Maverick Hybrid Smart OBD Power Manager.

Protects the small under-seat 12V battery and sensitive Ford BMS on 2022-2024
Ford Maverick Hybrids from triggering Deep Sleep (which disables FordPass
Scheduled Starts).

Feature-gated by param ``MaverickSmartPower`` (BOOL, default False). When
disabled, stock openpilot ``PowerMonitoring`` behavior runs 100% unchanged.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
import errno
import math
import os
import subprocess
import sys
import time
from typing import Any

# Parameter keys (declared in openpilot/common/params_keys.h)
PARAM_ENABLED = "MaverickSmartPower"
PARAM_HOME_WINDOW_MIN = "MaverickPowerHomeWindowMin"
PARAM_AWAY_WINDOW_SEC = "MaverickPowerAwayWindowSec"
PARAM_MIN_VOLTAGE = "MaverickPowerMinVoltage"
PARAM_MAX_OFFROAD_WH = "MaverickPowerMaxOffroadWh"
PARAM_DEV_STAY_AWAKE = "MaverickDevStayAwake"
PARAM_FAVORITE_SSID = "WifiFavoriteSSID"
PARAM_VBATT_PAUSE_CHARGING = "vbatt_pause_charging"
PARAM_DISABLE_POWER_DOWN = "DisablePowerDown"
PARAM_FORCE_POWER_DOWN = "ForcePowerDown"
PARAM_ATHENAD_UPLOAD_QUEUE = "AthenadUploadQueue"
PARAM_POWER_STATUS = "MaverickPowerStatus"

# Policy defaults & timing constants
DEFAULT_HOME_WINDOW_MIN = 12
DEFAULT_AWAY_WINDOW_SEC = 120
DEFAULT_MIN_VOLTAGE_V = 12.35
DEFAULT_VBATT_PAUSE_CHARGING_V = 11.8
DEFAULT_MAX_OFFROAD_WH = 2.0

HOME_VOLTAGE_MARGIN_V = 0.05
MIN_HOME_HEALTHY_VOLTAGE_V = 12.40
VOLTAGE_AVG_WINDOW_S = 10.0
HARD_VOLTAGE_MIN_OFFROAD_S = 30.0
HOME_EARLY_IDLE_MIN_OFFROAD_S = 120.0
PARKED_WAKE_AWAY_WINDOW_S = 90.0
DEV_STAY_AWAKE_MAX_S = 60.0 * 60.0
SSH_ACTIVE_MAX_OFFROAD_S = 15.0 * 60.0
SYNC_LEASE_PATH = "/tmp/maverick_sync_lease"
SYNC_LEASE_MAX_AGE_S = 600.0
DEFAULT_CHECK_INTERVAL_S = 5.0
DEFAULT_UPLOAD_CHECK_INTERVAL_S = 30.0
DEFAULT_SSH_CHECK_INTERVAL_S = 5.0

UPLOAD_ATTR_NAME = "user.upload"
UPLOAD_ATTR_VALUE = b"1"
UPLOAD_IMMEDIATE_FOLDERS = ("crash", "boot")
UPLOAD_PRIORITY_FILES = frozenset({"qlog", "qlog.zst", "qcamera.ts"})


def normalize_ssid(ssid: str | bytes | None) -> str:
  """Normalize an SSID string or bytes for reliable comparison."""
  if ssid is None:
    return ""
  if isinstance(ssid, bytes):
    text = ssid.decode("utf-8", errors="replace")
  else:
    text = str(ssid)
  if "\\x" in text:
    try:
      text = text.encode("utf-8").decode("unicode_escape").encode("latin-1").decode("utf-8", errors="replace")
    except Exception:
      pass
  return text.replace("\u2019", "'").strip("\x00\r\n")


def _has_wifi_default_route(proc_route_path: str = "/proc/net/route") -> bool | None:
  """Ultra-fast (<0.05 ms) check for an up wlan* route via procfs (returns None if unreadable)."""
  try:
    with open(proc_route_path, encoding="utf-8") as fh:
      lines = fh.readlines()[1:]
  except OSError:
    return None
  for line in lines:
    parts = line.split()
    if len(parts) < 4:
      continue
    iface, flags_hex = parts[0], parts[3]
    try:
      flags = int(flags_hex, 16)
    except ValueError:
      continue
    if iface.startswith("wlan") and (flags & 0x1):
      return True
  return False


def _probe_wpa_supplicant_ssid() -> tuple[bool, str | None]:
  """Query wpa_supplicant Unix socket. Returns `(socket_reachable, ssid_or_none)`."""
  try:
    from openpilot.common.hardware.comma.hardware import wpa_supplicant_cmd
    status = wpa_supplicant_cmd("STATUS")
    if not status:
      return False, None
    wpa_state = status.get("wpa_state", "")
    if wpa_state and wpa_state != "COMPLETED":
      # Socket responded authoritatively: Wi-Fi is NOT connected (do not spawn DBus/CLI!).
      return True, None
    ssid = normalize_ssid(status.get("ssid"))
    return True, (ssid or None)
  except Exception:
    return False, None


def _get_ssid_from_wpa_supplicant() -> str | None:
  _, ssid = _probe_wpa_supplicant_ssid()
  return ssid


def _get_ssid_from_networkmanager() -> str | None:
  try:
    from jeepney import DBusAddress
    from jeepney.io.blocking import open_dbus_connection
    from jeepney.wrappers import Properties
    from openpilot.system.ui.lib.networkmanager import (
      NM,
      NM_ACCESS_POINT_IFACE,
      NM_ACTIVE_CONNECTION_IFACE,
      NM_IFACE,
      NM_PATH,
    )

    conn = open_dbus_connection(bus="SYSTEM")
    try:
      nm_addr = DBusAddress(NM_PATH, bus_name=NM, interface=NM_IFACE)
      active_conns = conn.send_and_get_reply(Properties(nm_addr).get("ActiveConnections")).body[0][1]
      for conn_path in active_conns:
        conn_addr = DBusAddress(conn_path, bus_name=NM, interface=NM_ACTIVE_CONNECTION_IFACE)
        conn_type = conn.send_and_get_reply(Properties(conn_addr).get("Type")).body[0][1]
        if conn_type != "802-11-wireless":
          continue
        specific_obj = conn.send_and_get_reply(Properties(conn_addr).get("SpecificObject")).body[0][1]
        if specific_obj and specific_obj != "/":
          ap_addr = DBusAddress(specific_obj, bus_name=NM, interface=NM_ACCESS_POINT_IFACE)
          ssid_bytes = conn.send_and_get_reply(Properties(ap_addr).get("Ssid")).body[0][1]
          ssid = normalize_ssid(bytes(ssid_bytes))
          if ssid:
            return ssid
    finally:
      conn.close()
  except Exception:
    return None
  return None


def _get_ssid_from_cli() -> str | None:
  for cmd in (["iwgetid", "-r"], ["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"]):
    try:
      res = subprocess.run(cmd, capture_output=True, text=True, timeout=0.5, check=False)
      if res.returncode != 0:
        continue
      if cmd[0] == "iwgetid":
        ssid = normalize_ssid(res.stdout)
        if ssid:
          return ssid
      else:
        for line in res.stdout.splitlines():
          if line.startswith("yes:"):
            ssid = normalize_ssid(line.split(":", 1)[1])
            if ssid:
              return ssid
    except Exception:
      continue
  return None


def get_current_wifi_ssid() -> str | None:
  """Return the currently connected Wi-Fi SSID without blocking `hardwared` when disconnected."""
  if sys.platform != "linux":
    return None

  # Fast procfs gate: if no wlan* route is up at all, Wi-Fi is disconnected (<0.05 ms, zero forks).
  has_wifi_route = _has_wifi_default_route()
  if has_wifi_route is False:
    return None

  # Authoritative Unix-socket query: if wpa_supplicant responds cleanly (even DISCONNECTED),
  # stop immediately instead of falling through to blocking DBus + nmcli/iwgetid subprocesses.
  reachable, wpa_ssid = _probe_wpa_supplicant_ssid()
  if reachable:
    return wpa_ssid

  for probe in (_get_ssid_from_networkmanager, _get_ssid_from_cli):
    ssid = probe()
    if ssid:
      return ssid
  return None


def is_ssh_session_active(
  proc_net_paths: tuple[str, ...] = ("/proc/net/tcp", "/proc/net/tcp6"),
  port: int = 22,
) -> bool:
  """Return True if an ESTABLISHED TCP socket exists on local port `port` (<0.1 ms procfs scan)."""
  if sys.platform != "linux" and proc_net_paths == ("/proc/net/tcp", "/proc/net/tcp6"):
    return False
  port_hex = f":{int(port):04X}"
  for path in proc_net_paths:
    try:
      with open(path, encoding="utf-8") as fh:
        next(fh, None)  # header
        for line in fh:
          parts = line.split()
          if len(parts) < 4:
            continue
          # parts[1] = local_address (IP:PORT hex), parts[3] = st ("01" == TCP_ESTABLISHED)
          if parts[3] == "01" and parts[1].upper().endswith(port_hex):
            return True
    except OSError:
      continue
  return False


def is_sync_lease_active(
  lease_path: str = SYNC_LEASE_PATH,
  max_age_s: float = SYNC_LEASE_MAX_AGE_S,
  now_wall: float | None = None,
) -> bool:
  """Return True when an active Flywheel/dev sync lease exists at `lease_path`."""
  try:
    st = os.stat(lease_path)
  except OSError:
    return False

  now_ts = time.time() if now_wall is None else float(now_wall)
  # Support explicit unix expiry timestamp written into lease file (capped to max_age_s)
  try:
    with open(lease_path, encoding="utf-8") as fh:
      raw = fh.read(64).strip()
    if raw:
      expiry_ts = float(raw)
      if math.isfinite(expiry_ts):
        if expiry_ts <= now_ts:
          return False
        if (expiry_ts - now_ts) <= max(60.0, float(max_age_s) * 2.0):
          return True
  except (OSError, ValueError):
    pass

  age_s = now_ts - st.st_mtime
  return -60.0 <= age_s <= float(max_age_s)


def _default_log_root() -> str:
  try:
    from openpilot.common.hardware.hw import Paths
    return Paths.log_root()
  except Exception:
    return "/data/media/0/realdata"


def _file_is_uploaded(path: str) -> bool:
  getxattr_fn = getattr(os, "getxattr", None)
  if getxattr_fn is None:
    return False
  try:
    return getxattr_fn(path, UPLOAD_ATTR_NAME) == UPLOAD_ATTR_VALUE
  except OSError as e:
    if e.errno == errno.ENODATA or (hasattr(errno, "ENOATTR") and e.errno == errno.ENOATTR):
      return False
    # File vanished (e.g. deleted by deleter) -> do not block shutdown
    if e.errno == errno.ENOENT:
      return True
    return False


def is_upload_queue_idle(params: Any = None, log_root: str | None = None) -> bool:
  """Return True when no Athenad or priority loggerd uploads are pending.

  On non-Linux platforms lacking ``os.getxattr``, conservatively returns False
  so home Wi-Fi sessions keep their full window unless an explicit checker is
  injected.
  """
  if params is not None:
    try:
      queue = params.get(PARAM_ATHENAD_UPLOAD_QUEUE)
      if isinstance(queue, list) and len(queue) > 0:
        return False
    except Exception:
      pass

  if getattr(os, "getxattr", None) is None:
    return False

  root = log_root if log_root is not None else _default_log_root()
  if not os.path.isdir(root):
    return True

  try:
    entries = list(os.scandir(root))
  except OSError:
    return False

  for entry in entries:
    if not entry.is_dir(follow_symlinks=False):
      continue
    try:
      names = os.listdir(entry.path)
    except OSError:
      continue

    if entry.name in UPLOAD_IMMEDIATE_FOLDERS:
      for name in names:
        fn = os.path.join(entry.path, name)
        if os.path.isfile(fn) and not _file_is_uploaded(fn):
          return False
      continue

    if any(name.endswith(".lock") for name in names):
      continue

    for name in names:
      if name in UPLOAD_PRIORITY_FILES:
        fn = os.path.join(entry.path, name)
        if os.path.isfile(fn) and not _file_is_uploaded(fn):
          return False

  return True


class VoltageMovingAverage:
  """10-second time-window moving average for 12V battery voltage (Volts).

  Unlike stock power_monitoring.py's 45s tau LPF (which initializes at 12.0 V),
  this filter seeds directly from real vehicle readings, rejects brief 1-3 s
  actuator/relay dips, and settles on sustained drops within 10 seconds
  regardless of tick rate (2 Hz in hardwared vs. 1 Hz in tests).
  """

  def __init__(self, window_s: float = VOLTAGE_AVG_WINDOW_S):
    self.window_s = window_s
    self._samples: deque[tuple[float, float]] = deque()

  def reset(self) -> None:
    self._samples.clear()

  def update(self, voltage_v: float, now: float) -> float:
    if self._samples and now < self._samples[-1][0]:
      self._samples.clear()

    self._samples.append((now, voltage_v))
    cutoff = now - self.window_s
    while len(self._samples) > 1 and self._samples[0][0] <= cutoff:
      self._samples.popleft()

    return sum(v for _, v in self._samples) / len(self._samples)

  @property
  def value(self) -> float | None:
    if not self._samples:
      return None
    return sum(v for _, v in self._samples) / len(self._samples)

  @property
  def sample_count(self) -> int:
    return len(self._samples)


class MaverickPowerPolicy:
  """Smart offroad power shutdown policy for 2022-2024 Ford Maverick Hybrid."""

  def __init__(
    self,
    params: Any = None,
    wifi_ssid_getter: Callable[[], str | None] | None = None,
    wifi_checker: Callable[[str], bool] | None = None,
    upload_idle_checker: Callable[[], bool] | None = None,
    ssh_active_checker: Callable[[], bool] | None = None,
    sync_lease_checker: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    check_interval_s: float | None = None,
    log_root: str | None = None,
  ):
    self.params = params
    self._wifi_ssid_getter = wifi_ssid_getter
    self._wifi_checker = wifi_checker
    self._upload_idle_checker = upload_idle_checker
    self._ssh_active_checker = ssh_active_checker
    self._sync_lease_checker = sync_lease_checker
    self._clock = clock
    self._log_root = log_root

    # Cache expensive OS probes in production, but never cache injected test doubles by default
    self._wifi_cache_s = (
      check_interval_s
      if check_interval_s is not None
      else (0.0 if (wifi_ssid_getter is not None or wifi_checker is not None) else DEFAULT_CHECK_INTERVAL_S)
    )
    self._upload_cache_s = (
      check_interval_s
      if check_interval_s is not None
      else (0.0 if upload_idle_checker is not None else DEFAULT_UPLOAD_CHECK_INTERVAL_S)
    )
    self._ssh_cache_s = (
      check_interval_s
      if check_interval_s is not None
      else (0.0 if (ssh_active_checker is not None or sync_lease_checker is not None) else DEFAULT_SSH_CHECK_INTERVAL_S)
    )

    self._voltage_filter = VoltageMovingAverage(VOLTAGE_AVG_WINDOW_S)
    self._last_wifi_check_t: float | None = None
    self._cached_home_wifi: bool = False
    self._last_upload_check_t: float | None = None
    self._cached_upload_idle: bool = False
    self._last_ssh_check_t: float | None = None
    self._cached_ssh_active: bool = False
    self._cached_sync_lease_active: bool = False

    # Diagnostic / HUD status snapshot
    self._state: str = "disabled"
    self._last_enabled: bool = False
    self._last_voltage_v: float | None = None
    self._last_offroad_s: float = 0.0
    self._last_energy_wh: float = 0.0
    self._last_home_wifi: bool = False
    self._last_favorite_ssid: str = ""
    self._last_dev_stay_awake: bool = False
    self._last_ssh_active: bool = False
    self._last_sync_lease_active: bool = False
    self._last_shutdown_in_s: float | None = None
    self._last_shutdown_reason: str | None = None
    self._last_updated_mono_s: float = 0.0

  # --- Safe Params readers ---

  def _get_raw(self, key: str) -> Any:
    if self.params is None:
      return None
    try:
      return self.params.get(key, return_default=True)
    except TypeError:
      try:
        return self.params.get(key)
      except Exception:
        return None
    except Exception:
      return None

  def _get_bool(self, key: str, default: bool = False) -> bool:
    if self.params is None:
      return default
    try:
      if hasattr(self.params, "get_bool"):
        return bool(self.params.get_bool(key))
      val = self._get_raw(key)
      if val is None:
        return default
      if isinstance(val, bool):
        return val
      if isinstance(val, bytes):
        return val.strip(b"\x00\r\n ") in (b"1", b"true", b"True")
      if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes")
      return bool(val)
    except Exception:
      return default

  def _put_bool(self, key: str, value: bool) -> None:
    if self.params is None:
      return
    try:
      if hasattr(self.params, "put_bool"):
        self.params.put_bool(key, value)
      elif hasattr(self.params, "put"):
        self.params.put(key, value)
    except Exception:
      pass

  def _get_float(self, key: str, default: float, min_value: float | None = None) -> float:
    val = self._get_raw(key)
    if val in (None, b"", ""):
      return default
    try:
      if isinstance(val, bytes):
        val = val.decode("utf-8", errors="replace").strip("\x00\r\n ")
      parsed = float(val)
      if not math.isfinite(parsed):
        return default
      if min_value is not None and parsed <= min_value:
        return default
      return parsed
    except Exception:
      return default

  def _get_int(self, key: str, default: int, min_value: int | None = None) -> int:
    val = self._get_raw(key)
    if val in (None, b"", ""):
      return default
    try:
      if isinstance(val, bytes):
        val = val.decode("utf-8", errors="replace").strip("\x00\r\n ")
      parsed = int(float(val))
      if min_value is not None and parsed <= min_value:
        return default
      return parsed
    except Exception:
      return default

  def _get_str(self, key: str, default: str = "") -> str:
    val = self._get_raw(key)
    if val is None:
      return default
    return normalize_ssid(val)

  # --- Feature gate & helpers ---

  def is_enabled(self) -> bool:
    """Return True only when MaverickSmartPower param is enabled."""
    return self._get_bool(PARAM_ENABLED, False)

  @property
  def filtered_voltage_v(self) -> float | None:
    return self._voltage_filter.value

  def _reset_dev_stay_awake_if_set(self) -> None:
    if self._get_bool(PARAM_DEV_STAY_AWAKE, False):
      self._put_bool(PARAM_DEV_STAY_AWAKE, False)

  def _check_home_wifi(self, now: float) -> bool:
    if (
      self._wifi_cache_s > 0.0
      and self._last_wifi_check_t is not None
      and 0.0 <= (now - self._last_wifi_check_t) < self._wifi_cache_s
    ):
      return self._cached_home_wifi

    favorite_ssid = self._get_str(PARAM_FAVORITE_SSID)
    self._last_favorite_ssid = favorite_ssid
    if not favorite_ssid:
      is_home = False
    elif self._wifi_checker is not None:
      try:
        is_home = bool(self._wifi_checker(favorite_ssid))
      except Exception:
        is_home = False
    else:
      getter = self._wifi_ssid_getter if self._wifi_ssid_getter is not None else get_current_wifi_ssid
      try:
        current_ssid = normalize_ssid(getter())
      except Exception:
        current_ssid = ""
      is_home = bool(current_ssid) and current_ssid == favorite_ssid

    self._last_wifi_check_t = now
    self._cached_home_wifi = is_home
    self._last_home_wifi = is_home
    return is_home

  def _check_ssh_and_sync_active(self, now: float) -> tuple[bool, bool]:
    if (
      self._ssh_cache_s > 0.0
      and self._last_ssh_check_t is not None
      and 0.0 <= (now - self._last_ssh_check_t) < self._ssh_cache_s
    ):
      return self._cached_ssh_active, self._cached_sync_lease_active

    try:
      if self._ssh_active_checker is not None:
        ssh_active = bool(self._ssh_active_checker())
      else:
        ssh_active = is_ssh_session_active()
    except Exception:
      ssh_active = False

    try:
      if self._sync_lease_checker is not None:
        lease_active = bool(self._sync_lease_checker())
      else:
        lease_active = is_sync_lease_active() if sys.platform == "linux" else False
    except Exception:
      lease_active = False

    self._last_ssh_check_t = now
    self._cached_ssh_active = ssh_active
    self._cached_sync_lease_active = lease_active
    self._last_ssh_active = ssh_active
    self._last_sync_lease_active = lease_active
    return ssh_active, lease_active

  def _check_upload_idle(self, now: float) -> bool:
    if (
      self._upload_cache_s > 0.0
      and self._last_upload_check_t is not None
      and 0.0 <= (now - self._last_upload_check_t) < self._upload_cache_s
    ):
      return self._cached_upload_idle

    try:
      if self._upload_idle_checker is not None:
        idle = bool(self._upload_idle_checker())
      else:
        idle = is_upload_queue_idle(params=self.params, log_root=self._log_root)
    except Exception:
      idle = False

    self._last_upload_check_t = now
    self._cached_upload_idle = idle
    return idle

  def _effective_min_voltage_v(self) -> float:
    min_v = self._get_float(PARAM_MIN_VOLTAGE, DEFAULT_MIN_VOLTAGE_V, min_value=0.0)
    vbatt_pause_v = self._get_float(PARAM_VBATT_PAUSE_CHARGING, DEFAULT_VBATT_PAUSE_CHARGING_V, min_value=0.0)
    return max(min_v, vbatt_pause_v)

  def _set_status(
    self,
    state: str,
    voltage_v: float | None,
    offroad_s: float,
    energy_wh: float,
    home_wifi: bool,
    shutdown_reason: str | None,
    *,
    enabled: bool = True,
    dev_stay_awake: bool = False,
    ssh_active: bool = False,
    sync_lease_active: bool = False,
    shutdown_in_s: float | None = None,
    updated_mono_s: float | None = None,
  ) -> None:
    self._state = state
    self._last_enabled = bool(enabled)
    self._last_voltage_v = voltage_v
    self._last_offroad_s = offroad_s
    self._last_energy_wh = energy_wh
    self._last_home_wifi = home_wifi
    self._last_dev_stay_awake = bool(dev_stay_awake)
    self._last_ssh_active = bool(ssh_active)
    self._last_sync_lease_active = bool(sync_lease_active)
    self._last_shutdown_in_s = None if shutdown_in_s is None else max(0.0, float(shutdown_in_s))
    self._last_shutdown_reason = shutdown_reason
    if updated_mono_s is not None:
      self._last_updated_mono_s = float(updated_mono_s)

  # --- Public tick & decision API ---

  def reset(self) -> None:
    """Reset transient voltage filter and probe caches (e.g. on vehicle disconnect)."""
    self._voltage_filter.reset()
    self._last_wifi_check_t = None
    self._last_upload_check_t = None
    self._last_ssh_check_t = None
    self._cached_ssh_active = False
    self._cached_sync_lease_active = False
    self._last_voltage_v = None
    self._last_energy_wh = 0.0
    self._last_offroad_s = 0.0
    self._last_ssh_active = False
    self._last_sync_lease_active = False
    self._last_shutdown_in_s = None
    self._last_shutdown_reason = None

  def set_power_used(self, power_used_uwh: float) -> None:
    """Update cached offroad energy consumption (uWh) for status reporting."""
    self._last_energy_wh = max(0.0, float(power_used_uwh) / 1e6)

  def update(
    self,
    voltage_mv: float | None,
    ignition: bool,
    now: float | None = None,
    power_used_uwh: float | None = None,
  ) -> float | None:
    """Ingest a voltage sample (mV) and ignition state; returns 10s average voltage (V)."""
    t = self._clock() if now is None else now

    if ignition:
      self._reset_dev_stay_awake_if_set()
      self._last_offroad_s = 0.0
      self._last_shutdown_reason = None
      self._state = "onroad"

    if power_used_uwh is not None:
      self._last_energy_wh = max(0.0, float(power_used_uwh) / 1e6)

    if voltage_mv is None:
      self._voltage_filter.reset()
      self._last_voltage_v = None
      if not ignition:
        self._state = "disconnected"
      return None

    if math.isfinite(voltage_mv) and voltage_mv > 0.0:
      avg_v = self._voltage_filter.update(voltage_mv / 1000.0, t)
      self._last_voltage_v = avg_v
      return avg_v

    return self._voltage_filter.value

  def should_shutdown(
    self,
    ignition: bool,
    in_car: bool,
    offroad_timestamp: float | None,
    started_seen: bool,
    now: float | None = None,
    power_used_uwh: float | None = None,
    fallback_voltage_mv: float | None = None,
  ) -> bool:
    """Evaluate Maverick smart power shutdown policy.

    Callers should check ``is_enabled()`` before delegating here; if invoked
    directly while disabled, returns False and reports ``state="disabled"``.
    """
    energy_wh = (
      max(0.0, float(power_used_uwh) / 1e6)
      if power_used_uwh is not None
      else self._last_energy_wh
    )

    voltage_v = self._voltage_filter.value
    if voltage_v is None and fallback_voltage_mv is not None and math.isfinite(fallback_voltage_mv) and fallback_voltage_mv > 0.0:
      voltage_v = fallback_voltage_mv / 1000.0

    if not self.is_enabled():
      self._set_status(
        "disabled", voltage_v, 0.0, energy_wh, self._last_home_wifi, None,
        enabled=False, updated_mono_s=now,
      )
      return False

    if ignition:
      self._reset_dev_stay_awake_if_set()
      if self._get_bool(PARAM_FORCE_POWER_DOWN, False):
        self._set_status(
          "shutting_down", voltage_v, 0.0, energy_wh, self._last_home_wifi, "force_power_down",
          shutdown_in_s=0.0, updated_mono_s=now,
        )
        return True
      self._set_status(
        "onroad", voltage_v, 0.0, energy_wh, self._last_home_wifi, None,
        updated_mono_s=now,
      )
      return False

    if offroad_timestamp is None:
      self._set_status(
        "active", voltage_v, 0.0, energy_wh, self._last_home_wifi, None,
        updated_mono_s=now,
      )
      return False

    t = self._clock() if now is None else now
    offroad_s = max(0.0, t - offroad_timestamp)
    home_wifi = self._check_home_wifi(t)
    ssh_active, sync_lease_active = self._check_ssh_and_sync_active(t)

    if self._get_bool(PARAM_FORCE_POWER_DOWN, False):
      self._set_status(
        "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, "force_power_down",
        ssh_active=ssh_active, sync_lease_active=sync_lease_active, shutdown_in_s=0.0, updated_mono_s=t,
      )
      return True

    if not in_car:
      self._set_status(
        "not_in_car", voltage_v, offroad_s, energy_wh, home_wifi, None,
        ssh_active=ssh_active, sync_lease_active=sync_lease_active, updated_mono_s=t,
      )
      return False

    if self._get_bool(PARAM_DISABLE_POWER_DOWN, False):
      self._set_status(
        "power_down_disabled", voltage_v, offroad_s, energy_wh, home_wifi, None,
        ssh_active=ssh_active, sync_lease_active=sync_lease_active, updated_mono_s=t,
      )
      return False

    effective_min_v = self._effective_min_voltage_v()
    home_healthy_v = max(effective_min_v + HOME_VOLTAGE_MARGIN_V, MIN_HOME_HEALTHY_VOLTAGE_V)
    home_window_s = float(self._get_int(PARAM_HOME_WINDOW_MIN, DEFAULT_HOME_WINDOW_MIN, min_value=0)) * 60.0
    away_window_s = float(self._get_int(PARAM_AWAY_WINDOW_SEC, DEFAULT_AWAY_WINDOW_SEC, min_value=0))
    max_offroad_wh = self._get_float(PARAM_MAX_OFFROAD_WH, DEFAULT_MAX_OFFROAD_WH, min_value=0.0)
    dev_stay_awake = self._get_bool(PARAM_DEV_STAY_AWAKE, False)

    # 1. Hard voltage floor (bypasses DELAY_SHUTDOWN_TIME_S, MIN_ON_TIME_S, SSH/sync, and DevStayAwake)
    if voltage_v is not None and voltage_v < effective_min_v and offroad_s >= HARD_VOLTAGE_MIN_OFFROAD_S:
      self._set_status(
        "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, "low_voltage",
        dev_stay_awake=dev_stay_awake, ssh_active=ssh_active, sync_lease_active=sync_lease_active,
        shutdown_in_s=0.0, updated_mono_s=t,
      )
      return True

    # 2. DevStayAwake override (60 min driveway SSH window, still guarded by hard voltage floor above)
    if dev_stay_awake:
      if offroad_s >= DEV_STAY_AWAKE_MAX_S:
        self._set_status(
          "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, "dev_stay_awake_timeout",
          dev_stay_awake=True, ssh_active=ssh_active, sync_lease_active=sync_lease_active,
          shutdown_in_s=0.0, updated_mono_s=t,
        )
        return True
      self._set_status(
        "dev_stay_awake", voltage_v, offroad_s, energy_wh, home_wifi, None,
        dev_stay_awake=True, ssh_active=ssh_active, sync_lease_active=sync_lease_active,
        shutdown_in_s=DEV_STAY_AWAKE_MAX_S - offroad_s, updated_mono_s=t,
      )
      return False

    # 3. Offroad energy cap (immediate shutdown once reached — protects 12V BMS even during SSH/sync)
    if energy_wh >= max_offroad_wh:
      self._set_status(
        "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, "energy_cap",
        ssh_active=ssh_active, sync_lease_active=sync_lease_active, shutdown_in_s=0.0, updated_mono_s=t,
      )
      return True

    home_healthy = home_wifi and (voltage_v is not None) and (voltage_v >= home_healthy_v)

    # 3b. Active SSH (:22) or Flywheel sync lease (/tmp/maverick_sync_lease):
    # Never kill an active SSH/SCP session at 90s/120s! Strictly capped below hard 12.35V floor & 2.0 Wh cap.
    if ssh_active or sync_lease_active:
      ssh_window_s = max(home_window_s, SSH_ACTIVE_MAX_OFFROAD_S) if home_healthy else min(home_window_s, SSH_ACTIVE_MAX_OFFROAD_S)
      if ssh_window_s < away_window_s:
        ssh_window_s = away_window_s
      if offroad_s >= ssh_window_s:
        self._set_status(
          "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, "ssh_sync_timeout",
          ssh_active=ssh_active, sync_lease_active=sync_lease_active, shutdown_in_s=0.0, updated_mono_s=t,
        )
        return True
      self._set_status(
        "ssh_sync_active", voltage_v, offroad_s, energy_wh, home_wifi, None,
        ssh_active=ssh_active, sync_lease_active=sync_lease_active,
        shutdown_in_s=ssh_window_s - offroad_s, updated_mono_s=t,
      )
      return False

    # 4. Parked-wakeup protection (started_seen=False): never wait stock MIN_ON_TIME_S (1 hour)
    if not started_seen:
      parked_limit_s = away_window_s if home_healthy else min(away_window_s, PARKED_WAKE_AWAY_WINDOW_S)
      if offroad_s >= parked_limit_s:
        self._set_status(
          "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, "parked_wakeup",
          shutdown_in_s=0.0, updated_mono_s=t,
        )
        return True
      self._set_status(
        "parked_wakeup", voltage_v, offroad_s, energy_wh, home_wifi, None,
        shutdown_in_s=parked_limit_s - offroad_s, updated_mono_s=t,
      )
      return False

    # 5. Smart Wi-Fi window (normal post-drive offroad)
    if home_healthy:
      if offroad_s >= home_window_s:
        self._set_status(
          "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, "home_window_timeout",
          shutdown_in_s=0.0, updated_mono_s=t,
        )
        return True
      if offroad_s >= HOME_EARLY_IDLE_MIN_OFFROAD_S and self._check_upload_idle(t):
        self._set_status(
          "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, "home_uploads_idle",
          shutdown_in_s=0.0, updated_mono_s=t,
        )
        return True
      self._set_status(
        "home_wifi_window", voltage_v, offroad_s, energy_wh, home_wifi, None,
        shutdown_in_s=home_window_s - offroad_s, updated_mono_s=t,
      )
      return False

    # Away from home Wi-Fi (or home Wi-Fi with voltage below home healthy margin)
    if offroad_s >= away_window_s:
      reason = "voltage_margin_timeout" if home_wifi else "away_window"
      self._set_status(
        "shutting_down", voltage_v, offroad_s, energy_wh, home_wifi, reason,
        shutdown_in_s=0.0, updated_mono_s=t,
      )
      return True

    self._set_status(
      "away_window", voltage_v, offroad_s, energy_wh, home_wifi, None,
      shutdown_in_s=away_window_s - offroad_s, updated_mono_s=t,
    )
    return False

  def get_power_status(self) -> dict[str, Any]:
    """Return a clean diagnostic/HUD dictionary of current smart power state."""
    return {
      "state": self._state,
      "voltage_lpf_v": round(self._last_voltage_v, 3) if self._last_voltage_v is not None else None,
      "offroad_s": round(self._last_offroad_s, 1),
      "energy_wh": round(self._last_energy_wh, 4),
      "home_wifi": self._last_home_wifi,
      "shutdown_reason": self._last_shutdown_reason,
    }

  def get_power_status_payload(self, now_mono_s: float | None = None) -> dict[str, Any]:
    """Return full JSON-serializable `MaverickPowerStatus` payload for Params/MICI/HUD."""
    updated = (
      float(now_mono_s)
      if now_mono_s is not None
      else (self._last_updated_mono_s if self._last_updated_mono_s > 0.0 else float(self._clock()))
    )
    return {
      "enabled": bool(self._last_enabled),
      "state": self._state,
      "voltage_lpf_v": round(self._last_voltage_v, 3) if self._last_voltage_v is not None else 0.0,
      "offroad_s": round(self._last_offroad_s, 1),
      "energy_wh": round(self._last_energy_wh, 4),
      "home_wifi": bool(self._last_home_wifi),
      "favorite_ssid": self._last_favorite_ssid or self._get_str(PARAM_FAVORITE_SSID),
      "dev_stay_awake": bool(self._last_dev_stay_awake),
      "ssh_active": bool(self._last_ssh_active),
      "sync_lease_active": bool(self._last_sync_lease_active),
      "shutdown_in_s": None if self._last_shutdown_in_s is None else round(self._last_shutdown_in_s, 1),
      "shutdown_reason": self._last_shutdown_reason or "",
      "updated_mono_s": round(updated, 1),
    }
