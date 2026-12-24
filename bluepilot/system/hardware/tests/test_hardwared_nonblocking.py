"""Unit tests verifying hardwared.py avoids blocking/redundant /data/params writes."""
from __future__ import annotations

import ast
import importlib
import pathlib
import queue
import sys
import types
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
HARDWARED_PATH = REPO_ROOT / "openpilot" / "system" / "hardware" / "hardwared.py"


class RecordingParams:
  """In-memory Params double recording every put/put_bool call and block flag."""

  def __init__(self, initial: dict | None = None):
    self._store: dict = dict(initial or {})
    self.writes: list[tuple[str, str, object, bool]] = []

  def get(self, key: str, block: bool = False, return_default: bool = False):
    if key in self._store:
      return self._store[key]
    if return_default:
      if key in ("UptimeOffroad", "UptimeOnroad"):
        return 0.0
    return None

  def get_bool(self, key: str, block: bool = False) -> bool:
    return bool(self._store.get(key, False))

  def put(self, key: str, val, block: bool = False) -> None:
    self._store[key] = val
    self.writes.append(("put", key, val, bool(block)))

  def put_bool(self, key: str, val: bool, block: bool = False) -> None:
    self._store[key] = bool(val)
    self.writes.append(("put_bool", key, bool(val), bool(block)))

  def writes_for(self, key: str) -> list[tuple[str, str, object, bool]]:
    return [w for w in self.writes if w[1] == key]

  def clear_writes(self) -> None:
    self.writes.clear()


class _FakeClock:
  def __init__(self, start: float = 100.0):
    self.now = float(start)

  def __call__(self) -> float:
    return self.now

  def advance(self, dt: float) -> float:
    self.now += dt
    return self.now


class _FakeObj:
  """Flexible stub object for cereal messages."""

  def __init__(self, **kwargs):
    self.__dict__.update(kwargs)

  def to_dict(self) -> dict:
    return dict(self.__dict__)


class _FakeThermalStatus:
  ok = 0
  overheated = 1
  critical = 2


class _FakeNetworkType:
  none = 0
  wifi = 2


class _FakeNetworkStrength:
  unknown = 0


class _FakePandaType:
  unknown = 0
  dos = 1


class _FakeHarnessStatus:
  notConnected = 0
  normal = 1


class _FakeSubMaster:
  def __init__(self, services, poll=None):
    self.frame = 0
    self.updated = {s: False for s in services}
    self.alive = {s: False for s in services}
    self.valid = {s: False for s in services}
    self.recv_time = {s: 0.0 for s in services}
    self.data: dict = {
      "pandaStates": [],
      "peripheralState": _FakeObj(pandaType=_FakePandaType.dos, voltage=13800.0),
      "gpsLocationExternal": _FakeObj(),
      "selfdriveState": _FakeObj(enabled=False),
      "chestnutState": _FakeObj(),
    }
    self.on_update = None
    self._clock = None

  def __getitem__(self, key: str):
    return self.data[key]

  def update(self, timeout_ms: int = 0) -> None:
    self.frame += 1
    if self.on_update is not None:
      self.on_update(self)
    if self._clock is not None:
      self.recv_time["pandaStates"] = self._clock.now


class _FakePubMaster:
  def __init__(self, services):
    self.sent: list[tuple[str, object]] = []

  def send(self, service: str, msg) -> None:
    self.sent.append((service, msg))


class _FakeThermalConfig:
  def get_msg(self):
    return _FakeObj(
      memoryTempC=40.0,
      cpuTempC=[45.0],
      gpuTempC=[40.0],
      pmicTempC=[40.0],
      freeSpacePercent=50.0,
      memoryUsagePercent=0,
      gpuUsagePercent=0,
      cpuUsagePercent=[0],
      networkType=_FakeNetworkType.none,
      networkMetered=False,
      networkStrength=_FakeNetworkStrength.unknown,
      networkStats={},
      networkInfo=None,
      modemTempC=[],
      screenBrightnessPercent=50,
      fanSpeedPercentDesired=0,
      maxTempC=40.0,
      offroadPowerUsageUwh=0,
      carBatteryCapacityUwh=0,
      powerDrawW=0.0,
      somPowerDrawW=0.0,
      started=False,
      startedMonoTime=0,
      lastAthenaPingTime=0,
      thermalStatus=_FakeThermalStatus.ok,
      deviceType="mici",
    )


class _FakeMaverickPolicy:
  def __init__(self):
    self.payload = {
      "enabled": True,
      "state": "home_wifi_window",
      "home_wifi": True,
      "ssh_active": False,
      "sync_lease_active": False,
      "dev_stay_awake": False,
      "shutdown_reason": None,
    }

  def get_power_status_payload(self, now_mono_s: float = 0.0) -> dict:
    return dict(self.payload)


class _FakePowerMonitoring:
  def __init__(self, policy: _FakeMaverickPolicy):
    self._maverick_policy = policy

  def calculate(self, voltage, ignition) -> None:
    pass

  def get_power_used(self) -> int:
    return 0

  def get_car_battery_capacity(self) -> int:
    return 1000000

  def should_shutdown(self, ignition, in_car, off_ts, started_seen) -> bool:
    return False


class _FakeEndEvent:
  def __init__(self, max_ticks: int):
    self.max_ticks = max_ticks
    self.checks = 0

  def is_set(self) -> bool:
    done = self.checks >= self.max_ticks
    self.checks += 1
    return done


def _load_stubbed_hardwared(params: RecordingParams, policy: _FakeMaverickPolicy, alert_calls: list | None = None, temp_seq: list[float] | None = None):
  """Import openpilot.system.hardware.hardwared with pure-Python stubs (works on Windows)."""
  holder: dict = {"temp_idx": 0}

  def _make_sm(services, poll=None):
    sm = _FakeSubMaster(services, poll=poll)
    holder["sm"] = sm
    return sm

  def _make_pm(services):
    pm = _FakePubMaster(services)
    holder["pm"] = pm
    return pm

  def _new_message(name: str, valid: bool = True):
    return _FakeObj(deviceState=_FakeThermalConfig().get_msg())

  cereal_msg = types.ModuleType("openpilot.cereal.messaging")
  cereal_msg.PubMaster = _make_pm
  cereal_msg.SubMaster = _make_sm
  cereal_msg.new_message = _new_message

  log_mod = types.SimpleNamespace(
    DeviceState=types.SimpleNamespace(
      ThermalStatus=_FakeThermalStatus,
      NetworkType=_FakeNetworkType,
      NetworkStrength=_FakeNetworkStrength,
    ),
    PandaState=types.SimpleNamespace(
      PandaType=_FakePandaType,
      HarnessStatus=_FakeHarnessStatus,
    ),
  )
  cereal_mod = types.ModuleType("openpilot.cereal")
  cereal_mod.log = log_mod
  cereal_mod.messaging = cereal_msg

  services_mod = types.ModuleType("openpilot.cereal.services")
  # frequency=2 with DT_HW=0.5 makes round(frequency * DT_HW) == 1 so every tick runs the main loop body.
  services_mod.SERVICE_LIST = {"pandaStates": types.SimpleNamespace(frequency=2)}

  utils_mod = types.ModuleType("openpilot.common.utils")
  utils_mod.strip_deprecated_keys = lambda d: d

  class _FakeFilter:
    def __init__(self, x0, ts, dt, initialized=False):
      self.x = x0

    def update(self, x):
      self.x = x
      return x

  filter_mod = types.ModuleType("openpilot.common.filter_simple")
  filter_mod.FirstOrderFilter = _FakeFilter

  params_mod = types.ModuleType("openpilot.common.params")
  params_mod.Params = lambda: params

  realtime_mod = types.ModuleType("openpilot.common.realtime")
  realtime_mod.DT_HW = 0.5

  alert_mod = types.ModuleType("openpilot.selfdrive.selfdrived.alertmanager")
  if alert_calls is not None:
    alert_mod.set_offroad_alert = lambda name, show, extra=None: alert_calls.append((name, show, extra))
  else:
    alert_mod.set_offroad_alert = lambda *args, **kwargs: None

  class _FakeHardware:
    def get_device_type(self):
      return "mici"

    def initialize_hardware(self):
      pass

    def get_thermal_config(self):
      cfg = _FakeThermalConfig()
      if temp_seq is not None:
        orig_get_msg = cfg.get_msg

        def _get_msg_with_temp():
          m = orig_get_msg()
          idx = holder["temp_idx"]
          t = temp_seq[min(idx, len(temp_seq) - 1)]
          holder["temp_idx"] = idx + 1
          m.cpuTempC = [t]
          m.memoryTempC = t
          m.gpuTempC = [t]
          m.pmicTempC = [t]
          return m

        cfg.get_msg = _get_msg_with_temp
      return cfg

    def get_gpu_usage_percent(self):
      return 0.0

    def get_screen_brightness(self):
      return 50

    def booted(self):
      return True

    def set_power_save(self, enabled):
      pass

    def get_current_power_draw(self):
      return 3.0

    def get_som_power_draw(self):
      return 1.5

  hw_mod = types.ModuleType("openpilot.common.hardware")
  hw_mod.HARDWARE = _FakeHardware()
  hw_mod.COMMA_HARDWARE = False

  basedir_mod = types.ModuleType("openpilot.common.basedir")
  basedir_mod.BASEDIR = str(REPO_ROOT)

  git_mod = types.ModuleType("openpilot.common.git")
  git_mod.get_short_branch = lambda: "maverick-anticipate"

  usb_mod = types.ModuleType("openpilot.common.hardware.usb")
  usb_mod.CHESTNUT_FW_VERSION = "0"
  usb_mod.CHESTNUT_USB_PRODUCT = "chestnut"
  usb_mod.get_usb_state = lambda: []
  usb_mod.get_usb_topology = lambda: set()
  usb_mod.is_chestnut_usb_id = lambda *args, **kwargs: False
  usb_mod.set_usb_state = lambda *args, **kwargs: None

  linux_mod = types.ModuleType("openpilot.common.linux")
  linux_mod.LinuxSystemStats = lambda: types.SimpleNamespace(
    memory_usage_percent=lambda: 10.0,
    cpu_usage_percent=lambda: [5.0],
  )

  loggerd_cfg_mod = types.ModuleType("openpilot.system.loggerd.config")
  loggerd_cfg_mod.get_available_percent = lambda default=100.0: 50.0

  swag_mod = types.ModuleType("openpilot.common.swaglog")
  swag_mod.cloudlog = types.SimpleNamespace(
    event=lambda *a, **kw: None,
    warning=lambda *a, **kw: None,
    error=lambda *a, **kw: None,
    exception=lambda *a, **kw: None,
  )

  statsd_mod = types.ModuleType("openpilot.sunnypilot.system.statsd")
  statsd_mod.statlog = types.SimpleNamespace(sample=lambda *a, **kw: None, gauge=lambda *a, **kw: None)

  pm_mod = types.ModuleType("openpilot.system.hardware.power_monitoring")
  pm_mod.PowerMonitoring = lambda: _FakePowerMonitoring(policy)

  fan_mod = types.ModuleType("openpilot.system.hardware.fan_controller")
  fan_mod.FanController = lambda rate: types.SimpleNamespace(update=lambda temp, ign: 0)

  chestnut_mon_mod = types.ModuleType("openpilot.system.hardware.chestnut.monitoring")
  chestnut_mon_mod.chestnut_state_thread = lambda end_event: None

  chestnut_status_mod = types.ModuleType("openpilot.system.hardware.chestnut.status")
  chestnut_status_mod.ChestnutStatus = lambda: types.SimpleNamespace(update=lambda *a, **kw: None)

  version_mod = types.ModuleType("openpilot.common.version")
  version_mod.terms_version = "1"
  version_mod.training_version = "1"
  version_mod.terms_version_sp = "1"
  version_mod.get_build_metadata = lambda: types.SimpleNamespace(channel_type="mici", channel="maverick-anticipate")

  jetlink_mod = types.ModuleType("openpilot.bluepilot.system.hardware.jetlink_shutdown")
  jetlink_mod.JetlinkShutdown = lambda: types.SimpleNamespace(
    waiting=False,
    update_alert=lambda fn: None,
    step=lambda should_shutdown, reason: False,
  )

  fcntl_mod = types.ModuleType("fcntl")

  stubs = {
    "fcntl": fcntl_mod,
    "openpilot.cereal": cereal_mod,
    "openpilot.cereal.messaging": cereal_msg,
    "openpilot.cereal.services": services_mod,
    "openpilot.common.utils": utils_mod,
    "openpilot.common.filter_simple": filter_mod,
    "openpilot.common.params": params_mod,
    "openpilot.common.realtime": realtime_mod,
    "openpilot.selfdrive.selfdrived.alertmanager": alert_mod,
    "openpilot.common.hardware": hw_mod,
    "openpilot.common.basedir": basedir_mod,
    "openpilot.common.git": git_mod,
    "openpilot.common.hardware.usb": usb_mod,
    "openpilot.common.linux": linux_mod,
    "openpilot.system.loggerd.config": loggerd_cfg_mod,
    "openpilot.common.swaglog": swag_mod,
    "openpilot.sunnypilot.system.statsd": statsd_mod,
    "openpilot.system.hardware.power_monitoring": pm_mod,
    "openpilot.system.hardware.fan_controller": fan_mod,
    "openpilot.system.hardware.chestnut.monitoring": chestnut_mon_mod,
    "openpilot.system.hardware.chestnut.status": chestnut_status_mod,
    "openpilot.common.version": version_mod,
    "openpilot.bluepilot.system.hardware.jetlink_shutdown": jetlink_mod,
  }
  return stubs, holder


def _make_base_params() -> RecordingParams:
  return RecordingParams({
    "HasAcceptedTerms": "1",
    "HasAcceptedTermsSP": "1",
    "CompletedTrainingVersion": "1",
    "OffroadMode": False,
    "UptimeOffroad": 0.0,
    "UptimeOnroad": 0.0,
  })


def _make_panda(ignition: bool):
  return _FakeObj(
    pandaType=_FakePandaType.dos,
    ignitionLine=ignition,
    ignitionCan=False,
    harnessStatus=_FakeHarnessStatus.normal,
  )


class TestHardwaredAstContract(unittest.TestCase):
  def test_no_blocking_writes_for_uptime_is_engaged_network_metered_or_power_status(self):
    source = HARDWARED_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(HARDWARED_PATH))

    nonblocking_keys = {"UptimeOffroad", "UptimeOnroad", "IsEngaged", "NetworkMetered", "MaverickPowerStatus"}
    explicit_nonblocking_keys = {"UptimeOffroad", "UptimeOnroad", "IsEngaged"}
    preserved_blocking_keys = {"DoShutdown", "OnroadCycleRequested", "LastOffroadStatusPacket"}

    seen: dict[str, list[bool | None]] = {}
    for node in ast.walk(tree):
      if not isinstance(node, ast.Call):
        continue
      if not isinstance(node.func, ast.Attribute) or node.func.attr not in ("put", "put_bool"):
        continue
      if not isinstance(node.func.value, ast.Name) or node.func.value.id != "params":
        continue
      if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
        continue

      key = node.args[0].value
      block_val: bool | None = None
      for kw in node.keywords:
        if kw.arg == "block":
          self.assertIsInstance(kw.value, ast.Constant, f"{key} block arg must be a literal bool")
          block_val = kw.value.value
      seen.setdefault(key, []).append(block_val)

    for key in nonblocking_keys:
      self.assertIn(key, seen, f"Expected params write for {key}")
      for block_val in seen[key]:
        self.assertNotEqual(block_val, True, f"{key} must never pass block=True")

    for key in explicit_nonblocking_keys:
      self.assertTrue(all(v is False for v in seen[key]), f"{key} must explicitly pass block=False, got {seen[key]}")

    for key in preserved_blocking_keys:
      self.assertIn(key, seen, f"Expected preserved params write for {key}")
      self.assertTrue(all(v is True for v in seen[key]), f"{key} should remain block=True, got {seen[key]}")

  def test_bluepilot_markers_balanced(self):
    lines = HARDWARED_PATH.read_text(encoding="utf-8").splitlines()
    depth = 0
    for lineno, line in enumerate(lines, start=1):
      stripped = line.strip()
      if stripped.startswith("# BluePilot:") and "# End BluePilot" not in stripped:
        # Single-line inline annotations like `... # BluePilot` don't require an End marker.
        if line.lstrip().startswith("# BluePilot:"):
          depth += 1
      elif stripped == "# End BluePilot":
        depth -= 1
        self.assertGreaterEqual(depth, 0, f"Unmatched # End BluePilot at line {lineno}")
    self.assertEqual(depth, 0, "Unclosed # BluePilot block marker in hardwared.py")


class TestHardwaredNonBlockingRuntime(unittest.TestCase):
  def _run_ticks(
    self,
    params: RecordingParams,
    policy: _FakeMaverickPolicy,
    max_ticks: int,
    on_tick,
    clock: _FakeClock | None = None,
    hw_queue: queue.Queue | None = None,
    alert_calls: list | None = None,
    temp_seq: list[float] | None = None,
  ) -> dict:
    clock = clock or _FakeClock(100.0)
    hw_queue = hw_queue or queue.Queue(maxsize=1)
    stubs, holder = _load_stubbed_hardwared(params, policy, alert_calls=alert_calls, temp_seq=temp_seq)

    orig_submaster = stubs["openpilot.cereal.messaging"].SubMaster

    def _wrapped_sm(services, poll=None):
      sm = orig_submaster(services, poll=poll)
      sm._clock = clock
      sm.on_update = lambda s: on_tick(s, clock, hw_queue)
      return sm

    stubs["openpilot.cereal.messaging"].SubMaster = _wrapped_sm

    with mock.patch.dict(sys.modules, stubs):
      sys.modules.pop("openpilot.system.hardware.hardwared", None)
      hw_mod = importlib.import_module("openpilot.system.hardware.hardwared")
      with mock.patch.object(hw_mod.time, "monotonic", side_effect=clock):
        hw_mod.hardware_thread(_FakeEndEvent(max_ticks), hw_queue)

    sys.modules.pop("openpilot.system.hardware.hardwared", None)
    return holder

  def test_uptime_and_is_engaged_use_block_false_on_real_ticks(self):
    params = _make_base_params()
    policy = _FakeMaverickPolicy()

    def on_tick(sm, clock, hw_q):
      clock.advance(0.5)
      ign = 10 <= sm.frame <= 200
      sm.data["pandaStates"] = [_make_panda(ign)]
      sm.updated["pandaStates"] = True
      if sm.frame == 25:
        sm.data["selfdriveState"] = _FakeObj(enabled=True)
        sm.updated["selfdriveState"] = True
      elif sm.frame == 50:
        sm.data["selfdriveState"] = _FakeObj(enabled=False)
        sm.updated["selfdriveState"] = True
      else:
        sm.updated["selfdriveState"] = False

    self._run_ticks(params, policy, max_ticks=245, on_tick=on_tick)

    uptime_off = params.writes_for("UptimeOffroad")
    uptime_on = params.writes_for("UptimeOnroad")
    engaged_writes = params.writes_for("IsEngaged")

    # count = 0, 120, 240 -> 3 writes each
    self.assertEqual(len(uptime_off), 3)
    self.assertEqual(len(uptime_on), 3)
    self.assertTrue(all(not w[3] for w in uptime_off), f"Blocking UptimeOffroad write: {uptime_off}")
    self.assertTrue(all(not w[3] for w in uptime_on), f"Blocking UptimeOnroad write: {uptime_on}")

    self.assertGreaterEqual(len(engaged_writes), 4)
    self.assertTrue(all(not w[3] for w in engaged_writes), f"Blocking IsEngaged write: {engaged_writes}")
    self.assertIn(True, [w[2] for w in engaged_writes])
    self.assertIn(False, [w[2] for w in engaged_writes])

  def test_network_metered_writes_only_on_change(self):
    params = _make_base_params()
    policy = _FakeMaverickPolicy()
    hw_q: queue.Queue = queue.Queue(maxsize=1)

    def _hw_state(metered: bool):
      return _FakeObj(
        network_type=_FakeNetworkType.wifi,
        network_info=None,
        network_metered=metered,
        network_strength=_FakeNetworkStrength.unknown,
        network_stats={"wwanTx": 0, "wwanRx": 0},
        modem_temps=[],
        usb_state=[],
      )

    def on_tick(sm, clock, q):
      clock.advance(0.5)
      sm.data["pandaStates"] = [_make_panda(True)]
      sm.updated["pandaStates"] = True
      if sm.frame == 101:
        q.put_nowait(_hw_state(True))
      elif sm.frame == 121:
        q.put_nowait(_hw_state(False))

    self._run_ticks(params, policy, max_ticks=140, on_tick=on_tick, hw_queue=hw_q)

    nm_writes = params.writes_for("NetworkMetered")
    self.assertEqual([w[2] for w in nm_writes], [False, True, False])
    self.assertTrue(all(not w[3] for w in nm_writes))

  def test_maverick_power_status_change_only_onroad_and_5s_refresh_offroad(self):
    params = _make_base_params()
    policy = _FakeMaverickPolicy()
    policy.payload["state"] = "disabled"

    # Part 1: steady onroad for 30s (30 ticks x 1.0s) -> only 1 initial write, 0 periodic writes.
    # Toggle ssh_active at tick 15 -> 1 immediate write (total 2).
    # Stay steady for 15 more seconds -> still 2 total.
    def on_tick_onroad(sm, clock, q):
      clock.advance(1.0)
      sm.data["pandaStates"] = [_make_panda(True)]
      sm.updated["pandaStates"] = True
      if sm.frame == 15:
        policy.payload["ssh_active"] = True

    self._run_ticks(params, policy, max_ticks=30, on_tick=on_tick_onroad)
    pwr_onroad = params.writes_for("MaverickPowerStatus")
    self.assertEqual(len(pwr_onroad), 2, f"Expected only initial + ssh_active flip onroad, got {len(pwr_onroad)}")
    self.assertFalse(pwr_onroad[0][2]["ssh_active"])
    self.assertTrue(pwr_onroad[1][2]["ssh_active"])
    self.assertTrue(all(not w[3] for w in pwr_onroad))

    # Part 2: ignition=True while startup blocked (started_ts=None) is still onroad_active -> no 5s writes.
    params_blocked = _make_base_params()
    params_blocked._store["DoUninstall"] = True
    policy_blocked = _FakeMaverickPolicy()

    def on_tick_ign_blocked(sm, clock, q):
      clock.advance(1.0)
      sm.data["pandaStates"] = [_make_panda(True)]
      sm.updated["pandaStates"] = True

    self._run_ticks(params_blocked, policy_blocked, max_ticks=25, on_tick=on_tick_ign_blocked)
    self.assertEqual(len(params_blocked.writes_for("MaverickPowerStatus")), 1)

    # Part 3: offroad for 20s (20 ticks x 1.0s) -> refreshes every >= 5.0s.
    params_offroad = _make_base_params()
    policy_offroad = _FakeMaverickPolicy()

    def on_tick_offroad(sm, clock, q):
      clock.advance(1.0)
      sm.data["pandaStates"] = [_make_panda(False)]
      sm.updated["pandaStates"] = True

    self._run_ticks(params_offroad, policy_offroad, max_ticks=20, on_tick=on_tick_offroad)
    pwr_offroad = params_offroad.writes_for("MaverickPowerStatus")
    self.assertGreaterEqual(len(pwr_offroad), 4, f"Expected periodic 5s offroad refreshes, got {len(pwr_offroad)}")
    self.assertTrue(all(not w[3] for w in pwr_offroad))

  def test_steady_onroad_has_zero_blocking_param_writes_after_transition(self):
    params = _make_base_params()
    policy = _FakeMaverickPolicy()

    def on_tick(sm, clock, q):
      clock.advance(0.5)
      sm.data["pandaStates"] = [_make_panda(True)]
      sm.updated["pandaStates"] = True

    self._run_ticks(params, policy, max_ticks=250, on_tick=on_tick)

    blocking = [w for w in params.writes if w[3]]
    # Only the single offroad -> onroad LastOffroadStatusPacket edge may pass block=True.
    self.assertEqual([w[1] for w in blocking], ["LastOffroadStatusPacket"])
    # Steady onroad over 125s should emit NetworkMetered once and MaverickPowerStatus once.
    self.assertEqual(len(params.writes_for("NetworkMetered")), 1)
    self.assertEqual(len(params.writes_for("MaverickPowerStatus")), 1)
    self.assertEqual(len(params.writes_for("UptimeOnroad")), 3)

  def test_offroad_temp_alert_not_recleared_on_0p1c_wiggles(self):
    params = _make_base_params()
    policy = _FakeMaverickPolicy()
    alert_calls: list[tuple[str, bool, str | None]] = []
    # 20 ticks oscillating 0.1C while well below overheated/critical thresholds (show_alert=False)
    temps = [45.0 + 0.1 * (i % 7) for i in range(25)]

    def on_tick(sm, clock, q):
      clock.advance(0.5)
      sm.data["pandaStates"] = [_make_panda(True)]
      sm.updated["pandaStates"] = True

    self._run_ticks(params, policy, max_ticks=25, on_tick=on_tick, alert_calls=alert_calls, temp_seq=temps)

    temp_alert_calls = [c for c in alert_calls if c[0] == "Offroad_TemperatureTooHigh"]
    self.assertEqual(
      temp_alert_calls,
      [("Offroad_TemperatureTooHigh", False, None)],
      f"Expected exactly 1 initial clear with extra_text=None, got {temp_alert_calls}",
    )

  def test_offroad_alert_if_changed_preserves_extra_text_when_showing(self):
    params = _make_base_params()
    policy = _FakeMaverickPolicy()
    alert_calls: list[tuple[str, bool, str | None]] = []
    stubs, _ = _load_stubbed_hardwared(params, policy, alert_calls=alert_calls)

    with mock.patch.dict(sys.modules, stubs):
      sys.modules.pop("openpilot.system.hardware.hardwared", None)
      hw_mod = importlib.import_module("openpilot.system.hardware.hardwared")
      hw_mod.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", False, "45.0C")
      hw_mod.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", False, "45.1C")
      hw_mod.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", True, "95.0C")
      hw_mod.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", True, "95.0C")
      hw_mod.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", True, "96.2C")
      hw_mod.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", False, "50.0C")
      hw_mod.set_offroad_alert_if_changed("Offroad_TemperatureTooHigh", False, "50.1C")
    sys.modules.pop("openpilot.system.hardware.hardwared", None)

    self.assertEqual(
      alert_calls,
      [
        ("Offroad_TemperatureTooHigh", False, None),
        ("Offroad_TemperatureTooHigh", True, "95.0C"),
        ("Offroad_TemperatureTooHigh", True, "96.2C"),
        ("Offroad_TemperatureTooHigh", False, None),
      ],
    )


if __name__ == "__main__":
  unittest.main()
