"""CPU-only LAN Route Watcher for the Maverick Continuous Self-Improving Flywheel.

Designed to run every 5 minutes via Windows Task Scheduler (`--once`) or in loop
mode without ever touching the RTX 5080 or waking the truck unnecessarily:
  1. Fast `<1s` TCP port 22 probe to `cfg.comma_ip`.
  2. Base64 UTF-8 SSH probe (PowerShell 5.1 CRLF-safe) reading `peripheralState`
     (12V voltage, current) and `pandaStates[0]` (`ignitionLine`/`ignitionCan`)
     and logging every sample to `FlywheelDB.voltage_log`.
  3. Battery safety gate: skips pulling if `voltage_v < cfg.min_pull_voltage_v`
     (default `11.95 V`, matching the ~0.35 V comma OBD drop) to protect the Maverick Hybrid 12V BMS & FordPass Starts.
  4. Lists completed segments in `/data/media/0/realdata`, strictly excluding the
     newest segment when `ignition=True` or still actively recording.
  5. SCPs only un-synced segments (`fcamera.hevc`, `rlog.zst`, `qlog.zst`) into
     `hot_root/inbox/<segment_id>` via atomic `.part` staging and dispatches
     CPU-only `HardCaseMiner`.
"""

from __future__ import annotations

import argparse
import base64
from collections.abc import Callable
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any

from flywheel.config import FlywheelConfig
from flywheel.hard_case_miner import HardCaseMiner, SegmentMineSummary
from flywheel.storage import FlywheelDB, ensure_directories

SEGMENT_FILES: tuple[str, ...] = ("fcamera.hevc", "rlog.zst", "qlog.zst")
SYNC_LEASE_REMOTE_PATH = "/tmp/maverick_sync_lease"
SYNC_LEASE_TTL_S = 300

# Remote bash script (Base64-encoded over SSH) probing 12V battery & ignition state.
# Supports both BluePilot 7.x (`openpilot.*`) and 6.x (`cereal.*`) layouts on AGNOS 16.
_TELEMETRY_PROBE_SCRIPT = r"""set -u
REPO="/data/openpilot"
PY="/usr/local/venv/bin/python"
[ -x "$PY" ] || PY="python3"
export PYTHONPATH="$REPO:$REPO/msgq_repo:$REPO/opendbc_repo:${PYTHONPATH:-}"
"$PY" - <<'PY'
import json
import sys

out = {
  "voltage_mv": None,
  "current_ma": None,
  "ignition": False,
  "on_home_wifi": True,
}
try:
  try:
    import openpilot.cereal.messaging as messaging
  except ImportError:
    import cereal.messaging as messaging
  periph = messaging.recv_one(messaging.sub_sock("peripheralState", conflate=True, timeout=700))
  if periph is not None:
    out["voltage_mv"] = int(periph.peripheralState.voltage)
    out["current_ma"] = int(periph.peripheralState.current)
  ps = messaging.recv_one(messaging.sub_sock("pandaStates", conflate=True, timeout=300))
  if ps is not None and len(ps.pandaStates) > 0:
    st = ps.pandaStates[0]
    out["ignition"] = bool(st.ignitionLine or st.ignitionCan)
except Exception as exc:
  out["error"] = str(exc)

print("MAVERICK_TELEM:" + json.dumps(out))
PY
"""

# Remote bash script listing completed realdata segments sorted oldest -> newest.
# Flags any segment containing a `*.lock` file so actively recording / uploading segments are never pulled.
_LIST_SEGMENTS_SCRIPT_TEMPLATE = r"""set -u
REALDATA="__REALDATA_DIR__"
PY="/usr/local/venv/bin/python"
[ -x "$PY" ] || PY="python3"
"$PY" - "$REALDATA" <<'PY'
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

root = Path(sys.argv[1])
wanted = ("fcamera.hevc", "rlog.zst", "qlog.zst")
rows = []
now = datetime.now(timezone.utc).timestamp()
if root.is_dir():
  for entry in root.iterdir():
    if not entry.is_dir() or "--" not in entry.name:
      continue
    files = [name for name in wanted if (entry / name).is_file()]
    if not files:
      continue
    has_lock = any(True for _ in entry.glob("*.lock"))
    try:
      st = entry.stat()
      latest_mtime = max(
        [st.st_mtime] + [(entry / f).stat().st_mtime for f in files]
      )
    except OSError:
      continue
    rows.append({
      "segment_id": entry.name,
      "mtime": latest_mtime,
      "age_s": max(0.0, now - latest_mtime),
      "files": files,
      "locked": has_lock,
    })

rows.sort(key=lambda r: (r["mtime"], r["segment_id"]))
print("MAVERICK_SEGS:" + json.dumps(rows))
PY
"""

# Combined single-SSH telemetry probe + segment listing script (saves one SSH handshake + python startup on SD845).
_COMBINED_PROBE_AND_LIST_SCRIPT_TEMPLATE = r"""set -u
REPO="/data/openpilot"
REALDATA="__REALDATA_DIR__"
MIN_MV="__MIN_PULL_MV__"
PY="/usr/local/venv/bin/python"
[ -x "$PY" ] || PY="python3"
export PYTHONPATH="$REPO:$REPO/msgq_repo:$REPO/opendbc_repo:${PYTHONPATH:-}"
"$PY" - "$REALDATA" "$MIN_MV" <<'PY'
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
min_mv = int(sys.argv[2])
out = {
  "voltage_mv": None,
  "current_ma": None,
  "ignition": False,
  "on_home_wifi": True,
}
try:
  try:
    import openpilot.cereal.messaging as messaging
  except ImportError:
    import cereal.messaging as messaging
  periph = messaging.recv_one(messaging.sub_sock("peripheralState", conflate=True, timeout=700))
  if periph is not None:
    out["voltage_mv"] = int(periph.peripheralState.voltage)
    out["current_ma"] = int(periph.peripheralState.current)
  ps = messaging.recv_one(messaging.sub_sock("pandaStates", conflate=True, timeout=300))
  if ps is not None and len(ps.pandaStates) > 0:
    st = ps.pandaStates[0]
    out["ignition"] = bool(st.ignitionLine or st.ignitionCan)
except Exception as exc:
  out["error"] = str(exc)

print("MAVERICK_TELEM:" + json.dumps(out))

if out["voltage_mv"] is not None and out["voltage_mv"] >= min_mv:
  wanted = ("fcamera.hevc", "rlog.zst", "qlog.zst")
  rows = []
  now = datetime.now(timezone.utc).timestamp()
  if root.is_dir():
    for entry in root.iterdir():
      if not entry.is_dir() or "--" not in entry.name:
        continue
      files = [name for name in wanted if (entry / name).is_file()]
      if not files:
        continue
      has_lock = any(True for _ in entry.glob("*.lock"))
      try:
        st = entry.stat()
        latest_mtime = max(
          [st.st_mtime] + [(entry / f).stat().st_mtime for f in files]
        )
      except OSError:
        continue
      rows.append({
        "segment_id": entry.name,
        "mtime": latest_mtime,
        "age_s": max(0.0, now - latest_mtime),
        "files": files,
        "locked": has_lock,
      })
  rows.sort(key=lambda r: (r["mtime"], r["segment_id"]))
  print("MAVERICK_SEGS:" + json.dumps(rows))
PY
"""

_TOUCH_SYNC_LEASE_SCRIPT_TEMPLATE = r"""set -u
LEASE="__LEASE_PATH__"
TTL="__TTL_S__"
NOW=$(date +%s 2>/dev/null || echo 0)
if [ "$NOW" -gt 0 ] 2>/dev/null; then
  printf '%s\n' $((NOW + TTL)) > "${LEASE}.tmp" && mv -f "${LEASE}.tmp" "$LEASE"
else
  touch "$LEASE"
fi
"""

_CLEAR_SYNC_LEASE_SCRIPT_TEMPLATE = r"""set -u
rm -f "__LEASE_PATH__" "__LEASE_PATH__.tmp"
"""


@dataclass(slots=True)
class DeviceTelemetry:
  """12V battery and ignition snapshot probed from comma four over SSH."""

  voltage_mv: int | None = None
  current_ma: int | None = None
  ignition: bool = False
  on_home_wifi: bool = True
  error: str = ""

  @property
  def voltage_v(self) -> float | None:
    if self.voltage_mv is None:
      return None
    return self.voltage_mv / 1000.0

  def to_dict(self) -> dict[str, Any]:
    return {
      "voltage_mv": self.voltage_mv,
      "voltage_v": None if self.voltage_mv is None else round(self.voltage_mv / 1000.0, 3),
      "current_ma": self.current_ma,
      "ignition": self.ignition,
      "on_home_wifi": self.on_home_wifi,
      "error": self.error,
    }


@dataclass(slots=True)
class RemoteSegmentInfo:
  """Metadata for one route segment directory on `/data/media/0/realdata`."""

  segment_id: str
  route_id: str
  mtime: float
  age_s: float
  files: tuple[str, ...]
  locked: bool = False


@dataclass(slots=True)
class WatchCycleResult:
  """Structured report returned by one `RouteWatcher.run_once()` cycle."""

  status: str
  device_online: bool
  telemetry: DeviceTelemetry | None = None
  pulled_segments: list[str] = field(default_factory=list)
  skipped_existing: int = 0
  skipped_active_recording: list[str] = field(default_factory=list)
  mined_summaries: list[dict[str, Any]] = field(default_factory=list)
  errors: list[str] = field(default_factory=list)

  def to_dict(self) -> dict[str, Any]:
    return {
      "status": self.status,
      "device_online": self.device_online,
      "telemetry": self.telemetry.to_dict() if self.telemetry is not None else None,
      "pulled_segments": list(self.pulled_segments),
      "skipped_existing": self.skipped_existing,
      "skipped_active_recording": list(self.skipped_active_recording),
      "mined_summaries": list(self.mined_summaries),
      "errors": list(self.errors),
    }


def parse_route_id(segment_id: str) -> str:
  """Extract the parent route ID from a comma segment directory name."""
  parts = segment_id.rsplit("--", 1)
  if len(parts) == 2 and parts[1].isdigit():
    return parts[0]
  return segment_id


def tcp_port_probe(host: str, port: int = 22, timeout_s: float = 0.8) -> bool:
  """Fast `<1s` TCP port 22 connectivity probe to avoid slow SSH timeouts."""
  effective_timeout = max(0.05, min(float(timeout_s), 0.95))
  try:
    with socket.create_connection((host, int(port)), timeout=effective_timeout):
      return True
  except OSError:
    return False


def encode_remote_bash_b64(script: str) -> str:
  """Normalize line endings to LF and Base64-encode a bash script for SSH."""
  normalized = script.replace("\r\n", "\n").replace("\r", "\n")
  return base64.b64encode(normalized.encode("utf-8")).decode("ascii")


def build_base64_ssh_command(
  target: str,
  script: str,
  *,
  ssh_key: str | Path | None = None,
  connect_timeout_s: int = 5,
  control_path: str | None = None,
) -> list[str]:
  """Build a CRLF-safe OpenSSH invocation using Base64 UTF-8 transport."""
  b64 = encode_remote_bash_b64(script)
  cmd = [
    "ssh",
    "-o",
    f"ConnectTimeout={int(connect_timeout_s)}",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    "BatchMode=yes",
  ]
  if control_path and os.name != "nt":
    cmd.extend([
      "-o", "ControlMaster=auto",
      "-o", f"ControlPath={control_path}",
      "-o", "ControlPersist=60",
    ])
  if ssh_key is not None and str(ssh_key).strip():
    cmd.extend(["-i", str(ssh_key)])
  cmd.extend([target, f"echo {b64} | base64 -d | bash"])
  return cmd


def _default_ssh_exec(
  target: str,
  script: str,
  *,
  ssh_key: str | Path | None = None,
  timeout_s: float = 15.0,
  control_path: str | None = None,
) -> tuple[int, str, str]:
  cmd = build_base64_ssh_command(target, script, ssh_key=ssh_key, control_path=control_path)
  try:
    proc = subprocess.run(
      cmd,
      capture_output=True,
      text=True,
      timeout=timeout_s,
      check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr
  except (OSError, subprocess.TimeoutExpired) as exc:
    return 1, "", str(exc)


def _default_scp_pull(
  target: str,
  remote_path: str,
  local_path: Path,
  *,
  ssh_key: str | Path | None = None,
  timeout_s: float = 120.0,
  control_path: str | None = None,
) -> bool:
  local_path.parent.mkdir(parents=True, exist_ok=True)
  tmp_path = local_path.with_name(f"{local_path.name}.part")
  cmd = [
    "scp",
    "-q",
    "-o",
    "ConnectTimeout=10",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    "BatchMode=yes",
  ]
  if control_path and os.name != "nt":
    cmd.extend([
      "-o", "ControlMaster=auto",
      "-o", f"ControlPath={control_path}",
      "-o", "ControlPersist=60",
    ])
  if ssh_key is not None and str(ssh_key).strip():
    cmd.extend(["-i", str(ssh_key)])
  cmd.extend([f"{target}:{remote_path}", str(tmp_path)])
  try:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0 or not tmp_path.is_file():
      tmp_path.unlink(missing_ok=True)
      return False
    tmp_path.replace(local_path)
    return True
  except (OSError, subprocess.TimeoutExpired):
    tmp_path.unlink(missing_ok=True)
    return False


def _extract_prefixed_json(stdout: str, prefix: str) -> Any | None:
  for line in stdout.splitlines():
    stripped = line.strip()
    if stripped.startswith(prefix):
      return json.loads(stripped[len(prefix):])
  return None


class RouteWatcher:
  """Battery-safe CPU-only comma four LAN route watcher and ingestion dispatcher."""

  def __init__(
    self,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    *,
    ssh_key: str | Path | None = None,
    tcp_probe_fn: Callable[[str, int, float], bool] | None = None,
    ssh_exec_fn: Callable[[str], tuple[int, str, str]] | None = None,
    scp_pull_fn: Callable[[str, Path], bool] | None = None,
    miner: HardCaseMiner | None = None,
    active_segment_grace_s: float = 90.0,
    max_segments_per_cycle: int = 10,
    skip_mining: bool = False,
    enable_sync_lease: bool = True,
    sync_lease_ttl_s: int = SYNC_LEASE_TTL_S,
  ) -> None:
    self.db = db
    self.cfg = cfg
    self.ssh_key = ssh_key
    self._tcp_probe_fn = tcp_probe_fn or tcp_port_probe
    self._ssh_exec_fn = ssh_exec_fn
    self._scp_pull_fn = scp_pull_fn
    self._miner = miner
    self.active_segment_grace_s = float(active_segment_grace_s)
    self.max_segments_per_cycle = max(1, int(max_segments_per_cycle))
    self.skip_mining = bool(skip_mining)
    self.enable_sync_lease = bool(enable_sync_lease)
    self.sync_lease_ttl_s = max(30, int(sync_lease_ttl_s))
    self._control_path: str | None = (
      f"/tmp/maverick_watcher_{os.getpid()}.sock" if os.name != "nt" else None
    )

  def _run_ssh(self, script: str) -> tuple[int, str, str]:
    if self._ssh_exec_fn is not None:
      return self._ssh_exec_fn(script)
    return _default_ssh_exec(
      self.cfg.comma_target, script, ssh_key=self.ssh_key, control_path=self._control_path,
    )

  def _pull_file(self, remote_path: str, local_path: Path) -> bool:
    if self._scp_pull_fn is not None:
      return self._scp_pull_fn(remote_path, local_path)
    return _default_scp_pull(
      self.cfg.comma_target, remote_path, local_path, ssh_key=self.ssh_key, control_path=self._control_path,
    )

  def _acquire_sync_lease(self) -> bool:
    """Touch `/tmp/maverick_sync_lease` on comma four so MaverickSmartPower never sleeps mid-pull."""
    if not self.enable_sync_lease:
      return False
    script = (
      _TOUCH_SYNC_LEASE_SCRIPT_TEMPLATE
      .replace("__LEASE_PATH__", SYNC_LEASE_REMOTE_PATH)
      .replace("__TTL_S__", str(self.sync_lease_ttl_s))
    )
    try:
      rc, _, _ = self._run_ssh(script)
      return rc == 0
    except Exception:
      return False

  def _release_sync_lease(self) -> None:
    """Remove `/tmp/maverick_sync_lease` once pulls finish so device returns to normal power policy."""
    if not self.enable_sync_lease:
      return
    script = _CLEAR_SYNC_LEASE_SCRIPT_TEMPLATE.replace("__LEASE_PATH__", SYNC_LEASE_REMOTE_PATH)
    try:
      self._run_ssh(script)
    except Exception:
      pass

  def _get_miner(self) -> HardCaseMiner:
    if self._miner is None:
      self._miner = HardCaseMiner(self.db, self.cfg)
    return self._miner

  def is_device_online(self) -> bool:
    """Perform a fast `<1s` TCP port 22 probe against `cfg.comma_ip`."""
    probe_timeout = min(float(self.cfg.ssh_timeout_s), 0.95)
    return bool(self._tcp_probe_fn(self.cfg.comma_ip, 22, probe_timeout))

  def _parse_telemetry_payload(self, payload: dict[str, Any]) -> DeviceTelemetry:
    raw_v = payload.get("voltage_mv")
    raw_i = payload.get("current_ma")
    telem = DeviceTelemetry(
      voltage_mv=int(raw_v) if raw_v is not None else None,
      current_ma=int(raw_i) if raw_i is not None else None,
      ignition=bool(payload.get("ignition", False)),
      on_home_wifi=bool(payload.get("on_home_wifi", True)),
      error=str(payload.get("error", "")),
    )
    if telem.voltage_mv is not None:
      self.db.log_voltage(
        telem.voltage_mv,
        current_ma=telem.current_ma,
        ignition=telem.ignition,
        on_home_wifi=telem.on_home_wifi,
      )
    return telem

  def _parse_segment_rows(
    self,
    raw_rows: list[Any],
    *,
    ignition: bool,
  ) -> tuple[list[RemoteSegmentInfo], list[str]]:
    parsed: list[RemoteSegmentInfo] = []
    excluded: list[str] = []
    for row in raw_rows:
      if not isinstance(row, dict) or not row.get("segment_id"):
        continue
      seg_id = str(row["segment_id"])
      files = tuple(str(f) for f in row.get("files", ()) if str(f) in SEGMENT_FILES)
      if not files:
        continue
      is_locked = bool(row.get("locked", False))
      if is_locked:
        excluded.append(seg_id)
        continue
      parsed.append(
        RemoteSegmentInfo(
          segment_id=seg_id,
          route_id=parse_route_id(seg_id),
          mtime=float(row.get("mtime", 0.0)),
          age_s=float(row.get("age_s", 9999.0)),
          files=files,
          locked=False,
        )
      )

    parsed.sort(key=lambda s: (s.mtime, s.segment_id))

    # Never pull the newest segment while ignition is ON (currently recording!)
    if ignition and parsed:
      newest = parsed.pop()
      excluded.append(newest.segment_id)

    completed: list[RemoteSegmentInfo] = []
    for seg in parsed:
      if seg.age_s < self.active_segment_grace_s:
        excluded.append(seg.segment_id)
      else:
        completed.append(seg)
    # Pull newest completed segments first so recent test drives sync ahead of legacy backlog.
    completed.reverse()
    return completed, excluded

  def probe_device_telemetry(self) -> DeviceTelemetry:
    """Query `peripheralState` + `pandaStates` over Base64 SSH and log to `voltage_log`."""
    rc, stdout, stderr = self._run_ssh(_TELEMETRY_PROBE_SCRIPT)
    if rc != 0:
      return DeviceTelemetry(error=stderr.strip() or f"ssh exit {rc}")

    payload = _extract_prefixed_json(stdout, "MAVERICK_TELEM:")
    if not isinstance(payload, dict):
      return DeviceTelemetry(error="missing MAVERICK_TELEM JSON payload")

    return self._parse_telemetry_payload(payload)

  def list_completed_segments(self, *, ignition: bool) -> tuple[list[RemoteSegmentInfo], list[str]]:
    """List completed segments on `/data/media/0/realdata`, excluding locked & active recordings."""
    script = _LIST_SEGMENTS_SCRIPT_TEMPLATE.replace("__REALDATA_DIR__", self.cfg.device_realdata_dir)
    rc, stdout, stderr = self._run_ssh(script)
    if rc != 0:
      raise RuntimeError(f"Failed to list remote segments (rc={rc}): {stderr.strip()}")

    raw_rows = _extract_prefixed_json(stdout, "MAVERICK_SEGS:")
    if not isinstance(raw_rows, list):
      return [], []
    return self._parse_segment_rows(raw_rows, ignition=ignition)

  def pull_segment(self, seg: RemoteSegmentInfo, *, voltage_mv: int | None) -> Path | None:
    """Atomically SCP ALL listed files for a completed segment into `cfg.inbox_dir/<segment_id>`.

    Never marks a partially-downloaded segment as `pulled` in `FlywheelDB`.
    """
    ensure_directories(self.cfg, include_cold=False)
    local_dir = self.cfg.inbox_dir / seg.segment_id
    local_dir.mkdir(parents=True, exist_ok=True)

    if not seg.files:
      return None

    all_ok = True
    for fname in seg.files:
      remote_file = f"{self.cfg.device_realdata_dir.rstrip('/')}/{seg.segment_id}/{fname}"
      local_file = local_dir / fname
      if not self._pull_file(remote_file, local_file):
        all_ok = False
        break

    if not all_ok:
      # Clean up any partial staging artifacts so the next cycle retries cleanly
      for part_file in local_dir.glob("*.part"):
        try:
          part_file.unlink(missing_ok=True)
        except OSError:
          pass
      return None

    self.db.upsert_segment(
      seg.segment_id,
      route_id=seg.route_id,
      status="pulled",
      voltage_mv=voltage_mv,
    )
    return local_dir

  def run_once(self) -> WatchCycleResult:
    """Execute one complete battery-safe LAN poll -> lease -> pull -> CPU hard-case mine cycle."""
    if not self.is_device_online():
      return WatchCycleResult(status="offline", device_online=False)

    # Combine telemetry probe + segment listing into ONE SSH round-trip on live device,
    # while falling back seamlessly to `list_completed_segments` when mocked SSH replies telemetry-only.
    min_pull_mv = int(round(float(self.cfg.min_pull_voltage_v) * 1000.0))
    combined_script = (
      _COMBINED_PROBE_AND_LIST_SCRIPT_TEMPLATE
      .replace("__REALDATA_DIR__", self.cfg.device_realdata_dir)
      .replace("__MIN_PULL_MV__", str(min_pull_mv))
    )
    rc, stdout, stderr = self._run_ssh(combined_script)
    if rc != 0:
      telem_err = DeviceTelemetry(error=stderr.strip() or f"ssh exit {rc}")
      return WatchCycleResult(
        status="telemetry_unavailable",
        device_online=True,
        telemetry=telem_err,
        errors=[telem_err.error or "voltage unreadable"],
      )

    telem_payload = _extract_prefixed_json(stdout, "MAVERICK_TELEM:")
    if not isinstance(telem_payload, dict):
      telem_err = DeviceTelemetry(error="missing MAVERICK_TELEM JSON payload")
      return WatchCycleResult(
        status="telemetry_unavailable",
        device_online=True,
        telemetry=telem_err,
        errors=[telem_err.error],
      )
    telemetry = self._parse_telemetry_payload(telem_payload)
    if telemetry.voltage_v is None:
      return WatchCycleResult(
        status="telemetry_unavailable",
        device_online=True,
        telemetry=telemetry,
        errors=[telemetry.error or "voltage unreadable"],
      )

    # Strict 12V battery protection gate (>= 11.95 V by default; ~12.30 V actual after OBD drop)
    if telemetry.voltage_v < self.cfg.min_pull_voltage_v:
      return WatchCycleResult(
        status="skipped_low_voltage",
        device_online=True,
        telemetry=telemetry,
      )

    errors: list[str] = []
    inline_segs = _extract_prefixed_json(stdout, "MAVERICK_SEGS:")
    if isinstance(inline_segs, list):
      completed, excluded_active = self._parse_segment_rows(inline_segs, ignition=telemetry.ignition)
    else:
      try:
        completed, excluded_active = self.list_completed_segments(ignition=telemetry.ignition)
      except RuntimeError as exc:
        return WatchCycleResult(
          status="list_error",
          device_online=True,
          telemetry=telemetry,
          errors=[str(exc)],
        )

    synced_ids = self.db.get_synced_segment_ids()
    pending: list[RemoteSegmentInfo] = []
    skipped_existing = 0
    for seg in completed:
      if seg.segment_id in synced_ids:
        skipped_existing += 1
      else:
        pending.append(seg)

    pulled_ids: list[str] = []
    mined_summaries: list[dict[str, Any]] = []
    batch = pending[: self.max_segments_per_cycle]

    lease_acquired = False
    try:
      if batch:
        lease_acquired = self._acquire_sync_lease()

      for idx, seg in enumerate(batch):
        if idx > 0 and lease_acquired:
          self._acquire_sync_lease()
        local_dir = self.pull_segment(seg, voltage_mv=telemetry.voltage_mv)
        if local_dir is None:
          errors.append(f"scp failed for {seg.segment_id}")
          continue
        pulled_ids.append(seg.segment_id)

        if not self.skip_mining:
          try:
            summary: SegmentMineSummary = self._get_miner().mine_segment(
              local_dir,
              segment_id=seg.segment_id,
              route_id=seg.route_id,
              voltage_mv=telemetry.voltage_mv,
            )
            mined_summaries.append(summary.to_dict())
          except Exception as exc:
            self.db.update_segment(seg.segment_id, status="mine_error")
            errors.append(f"mining failed for {seg.segment_id}: {exc}")
    finally:
      if lease_acquired:
        self._release_sync_lease()

    status = "synced" if pulled_ids else "up_to_date"
    return WatchCycleResult(
      status=status,
      device_online=True,
      telemetry=telemetry,
      pulled_segments=pulled_ids,
      skipped_existing=skipped_existing,
      skipped_active_recording=excluded_active,
      mined_summaries=mined_summaries,
      errors=errors,
    )

  def run_forever(self, interval_s: float = 300.0, *, max_cycles: int | None = None) -> int:
    """Poll continuously every `interval_s` seconds using `time.monotonic()`."""
    cycles = 0
    while max_cycles is None or cycles < max_cycles:
      t0 = time.monotonic()
      self.run_once()
      cycles += 1
      if max_cycles is not None and cycles >= max_cycles:
        break
      remaining = interval_s - (time.monotonic() - t0)
      if remaining > 0.0:
        time.sleep(remaining)
    return cycles


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Maverick Flywheel CPU-only LAN Route Watcher.")
  parser.add_argument("--once", action="store_true", help="Run a single check/sync pass and exit (for Task Scheduler)")
  parser.add_argument("--interval", type=float, default=300.0, help="Polling interval in seconds when not using --once")
  parser.add_argument("--max-segments", type=int, default=10, help="Max new segments to pull per cycle")
  parser.add_argument("--skip-mining", action="store_true", help="Pull into inbox/ without invoking HardCaseMiner")
  parser.add_argument("--ssh-key", type=Path, default=None, help="Optional SSH private key path")
  parser.add_argument("--comma-ip", type=str, default=None, help="Override comma four LAN IP")
  parser.add_argument("--hot-root", type=Path, default=None, help="Override Flywheel hot SSD root")
  parser.add_argument("--cold-root", type=Path, default=None, help="Override cold archive routes root")
  args = parser.parse_args(argv)

  overrides: dict[str, Any] = {}
  if args.comma_ip:
    overrides["comma_ip"] = args.comma_ip
  if args.hot_root is not None:
    overrides["hot_root"] = args.hot_root
  if args.cold_root is not None:
    overrides["cold_routes_root"] = args.cold_root
  cfg = FlywheelConfig.from_env(**overrides)

  with FlywheelDB(cfg.db_path) as db:
    watcher = RouteWatcher(
      db,
      cfg,
      ssh_key=args.ssh_key,
      max_segments_per_cycle=args.max_segments,
      skip_mining=args.skip_mining,
    )
    if args.once:
      result = watcher.run_once()
      print(json.dumps(result.to_dict(), indent=2))
      return 0
    try:
      watcher.run_forever(interval_s=args.interval)
    except KeyboardInterrupt:
      pass
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
