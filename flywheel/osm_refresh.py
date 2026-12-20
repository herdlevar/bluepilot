"""Monthly Washington Geofabrik OSM PBF refresh, validation, and atomic device swap.

Workflow:
1. Download fresh `washington-latest.osm.pbf` from Geofabrik (or use local `--pbf`).
2. Compile offline SQLite R-Tree index via `bluepilot.selfdrive.anticipate.build_osm_index.build_index_from_pbf`.
3. Validate `node_count > 200,000` and spatial query latency `< 50 ms`, and compute SHA256.
4. Probe comma four via SSH for 12V battery voltage (`V_batt >= 12.45 V`, ignition OFF).
5. Stage to `/data/media/0/osm/maverick_stops.sqlite.new`, verify SHA256 on device,
   back up active file to `.prev.sqlite`, atomically rename `.new -> .sqlite`,
   and log every run in `FlywheelDB.osm_runs`.
"""
from __future__ import annotations

import argparse
import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import shutil
import socket
import subprocess
import time
from typing import Any
from urllib.request import Request, urlopen
import uuid

from bluepilot.selfdrive.anticipate.build_osm_index import build_index_from_pbf
from bluepilot.selfdrive.anticipate.map_anchor import OsmSpatialIndex
from flywheel.config import FlywheelConfig
from flywheel.storage import FlywheelDB, ensure_directories, utc_now_iso

logger = logging.getLogger("flywheel.osm_refresh")

DEFAULT_WA_GEOFABRIK_PBF_URL = "https://download.geofabrik.de/north-america/us/washington-latest.osm.pbf"
DEFAULT_MIN_WA_NODES = 200_000
DEFAULT_MAX_QUERY_MS = 50.0

# Representative Washington road-corridor probe points (Seattle, Tacoma, Bellevue, Edmonds)
_WA_BENCHMARK_COORDS: tuple[tuple[float, float], ...] = (
  (47.6062, -122.3321),
  (47.2529, -122.4443),
  (47.6101, -122.2015),
  (47.8107, -122.3774),
)

_VOLTAGE_PROBE_BASH = """
set -u
PY="/usr/local/venv/bin/python"
[ -x "$PY" ] || PY="python3"
export PYTHONPATH="/data/openpilot:/data/openpilot/msgq_repo:/data/openpilot/opendbc_repo:${PYTHONPATH:-}"
"$PY" - <<'PY'
import json, sys
sys.path.insert(0, "/data/openpilot")
out = {"reachable": True, "voltage_mv": None, "current_ma": None, "ignition": False}
try:
  try:
    import openpilot.cereal.messaging as messaging
  except ImportError:
    import cereal.messaging as messaging
  ps = messaging.recv_one(messaging.sub_sock("pandaStates", conflate=True, timeout=400))
  if ps and len(ps.pandaStates) > 0:
    st = ps.pandaStates[0]
    out["ignition"] = bool(st.ignitionLine or st.ignitionCan)
  periph = messaging.recv_one(messaging.sub_sock("peripheralState", conflate=True, timeout=800))
  if periph:
    out["voltage_mv"] = int(periph.peripheralState.voltage)
    out["current_ma"] = int(periph.peripheralState.current)
except Exception as exc:
  out["error"] = str(exc)
print(json.dumps(out))
PY
""".strip()


@dataclass
class DeviceVoltageProbe:
  """Snapshot returned by SSH 12V battery & ignition safety check."""

  reachable: bool
  voltage_mv: int | None = None
  current_ma: int | None = None
  ignition: bool = False
  error: str = ""

  @property
  def voltage_v(self) -> float | None:
    if self.voltage_mv is None:
      return None
    return round(self.voltage_mv / 1000.0, 3)


@dataclass
class OsmValidationResult:
  """Sanity-check results on a freshly compiled OSM SQLite spatial index."""

  valid: bool
  node_count: int
  query_ms: float
  sha256: str
  reason: str = ""


@dataclass
class OsmRefreshResult:
  """Structured outcome of one monthly WA OSM index refresh run."""

  run_id: str
  created_at: str
  pbf_path: str
  db_path: str
  node_count: int = 0
  query_ms: float = 0.0
  sha256: str = ""
  validation_passed: bool = False
  pushed_to_device: bool = False
  voltage_v: float | None = None
  status: str = "failed"
  detail: dict[str, Any] = field(default_factory=dict)

  def to_dict(self) -> dict[str, Any]:
    return {
      "run_id": self.run_id,
      "created_at": self.created_at,
      "pbf_path": self.pbf_path,
      "db_path": self.db_path,
      "node_count": self.node_count,
      "query_ms": round(self.query_ms, 3),
      "sha256": self.sha256,
      "validation_passed": self.validation_passed,
      "pushed_to_device": self.pushed_to_device,
      "voltage_v": self.voltage_v,
      "status": self.status,
      "detail": dict(self.detail),
    }


def compute_sha256(path: str | Path) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as fh:
    while chunk := fh.read(1024 * 1024):
      h.update(chunk)
  return h.hexdigest()


def download_geofabrik_pbf(
  url: str,
  dest_path: str | Path,
  *,
  timeout_s: float = 300.0,
) -> Path:
  """Stream Geofabrik `.osm.pbf` atomically via `.part` temp file."""
  target = Path(dest_path)
  target.parent.mkdir(parents=True, exist_ok=True)
  part_path = target.with_suffix(target.suffix + ".part")

  req = Request(url, headers={"User-Agent": "BluePilot-MaverickFlywheel/1.0"})
  try:
    with urlopen(req, timeout=timeout_s) as resp, open(part_path, "wb") as out_fh:
      shutil.copyfileobj(resp, out_fh, length=1024 * 1024)
    if part_path.stat().st_size == 0:
      raise RuntimeError(f"Downloaded empty PBF from {url}")
    part_path.replace(target)
    return target
  except Exception:
    if part_path.exists():
      try:
        part_path.unlink()
      except OSError:
        pass
    raise


def validate_osm_index(
  db_path: str | Path,
  *,
  min_nodes: int = DEFAULT_MIN_WA_NODES,
  max_query_ms: float = DEFAULT_MAX_QUERY_MS,
  probe_coords: Sequence[tuple[float, float]] = _WA_BENCHMARK_COORDS,
) -> OsmValidationResult:
  """Verify SQLite OSM index integrity, minimum node count, and <50 ms spatial query latency."""
  path = Path(db_path)
  if not path.is_file() or path.stat().st_size == 0:
    return OsmValidationResult(valid=False, node_count=0, query_ms=0.0, sha256="", reason="sqlite_missing_or_empty")

  sha256 = compute_sha256(path)
  idx = OsmSpatialIndex(path)
  try:
    if not idx.is_available:
      return OsmValidationResult(valid=False, node_count=0, query_ms=0.0, sha256=sha256, reason="sqlite_unreadable")
    node_count = idx.count_nodes()

    # Warmup + timed spatial radius queries
    coords = list(probe_coords) or list(_WA_BENCHMARK_COORDS)
    idx.query_radius(coords[0][0], coords[0][1], 220.0)
    elapsed_ms_list: list[float] = []
    for lat, lon in coords:
      t0 = time.perf_counter()
      idx.query_radius(lat, lon, 220.0)
      elapsed_ms_list.append((time.perf_counter() - t0) * 1000.0)
    avg_query_ms = sum(elapsed_ms_list) / max(len(elapsed_ms_list), 1)
  finally:
    idx.close()

  if node_count < int(min_nodes):
    return OsmValidationResult(
      valid=False,
      node_count=node_count,
      query_ms=avg_query_ms,
      sha256=sha256,
      reason=f"node_count {node_count} < min_nodes {min_nodes}",
    )
  if avg_query_ms >= float(max_query_ms):
    return OsmValidationResult(
      valid=False,
      node_count=node_count,
      query_ms=avg_query_ms,
      sha256=sha256,
      reason=f"query_ms {avg_query_ms:.2f} >= max_query_ms {max_query_ms:.2f}",
    )
  return OsmValidationResult(
    valid=True,
    node_count=node_count,
    query_ms=avg_query_ms,
    sha256=sha256,
    reason="ok",
  )


def _ssh_base_args(timeout_s: float = 10.0) -> list[str]:
  return [
    "-o", f"ConnectTimeout={max(1, int(round(timeout_s)))}",
    "-o", "ServerAliveInterval=15",
    "-o", "StrictHostKeyChecking=accept-new",
    "-o", "BatchMode=yes",
  ]


def _default_ssh_exec(cfg: FlywheelConfig, bash_script: str) -> tuple[int, str, str]:
  normalized = bash_script.replace("\r\n", "\n").replace("\r", "\n")
  b64 = base64.b64encode(normalized.encode("utf-8")).decode("ascii")
  cmd = ["ssh", *_ssh_base_args(10.0), cfg.comma_target, f"echo {b64} | base64 -d | bash"]
  proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
  return int(proc.returncode), proc.stdout or "", proc.stderr or ""


def _default_scp_push(cfg: FlywheelConfig, local_path: Path, remote_path: str) -> tuple[int, str, str]:
  cmd = ["scp", *_ssh_base_args(10.0), str(local_path), f"{cfg.comma_target}:{remote_path}"]
  proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
  return int(proc.returncode), proc.stdout or "", proc.stderr or ""


def is_comma_reachable(ip: str, port: int = 22, timeout_s: float = 1.0) -> bool:
  try:
    with socket.create_connection((ip, port), timeout=timeout_s):
      return True
  except OSError:
    return False


def probe_device_voltage(
  cfg: FlywheelConfig,
  *,
  ssh_exec_fn: Callable[[FlywheelConfig, str], tuple[int, str, str]] | None = None,
  tcp_check_fn: Callable[[str, int, float], bool] | None = None,
) -> DeviceVoltageProbe:
  """Check comma four reachability and live 12V battery voltage over Base64 SSH."""
  tcp_fn = tcp_check_fn or is_comma_reachable
  if not tcp_fn(cfg.comma_ip, 22, cfg.ssh_timeout_s):
    return DeviceVoltageProbe(reachable=False, error="device_unreachable")

  exec_fn = ssh_exec_fn or _default_ssh_exec
  rc, out, err = exec_fn(cfg, _VOLTAGE_PROBE_BASH)
  if rc != 0:
    return DeviceVoltageProbe(reachable=False, error=(err or out).strip()[:200])

  for line in reversed(out.splitlines()):
    line = line.strip()
    if line.startswith("{") and line.endswith("}"):
      try:
        data = json.loads(line)
        return DeviceVoltageProbe(
          reachable=bool(data.get("reachable", True)),
          voltage_mv=int(data["voltage_mv"]) if data.get("voltage_mv") is not None else None,
          current_ma=int(data["current_ma"]) if data.get("current_ma") is not None else None,
          ignition=bool(data.get("ignition", False)),
          error=str(data.get("error", "")),
        )
      except (ValueError, TypeError):
        pass
  return DeviceVoltageProbe(reachable=True, error="unparseable_voltage_probe")


def atomic_push_osm_to_device(
  local_db_path: Path,
  expected_sha256: str,
  cfg: FlywheelConfig,
  *,
  ssh_exec_fn: Callable[[FlywheelConfig, str], tuple[int, str, str]] | None = None,
  scp_push_fn: Callable[[FlywheelConfig, Path, str], tuple[int, str, str]] | None = None,
) -> tuple[bool, str]:
  """Stage `.new`, verify SHA256 on comma four, back up `.prev.sqlite`, and atomically swap."""
  exec_fn = ssh_exec_fn or _default_ssh_exec
  push_fn = scp_push_fn or _default_scp_push

  remote_dir = cfg.device_osm_dir.rstrip("/")
  remote_active = cfg.device_osm_path
  remote_new = f"{remote_active}.new"
  remote_prev = f"{remote_dir}/{Path(cfg.device_osm_filename).stem}.prev.sqlite"

  rc_mkdir, _, mkdir_err = exec_fn(cfg, f"set -e\nmkdir -p '{remote_dir}'\n")
  if rc_mkdir != 0:
    return False, f"mkdir_failed: {mkdir_err.strip()}"

  rc_scp, _, scp_err = push_fn(cfg, local_db_path, remote_new)
  if rc_scp != 0:
    return False, f"scp_failed: {scp_err.strip()}"

  swap_script = f"""
set -euo pipefail
NEW_FILE='{remote_new}'
ACTIVE_FILE='{remote_active}'
PREV_FILE='{remote_prev}'
EXPECTED='{expected_sha256}'
ACTUAL=$(sha256sum "$NEW_FILE" | awk '{{print $1}}')
if [ "$ACTUAL" != "$EXPECTED" ]; then
  rm -f "$NEW_FILE"
  echo "SHA256 mismatch: expected=$EXPECTED actual=$ACTUAL" >&2
  exit 2
fi
if [ -f "$ACTIVE_FILE" ]; then
  cp -f "$ACTIVE_FILE" "$PREV_FILE"
fi
mv -f "$NEW_FILE" "$ACTIVE_FILE"
echo "SWAPPED_OK:$ACTUAL"
""".strip()

  rc_swap, swap_out, swap_err = exec_fn(cfg, swap_script)
  if rc_swap != 0:
    return False, f"swap_failed: {(swap_err or swap_out).strip()}"
  return True, "ok"


def run_osm_refresh(
  db: FlywheelDB | None,
  cfg: FlywheelConfig | None = None,
  *,
  pbf_path: str | Path | None = None,
  pbf_url: str = DEFAULT_WA_GEOFABRIK_PBF_URL,
  min_nodes: int = DEFAULT_MIN_WA_NODES,
  max_query_ms: float = DEFAULT_MAX_QUERY_MS,
  push_to_device: bool = True,
  probe_coords: Sequence[tuple[float, float]] = _WA_BENCHMARK_COORDS,
  download_fn: Callable[[str, Path], Path] | None = None,
  build_fn: Callable[[Path, Path], Any] | None = None,
  voltage_probe_fn: Callable[[FlywheelConfig], DeviceVoltageProbe] | None = None,
  ssh_exec_fn: Callable[[FlywheelConfig, str], tuple[int, str, str]] | None = None,
  scp_push_fn: Callable[[FlywheelConfig, Path, str], tuple[int, str, str]] | None = None,
) -> OsmRefreshResult:
  """Download, compile, sanity-check, and voltage-gated hot-push the WA OSM spatial index."""
  config = cfg or FlywheelConfig.from_env()
  ensure_directories(config, include_cold=False)
  run_id = f"osm-{uuid.uuid4().hex[:10]}"
  created_at = utc_now_iso()

  local_pbf = Path(pbf_path) if pbf_path is not None else (config.osm_dir / "washington-latest.osm.pbf")
  staged_db = config.osm_dir / f"wa_maverick_stops_{run_id}.sqlite"
  latest_db = config.osm_dir / "wa_maverick_stops.sqlite"

  # 1. Acquire PBF
  if pbf_path is None:
    dl = download_fn or download_geofabrik_pbf
    try:
      local_pbf = Path(dl(pbf_url, local_pbf))
    except Exception as exc:
      res = OsmRefreshResult(
        run_id=run_id,
        created_at=created_at,
        pbf_path=str(local_pbf),
        db_path=str(staged_db),
        status="download_failed",
        detail={"error": str(exc), "url": pbf_url},
      )
      if db is not None:
        db.add_osm_run(run_id, 0, 0.0, staged_db, "", pushed_to_device=False, status=res.status, created_at=created_at)
      return res
  elif not local_pbf.is_file():
    res = OsmRefreshResult(
      run_id=run_id,
      created_at=created_at,
      pbf_path=str(local_pbf),
      db_path=str(staged_db),
      status="pbf_missing",
      detail={"error": f"PBF file not found: {local_pbf}"},
    )
    if db is not None:
      db.add_osm_run(run_id, 0, 0.0, staged_db, "", pushed_to_device=False, status=res.status, created_at=created_at)
    return res

  # 2. Build SQLite R-Tree index
  builder = build_fn or build_index_from_pbf
  try:
    builder(local_pbf, staged_db)
  except Exception as exc:
    res = OsmRefreshResult(
      run_id=run_id,
      created_at=created_at,
      pbf_path=str(local_pbf),
      db_path=str(staged_db),
      status="build_failed",
      detail={"error": str(exc)},
    )
    if db is not None:
      db.add_osm_run(run_id, 0, 0.0, staged_db, "", pushed_to_device=False, status=res.status, created_at=created_at)
    return res

  # 3. Validate node count (> 200k default) and query latency (< 50 ms default)
  validation = validate_osm_index(
    staged_db,
    min_nodes=min_nodes,
    max_query_ms=max_query_ms,
    probe_coords=probe_coords,
  )
  if not validation.valid:
    res = OsmRefreshResult(
      run_id=run_id,
      created_at=created_at,
      pbf_path=str(local_pbf),
      db_path=str(staged_db),
      node_count=validation.node_count,
      query_ms=validation.query_ms,
      sha256=validation.sha256,
      validation_passed=False,
      pushed_to_device=False,
      status="validation_failed",
      detail={"reason": validation.reason},
    )
    if db is not None:
      db.add_osm_run(
        run_id, validation.node_count, validation.query_ms, staged_db, validation.sha256,
        pushed_to_device=False, status=res.status, created_at=created_at,
      )
    return res

  # Publish verified latest local copy on hot SSD
  shutil.copy2(staged_db, latest_db)

  pushed = False
  voltage_v: float | None = None
  status = "validated_local"
  detail: dict[str, Any] = {"latest_db": str(latest_db)}

  # 4. Optional voltage-gated atomic push to comma four
  if push_to_device:
    probe_fn = voltage_probe_fn or (lambda c: probe_device_voltage(c, ssh_exec_fn=ssh_exec_fn))
    probe = probe_fn(config)
    voltage_v = probe.voltage_v
    if db is not None and probe.reachable and probe.voltage_mv is not None:
      db.log_voltage(
        probe.voltage_mv,
        current_ma=probe.current_ma,
        ignition=probe.ignition,
        on_home_wifi=True,
      )

    if not probe.reachable:
      status = "staged_device_offline"
      detail["push_skipped"] = probe.error or "device_unreachable"
    elif probe.ignition:
      status = "staged_ignition_on"
      detail["push_skipped"] = "ignition_on"
    elif probe.voltage_v is None or probe.voltage_v < config.min_push_voltage_v:
      status = "staged_low_voltage"
      detail["push_skipped"] = f"voltage={probe.voltage_v}V < min_push={config.min_push_voltage_v}V"
    else:
      ok, swap_msg = atomic_push_osm_to_device(
        latest_db,
        validation.sha256,
        config,
        ssh_exec_fn=ssh_exec_fn,
        scp_push_fn=scp_push_fn,
      )
      if ok:
        pushed = True
        status = "pushed"
        detail["device_path"] = config.device_osm_path
      else:
        status = "push_failed"
        detail["push_error"] = swap_msg

  res = OsmRefreshResult(
    run_id=run_id,
    created_at=created_at,
    pbf_path=str(local_pbf),
    db_path=str(latest_db),
    node_count=validation.node_count,
    query_ms=validation.query_ms,
    sha256=validation.sha256,
    validation_passed=True,
    pushed_to_device=pushed,
    voltage_v=voltage_v,
    status=status,
    detail=detail,
  )
  if db is not None:
    db.add_osm_run(
      run_id,
      validation.node_count,
      validation.query_ms,
      latest_db,
      validation.sha256,
      pushed_to_device=pushed,
      status=status,
      created_at=created_at,
    )
  return res


# Friendly alias for Control Center button wiring
refresh_washington_osm = run_osm_refresh


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Maverick Flywheel monthly WA OSM index refresh")
  parser.add_argument("--pbf", default=None, help="Existing local .osm.pbf path (skip Geofabrik download)")
  parser.add_argument("--url", default=DEFAULT_WA_GEOFABRIK_PBF_URL, help="Geofabrik PBF download URL")
  parser.add_argument("--min-nodes", type=int, default=DEFAULT_MIN_WA_NODES, help="Minimum required OSM node count")
  parser.add_argument("--max-query-ms", type=float, default=DEFAULT_MAX_QUERY_MS, help="Maximum allowed query latency (ms)")
  parser.add_argument("--no-push", action="store_true", help="Build and validate locally without pushing to comma four")
  parser.add_argument("--hot-root", default=None, help="Override Flywheel hot SSD root")
  parser.add_argument("--comma-ip", default=None, help="Override comma four LAN IP")
  args = parser.parse_args(list(argv) if argv is not None else None)

  overrides: dict[str, Any] = {}
  if args.hot_root:
    overrides["hot_root"] = Path(args.hot_root)
  if args.comma_ip:
    overrides["comma_ip"] = args.comma_ip
  cfg = FlywheelConfig.from_env(**overrides)
  ensure_directories(cfg, include_cold=False)
  with FlywheelDB(cfg.db_path) as db:
    res = run_osm_refresh(
      db,
      cfg,
      pbf_path=args.pbf,
      pbf_url=args.url,
      min_nodes=args.min_nodes,
      max_query_ms=args.max_query_ms,
      push_to_device=not args.no_push,
    )
  print(json.dumps(res.to_dict(), indent=2))
  return 0 if res.validation_passed else 1


if __name__ == "__main__":
  raise SystemExit(main())
