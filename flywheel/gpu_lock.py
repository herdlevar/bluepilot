"""Polite RTX 5080 shared lock, miner guard, and Night Owl window enforcement.

Shares the exact ``gpu_work.lock`` JSON schema with ``wow-shorts-pipeline``
(``{"pid": ..., "started_at": ..., "job": ...}``), integrates with
``miner_guard.py`` when available, backs off cleanly if ``Wow.exe`` or
``ffmpeg.exe`` (MTB/WoW NVENC) is running, and enforces the 1:00-6:00 AM PT
Night Owl window unless ``force_manual=True``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import csv
import ctypes
from datetime import datetime, timezone
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from flywheel.config import DEFAULT_GPU_LOCK_FILE, DEFAULT_MINER_GUARD_DIR, FlywheelConfig

BLOCKING_PROCESSES: tuple[str, ...] = ("wow.exe", "ffmpeg.exe")
STALE_CORRUPT_LOCK_AGE_S = 5.0


class GpuGuardError(RuntimeError):
  """Base error raised when PoliteGpuGuard defers a GPU job."""


class NightOwlWindowError(GpuGuardError):
  """Raised when an automatic GPU job is attempted outside the Night Owl window."""


class GpuBusyError(GpuGuardError):
  """Raised when the RTX 5080 is busy (Wow.exe, ffmpeg.exe, or live gpu_work.lock)."""


def _utc_epoch_now() -> float:
  return datetime.now(timezone.utc).timestamp()


def _resolve_timezone(tz_name: str):
  try:
    return ZoneInfo(tz_name)
  except (ZoneInfoNotFoundError, KeyError, OSError):
    return datetime.now().astimezone().tzinfo or timezone.utc


def is_in_night_owl_window(
  now: datetime | None = None,
  *,
  start_hour: int = 1,
  end_hour: int = 6,
  tz_name: str = "America/Los_Angeles",
) -> bool:
  """Return True if ``now`` falls inside ``[start_hour, end_hour)`` in ``tz_name``."""
  tz = _resolve_timezone(tz_name)
  if now is None:
    local_now = datetime.now(tz)
  elif now.tzinfo is None:
    local_now = now.replace(tzinfo=tz)
  else:
    local_now = now.astimezone(tz)

  hour = local_now.hour
  if start_hour == end_hour:
    return True
  if start_hour < end_hour:
    return start_hour <= hour < end_hour
  return hour >= start_hour or hour < end_hour


def pid_is_alive(pid: int) -> bool:
  """Check whether a local OS process ID is still running."""
  if pid <= 0:
    return False
  if os.name == "nt":
    process_query_limited_information = 0x1000
    still_active = 259
    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(process_query_limited_information, False, int(pid))
    if not handle:
      return False
    try:
      exit_code = ctypes.c_ulong()
      if k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
        return int(exit_code.value) == still_active
      return True
    finally:
      k32.CloseHandle(handle)
  try:
    os.kill(pid, 0)
    return True
  except OSError:
    return False


def list_running_process_names() -> list[str]:
  """Return running process image names (e.g. ['Wow.exe', 'ffmpeg.exe'])."""
  try:
    if os.name == "nt":
      no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
      res = subprocess.run(
        ["tasklist", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
        creationflags=no_window,
      )
      if res.returncode != 0:
        return []
      names: list[str] = []
      for row in csv.reader(io.StringIO(res.stdout)):
        if row and row[0]:
          names.append(row[0].strip())
      return names

    res = subprocess.run(
      ["ps", "-eo", "comm="],
      capture_output=True,
      text=True,
      timeout=5,
      check=False,
    )
    if res.returncode != 0:
      return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]
  except Exception:
    return []


def load_miner_guard(miner_guard_dir: Path | None) -> Any | None:
  """Dynamically import ``miner_guard.py`` from ``miner_guard_dir`` if present."""
  if miner_guard_dir is None:
    return None
  script = Path(miner_guard_dir) / "miner_guard.py"
  if not script.is_file():
    return None
  try:
    spec = importlib.util.spec_from_file_location("maverick_flywheel_miner_guard", str(script))
    if spec is None or spec.loader is None:
      return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
  except Exception:
    return None


def clear_cuda_cache() -> bool:
  """Release cached PyTorch CUDA VRAM if torch is already loaded and CUDA is active."""
  torch_mod = sys.modules.get("torch")
  if torch_mod is None:
    return False
  try:
    if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
      torch_mod.cuda.empty_cache()
      return True
  except Exception:
    pass
  return False


class PoliteGpuGuard:
  """Coordinates polite RTX 5080 usage across Flywheel, WoW Shorts, MTB renders, and Doomsday."""

  def __init__(
    self,
    cfg: FlywheelConfig | None = None,
    *,
    lock_file: Path | None = None,
    miner_guard_dir: Path | None = None,
    miner_guard: Any | None = None,
    use_miner_guard: bool | None = None,
    process_lister: Callable[[], Sequence[str]] | None = None,
    pid_alive_fn: Callable[[int], bool] | None = None,
    now_fn: Callable[[], datetime] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    blocking_processes: Sequence[str] = BLOCKING_PROCESSES,
  ):
    self.cfg = cfg or FlywheelConfig()
    self.lock_file = Path(lock_file) if lock_file is not None else Path(self.cfg.gpu_lock_file)
    self.miner_guard_dir = Path(miner_guard_dir) if miner_guard_dir is not None else Path(self.cfg.miner_guard_dir)
    self._process_lister = process_lister or list_running_process_names
    self._pid_alive = pid_alive_fn or pid_is_alive
    self._now_fn = now_fn
    self._sleep = sleep_fn
    self._blocking_set = {p.lower() for p in blocking_processes}
    self._depth = 0

    self._miner_guard: Any | None = None
    if miner_guard is not None:
      self._miner_guard = miner_guard
    elif use_miner_guard is False:
      self._miner_guard = None
    else:
      # Safety guard: if caller pointed lock_file at a sandbox/temp path while leaving
      # miner_guard_dir at the real host default, never disturb the real Doomsday miner
      # unless use_miner_guard=True was explicitly requested.
      using_temp_lock_with_default_guard = (
        use_miner_guard is None
        and self.lock_file.resolve() != DEFAULT_GPU_LOCK_FILE.resolve()
        and self.miner_guard_dir.resolve() == DEFAULT_MINER_GUARD_DIR.resolve()
      )
      if not using_temp_lock_with_default_guard:
        self._miner_guard = load_miner_guard(self.miner_guard_dir)

  def _now_local(self) -> datetime:
    tz = _resolve_timezone(self.cfg.timezone_name)
    if self._now_fn is not None:
      dt = self._now_fn()
      return dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)
    return datetime.now(tz)

  def is_night_owl_window(self) -> bool:
    return is_in_night_owl_window(
      self._now_local(),
      start_hour=self.cfg.night_owl_start_hour,
      end_hour=self.cfg.night_owl_end_hour,
      tz_name=self.cfg.timezone_name,
    )

  def detect_blocking_processes(self) -> list[str]:
    """Return active process names that conflict with background GPU training (e.g. Wow.exe, ffmpeg.exe)."""
    try:
      running = self._process_lister()
    except Exception:
      return []
    hits: list[str] = []
    seen: set[str] = set()
    for name in running:
      low = str(name).strip().lower()
      if low in self._blocking_set and low not in seen:
        seen.add(low)
        hits.append(str(name).strip())
    return hits

  def read_lock(self) -> dict[str, Any] | None:
    if not self.lock_file.exists():
      return None
    try:
      data = json.loads(self.lock_file.read_text(encoding="utf-8"))
      return data if isinstance(data, dict) else {"pid": -1, "raw": True}
    except Exception:
      return {"pid": -1, "raw": True}

  def _lock_is_stale(self, holder: dict[str, Any]) -> bool:
    holder_pid = int(holder.get("pid") or 0)
    if holder_pid > 0:
      return not self._pid_alive(holder_pid)
    try:
      age = _utc_epoch_now() - self.lock_file.stat().st_mtime
      return age > STALE_CORRUPT_LOCK_AGE_S
    except FileNotFoundError:
      return True

  def is_lock_held_by_other(self) -> tuple[bool, dict[str, Any] | None]:
    holder = self.read_lock()
    if holder is None:
      return False, None
    holder_pid = int(holder.get("pid") or 0)
    if holder_pid == os.getpid():
      return False, holder
    if self._lock_is_stale(holder):
      return False, holder
    return True, holder

  def can_run(self, *, force_manual: bool = False) -> tuple[bool, str]:
    """Check whether a GPU job may run right now without acquiring the lock."""
    if not force_manual and not self.is_night_owl_window():
      return (
        False,
        f"outside_night_owl_window ({self.cfg.night_owl_start_hour:02d}:00-{self.cfg.night_owl_end_hour:02d}:00 PT)",
      )

    blockers = self.detect_blocking_processes()
    if blockers:
      return False, f"blocking_process:{','.join(blockers)}"

    held, holder = self.is_lock_held_by_other()
    if held and holder is not None:
      return False, f"gpu_lock_held:pid={holder.get('pid')}:job={holder.get('job', 'unknown')}"

    return True, "ok"

  def _try_acquire_lock_file(self, job: str, *, wait_timeout_s: float, poll_interval_s: float) -> dict[str, Any]:
    self.lock_file.parent.mkdir(parents=True, exist_ok=True)
    my_pid = os.getpid()
    job_desc = str(job)[:180]
    deadline = time.monotonic() + max(0.0, float(wait_timeout_s))

    while True:
      blockers = self.detect_blocking_processes()
      if blockers:
        if time.monotonic() >= deadline:
          raise GpuBusyError(f"RTX 5080 busy with active process(es): {', '.join(blockers)}")
        self._sleep(poll_interval_s)
        continue

      try:
        fd = os.open(str(self.lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        started_at = _utc_epoch_now()
        payload = {
          "pid": my_pid,
          "started_at": started_at,
          "job": job_desc,
        }
        try:
          os.write(fd, json.dumps(payload, indent=2).encode("utf-8"))
        finally:
          os.close(fd)
        return payload
      except FileExistsError:
        holder = self.read_lock() or {}
        holder_pid = int(holder.get("pid") or 0)
        if holder_pid == my_pid:
          return holder
        if self._lock_is_stale(holder):
          try:
            self.lock_file.unlink(missing_ok=True)
          except OSError:
            pass
          continue
        if time.monotonic() >= deadline:
          raise GpuBusyError(
            f"GPU lock held by live PID {holder_pid} ({holder.get('job', 'unknown')})"
          ) from None
        self._sleep(poll_interval_s)

  def _pause_miner(self) -> dict[str, Any]:
    if self._miner_guard is None or not hasattr(self._miner_guard, "pause_miner"):
      return {"action": "unavailable"}
    try:
      res = self._miner_guard.pause_miner()
      return res if isinstance(res, dict) else {"action": "paused"}
    except Exception as exc:
      return {"action": "error", "reason": str(exc)}

  def _resume_miner(self) -> dict[str, Any]:
    if self._miner_guard is None or not hasattr(self._miner_guard, "resume_miner"):
      return {"action": "unavailable"}
    try:
      res = self._miner_guard.resume_miner()
      return res if isinstance(res, dict) else {"action": "resumed"}
    except Exception as exc:
      return {"action": "error", "reason": str(exc)}

  @contextlib.contextmanager
  def acquire(
    self,
    job: str = "maverick_flywheel_gpu",
    *,
    force_manual: bool = False,
    wait_timeout_s: float = 0.0,
    poll_interval_s: float = 2.0,
  ) -> Iterator[dict[str, Any]]:
    """Acquire shared ``gpu_work.lock``, pause Doomsday miner, and always clean up."""
    if not force_manual and not self.is_night_owl_window():
      raise NightOwlWindowError(
        f"Automatic GPU job '{job}' deferred: outside Night Owl window "
        f"({self.cfg.night_owl_start_hour:02d}:00-{self.cfg.night_owl_end_hour:02d}:00 PT). "
        "Pass force_manual=True to override."
      )

    if self._depth > 0:
      self._depth += 1
      try:
        yield {
          "acquired": True,
          "reentrant": True,
          "pid": os.getpid(),
          "job": job,
          "force_manual": force_manual,
          "miner_paused": False,
        }
      finally:
        self._depth = max(0, self._depth - 1)
      return

    payload = self._try_acquire_lock_file(job, wait_timeout_s=wait_timeout_s, poll_interval_s=poll_interval_s)
    self._depth += 1
    miner_pause_result: dict[str, Any] = {"action": "noop"}
    try:
      miner_pause_result = self._pause_miner()
      yield {
        "acquired": True,
        "reentrant": False,
        "pid": payload.get("pid", os.getpid()),
        "started_at": payload.get("started_at"),
        "job": payload.get("job", job),
        "force_manual": force_manual,
        "miner_paused": miner_pause_result.get("action") == "paused",
        "miner_pause_result": miner_pause_result,
      }
    finally:
      clear_cuda_cache()
      if miner_pause_result.get("action") == "paused":
        self._resume_miner()
      self._depth = max(0, self._depth - 1)
      if self._depth == 0:
        holder = self.read_lock()
        if holder and int(holder.get("pid") or 0) == os.getpid():
          try:
            self.lock_file.unlink(missing_ok=True)
          except OSError:
            pass

  def get_gpu_status(self) -> dict[str, Any]:
    """Return a clean JSON-serializable GPU & miner status snapshot for Control Center :8095."""
    in_window = self.is_night_owl_window()
    blockers = self.detect_blocking_processes()
    holder = self.read_lock()
    lock_stale = False
    lock_active = False
    live_holder: dict[str, Any] | None = None
    if holder is not None:
      lock_stale = self._lock_is_stale(holder)
      if not lock_stale:
        lock_active = True
        live_holder = holder

    held_by_other = lock_active and live_holder is not None and int(live_holder.get("pid") or 0) != os.getpid()
    available = (not blockers) and (not held_by_other)
    can_auto_run = available and in_window

    if blockers:
      reason = f"blocking_process:{','.join(blockers)}"
    elif held_by_other and live_holder is not None:
      reason = f"gpu_lock_held:pid={live_holder.get('pid')}:job={live_holder.get('job', 'unknown')}"
    elif not in_window:
      reason = "outside_night_owl_window"
    else:
      reason = "ok"

    miner_status: dict[str, Any] | None = None
    if self._miner_guard is not None and hasattr(self._miner_guard, "get_miner_status"):
      try:
        st = self._miner_guard.get_miner_status()
        if isinstance(st, dict):
          miner_status = st
      except Exception:
        miner_status = None

    return {
      "available": available,
      "can_auto_run_now": can_auto_run,
      "reason": reason,
      "in_night_owl_window": in_window,
      "night_owl_window_pt": f"{self.cfg.night_owl_start_hour:02d}:00-{self.cfg.night_owl_end_hour:02d}:00 PT",
      "blocking_processes": blockers,
      "lock_file": str(self.lock_file),
      "lock_active": lock_active,
      "lock_holder": live_holder,
      "lock_stale": lock_stale,
      "miner_guard_available": self._miner_guard is not None,
      "miner_status": miner_status,
    }
