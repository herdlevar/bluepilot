"""Maverick Continuous Self-Improving Flywheel package.

Host-side continuous learning, route ingestion, hard-case mining, polite RTX
5080 teacher/student training, upstream BluePilot sync, WA OSM refresh, and
local Web Control Center (:8095). Kept completely separate from openpilot/ so
zero upstream hooks are touched.
"""
from flywheel.config import DEFAULT_WA_MUTCD_CLASSES, FlywheelConfig
from flywheel.gpu_lock import (
  BLOCKING_PROCESSES,
  GpuBusyError,
  GpuGuardError,
  NightOwlWindowError,
  PoliteGpuGuard,
  is_in_night_owl_window,
  pid_is_alive,
)
from flywheel.storage import FlywheelDB, ensure_directories, utc_now_iso

__all__ = [
  "BLOCKING_PROCESSES",
  "DEFAULT_WA_MUTCD_CLASSES",
  "FlywheelConfig",
  "FlywheelDB",
  "GpuBusyError",
  "GpuGuardError",
  "NightOwlWindowError",
  "PoliteGpuGuard",
  "ensure_directories",
  "is_in_night_owl_window",
  "pid_is_alive",
  "utc_now_iso",
]
