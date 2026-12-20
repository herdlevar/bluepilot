"""Lightweight stdlib scheduler loop for `sync-scheduler` container (zero cron daemon).

Runs:
- Weekly upstream BluePilot `bp-current` sync (`flywheel.bluepilot_sync.run_bluepilot_sync`)
  every Sunday at 03:30 PT (configurable).
- Monthly Washington Geofabrik OSM refresh (`flywheel.osm_refresh.run_osm_refresh`)
  on the 1st of each month at 04:00 PT (configurable).

Supports `--once` and `--dry-run` for deterministic unit testing and manual triggers.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from flywheel.bluepilot_sync import run_bluepilot_sync
from flywheel.config import FlywheelConfig
from flywheel.osm_refresh import run_osm_refresh
from flywheel.storage import FlywheelDB, ensure_directories

logger = logging.getLogger("flywheel.sync_daemon")


def _resolve_tz(tz_name: str):
  try:
    return ZoneInfo(tz_name)
  except (ZoneInfoNotFoundError, KeyError, ValueError):
    # Fallback to fixed PST (-08:00) on minimal hosts lacking tzdata
    return timezone(timedelta(hours=-8))


@dataclass(frozen=True)
class SyncScheduleConfig:
  """Local-timezone schedule windows for weekly BluePilot sync & monthly OSM refresh."""

  sync_weekday: int = 6       # Sunday (Monday=0 .. Sunday=6)
  sync_hour: int = 3
  sync_minute: int = 30
  osm_day: int = 1            # 1st of each month
  osm_hour: int = 4
  osm_minute: int = 0
  window_minutes: int = 59    # Fire once any time within [HH:MM, HH:MM + window_minutes]
  poll_interval_s: float = 30.0
  base_branch: str = "maverick-anticipate"


class FlywheelSyncDaemon:
  """Deduplicated stdlib scheduler executing weekly BluePilot sync & monthly OSM refresh."""

  def __init__(
    self,
    cfg: FlywheelConfig | None = None,
    *,
    db: FlywheelDB | None = None,
    schedule: SyncScheduleConfig | None = None,
    now_fn: Callable[[], datetime] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    sync_fn: Callable[[FlywheelDB, FlywheelConfig], Any] | None = None,
    osm_fn: Callable[[FlywheelDB, FlywheelConfig], Any] | None = None,
  ) -> None:
    self.cfg = cfg or FlywheelConfig.from_env()
    self._owns_db = db is None
    self._db = db
    self.schedule = schedule or SyncScheduleConfig()
    self._tz = _resolve_tz(self.cfg.timezone_name)
    self._now_fn = now_fn or (lambda: datetime.now(self._tz))
    self._sleep_fn = sleep_fn
    self._sync_fn = sync_fn or (
      lambda d, c: run_bluepilot_sync(d, c, base_branch=self.schedule.base_branch)
    )
    self._osm_fn = osm_fn or (lambda d, c: run_osm_refresh(d, c))

    self._last_sync_week: tuple[int, int] | None = None
    self._last_osm_month: tuple[int, int] | None = None
    self._stop_requested: bool = False

  def _get_db(self) -> FlywheelDB:
    if self._db is None:
      ensure_directories(self.cfg, include_cold=False)
      self._db = FlywheelDB(self.cfg.db_path)
    return self._db

  def close(self) -> None:
    if self._owns_db and self._db is not None:
      self._db.close()
      self._db = None

  def stop(self) -> None:
    self._stop_requested = True

  def _normalize_dt(self, dt: datetime) -> datetime:
    if dt.tzinfo is None:
      return dt.replace(tzinfo=self._tz)
    return dt.astimezone(self._tz)

  def _in_time_window(self, local_dt: datetime, start_hour: int, start_minute: int) -> bool:
    cur_min = local_dt.hour * 60 + local_dt.minute
    start_min = start_hour * 60 + start_minute
    end_min = start_min + max(0, int(self.schedule.window_minutes))
    return start_min <= cur_min <= end_min

  def is_sync_due(self, local_dt: datetime) -> bool:
    if local_dt.weekday() != self.schedule.sync_weekday:
      return False
    if not self._in_time_window(local_dt, self.schedule.sync_hour, self.schedule.sync_minute):
      return False
    iso = local_dt.isocalendar()
    week_key = (int(iso[0]), int(iso[1]))
    return self._last_sync_week != week_key

  def is_osm_due(self, local_dt: datetime) -> bool:
    if local_dt.day != self.schedule.osm_day:
      return False
    if not self._in_time_window(local_dt, self.schedule.osm_hour, self.schedule.osm_minute):
      return False
    month_key = (local_dt.year, local_dt.month)
    return self._last_osm_month != month_key

  @staticmethod
  def _serialize_result(res: Any) -> Any:
    if hasattr(res, "to_dict") and callable(res.to_dict):
      return res.to_dict()
    return res

  def tick(
    self,
    now: datetime | None = None,
    *,
    dry_run: bool = False,
    force_sync: bool = False,
    force_osm: bool = False,
  ) -> dict[str, Any]:
    """Evaluate schedule once and run any due weekly sync or monthly OSM refresh."""
    local_dt = self._normalize_dt(now if now is not None else self._now_fn())
    iso = local_dt.isocalendar()
    week_key = (int(iso[0]), int(iso[1]))
    month_key = (local_dt.year, local_dt.month)

    sync_due = force_sync or self.is_sync_due(local_dt)
    osm_due = force_osm or self.is_osm_due(local_dt)

    report: dict[str, Any] = {
      "timestamp": local_dt.isoformat(),
      "dry_run": bool(dry_run),
      "sync_due": sync_due,
      "osm_due": osm_due,
      "sync_ran": False,
      "osm_ran": False,
      "sync_result": None,
      "osm_result": None,
      "errors": [],
    }

    if dry_run:
      return report

    db = self._get_db()

    if sync_due:
      try:
        res = self._sync_fn(db, self.cfg)
        report["sync_ran"] = True
        report["sync_result"] = self._serialize_result(res)
        self._last_sync_week = week_key
      except Exception as exc:
        logger.exception("Weekly BluePilot sync failed")
        report["errors"].append(f"bluepilot_sync: {exc}")

    if osm_due:
      try:
        res = self._osm_fn(db, self.cfg)
        report["osm_ran"] = True
        report["osm_result"] = self._serialize_result(res)
        self._last_osm_month = month_key
      except Exception as exc:
        logger.exception("Monthly WA OSM refresh failed")
        report["errors"].append(f"osm_refresh: {exc}")

    return report

  def run(
    self,
    *,
    once: bool = False,
    dry_run: bool = False,
    force_sync: bool = False,
    force_osm: bool = False,
    max_ticks: int | None = None,
  ) -> list[dict[str, Any]]:
    """Run scheduler loop until stopped, interrupted, or `once`/`max_ticks` finishes."""
    reports: list[dict[str, Any]] = []
    ticks = 0
    try:
      while not self._stop_requested:
        rep = self.tick(dry_run=dry_run, force_sync=force_sync, force_osm=force_osm)
        reports.append(rep)
        ticks += 1
        if once or (max_ticks is not None and ticks >= max_ticks):
          break
        self._sleep_fn(max(0.01, float(self.schedule.poll_interval_s)))
    except KeyboardInterrupt:
      pass
    finally:
      self.close()
    return reports


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Maverick Flywheel weekly BluePilot & monthly OSM scheduler")
  parser.add_argument("--once", action="store_true", help="Evaluate schedule once and exit")
  parser.add_argument("--dry-run", action="store_true", help="Report due jobs without running sync/OSM")
  parser.add_argument("--force-sync", action="store_true", help="Force weekly BluePilot sync immediately")
  parser.add_argument("--force-osm", action="store_true", help="Force monthly WA OSM refresh immediately")
  parser.add_argument("--poll-interval", type=float, default=30.0, help="Loop poll interval in seconds")
  parser.add_argument("--hot-root", default=None, help="Override Flywheel hot data directory")
  parser.add_argument("--comma-ip", default=None, help="Override comma four LAN IP")
  args = parser.parse_args(list(argv) if argv is not None else None)

  overrides: dict[str, Any] = {}
  if args.hot_root:
    overrides["hot_root"] = Path(args.hot_root)
  if args.comma_ip:
    overrides["comma_ip"] = args.comma_ip
  cfg = FlywheelConfig.from_env(**overrides)
  schedule = SyncScheduleConfig(poll_interval_s=args.poll_interval)
  daemon = FlywheelSyncDaemon(cfg, schedule=schedule)
  reports = daemon.run(
    once=args.once,
    dry_run=args.dry_run,
    force_sync=args.force_sync,
    force_osm=args.force_osm,
  )
  if reports:
    print(json.dumps(reports[-1], indent=2))
    return 0 if not reports[-1]["errors"] else 1
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
