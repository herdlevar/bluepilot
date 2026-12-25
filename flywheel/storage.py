"""SQLite WAL state coordinator and directory manager for the Maverick Flywheel."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any
import uuid

from flywheel.config import FlywheelConfig

VALID_REVIEW_STATUSES = frozenset({"pending", "approved", "rejected", "hard_negative"})
VALID_REVIEW_SPLITS = frozenset({"train", "val", "golden"})
VALID_TRAIN_TASKS = frozenset({"stage1", "stage2_tl", "stage2_sl", "all"})
VALID_TRAIN_JOB_STATUSES = frozenset({"queued", "running", "succeeded", "failed", "cancelled"})
VALID_TRAIN_COMPLETE_STATUSES = frozenset({"succeeded", "failed", "cancelled"})

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS segments (
  segment_id TEXT PRIMARY KEY,
  route_id TEXT NOT NULL DEFAULT '',
  pulled_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pulled',
  hard_case_count INTEGER NOT NULL DEFAULT 0,
  miles REAL NOT NULL DEFAULT 0.0,
  archived_path TEXT,
  pruned INTEGER NOT NULL DEFAULT 0,
  voltage_mv INTEGER,
  git_commit TEXT NOT NULL DEFAULT '',
  anticipate_frames INTEGER NOT NULL DEFAULT 0,
  selfdrived_lag_count INTEGER NOT NULL DEFAULT 0,
  modeld_lag_count INTEGER NOT NULL DEFAULT 0,
  controls_mismatch_count INTEGER NOT NULL DEFAULT 0,
  process_not_running_count INTEGER NOT NULL DEFAULT 0,
  watchdog_disabled_count INTEGER NOT NULL DEFAULT 0,
  safety_trip_count INTEGER NOT NULL DEFAULT 0,
  telemetry_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS voltage_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  voltage_mv INTEGER NOT NULL,
  current_ma INTEGER,
  ignition INTEGER NOT NULL DEFAULT 0,
  on_home_wifi INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS mined_clips (
  clip_id TEXT PRIMARY KEY,
  segment_id TEXT NOT NULL,
  frame_idx INTEGER NOT NULL DEFAULT 0,
  reason TEXT NOT NULL,
  image_path TEXT NOT NULL,
  clip_meta_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_items (
  item_id TEXT PRIMARY KEY,
  clip_id TEXT NOT NULL,
  image_path TEXT NOT NULL,
  reason TEXT NOT NULL,
  proposed_boxes_json TEXT NOT NULL DEFAULT '[]',
  approved_boxes_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'pending',
  reviewed_at TEXT,
  split TEXT NOT NULL DEFAULT 'train'
);

CREATE TABLE IF NOT EXISTS model_versions (
  version_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  onnx_path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  metrics_json TEXT NOT NULL DEFAULT '{}',
  gates_passed INTEGER NOT NULL DEFAULT 0,
  promoted INTEGER NOT NULL DEFAULT 0,
  active_on_device INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS sync_runs (
  run_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  upstream_ref TEXT NOT NULL,
  upstream_sha TEXT NOT NULL,
  test_branch TEXT NOT NULL,
  tests_passed INTEGER NOT NULL DEFAULT 0,
  hooks_ok INTEGER NOT NULL DEFAULT 0,
  gates_passed INTEGER NOT NULL DEFAULT 0,
  summary_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS osm_runs (
  run_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  node_count INTEGER NOT NULL DEFAULT 0,
  query_ms REAL NOT NULL DEFAULT 0.0,
  db_path TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  pushed_to_device INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'pending'
);

CREATE TABLE IF NOT EXISTS train_jobs (
  job_id TEXT PRIMARY KEY,
  task TEXT NOT NULL DEFAULT 'all',
  status TEXT NOT NULL DEFAULT 'queued',
  requested_by TEXT NOT NULL DEFAULT 'ui',
  worker_id TEXT,
  created_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT,
  progress_pct REAL NOT NULL DEFAULT 0.0,
  stage_label TEXT NOT NULL DEFAULT '',
  metrics_json TEXT NOT NULL DEFAULT '{}',
  error TEXT,
  force_now INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS workers (
  worker_id TEXT PRIMARY KEY,
  hostname TEXT NOT NULL DEFAULT '',
  gpu_name TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL DEFAULT 'idle',
  last_seen_at TEXT NOT NULL,
  current_job_id TEXT,
  meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS hil_soak_runs (
  run_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  git_commit TEXT NOT NULL DEFAULT '',
  model_sha256 TEXT NOT NULL DEFAULT '',
  mode TEXT NOT NULL DEFAULT 'onroad_soak',
  duration_s REAL NOT NULL DEFAULT 0.0,
  passed INTEGER NOT NULL DEFAULT 0,
  selfdrived_lag_count INTEGER NOT NULL DEFAULT 0,
  modeld_lag_count INTEGER NOT NULL DEFAULT 0,
  controls_mismatch_count INTEGER NOT NULL DEFAULT 0,
  process_not_running_count INTEGER NOT NULL DEFAULT 0,
  max_stage1_ms REAL NOT NULL DEFAULT 0.0,
  thread_isolation_ok INTEGER NOT NULL DEFAULT 0,
  summary_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_segments_status ON segments(status);
CREATE INDEX IF NOT EXISTS idx_voltage_log_ts ON voltage_log(ts);
CREATE INDEX IF NOT EXISTS idx_mined_clips_segment ON mined_clips(segment_id);
CREATE INDEX IF NOT EXISTS idx_review_items_status_split ON review_items(status, split);
CREATE INDEX IF NOT EXISTS idx_model_versions_active ON model_versions(active_on_device);
CREATE INDEX IF NOT EXISTS idx_sync_runs_created ON sync_runs(created_at);
CREATE INDEX IF NOT EXISTS idx_osm_runs_created ON osm_runs(created_at);
CREATE INDEX IF NOT EXISTS idx_train_jobs_status_created ON train_jobs(status, created_at);
CREATE INDEX IF NOT EXISTS idx_workers_last_seen ON workers(last_seen_at);
CREATE INDEX IF NOT EXISTS idx_hil_soak_runs_created ON hil_soak_runs(created_at);
CREATE INDEX IF NOT EXISTS idx_hil_soak_runs_commit ON hil_soak_runs(git_commit, created_at);
"""

_SEGMENT_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
  ("git_commit", "TEXT NOT NULL DEFAULT ''"),
  ("anticipate_frames", "INTEGER NOT NULL DEFAULT 0"),
  ("selfdrived_lag_count", "INTEGER NOT NULL DEFAULT 0"),
  ("modeld_lag_count", "INTEGER NOT NULL DEFAULT 0"),
  ("controls_mismatch_count", "INTEGER NOT NULL DEFAULT 0"),
  ("process_not_running_count", "INTEGER NOT NULL DEFAULT 0"),
  ("watchdog_disabled_count", "INTEGER NOT NULL DEFAULT 0"),
  ("safety_trip_count", "INTEGER NOT NULL DEFAULT 0"),
  ("telemetry_json", "TEXT NOT NULL DEFAULT '{}'"),
)


DEFAULT_HORIZON_ROI = (0.05, 0.22, 0.95, 0.68)


def infer_model_stage(
  version_id: str,
  onnx_path: str = "",
  metrics: dict[str, Any] | None = None,
) -> str:
  """Infer model pipeline stage (`stage1`, `stage2_tl`, or `stage2_sl`)."""
  if isinstance(metrics, dict):
    raw_stage = str(metrics.get("stage") or "").strip().lower()
    if raw_stage.startswith("stage2_tl"):
      return "stage2_tl"
    if raw_stage.startswith("stage2_sl"):
      return "stage2_sl"
    if raw_stage.startswith("stage1"):
      return "stage1"
  vid = str(version_id or "").strip().lower()
  fname = Path(str(onnx_path or "")).name.lower()
  if "stage2_tl" in vid or "stage2_tl" in fname:
    return "stage2_tl"
  if "stage2_sl" in vid or "stage2_sl" in fname:
    return "stage2_sl"
  return "stage1"


def _box_overlaps_horizon_roi(
  box: dict[str, Any],
  roi: tuple[float, float, float, float] = DEFAULT_HORIZON_ROI,
) -> bool:
  coords = box.get("bbox_norm")
  if not isinstance(coords, (list, tuple)) or len(coords) != 4:
    coords = box.get("xyxy")
  if not isinstance(coords, (list, tuple)) or len(coords) != 4:
    return False
  try:
    x1, y1, x2, y2 = (float(v) for v in coords)
  except (TypeError, ValueError):
    return False
  rx1, ry1, rx2, ry2 = roi
  return x2 > rx1 and x1 < rx2 and y2 > ry1 and y1 < ry2


def utc_now_iso() -> str:
  """Return current UTC timestamp in ISO-8601 format."""
  return datetime.now(timezone.utc).isoformat()


def _to_json_str(value: Any, default_str: str) -> str:
  if value is None:
    return default_str
  if isinstance(value, str):
    return value
  return json.dumps(value, separators=(",", ":"))


def _parse_json(raw: str | None, fallback: Any) -> Any:
  if not raw:
    return fallback
  try:
    return json.loads(raw)
  except Exception:
    return fallback


def ensure_directories(cfg: FlywheelConfig, *, include_cold: bool = True) -> dict[str, Path]:
  """Create all configured Flywheel hot-SSD (and optional cold-archive) directories.

  Never hardcodes drive letters; always uses ``cfg`` paths so unit tests using
  temporary directories never touch ``D:\\`` or ``Z:\\``.
  """
  dirs: dict[str, Path] = {
    "hot_root": cfg.hot_root,
    "inbox": cfg.inbox_dir,
    "mined": cfg.mined_dir,
    "dataset": cfg.dataset_dir,
    "golden": cfg.golden_dir,
    "models": cfg.models_dir,
    "osm": cfg.osm_dir,
    "worktrees": cfg.worktrees_dir,
    "logs": cfg.logs_dir,
  }
  if include_cold:
    dirs["cold_routes"] = cfg.cold_routes_root

  for path in dirs.values():
    path.mkdir(parents=True, exist_ok=True)
  return dirs


class FlywheelDB:
  """Thread-safe WAL SQLite coordinator for all Maverick Flywheel state."""

  def __init__(self, db_path: str | Path):
    self.db_path = Path(db_path)
    self.db_path.parent.mkdir(parents=True, exist_ok=True)
    self._lock = threading.RLock()
    self._closed = False
    self._conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
    self._conn.row_factory = sqlite3.Row
    with self._lock:
      self._conn.execute("PRAGMA journal_mode=WAL;")
      self._conn.execute("PRAGMA synchronous=NORMAL;")
      self._conn.execute("PRAGMA foreign_keys=ON;")
      self._conn.execute("PRAGMA busy_timeout=5000;")
      self._conn.executescript(SCHEMA_SQL)
      self._migrate_schema_locked()
      self._conn.commit()

  def _migrate_schema_locked(self) -> None:
    """Idempotently add new telemetry columns on existing Flywheel SQLite databases."""
    cols = {
      str(r["name"])
      for r in self._conn.execute("PRAGMA table_info(segments)").fetchall()
    }
    for col_name, col_def in _SEGMENT_MIGRATION_COLUMNS:
      if col_name not in cols:
        self._conn.execute(f"ALTER TABLE segments ADD COLUMN {col_name} {col_def}")

  @property
  def closed(self) -> bool:
    return self._closed

  def close(self) -> None:
    """Flush WAL and close SQLite handle cleanly (Windows temp-dir safe)."""
    with self._lock:
      if self._closed:
        return
      try:
        self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
      except sqlite3.Error:
        pass
      self._conn.close()
      self._closed = True

  def __enter__(self) -> FlywheelDB:
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    self.close()

  def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
    with self._lock:
      cur = self._conn.execute(sql, params)
      self._conn.commit()
      return cur

  def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with self._lock:
      rows = self._conn.execute(sql, params).fetchall()
      return [dict(r) for r in rows]

  # --- Row hydration helpers ---

  @staticmethod
  def _hydrate_segment(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["pruned"] = bool(d["pruned"])
    d["git_commit"] = str(d.get("git_commit") or "")
    for int_col in (
      "anticipate_frames",
      "selfdrived_lag_count",
      "modeld_lag_count",
      "controls_mismatch_count",
      "process_not_running_count",
      "watchdog_disabled_count",
      "safety_trip_count",
    ):
      d[int_col] = int(d.get(int_col) or 0)
    d["telemetry"] = _parse_json(d.get("telemetry_json"), {})
    return d

  @staticmethod
  def _hydrate_voltage(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["ignition"] = bool(d["ignition"])
    d["on_home_wifi"] = bool(d["on_home_wifi"])
    d["voltage_v"] = round(d["voltage_mv"] / 1000.0, 3)
    return d

  @staticmethod
  def _hydrate_clip(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["clip_meta"] = _parse_json(d.get("clip_meta_json"), {})
    return d

  @staticmethod
  def _hydrate_review(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["proposed_boxes"] = _parse_json(d.get("proposed_boxes_json"), [])
    d["approved_boxes"] = _parse_json(d.get("approved_boxes_json"), [])
    return d

  @staticmethod
  def _hydrate_model(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["metrics"] = _parse_json(d.get("metrics_json"), {})
    d["gates_passed"] = bool(d["gates_passed"])
    d["promoted"] = bool(d["promoted"])
    d["active_on_device"] = bool(d["active_on_device"])
    d["stage"] = infer_model_stage(str(d.get("version_id") or ""), str(d.get("onnx_path") or ""), d["metrics"])
    return d

  @staticmethod
  def _hydrate_sync(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["summary"] = _parse_json(d.get("summary_json"), {})
    d["tests_passed"] = bool(d["tests_passed"])
    d["hooks_ok"] = bool(d["hooks_ok"])
    d["gates_passed"] = bool(d["gates_passed"])
    return d

  @staticmethod
  def _hydrate_osm(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["pushed_to_device"] = bool(d["pushed_to_device"])
    return d

  @staticmethod
  def _hydrate_train_job(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["progress_pct"] = float(d.get("progress_pct") or 0.0)
    d["metrics"] = _parse_json(d.get("metrics_json"), {})
    d["force_now"] = bool(d.get("force_now", 0))
    return d

  @staticmethod
  def _hydrate_worker(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["meta"] = _parse_json(d.get("meta_json"), {})
    return d

  @staticmethod
  def _hydrate_hil_soak(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
      return None
    d = dict(row)
    d["duration_s"] = float(d.get("duration_s") or 0.0)
    d["max_stage1_ms"] = float(d.get("max_stage1_ms") or 0.0)
    d["passed"] = bool(d.get("passed", 0))
    d["thread_isolation_ok"] = bool(d.get("thread_isolation_ok", 0))
    for int_col in (
      "selfdrived_lag_count",
      "modeld_lag_count",
      "controls_mismatch_count",
      "process_not_running_count",
    ):
      d[int_col] = int(d.get(int_col) or 0)
    d["summary"] = _parse_json(d.get("summary_json"), {})
    return d

  # --- segments ---

  def upsert_segment(
    self,
    segment_id: str,
    *,
    route_id: str = "",
    pulled_at: str | None = None,
    status: str = "pulled",
    hard_case_count: int = 0,
    miles: float = 0.0,
    archived_path: str | None = None,
    pruned: bool = False,
    voltage_mv: int | None = None,
    git_commit: str | None = None,
    anticipate_frames: int | None = None,
    selfdrived_lag_count: int | None = None,
    modeld_lag_count: int | None = None,
    controls_mismatch_count: int | None = None,
    process_not_running_count: int | None = None,
    watchdog_disabled_count: int | None = None,
    safety_trip_count: int | None = None,
    telemetry: dict[str, Any] | str | None = None,
  ) -> dict[str, Any]:
    ts = pulled_at or utc_now_iso()
    with self._lock:
      existing = self._conn.execute("SELECT * FROM segments WHERE segment_id = ?", (segment_id,)).fetchone()
      cur_commit = str(existing["git_commit"] or "") if existing is not None else ""
      cur_ant = int(existing["anticipate_frames"] or 0) if existing is not None else 0
      cur_sd_lag = int(existing["selfdrived_lag_count"] or 0) if existing is not None else 0
      cur_md_lag = int(existing["modeld_lag_count"] or 0) if existing is not None else 0
      cur_cm = int(existing["controls_mismatch_count"] or 0) if existing is not None else 0
      cur_pnr = int(existing["process_not_running_count"] or 0) if existing is not None else 0
      cur_wd = int(existing["watchdog_disabled_count"] or 0) if existing is not None else 0
      cur_safety = int(existing["safety_trip_count"] or 0) if existing is not None else 0
      cur_telem_json = str(existing["telemetry_json"] or "{}") if existing is not None else "{}"

      commit_val = str(git_commit).strip() if git_commit is not None else cur_commit
      ant_val = int(anticipate_frames) if anticipate_frames is not None else cur_ant
      sd_lag_val = int(selfdrived_lag_count) if selfdrived_lag_count is not None else cur_sd_lag
      md_lag_val = int(modeld_lag_count) if modeld_lag_count is not None else cur_md_lag
      cm_val = int(controls_mismatch_count) if controls_mismatch_count is not None else cur_cm
      pnr_val = int(process_not_running_count) if process_not_running_count is not None else cur_pnr
      wd_val = int(watchdog_disabled_count) if watchdog_disabled_count is not None else cur_wd
      safety_val = int(safety_trip_count) if safety_trip_count is not None else cur_safety
      telem_val = _to_json_str(telemetry, "{}") if telemetry is not None else cur_telem_json

      self._conn.execute(
        """
        INSERT INTO segments (
          segment_id, route_id, pulled_at, status, hard_case_count,
          miles, archived_path, pruned, voltage_mv,
          git_commit, anticipate_frames, selfdrived_lag_count, modeld_lag_count,
          controls_mismatch_count, process_not_running_count,
          watchdog_disabled_count, safety_trip_count, telemetry_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(segment_id) DO UPDATE SET
          route_id = excluded.route_id,
          pulled_at = excluded.pulled_at,
          status = excluded.status,
          hard_case_count = excluded.hard_case_count,
          miles = excluded.miles,
          archived_path = excluded.archived_path,
          pruned = excluded.pruned,
          voltage_mv = excluded.voltage_mv,
          git_commit = excluded.git_commit,
          anticipate_frames = excluded.anticipate_frames,
          selfdrived_lag_count = excluded.selfdrived_lag_count,
          modeld_lag_count = excluded.modeld_lag_count,
          controls_mismatch_count = excluded.controls_mismatch_count,
          process_not_running_count = excluded.process_not_running_count,
          watchdog_disabled_count = excluded.watchdog_disabled_count,
          safety_trip_count = excluded.safety_trip_count,
          telemetry_json = excluded.telemetry_json
        """,
        (
          segment_id,
          route_id,
          ts,
          status,
          int(hard_case_count),
          float(miles),
          archived_path,
          int(bool(pruned)),
          int(voltage_mv) if voltage_mv is not None else None,
          commit_val,
          ant_val,
          sd_lag_val,
          md_lag_val,
          cm_val,
          pnr_val,
          wd_val,
          safety_val,
          telem_val,
        ),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM segments WHERE segment_id = ?", (segment_id,)).fetchone()
      return self._hydrate_segment(row) or {}

  def update_segment(self, segment_id: str, **fields: Any) -> bool:
    allowed = {
      "route_id",
      "pulled_at",
      "status",
      "hard_case_count",
      "miles",
      "archived_path",
      "pruned",
      "voltage_mv",
      "git_commit",
      "anticipate_frames",
      "selfdrived_lag_count",
      "modeld_lag_count",
      "controls_mismatch_count",
      "process_not_running_count",
      "watchdog_disabled_count",
      "safety_trip_count",
      "telemetry_json",
    }
    normalized = dict(fields)
    if "telemetry" in normalized and "telemetry_json" not in normalized:
      normalized["telemetry_json"] = _to_json_str(normalized.pop("telemetry"), "{}")
    updates = {k: v for k, v in normalized.items() if k in allowed}
    if not updates:
      return False
    if "pruned" in updates:
      updates["pruned"] = int(bool(updates["pruned"]))
    cols = ", ".join(f"{k} = ?" for k in updates)
    vals = [*updates.values(), segment_id]
    with self._lock:
      cur = self._conn.execute(f"UPDATE segments SET {cols} WHERE segment_id = ?", tuple(vals))
      self._conn.commit()
      return cur.rowcount > 0

  def get_segment(self, segment_id: str) -> dict[str, Any] | None:
    with self._lock:
      row = self._conn.execute("SELECT * FROM segments WHERE segment_id = ?", (segment_id,)).fetchone()
      return self._hydrate_segment(row)

  def has_segment(self, segment_id: str) -> bool:
    with self._lock:
      row = self._conn.execute("SELECT 1 FROM segments WHERE segment_id = ?", (segment_id,)).fetchone()
      return row is not None

  def get_synced_segment_ids(self) -> set[str]:
    with self._lock:
      rows = self._conn.execute("SELECT segment_id FROM segments").fetchall()
      return {str(r["segment_id"]) for r in rows}

  def list_segments(self, *, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
    with self._lock:
      if status is not None:
        rows = self._conn.execute(
          "SELECT * FROM segments WHERE status = ? ORDER BY pulled_at DESC LIMIT ?",
          (status, int(limit)),
        ).fetchall()
      else:
        rows = self._conn.execute(
          "SELECT * FROM segments ORDER BY pulled_at DESC LIMIT ?",
          (int(limit),),
        ).fetchall()
      return [self._hydrate_segment(r) for r in rows if r is not None]

  # --- voltage_log ---

  def log_voltage(
    self,
    voltage_mv: int,
    *,
    current_ma: int | None = None,
    ignition: bool = False,
    on_home_wifi: bool = True,
    ts: str | None = None,
  ) -> int:
    stamp = ts or utc_now_iso()
    with self._lock:
      cur = self._conn.execute(
        """
        INSERT INTO voltage_log (ts, voltage_mv, current_ma, ignition, on_home_wifi)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
          stamp,
          int(voltage_mv),
          int(current_ma) if current_ma is not None else None,
          int(bool(ignition)),
          int(bool(on_home_wifi)),
        ),
      )
      self._conn.commit()
      return int(cur.lastrowid or 0)

  def list_voltage_log(self, *, limit: int = 200, ascending: bool = False) -> list[dict[str, Any]]:
    order = "ASC" if ascending else "DESC"
    with self._lock:
      rows = self._conn.execute(
        f"SELECT * FROM voltage_log ORDER BY ts {order}, id {order} LIMIT ?",
        (int(limit),),
      ).fetchall()
      return [self._hydrate_voltage(r) for r in rows if r is not None]

  def get_latest_voltage(self) -> dict[str, Any] | None:
    rows = self.list_voltage_log(limit=1, ascending=False)
    return rows[0] if rows else None

  # --- mined_clips ---

  def add_mined_clip(
    self,
    clip_id: str,
    segment_id: str,
    frame_idx: int,
    reason: str,
    image_path: str | Path,
    clip_meta: dict[str, Any] | str | None = None,
    *,
    created_at: str | None = None,
  ) -> dict[str, Any]:
    ts = created_at or utc_now_iso()
    meta_json = _to_json_str(clip_meta, "{}")
    with self._lock:
      self._conn.execute(
        """
        INSERT INTO mined_clips (
          clip_id, segment_id, frame_idx, reason, image_path, clip_meta_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(clip_id) DO UPDATE SET
          segment_id = excluded.segment_id,
          frame_idx = excluded.frame_idx,
          reason = excluded.reason,
          image_path = excluded.image_path,
          clip_meta_json = excluded.clip_meta_json,
          created_at = excluded.created_at
        """,
        (clip_id, segment_id, int(frame_idx), reason, str(image_path), meta_json, ts),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM mined_clips WHERE clip_id = ?", (clip_id,)).fetchone()
      return self._hydrate_clip(row) or {}

  def get_mined_clip(self, clip_id: str) -> dict[str, Any] | None:
    with self._lock:
      row = self._conn.execute("SELECT * FROM mined_clips WHERE clip_id = ?", (clip_id,)).fetchone()
      return self._hydrate_clip(row)

  def list_mined_clips(
    self,
    *,
    segment_id: str | None = None,
    unqueued_only: bool = False,
    limit: int = 500,
  ) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if segment_id is not None:
      clauses.append("m.segment_id = ?")
      params.append(segment_id)
    if unqueued_only:
      clauses.append("NOT EXISTS (SELECT 1 FROM review_items r WHERE r.clip_id = m.clip_id)")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with self._lock:
      rows = self._conn.execute(
        f"SELECT m.* FROM mined_clips m {where} ORDER BY m.created_at DESC LIMIT ?",
        tuple(params),
      ).fetchall()
      return [self._hydrate_clip(r) for r in rows if r is not None]

  # --- review_items ---

  def add_review_item(
    self,
    item_id: str,
    clip_id: str,
    image_path: str | Path,
    reason: str,
    proposed_boxes: list[dict[str, Any]] | str | None = None,
    *,
    approved_boxes: list[dict[str, Any]] | str | None = None,
    status: str = "pending",
    reviewed_at: str | None = None,
    split: str = "train",
  ) -> dict[str, Any]:
    if status not in VALID_REVIEW_STATUSES:
      raise ValueError(f"Invalid review status: {status!r}")
    if split not in VALID_REVIEW_SPLITS:
      raise ValueError(f"Invalid review split: {split!r}")
    prop_json = _to_json_str(proposed_boxes, "[]")
    appr_json = _to_json_str(approved_boxes, "[]")
    with self._lock:
      self._conn.execute(
        """
        INSERT INTO review_items (
          item_id, clip_id, image_path, reason, proposed_boxes_json,
          approved_boxes_json, status, reviewed_at, split
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(item_id) DO UPDATE SET
          clip_id = excluded.clip_id,
          image_path = excluded.image_path,
          reason = excluded.reason,
          proposed_boxes_json = excluded.proposed_boxes_json,
          approved_boxes_json = excluded.approved_boxes_json,
          status = excluded.status,
          reviewed_at = excluded.reviewed_at,
          split = excluded.split
        """,
        (item_id, clip_id, str(image_path), reason, prop_json, appr_json, status, reviewed_at, split),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM review_items WHERE item_id = ?", (item_id,)).fetchone()
      return self._hydrate_review(row) or {}

  def get_review_item(self, item_id: str) -> dict[str, Any] | None:
    with self._lock:
      row = self._conn.execute("SELECT * FROM review_items WHERE item_id = ?", (item_id,)).fetchone()
      return self._hydrate_review(row)

  def get_next_pending_review(self, *, offset: int = 0) -> dict[str, Any] | None:
    with self._lock:
      row = self._conn.execute(
        "SELECT * FROM review_items WHERE status = 'pending' ORDER BY rowid ASC LIMIT 1 OFFSET ?",
        (max(0, int(offset)),),
      ).fetchone()
      return self._hydrate_review(row)

  def list_review_items(
    self,
    *,
    status: str | None = None,
    split: str | None = None,
    limit: int = 500,
  ) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if status is not None:
      clauses.append("status = ?")
      params.append(status)
    if split is not None:
      clauses.append("split = ?")
      params.append(split)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with self._lock:
      rows = self._conn.execute(
        f"SELECT * FROM review_items {where} ORDER BY rowid ASC LIMIT ?",
        tuple(params),
      ).fetchall()
      return [self._hydrate_review(r) for r in rows if r is not None]

  def decide_review_item(
    self,
    item_id: str,
    status: str,
    approved_boxes: list[dict[str, Any]] | str | None = None,
    *,
    split: str | None = None,
    reviewed_at: str | None = None,
  ) -> dict[str, Any] | None:
    if status not in VALID_REVIEW_STATUSES:
      raise ValueError(f"Invalid review status: {status!r}")
    if split is not None and split not in VALID_REVIEW_SPLITS:
      raise ValueError(f"Invalid review split: {split!r}")

    with self._lock:
      existing = self._conn.execute("SELECT * FROM review_items WHERE item_id = ?", (item_id,)).fetchone()
      if existing is None:
        return None
      if approved_boxes is not None:
        appr_json = _to_json_str(approved_boxes, "[]")
      elif status == "hard_negative":
        appr_json = "[]"
      elif status == "approved":
        appr_json = existing["proposed_boxes_json"]
      else:
        appr_json = existing["approved_boxes_json"]

      new_split = split if split is not None else existing["split"]
      stamp = reviewed_at or utc_now_iso()
      self._conn.execute(
        """
        UPDATE review_items
        SET status = ?, approved_boxes_json = ?, reviewed_at = ?, split = ?
        WHERE item_id = ?
        """,
        (status, appr_json, stamp, new_split, item_id),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM review_items WHERE item_id = ?", (item_id,)).fetchone()
      return self._hydrate_review(row)

  def count_review_items(self) -> dict[str, int]:
    counts = {"pending": 0, "approved": 0, "rejected": 0, "hard_negative": 0, "total": 0}
    with self._lock:
      rows = self._conn.execute("SELECT status, COUNT(*) AS cnt FROM review_items GROUP BY status").fetchall()
      for r in rows:
        st = str(r["status"])
        cnt = int(r["cnt"])
        counts[st] = cnt
        counts["total"] += cnt
    return counts

  @staticmethod
  def _clip_route_prefix(clip_id: str) -> str:
    cid = str(clip_id or "")
    if "--" in cid:
      parts = cid.split("--")
      if len(parts) >= 2:
        return f"{parts[0]}--{parts[1]}"
    if "_" in cid:
      return cid.split("_", 1)[0]
    return cid

  def curate_golden_split(
    self,
    *,
    target_count: int = 25,
    priority_classes: Sequence[str] = (
      "stop_sign",
      "traffic_light_red",
      "traffic_light_red_left",
      "traffic_light_yellow",
      "traffic_light_green",
      "speed_limit_sign",
    ),
  ) -> dict[str, Any]:
    """Deterministically promote approved boxed items from train/val into frozen ``golden``.

    Idempotent: if ``golden`` already has ``>= target_count`` approved/hard_negative items,
    promotes nothing. Never touches ``pending``, ``rejected``, or ``hard_negative`` items.
    """
    target = max(0, int(target_count))
    prio_list = [str(c).strip() for c in priority_classes if str(c).strip()]
    tier0_classes = prio_list[:3]
    tier1_classes = prio_list[3:]

    with self._lock:
      existing_row = self._conn.execute(
        """
        SELECT COUNT(*) AS cnt FROM review_items
        WHERE split = 'golden' AND status IN ('approved', 'hard_negative')
        """
      ).fetchone()
      existing_golden = int(existing_row["cnt"]) if existing_row else 0
      if existing_golden >= target:
        return {
          "ok": True,
          "target_count": target,
          "existing_golden_before": existing_golden,
          "promoted_count": 0,
          "golden_total": existing_golden,
          "promoted_item_ids": [],
          "class_counts": {},
          "route_counts": {},
          "already_satisfied": True,
        }

      needed = target - existing_golden
      rows = self._conn.execute(
        """
        SELECT item_id, clip_id, approved_boxes_json
        FROM review_items
        WHERE status = 'approved' AND split IN ('train', 'val')
        ORDER BY item_id ASC
        """
      ).fetchall()

      candidates: list[dict[str, Any]] = []
      other_classes_set: set[str] = set()
      prio_set = set(prio_list)
      for r in rows:
        boxes = _parse_json(r["approved_boxes_json"], [])
        if not isinstance(boxes, list) or not boxes:
          continue
        valid_classes: list[str] = []
        roi_classes: set[str] = set()
        for b in boxes:
          if not isinstance(b, dict) or not b:
            continue
          cls_name = str(b.get("cls") or b.get("class") or "").strip()
          if cls_name:
            valid_classes.append(cls_name)
            if _box_overlaps_horizon_roi(b):
              roi_classes.add(cls_name)
        if not valid_classes:
          continue
        cls_set = set(valid_classes)
        for c in cls_set:
          if c not in prio_set:
            other_classes_set.add(c)
        candidates.append({
          "item_id": str(r["item_id"]),
          "clip_id": str(r["clip_id"]),
          "route_prefix": self._clip_route_prefix(str(r["clip_id"])),
          "classes": cls_set,
          "roi_classes": roi_classes,
        })

      selected: list[dict[str, Any]] = []
      selected_ids: set[str] = set()
      route_counts: dict[str, int] = {}
      class_counts: dict[str, int] = {}
      roi_visible_count = 0

      def _pick_round_robin(class_order: Sequence[str]) -> None:
        nonlocal roi_visible_count
        while len(selected) < needed and class_order:
          picked_any = False
          for cls_name in class_order:
            if len(selected) >= needed:
              break
            eligible = [
              c for c in candidates
              if c["item_id"] not in selected_ids and cls_name in c["classes"]
            ]
            if not eligible:
              continue
            eligible.sort(
              key=lambda c: (
                0 if cls_name in c["roi_classes"] else 1,
                route_counts.get(c["route_prefix"], 0),
                c["item_id"],
              )
            )
            chosen = eligible[0]
            selected.append(chosen)
            selected_ids.add(chosen["item_id"])
            rp = chosen["route_prefix"]
            route_counts[rp] = route_counts.get(rp, 0) + 1
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            if cls_name in chosen["roi_classes"]:
              roi_visible_count += 1
            picked_any = True
          if not picked_any:
            break

      _pick_round_robin(tier0_classes)
      _pick_round_robin(tier1_classes)
      _pick_round_robin(sorted(other_classes_set))

      if selected:
        self._conn.executemany(
          """
          UPDATE review_items
          SET split = 'golden'
          WHERE item_id = ? AND status = 'approved' AND split IN ('train', 'val')
          """,
          [(c["item_id"],) for c in selected],
        )
        self._conn.commit()

      return {
        "ok": True,
        "target_count": target,
        "existing_golden_before": existing_golden,
        "promoted_count": len(selected),
        "golden_total": existing_golden + len(selected),
        "promoted_item_ids": [c["item_id"] for c in selected],
        "class_counts": class_counts,
        "route_counts": route_counts,
        "roi_visible_count": roi_visible_count,
        "already_satisfied": False,
      }

  # --- model_versions ---

  def _clear_active_for_stage_locked(self, target_stage: str) -> None:
    active_rows = self._conn.execute(
      "SELECT version_id, onnx_path, metrics_json FROM model_versions WHERE active_on_device = 1"
    ).fetchall()
    ids_to_clear = [
      str(r["version_id"])
      for r in active_rows
      if infer_model_stage(
        str(r["version_id"] or ""),
        str(r["onnx_path"] or ""),
        _parse_json(r["metrics_json"], {}),
      ) == target_stage
    ]
    if ids_to_clear:
      placeholders = ", ".join("?" for _ in ids_to_clear)
      self._conn.execute(
        f"UPDATE model_versions SET active_on_device = 0 WHERE version_id IN ({placeholders})",
        tuple(ids_to_clear),
      )

  def add_model_version(
    self,
    version_id: str,
    onnx_path: str | Path,
    sha256: str,
    *,
    metrics: dict[str, Any] | str | None = None,
    gates_passed: bool = False,
    promoted: bool = False,
    active_on_device: bool = False,
    created_at: str | None = None,
  ) -> dict[str, Any]:
    ts = created_at or utc_now_iso()
    metrics_json = _to_json_str(metrics, "{}")
    parsed_metrics = _parse_json(metrics_json, {})
    target_stage = infer_model_stage(version_id, str(onnx_path), parsed_metrics)
    with self._lock:
      if active_on_device:
        self._clear_active_for_stage_locked(target_stage)
      self._conn.execute(
        """
        INSERT INTO model_versions (
          version_id, created_at, onnx_path, sha256, metrics_json,
          gates_passed, promoted, active_on_device
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(version_id) DO UPDATE SET
          created_at = excluded.created_at,
          onnx_path = excluded.onnx_path,
          sha256 = excluded.sha256,
          metrics_json = excluded.metrics_json,
          gates_passed = excluded.gates_passed,
          promoted = excluded.promoted,
          active_on_device = excluded.active_on_device
        """,
        (
          version_id,
          ts,
          str(onnx_path),
          sha256,
          metrics_json,
          int(bool(gates_passed)),
          int(bool(promoted)),
          int(bool(active_on_device)),
        ),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM model_versions WHERE version_id = ?", (version_id,)).fetchone()
      return self._hydrate_model(row) or {}

  def get_model_version(self, version_id: str) -> dict[str, Any] | None:
    with self._lock:
      row = self._conn.execute("SELECT * FROM model_versions WHERE version_id = ?", (version_id,)).fetchone()
      return self._hydrate_model(row)

  def get_active_model_version(self, *, stage: str | None = None) -> dict[str, Any] | None:
    with self._lock:
      rows = self._conn.execute(
        "SELECT * FROM model_versions WHERE active_on_device = 1 ORDER BY created_at DESC, rowid DESC"
      ).fetchall()
      for r in rows:
        hydrated = self._hydrate_model(r)
        if hydrated is None:
          continue
        if stage is None or hydrated["stage"] == stage:
          return hydrated
      return None

  def list_model_versions(self, *, limit: int = 100) -> list[dict[str, Any]]:
    with self._lock:
      rows = self._conn.execute(
        "SELECT * FROM model_versions ORDER BY created_at DESC LIMIT ?",
        (int(limit),),
      ).fetchall()
      return [self._hydrate_model(r) for r in rows if r is not None]

  def set_active_model_version(self, version_id: str, *, promoted: bool = True) -> bool:
    with self._lock:
      row = self._conn.execute(
        "SELECT version_id, onnx_path, metrics_json FROM model_versions WHERE version_id = ?",
        (version_id,),
      ).fetchone()
      if row is None:
        return False
      target_stage = infer_model_stage(
        str(row["version_id"] or ""),
        str(row["onnx_path"] or ""),
        _parse_json(row["metrics_json"], {}),
      )
      self._clear_active_for_stage_locked(target_stage)
      self._conn.execute(
        "UPDATE model_versions SET active_on_device = 1, promoted = ? WHERE version_id = ?",
        (int(bool(promoted)), version_id),
      )
      self._conn.commit()
      return True

  # --- sync_runs ---

  def add_sync_run(
    self,
    run_id: str,
    upstream_ref: str,
    upstream_sha: str,
    test_branch: str,
    *,
    tests_passed: bool = False,
    hooks_ok: bool = False,
    gates_passed: bool = False,
    summary: dict[str, Any] | str | None = None,
    status: str = "completed",
    created_at: str | None = None,
  ) -> dict[str, Any]:
    ts = created_at or utc_now_iso()
    summary_json = _to_json_str(summary, "{}")
    with self._lock:
      self._conn.execute(
        """
        INSERT INTO sync_runs (
          run_id, created_at, upstream_ref, upstream_sha, test_branch,
          tests_passed, hooks_ok, gates_passed, summary_json, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
          created_at = excluded.created_at,
          upstream_ref = excluded.upstream_ref,
          upstream_sha = excluded.upstream_sha,
          test_branch = excluded.test_branch,
          tests_passed = excluded.tests_passed,
          hooks_ok = excluded.hooks_ok,
          gates_passed = excluded.gates_passed,
          summary_json = excluded.summary_json,
          status = excluded.status
        """,
        (
          run_id,
          ts,
          upstream_ref,
          upstream_sha,
          test_branch,
          int(bool(tests_passed)),
          int(bool(hooks_ok)),
          int(bool(gates_passed)),
          summary_json,
          status,
        ),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM sync_runs WHERE run_id = ?", (run_id,)).fetchone()
      return self._hydrate_sync(row) or {}

  def list_sync_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
    with self._lock:
      rows = self._conn.execute(
        "SELECT * FROM sync_runs ORDER BY created_at DESC LIMIT ?",
        (int(limit),),
      ).fetchall()
      return [self._hydrate_sync(r) for r in rows if r is not None]

  def get_latest_sync_run(self) -> dict[str, Any] | None:
    runs = self.list_sync_runs(limit=1)
    return runs[0] if runs else None

  # --- osm_runs ---

  def add_osm_run(
    self,
    run_id: str,
    node_count: int,
    query_ms: float,
    db_path: str | Path,
    sha256: str,
    *,
    pushed_to_device: bool = False,
    status: str = "completed",
    created_at: str | None = None,
  ) -> dict[str, Any]:
    ts = created_at or utc_now_iso()
    with self._lock:
      self._conn.execute(
        """
        INSERT INTO osm_runs (
          run_id, created_at, node_count, query_ms, db_path, sha256,
          pushed_to_device, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
          created_at = excluded.created_at,
          node_count = excluded.node_count,
          query_ms = excluded.query_ms,
          db_path = excluded.db_path,
          sha256 = excluded.sha256,
          pushed_to_device = excluded.pushed_to_device,
          status = excluded.status
        """,
        (
          run_id,
          ts,
          int(node_count),
          float(query_ms),
          str(db_path),
          sha256,
          int(bool(pushed_to_device)),
          status,
        ),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM osm_runs WHERE run_id = ?", (run_id,)).fetchone()
      return self._hydrate_osm(row) or {}

  def list_osm_runs(self, *, limit: int = 50) -> list[dict[str, Any]]:
    with self._lock:
      rows = self._conn.execute(
        "SELECT * FROM osm_runs ORDER BY created_at DESC LIMIT ?",
        (int(limit),),
      ).fetchall()
      return [self._hydrate_osm(r) for r in rows if r is not None]

  def get_latest_osm_run(self) -> dict[str, Any] | None:
    runs = self.list_osm_runs(limit=1)
    return runs[0] if runs else None

  # --- train_jobs (Dual-GPU outbound RTX 5080 training queue) ---

  def enqueue_train_job(
    self,
    task: str = "all",
    *,
    requested_by: str = "ui",
    force_now: bool = False,
    job_id: str | None = None,
    stage_label: str = "queued",
    metrics: dict[str, Any] | str | None = None,
    created_at: str | None = None,
  ) -> dict[str, Any]:
    task_clean = str(task).strip()
    if task_clean not in VALID_TRAIN_TASKS:
      raise ValueError(f"Invalid train task: {task!r} (expected one of {sorted(VALID_TRAIN_TASKS)})")
    jid = job_id or f"train-{task_clean}-{uuid.uuid4().hex[:8]}"
    ts = created_at or utc_now_iso()
    metrics_json = _to_json_str(metrics, "{}")
    with self._lock:
      self._conn.execute(
        """
        INSERT INTO train_jobs (
          job_id, task, status, requested_by, worker_id, created_at,
          started_at, finished_at, progress_pct, stage_label, metrics_json,
          error, force_now
        ) VALUES (?, ?, 'queued', ?, NULL, ?, NULL, NULL, 0.0, ?, ?, NULL, ?)
        """,
        (
          jid,
          task_clean,
          str(requested_by or "ui"),
          ts,
          str(stage_label or "queued"),
          metrics_json,
          int(bool(force_now)),
        ),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM train_jobs WHERE job_id = ?", (jid,)).fetchone()
      return self._hydrate_train_job(row) or {}

  def get_train_job(self, job_id: str) -> dict[str, Any] | None:
    with self._lock:
      row = self._conn.execute("SELECT * FROM train_jobs WHERE job_id = ?", (job_id,)).fetchone()
      return self._hydrate_train_job(row)

  def claim_next_train_job(
    self,
    worker_id: str,
    *,
    allowed_tasks: tuple[str, ...] | list[str] | set[str] | None = None,
    started_at: str | None = None,
  ) -> dict[str, Any] | None:
    wid = str(worker_id or "").strip()
    if not wid:
      raise ValueError("worker_id must be non-empty")
    ts = started_at or utc_now_iso()
    with self._lock:
      if allowed_tasks:
        valid_filter = [str(t).strip() for t in allowed_tasks if str(t).strip() in VALID_TRAIN_TASKS]
        if not valid_filter:
          return None
        placeholders = ", ".join("?" for _ in valid_filter)
        row = self._conn.execute(
          f"""
          SELECT * FROM train_jobs
          WHERE status = 'queued' AND task IN ({placeholders})
          ORDER BY force_now DESC, created_at ASC, rowid ASC
          LIMIT 1
          """,
          tuple(valid_filter),
        ).fetchone()
      else:
        row = self._conn.execute(
          """
          SELECT * FROM train_jobs
          WHERE status = 'queued'
          ORDER BY force_now DESC, created_at ASC, rowid ASC
          LIMIT 1
          """
        ).fetchone()
      if row is None:
        return None
      jid = str(row["job_id"])
      self._conn.execute(
        """
        UPDATE train_jobs
        SET status = 'running', worker_id = ?, started_at = ?, stage_label = 'claimed'
        WHERE job_id = ? AND status = 'queued'
        """,
        (wid, ts, jid),
      )
      self._conn.commit()
      claimed = self._conn.execute("SELECT * FROM train_jobs WHERE job_id = ?", (jid,)).fetchone()
      return self._hydrate_train_job(claimed)

  def update_train_job_progress(
    self,
    job_id: str,
    *,
    progress_pct: float | None = None,
    stage_label: str | None = None,
    metrics: dict[str, Any] | str | None = None,
    status: str | None = None,
    worker_id: str | None = None,
  ) -> dict[str, Any] | None:
    if status is not None and status not in VALID_TRAIN_JOB_STATUSES:
      raise ValueError(f"Invalid train job status: {status!r}")
    with self._lock:
      existing = self._conn.execute("SELECT * FROM train_jobs WHERE job_id = ?", (job_id,)).fetchone()
      if existing is None:
        return None
      updates: list[str] = []
      params: list[Any] = []
      if progress_pct is not None:
        clamped = max(0.0, min(100.0, float(progress_pct)))
        updates.append("progress_pct = ?")
        params.append(round(clamped, 2))
      if stage_label is not None:
        updates.append("stage_label = ?")
        params.append(str(stage_label))
      if metrics is not None:
        updates.append("metrics_json = ?")
        params.append(_to_json_str(metrics, "{}"))
      if status is not None:
        updates.append("status = ?")
        params.append(status)
      if worker_id is not None:
        updates.append("worker_id = ?")
        params.append(str(worker_id))
      if updates:
        params.append(job_id)
        self._conn.execute(f"UPDATE train_jobs SET {', '.join(updates)} WHERE job_id = ?", tuple(params))
        self._conn.commit()
      row = self._conn.execute("SELECT * FROM train_jobs WHERE job_id = ?", (job_id,)).fetchone()
      return self._hydrate_train_job(row)

  def complete_train_job(
    self,
    job_id: str,
    *,
    status: str = "succeeded",
    metrics: dict[str, Any] | str | None = None,
    error: str | None = None,
    stage_label: str | None = None,
    finished_at: str | None = None,
  ) -> dict[str, Any] | None:
    st = str(status).strip()
    if st not in VALID_TRAIN_COMPLETE_STATUSES:
      raise ValueError(f"Invalid completion status: {status!r} (expected succeeded|failed|cancelled)")
    ts = finished_at or utc_now_iso()
    with self._lock:
      existing = self._conn.execute("SELECT * FROM train_jobs WHERE job_id = ?", (job_id,)).fetchone()
      if existing is None:
        return None
      metrics_json = _to_json_str(metrics, "{}") if metrics is not None else existing["metrics_json"]
      pct = 100.0 if st == "succeeded" else float(existing["progress_pct"] or 0.0)
      label = stage_label if stage_label is not None else ("completed" if st == "succeeded" else st)
      self._conn.execute(
        """
        UPDATE train_jobs
        SET status = ?, finished_at = ?, progress_pct = ?, stage_label = ?,
            metrics_json = ?, error = ?
        WHERE job_id = ?
        """,
        (st, ts, pct, str(label), metrics_json, error, job_id),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM train_jobs WHERE job_id = ?", (job_id,)).fetchone()
      return self._hydrate_train_job(row)

  def list_train_jobs(
    self,
    *,
    status: str | None = None,
    limit: int = 50,
  ) -> list[dict[str, Any]]:
    if status is not None and status not in VALID_TRAIN_JOB_STATUSES:
      raise ValueError(f"Invalid train job status: {status!r}")
    with self._lock:
      if status is not None:
        rows = self._conn.execute(
          "SELECT * FROM train_jobs WHERE status = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
          (status, int(limit)),
        ).fetchall()
      else:
        rows = self._conn.execute(
          "SELECT * FROM train_jobs ORDER BY created_at DESC, rowid DESC LIMIT ?",
          (int(limit),),
        ).fetchall()
      return [self._hydrate_train_job(r) for r in rows if r is not None]

  def clear_failed_train_jobs(self) -> int:
    """Delete all `failed` rows from `train_jobs` and return count removed."""
    with self._lock:
      cur = self._conn.execute("DELETE FROM train_jobs WHERE status = 'failed'")
      self._conn.commit()
      return int(cur.rowcount or 0)

  # --- workers (Dual-GPU fleet heartbeats: nr200 RTX 4060 + PC RTX 5080) ---

  def upsert_worker_heartbeat(
    self,
    worker_id: str,
    *,
    hostname: str = "",
    gpu_name: str = "",
    status: str = "idle",
    current_job_id: str | None = None,
    meta: dict[str, Any] | str | None = None,
    last_seen_at: str | None = None,
  ) -> dict[str, Any]:
    wid = str(worker_id or "").strip()
    if not wid:
      raise ValueError("worker_id must be non-empty")
    ts = last_seen_at or utc_now_iso()
    meta_json = _to_json_str(meta, "{}")
    with self._lock:
      self._conn.execute(
        """
        INSERT INTO workers (
          worker_id, hostname, gpu_name, status, last_seen_at, current_job_id, meta_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(worker_id) DO UPDATE SET
          hostname = excluded.hostname,
          gpu_name = excluded.gpu_name,
          status = excluded.status,
          last_seen_at = excluded.last_seen_at,
          current_job_id = excluded.current_job_id,
          meta_json = excluded.meta_json
        """,
        (wid, str(hostname or ""), str(gpu_name or ""), str(status or "idle"), ts, current_job_id, meta_json),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM workers WHERE worker_id = ?", (wid,)).fetchone()
      return self._hydrate_worker(row) or {}

  def get_worker(self, worker_id: str) -> dict[str, Any] | None:
    with self._lock:
      row = self._conn.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,)).fetchone()
      return self._hydrate_worker(row)

  def list_workers(self, *, limit: int = 50) -> list[dict[str, Any]]:
    with self._lock:
      rows = self._conn.execute(
        "SELECT * FROM workers ORDER BY last_seen_at DESC, worker_id ASC LIMIT ?",
        (int(limit),),
      ).fetchall()
      return [self._hydrate_worker(r) for r in rows if r is not None]

  # --- hil_soak_runs (Loaded onroad HIL soak verification records) ---

  def add_hil_soak_run(
    self,
    run_id: str,
    git_commit: str,
    *,
    model_sha256: str = "",
    mode: str = "onroad_soak",
    duration_s: float = 0.0,
    passed: bool = False,
    selfdrived_lag_count: int = 0,
    modeld_lag_count: int = 0,
    controls_mismatch_count: int = 0,
    process_not_running_count: int = 0,
    max_stage1_ms: float = 0.0,
    thread_isolation_ok: bool = False,
    summary: dict[str, Any] | str | None = None,
    created_at: str | None = None,
  ) -> dict[str, Any]:
    rid = str(run_id or "").strip()
    if not rid:
      raise ValueError("run_id must be non-empty")
    ts = created_at or utc_now_iso()
    summary_json = _to_json_str(summary, "{}")
    with self._lock:
      self._conn.execute(
        """
        INSERT INTO hil_soak_runs (
          run_id, created_at, git_commit, model_sha256, mode, duration_s,
          passed, selfdrived_lag_count, modeld_lag_count, controls_mismatch_count,
          process_not_running_count, max_stage1_ms, thread_isolation_ok, summary_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
          created_at = excluded.created_at,
          git_commit = excluded.git_commit,
          model_sha256 = excluded.model_sha256,
          mode = excluded.mode,
          duration_s = excluded.duration_s,
          passed = excluded.passed,
          selfdrived_lag_count = excluded.selfdrived_lag_count,
          modeld_lag_count = excluded.modeld_lag_count,
          controls_mismatch_count = excluded.controls_mismatch_count,
          process_not_running_count = excluded.process_not_running_count,
          max_stage1_ms = excluded.max_stage1_ms,
          thread_isolation_ok = excluded.thread_isolation_ok,
          summary_json = excluded.summary_json
        """,
        (
          rid,
          ts,
          str(git_commit or "").strip(),
          str(model_sha256 or "").strip(),
          str(mode or "onroad_soak").strip(),
          float(duration_s),
          int(bool(passed)),
          int(selfdrived_lag_count),
          int(modeld_lag_count),
          int(controls_mismatch_count),
          int(process_not_running_count),
          float(max_stage1_ms),
          int(bool(thread_isolation_ok)),
          summary_json,
        ),
      )
      self._conn.commit()
      row = self._conn.execute("SELECT * FROM hil_soak_runs WHERE run_id = ?", (rid,)).fetchone()
      return self._hydrate_hil_soak(row) or {}

  def list_hil_soak_runs(
    self,
    *,
    mode: str | None = None,
    git_commit: str | None = None,
    limit: int = 50,
  ) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if mode is not None:
      clauses.append("mode = ?")
      params.append(str(mode))
    if git_commit is not None and str(git_commit).strip():
      prefix = str(git_commit).strip()
      clauses.append("(git_commit = ? OR git_commit LIKE ?)")
      params.extend([prefix, f"{prefix[:12]}%"])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(int(limit))
    with self._lock:
      rows = self._conn.execute(
        f"SELECT * FROM hil_soak_runs {where} ORDER BY created_at DESC, rowid DESC LIMIT ?",
        tuple(params),
      ).fetchall()
      return [self._hydrate_hil_soak(r) for r in rows if r is not None]

  def get_latest_hil_soak_run(
    self,
    *,
    mode: str | None = None,
    git_commit: str | None = None,
  ) -> dict[str, Any] | None:
    runs = self.list_hil_soak_runs(mode=mode, git_commit=git_commit, limit=1)
    return runs[0] if runs else None

  # --- Strict 6-Gate Shadow-to-Active Graduation Gate ---

  def get_shadow_graduation_status(
    self,
    *,
    required_miles: float = 100.0,
    min_recall: float = 0.98,
    min_golden_clips: int = 20,
    expected_git_commit: str | None = None,
    min_soak_duration_s: float = 120.0,
    max_stage1_ms: float = 260.0,
    min_baseline_commit: str | None = None,
  ) -> dict[str, Any]:
    """Evaluate strict 6-gate Shadow-to-Active graduation readiness from real WA data."""
    from flywheel.graduation import evaluate_shadow_graduation

    return evaluate_shadow_graduation(
      self,
      required_miles=required_miles,
      min_recall=min_recall,
      min_golden_clips=min_golden_clips,
      expected_git_commit=expected_git_commit,
      min_soak_duration_s=min_soak_duration_s,
      max_stage1_ms=max_stage1_ms,
      min_baseline_commit=min_baseline_commit,
    )

  # --- Dashboard summary ---

  def get_health_summary(self, *, min_baseline_commit: str | None = None) -> dict[str, Any]:
    with self._lock:
      seg_agg = self._conn.execute(
        """
        SELECT
          COUNT(*) AS total_segments,
          COALESCE(SUM(miles), 0.0) AS total_miles,
          COALESCE(SUM(hard_case_count), 0) AS total_hard_cases,
          COALESCE(SUM(CASE WHEN pruned = 1 THEN 1 ELSE 0 END), 0) AS pruned_segments,
          COALESCE(SUM(CASE WHEN archived_path IS NOT NULL AND archived_path != '' THEN 1 ELSE 0 END), 0) AS archived_segments
        FROM segments
        """
      ).fetchone()
      clip_cnt = self._conn.execute("SELECT COUNT(*) AS cnt FROM mined_clips").fetchone()
    return {
      "total_segments": int(seg_agg["total_segments"]) if seg_agg else 0,
      "total_miles": round(float(seg_agg["total_miles"]), 2) if seg_agg else 0.0,
      "total_hard_cases": int(seg_agg["total_hard_cases"]) if seg_agg else 0,
      "pruned_segments": int(seg_agg["pruned_segments"]) if seg_agg else 0,
      "archived_segments": int(seg_agg["archived_segments"]) if seg_agg else 0,
      "total_mined_clips": int(clip_cnt["cnt"]) if clip_cnt else 0,
      "review_counts": self.count_review_items(),
      "latest_voltage": self.get_latest_voltage(),
      "active_model": self.get_active_model_version(),
      "latest_sync_run": self.get_latest_sync_run(),
      "latest_osm_run": self.get_latest_osm_run(),
      "workers": self.list_workers(limit=20),
      "recent_train_jobs": self.list_train_jobs(limit=10),
      "shadow_graduation": self.get_shadow_graduation_status(
        min_baseline_commit=min_baseline_commit,
      ),
    }
