"""Maverick Continuous Self-Improving Flywheel — Local Web Control Center (:8095).

Stdlib-only, zero-CDN, dark-mode local web UI and JSON REST API providing:
1. Review Queue (`/api/review/next`, `/api/review/<id>/decide`, `/media/<clip>`)
   with interactive HTML5 canvas & keyboard shortcuts (`A`, `R`, `N`, `S`, Left/Right).
2. Models & Replay Gates (`/api/models`, `/api/actions/run-teacher`,
   `/api/actions/retrain`, `/api/actions/hot-push`, `/api/actions/rollback`).
3. BluePilot & OSM Sync (`/api/sync`, `/api/actions/check-bluepilot`,
   `/api/actions/refresh-osm`) with copy-ready deploy command (never auto-deploys code).
4. Maverick Health (`/api/health`) with SVG 12V voltage trend, synced miles,
   D:\\ & Z:\\ disk usage, and live `gpu_work.lock` / Doomsday miner status.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import is_dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
import mimetypes
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import uuid

from flywheel.config import FlywheelConfig
from flywheel.gpu_lock import PoliteGpuGuard
from flywheel.graduation import evaluate_shadow_graduation
from flywheel.storage import (
  FlywheelDB,
  VALID_REVIEW_SPLITS,
  VALID_REVIEW_STATUSES,
  VALID_TRAIN_COMPLETE_STATUSES,
  VALID_TRAIN_JOB_STATUSES,
  VALID_TRAIN_TASKS,
  ensure_directories,
  infer_model_stage,
  utc_now_iso,
)

DEFAULT_CONTROL_CENTER_HOST = "127.0.0.1"
DEFAULT_CONTROL_CENTER_PORT = 8095
WORKER_ONLINE_TTL_S = 180.0
MAX_JSON_BODY_BYTES = 1_048_576  # 1 MiB
ALLOWED_MEDIA_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})

ACTION_NAMES = frozenset({
  "run-teacher",
  "retrain",
  "hot-push",
  "rollback",
  "check-bluepilot",
  "refresh-osm",
})


def get_disk_usage(path: Path) -> dict[str, Any]:
  """Return GB disk-usage metrics for ``path`` (walking up to existing ancestor if needed)."""
  target = Path(path)
  probe = target
  while not probe.exists():
    parent = probe.parent
    if parent == probe:
      break
    probe = parent

  if not probe.exists():
    return {
      "path": str(target),
      "available": False,
      "total_gb": 0.0,
      "used_gb": 0.0,
      "free_gb": 0.0,
      "used_pct": 0.0,
    }
  try:
    usage = shutil.disk_usage(probe)
    gb = 1024.0 ** 3
    total_gb = round(usage.total / gb, 2)
    used_gb = round(usage.used / gb, 2)
    free_gb = round(usage.free / gb, 2)
    used_pct = round((usage.used / usage.total) * 100.0, 1) if usage.total > 0 else 0.0
    return {
      "path": str(target),
      "available": True,
      "total_gb": total_gb,
      "used_gb": used_gb,
      "free_gb": free_gb,
      "used_pct": used_pct,
    }
  except OSError:
    return {
      "path": str(target),
      "available": False,
      "total_gb": 0.0,
      "used_gb": 0.0,
      "free_gb": 0.0,
      "used_pct": 0.0,
    }


def _relabel_boxes(boxes: list[dict[str, Any]], new_class: str) -> list[dict[str, Any]]:
  """Relabel existing proposed boxes to ``new_class`` (never fabricates fake placeholder boxes)."""
  if not boxes:
    return []
  updated: list[dict[str, Any]] = []
  for box in boxes:
    if isinstance(box, dict):
      copy = dict(box)
      copy["cls"] = new_class
      copy["source"] = "human_relabel"
      updated.append(copy)
  return updated


def _build_safe_deploy_command(cfg: FlywheelConfig, latest_sync: dict[str, Any] | None) -> str:
  if latest_sync:
    summary = latest_sync.get("summary")
    if isinstance(summary, dict) and summary.get("deploy_command"):
      return str(summary["deploy_command"])
  branch = "maverick-anticipate"
  if latest_sync and latest_sync.get("test_branch"):
    branch = str(latest_sync["test_branch"])
  return (
    f"powershell -ExecutionPolicy Bypass -File scripts/maverick_ssh_tools.ps1 "
    f"-Action Deploy -CommaIp {cfg.comma_ip} -Branch {branch}"
  )


def _resolve_callable(module_name: str, candidate_names: tuple[str, ...]) -> Callable[..., Any]:
  mod = importlib.import_module(module_name)
  for attr in candidate_names:
    fn = getattr(mod, attr, None)
    if callable(fn):
      return fn
  raise RuntimeError(f"Module {module_name} does not expose any of {candidate_names}")


def _default_action_handlers(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  gpu_guard: PoliteGpuGuard,
) -> dict[str, Callable[[dict[str, Any]], Any]]:
  """Lazy default dispatchers into Flywheel worker modules (never auto-deploys code)."""

  def _run_teacher(payload: dict[str, Any]) -> Any:
    fn = _resolve_callable("flywheel.teacher_trainer", ("run_teacher_pass",))
    force = bool(payload.get("force_manual", True))
    return fn(db, cfg, force_manual=force, gpu_guard=gpu_guard)

  def _retrain(payload: dict[str, Any]) -> Any:
    fn = _resolve_callable("flywheel.teacher_trainer", ("train_and_evaluate_student",))
    force = bool(payload.get("force_manual", True))
    return fn(db, cfg, force_manual=force, gpu_guard=gpu_guard)

  def _hot_push(payload: dict[str, Any]) -> Any:
    fn = _resolve_callable("flywheel.teacher_trainer", ("hot_push_model",))
    version_id = payload.get("version_id")
    if version_id:
      versions = db.list_model_versions(limit=200)
      match = next((v for v in versions if v.get("version_id") == str(version_id)), None)
      if match is not None:
        stage = match.get("stage") or infer_model_stage(
          str(match.get("version_id") or ""),
          str(match.get("onnx_path") or ""),
          match.get("metrics"),
        )
        if stage != "stage1":
          raise RuntimeError(
            f"Refusing to hot-push {version_id}: stage is {stage!r}, expected 'stage1' for {cfg.device_model_filename}"
          )
        if not match.get("gates_passed"):
          raise RuntimeError(f"Refusing to hot-push {version_id}: failed 4-gate replay")
    else:
      versions = db.list_model_versions(limit=50)
      green = next(
        (
          v for v in versions
          if v.get("gates_passed")
          and (
            v.get("stage")
            or infer_model_stage(str(v.get("version_id") or ""), str(v.get("onnx_path") or ""), v.get("metrics"))
          ) == "stage1"
        ),
        None,
      )
      if green is None:
        raise RuntimeError("No stage1 model version with gates_passed=True available to hot-push")
      version_id = green["version_id"]
    return fn(db, cfg, str(version_id))

  def _rollback(_payload: dict[str, Any]) -> Any:
    fn = _resolve_callable("flywheel.teacher_trainer", ("rollback_model",))
    return fn(db, cfg)

  def _check_bluepilot(_payload: dict[str, Any]) -> Any:
    fn = _resolve_callable("flywheel.bluepilot_sync", ("run_bluepilot_sync", "sync_bluepilot", "check_upstream"))
    return fn(db, cfg)

  def _refresh_osm(_payload: dict[str, Any]) -> Any:
    fn = _resolve_callable("flywheel.osm_refresh", ("run_osm_refresh", "refresh_osm"))
    return fn(db, cfg)

  return {
    "run-teacher": _run_teacher,
    "retrain": _retrain,
    "hot-push": _hot_push,
    "rollback": _rollback,
    "check-bluepilot": _check_bluepilot,
    "refresh-osm": _refresh_osm,
  }


class BackgroundJobManager:
  """Serialized daemon worker queue for 1-click Control Center background actions."""

  def __init__(self, handlers: dict[str, Callable[[dict[str, Any]], Any]], *, max_history: int = 50) -> None:
    self._handlers = dict(handlers)
    self._max_history = max(10, int(max_history))
    self._lock = threading.Lock()
    self._jobs: dict[str, dict[str, Any]] = {}
    self._order: list[str] = []
    self._queue: queue.Queue[str | None] = queue.Queue()
    self._stop_event = threading.Event()
    self._thread: threading.Thread | None = None

  def start(self) -> None:
    with self._lock:
      if self._thread is not None and self._thread.is_alive():
        return
      self._stop_event.clear()
      self._thread = threading.Thread(target=self._worker_loop, name="flywheel_job_worker", daemon=True)
      self._thread.start()

  def stop(self, timeout_s: float = 3.0) -> None:
    self._stop_event.set()
    self._queue.put(None)
    thread = self._thread
    if thread is not None and thread.is_alive():
      thread.join(timeout=timeout_s)
    self._thread = None

  def submit(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if action not in self._handlers:
      raise KeyError(f"Unknown action: {action}")
    req_payload = dict(payload or {})
    job_id = f"{action}-{uuid.uuid4().hex[:8]}"
    record: dict[str, Any] = {
      "job_id": job_id,
      "action": action,
      "payload": req_payload,
      "status": "queued",
      "created_at": utc_now_iso(),
      "started_at": None,
      "finished_at": None,
      "duration_s": None,
      "result": None,
      "error": None,
    }
    with self._lock:
      self._jobs[job_id] = record
      self._order.insert(0, job_id)
      while len(self._order) > self._max_history:
        stale_id = self._order.pop()
        self._jobs.pop(stale_id, None)
    self._queue.put(job_id)
    return dict(record)

  def get_job(self, job_id: str) -> dict[str, Any] | None:
    with self._lock:
      rec = self._jobs.get(job_id)
      return dict(rec) if rec is not None else None

  def list_jobs(self, *, limit: int = 20) -> list[dict[str, Any]]:
    with self._lock:
      ids = self._order[:max(1, int(limit))]
      return [dict(self._jobs[jid]) for jid in ids if jid in self._jobs]

  def wait_for_idle(self, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while time.monotonic() < deadline:
      with self._lock:
        busy = any(j["status"] in ("queued", "running") for j in self._jobs.values())
      if not busy:
        return True
      time.sleep(0.02)
    return False

  def _worker_loop(self) -> None:
    while not self._stop_event.is_set():
      try:
        job_id = self._queue.get(timeout=0.1)
      except queue.Empty:
        continue
      if job_id is None:
        self._queue.task_done()
        break

      with self._lock:
        rec = self._jobs.get(job_id)
        if rec is None:
          self._queue.task_done()
          continue
        rec["status"] = "running"
        rec["started_at"] = utc_now_iso()
        action = rec["action"]
        payload = dict(rec["payload"])

      t0 = time.monotonic()
      handler = self._handlers[action]
      try:
        result = handler(payload)
        elapsed = round(time.monotonic() - t0, 3)
        with self._lock:
          if job_id in self._jobs:
            self._jobs[job_id]["status"] = "succeeded"
            self._jobs[job_id]["finished_at"] = utc_now_iso()
            self._jobs[job_id]["duration_s"] = elapsed
            self._jobs[job_id]["result"] = _json_safe(result)
      except Exception as exc:
        elapsed = round(time.monotonic() - t0, 3)
        with self._lock:
          if job_id in self._jobs:
            self._jobs[job_id]["status"] = "failed"
            self._jobs[job_id]["finished_at"] = utc_now_iso()
            self._jobs[job_id]["duration_s"] = elapsed
            self._jobs[job_id]["error"] = f"{type(exc).__name__}: {exc}"
      finally:
        self._queue.task_done()


def _json_safe(value: Any) -> Any:
  if value is None or isinstance(value, (bool, int, float, str)):
    return value
  if isinstance(value, Path):
    return str(value)
  if isinstance(value, dict):
    return {str(k): _json_safe(v) for k, v in value.items()}
  if isinstance(value, (list, tuple, set)):
    return [_json_safe(v) for v in value]
  if hasattr(value, "to_dict") and callable(value.to_dict):
    return _json_safe(value.to_dict())
  if is_dataclass(value) and not isinstance(value, type):
    return {f: _json_safe(getattr(value, f)) for f in value.__dataclass_fields__}
  return str(value)


def resolve_media_path(
  clip_ref: str,
  db: FlywheelDB,
  cfg: FlywheelConfig,
) -> Path | None:
  """Safely resolve a `/media/<clip>` identifier or filename under Flywheel directories.

  Blocks any path-traversal attempts outside configured hot-SSD roots.
  """
  if not clip_ref or "\x00" in clip_ref:
    return None

  allowed_roots = [
    cfg.mined_dir.resolve(),
    cfg.dataset_dir.resolve(),
    cfg.inbox_dir.resolve(),
    cfg.hot_root.resolve(),
  ]

  def _is_allowed(candidate: Path) -> Path | None:
    try:
      resolved = candidate.resolve()
    except OSError:
      return None
    if not resolved.is_file():
      return None
    if resolved.suffix.lower() not in ALLOWED_MEDIA_EXTS:
      return None
    for root in allowed_roots:
      try:
        if resolved.is_relative_to(root):
          return resolved
      except ValueError:
        continue
    return None

  # 1. Exact DB lookup by review item_id or mined clip_id
  item = db.get_review_item(clip_ref)
  if item and item.get("image_path"):
    hit = _is_allowed(Path(item["image_path"]))
    if hit is not None:
      return hit

  clip = db.get_mined_clip(clip_ref)
  if clip and clip.get("image_path"):
    hit = _is_allowed(Path(clip["image_path"]))
    if hit is not None:
      return hit

  # 2. Direct relative path under mined_dir / dataset_dir / hot_root (reject traversal)
  cleaned = unquote(clip_ref).lstrip("/\\")
  if ".." in Path(cleaned).parts:
    return None
  for base in (cfg.mined_dir, cfg.dataset_dir, cfg.hot_root):
    hit = _is_allowed(base / cleaned)
    if hit is not None:
      return hit
  return None


CONTROL_CENTER_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Maverick Flywheel Control Center</title>
<style>
:root{
  --bg:#090d12;--panel:#121821;--panel2:#18212d;--border:#263244;
  --text:#e6edf3;--muted:#8b9bb0;--accent:#38bdf8;--green:#22c55e;
  --amber:#f59e0b;--red:#ef4444;--purple:#a78bfa;--teal:#14b8a6;
}
*{box-sizing:border-box;margin:0;padding:0}
body{
  background:var(--bg);color:var(--text);font-size:14px;line-height:1.4;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
}
.shell{max-width:1280px;margin:0 auto;padding:14px;display:grid;gap:12px}
.topbar{
  display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;
  background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:12px 16px;
}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:17px}
.brand small{color:var(--muted);font-weight:500;font-size:12px}
.status-row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.tabs{display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid var(--border);padding-bottom:8px}
.tab-btn{
  background:var(--panel);color:var(--muted);border:1px solid var(--border);
  border-radius:9px;padding:8px 14px;font-weight:600;cursor:pointer;font-size:13px;
}
.tab-btn.active{background:#12263a;color:#e0f2fe;border-color:var(--accent)}
.tab-panel{display:none;gap:12px}
.tab-panel.active{display:grid}
.grid2{display:grid;grid-template-columns:1fr;gap:12px}
@media(min-width:900px){.grid2{grid-template-columns:1.45fr 1fr}}
.grid-eq{display:grid;grid-template-columns:1fr;gap:12px}
@media(min-width:860px){.grid-eq{grid-template-columns:1fr 1fr}}
.card{
  background:var(--panel);border:1px solid var(--border);border-radius:12px;
  padding:14px;display:grid;gap:10px;align-content:start;
}
.card-h{
  display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;
  font-size:12px;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);font-weight:700;
}
.pill{
  display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:999px;
  font-size:11px;font-weight:700;letter-spacing:.35px;border:1px solid var(--border);
  background:var(--panel2);color:var(--text);
}
.p-ok{background:#052e16;color:#86efac;border-color:#15803d}
.p-warn{background:#451a03;color:#fcd34d;border-color:#b45309}
.p-bad{background:#450a0a;color:#fca5a5;border-color:#b91c1c}
.p-info{background:#0c2d48;color:#7dd3fc;border-color:#0284c7}
.p-purple{background:#2e1065;color:#ddd6fe;border-color:#7c3aed}
.btn{
  background:var(--panel2);color:var(--text);border:1px solid var(--border);
  border-radius:8px;padding:7px 12px;font-size:13px;font-weight:600;cursor:pointer;
}
.btn:hover{border-color:var(--accent)}
.btn:disabled{opacity:.45;cursor:not-allowed}
.btn-ok{background:#052e16;border-color:#16a34a;color:#bbf7d0}
.btn-bad{background:#450a0a;border-color:#dc2626;color:#fecaca}
.btn-warn{background:#451a03;border-color:#d97706;color:#fde68a}
.btn-accent{background:#0c2d48;border-color:#0284c7;color:#e0f2fe}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.canvas-wrap{
  position:relative;background:#040608;border:1px solid var(--border);border-radius:10px;
  min-height:320px;display:flex;align-items:center;justify-content:center;overflow:hidden;
}
canvas{max-width:100%;height:auto;display:block}
.empty-msg{color:var(--muted);padding:24px;text-align:center}
.kbd-bar{display:flex;flex-wrap:wrap;gap:8px;font-size:12px;color:var(--muted)}
kbd{
  background:var(--panel2);border:1px solid var(--border);border-radius:5px;
  padding:1px 6px;color:var(--text);font-family:monospace;font-size:12px;
}
.kv-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}
.kv{background:var(--panel2);border:1px solid var(--border);border-radius:9px;padding:9px 10px}
.kv .k{font-size:11px;color:var(--muted);text-transform:uppercase}
.kv .v{font-size:18px;font-weight:700;margin-top:2px;font-variant-numeric:tabular-nums}
.bar-track{height:10px;background:#070a0f;border:1px solid var(--border);border-radius:999px;overflow:hidden}
.bar-fill{height:100%;border-radius:999px;background:linear-gradient(90deg,var(--teal),var(--accent))}
.code-box{
  background:#06090e;border:1px solid var(--border);border-radius:8px;padding:10px;
  font-family:Consolas,monospace;font-size:12px;color:#7dd3fc;overflow-x:auto;white-space:pre-wrap;
}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 6px;border-bottom:1px solid var(--border)}
th{color:var(--muted);text-transform:uppercase;font-size:11px}
.banner-safe{
  background:#1c1917;border:1px solid #b45309;color:#fde68a;border-radius:9px;
  padding:8px 12px;font-size:12px;font-weight:600;
}
.fleet-bar{
  display:grid;grid-template-columns:1fr;gap:10px;
  background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:10px 14px;
}
@media(min-width:860px){.fleet-bar{grid-template-columns:1fr 1fr auto;align-items:center}}
.fleet-node{display:grid;gap:4px;background:var(--panel2);border:1px solid var(--border);border-radius:9px;padding:8px 10px}
.fleet-top{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px;font-weight:700}
.url-badges{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.url-badge{
  background:#0c1929;color:#7dd3fc;border:1px solid #1e3a5f;border-radius:999px;
  padding:4px 9px;font-size:11px;font-family:Consolas,monospace;cursor:pointer;font-weight:600;
}
.url-badge:hover{border-color:var(--accent);color:#e0f2fe}
.toast{
  position:fixed;right:16px;bottom:16px;background:#0c2d48;color:#e0f2fe;
  border:1px solid var(--accent);border-radius:9px;padding:8px 14px;font-size:13px;
  display:none;z-index:20;
}
.muted{color:var(--muted)}
</style>
</head>
<body>
<div class="shell">
  <div class="topbar">
    <div class="brand">
      <span>Maverick Flywheel Control Center</span>
      <small>nr200:8095 · Dual-GPU v2 · Zero-CDN Offline UI</small>
    </div>
    <div class="status-row">
      <span id="hdrPending" class="pill p-info">Pending: --</span>
      <span id="hdrModel" class="pill">Model: --</span>
      <span id="hdrVolt" class="pill">12V: --</span>
      <span id="hdrGpu" class="pill">RTX 5080: --</span>
    </div>
  </div>

  <!-- DUAL-GPU FLEET STATUS & ACCESS URL QUICK-COPY BAR -->
  <div class="fleet-bar" id="fleetBar">
    <div class="fleet-node">
      <div class="fleet-top">
        <span>nr200 RTX 4060 Teacher</span>
        <span id="fleet4060Pill" class="pill">OFFLINE</span>
      </div>
      <div id="fleet4060Meta" class="muted" style="font-size:11px">Waiting for nr200-rtx4060-teacher heartbeat…</div>
    </div>
    <div class="fleet-node">
      <div class="fleet-top">
        <span>PC RTX 5080 Trainer</span>
        <span id="fleet5080Pill" class="pill">OFFLINE</span>
      </div>
      <div id="fleet5080Meta" class="muted" style="font-size:11px">Waiting for pc-rtx5080-trainer heartbeat…</div>
      <div class="bar-track" style="height:6px"><div id="fleet5080Bar" class="bar-fill" style="width:0%"></div></div>
    </div>
    <div class="url-badges" title="Click any badge to copy Control Center URL">
      <button class="url-badge" data-copy-host="192.168.86.58:8095" type="button">192.168.86.58:8095</button>
      <button class="url-badge" data-copy-host="nr200.local:8095" type="button">nr200.local:8095</button>
      <button class="url-badge" data-copy-host="100.73.208.174:8095" type="button">100.73.208.174:8095</button>
    </div>
  </div>

  <!-- STRICT 6-GATE 100-MILE SHADOW-TO-ACTIVE GRADUATION BANNER -->
  <div class="card" id="gradCard" style="padding:10px 14px;gap:8px">
    <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px">
      <div style="display:flex;align-items:center;gap:8px">
        <span style="font-size:12px;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);font-weight:700">Shadow-to-Active 6-Gate Release Gate</span>
        <span id="gradStatusPill" class="pill p-warn">SHADOW REQUIRED</span>
        <span id="gateBaselinePill" class="pill p-info" style="display:none">Baseline: --</span>
      </div>
      <div class="status-row">
        <span id="gateMilesPill" class="pill">Miles: 0 / 100</span>
        <span id="gateRtPill" class="pill">RT Lag: --</span>
        <span id="gateSafetyPill" class="pill">Safety/WD: 0</span>
        <span id="gatePhantomPill" class="pill">Phantom/Queue: --</span>
        <span id="gateRecallPill" class="pill">WA Recall: --</span>
        <span id="gateHilPill" class="pill">HIL Soak: --</span>
      </div>
    </div>
    <div class="bar-track" style="height:8px"><div id="gradMilesBar" class="bar-fill" style="width:0%"></div></div>
    <div id="gradBlockers" class="muted" style="font-size:12px">Checking 6 strict release gates…</div>
  </div>

  <div class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="review" type="button">1. Review Queue</button>
    <button class="tab-btn" data-tab="models" type="button">2. Models &amp; Replay Gates</button>
    <button class="tab-btn" data-tab="sync" type="button">3. BluePilot &amp; OSM Sync</button>
    <button class="tab-btn" data-tab="health" type="button">4. Maverick Health</button>
  </div>

  <!-- TAB 1: REVIEW QUEUE -->
  <section id="tab-review" class="tab-panel active">
    <div class="grid2">
      <div class="card">
        <div class="card-h">
          <span>WA Hard-Case Review Canvas</span>
          <span id="revMeta" class="muted">Loading queue…</span>
        </div>
        <div class="canvas-wrap">
          <canvas id="reviewCanvas" width="960" height="540"></canvas>
          <div id="revEmpty" class="empty-msg" style="display:none">Queue clear! No pending hard-case frames.</div>
        </div>
        <div class="toolbar">
          <button id="btnApprove" class="btn btn-ok" type="button">Approve [A]</button>
          <button id="btnReject" class="btn btn-bad" type="button">Reject [R]</button>
          <button id="btnHardNeg" class="btn btn-warn" type="button">Hard Negative [N]</button>
          <button id="btnStopAhead" class="btn btn-accent" type="button">Tag STOP AHEAD [S]</button>
          <button id="btnDropCars" class="btn" type="button">Drop Cars [C]</button>
          <button id="btnUndo" class="btn" type="button" disabled>Undo [Z]</button>
          <button id="btnPrev" class="btn" type="button">&larr; Prev</button>
          <button id="btnNext" class="btn" type="button">Next &rarr;</button>
        </div>
        <div class="kbd-bar">
          <span><kbd>A</kbd> Approve</span>
          <span><kbd>R</kbd> Reject</span>
          <span><kbd>N</kbd> Hard Negative (empty boxes)</span>
          <span><kbd>S</kbd> Relabel <code>stop_ahead_w3_1</code></span>
          <span><kbd>C</kbd> Drop car boxes</span>
          <span><kbd>Z</kbd> Undo last decision</span>
          <span><kbd>&larr;</kbd>/<kbd>&rarr;</kbd> Navigate</span>
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <span>Queue Progress &amp; Proposed Boxes</span>
          <span id="revReasonPill" class="pill p-purple">--</span>
        </div>
        <div class="kv-row">
          <div class="kv"><div class="k">Pending</div><div id="cntPending" class="v">0</div></div>
          <div class="kv"><div class="k">Approved</div><div id="cntApproved" class="v">0</div></div>
          <div class="kv"><div class="k">Hard Neg</div><div id="cntHardNeg" class="v">0</div></div>
          <div class="kv"><div class="k">Rejected</div><div id="cntRejected" class="v">0</div></div>
        </div>
        <div class="card-h" style="margin-top:4px"><span>Teacher Proposals</span></div>
        <table>
          <thead><tr><th>Class</th><th>Conf</th><th>Box</th><th>Edit</th></tr></thead>
          <tbody id="boxTable"><tr><td colspan="4" class="muted">No item loaded</td></tr></tbody>
        </table>
        <div class="card-h" style="margin-top:4px"><span>Clip Metadata</span></div>
        <div id="clipMetaBox" class="code-box">{}</div>
      </div>
    </div>
  </section>

  <!-- TAB 2: MODELS & REPLAY GATES -->
  <section id="tab-models" class="tab-panel">
    <div class="card">
      <div class="card-h">
        <span>1-Click Train Now on RTX 5080 (Outbound Poll &amp; Night Owl 00:30–06:30 PT)</span>
        <span id="trainQueuePill" class="pill p-info">Queue: 0</span>
      </div>
      <div class="toolbar">
        <button class="btn btn-ok" data-train-task="stage1" type="button">Stage-1 YOLO11n</button>
        <button class="btn btn-accent" data-train-task="stage2_tl" type="button">Stage-2 Turn Arrows</button>
        <button class="btn btn-accent" data-train-task="stage2_sl" type="button">Stage-2 Speed Limits</button>
        <button class="btn btn-warn" data-train-task="all" type="button">Train All</button>
        <button id="refreshTrainJobsBtn" class="btn" type="button">Refresh Fleet</button>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th>Job ID</th><th>Task</th><th>Status</th><th>Worker</th>
              <th>Progress</th><th>Stage</th><th>Metrics / Error</th>
            </tr>
          </thead>
          <tbody id="trainJobsBody"><tr><td colspan="7" class="muted">No RTX 5080 training jobs queued yet</td></tr></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-h">
        <span>Student Fine-Tuning &amp; Device Promotion</span>
        <span id="retrainReadyPill" class="pill">Dataset: --</span>
      </div>
      <div class="toolbar">
        <button class="btn btn-accent" data-action="run-teacher" type="button">Run Teacher Pass</button>
        <button class="btn btn-ok" data-action="retrain" type="button">Retrain Student (192x384)</button>
        <button class="btn btn-warn" data-action="hot-push" type="button">Hot-Push Latest Green</button>
        <button class="btn btn-bad" data-action="rollback" type="button">Rollback Device Model</button>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr>
              <th>Version</th><th>Created</th><th>SHA256</th>
              <th>mAP50</th><th>Recall</th><th>FP / 100mi</th>
              <th>4-Gate Status</th><th>State</th><th>Action</th>
            </tr>
          </thead>
          <tbody id="modelsBody"><tr><td colspan="9" class="muted">No model versions recorded yet</td></tr></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-h"><span>Background Action Jobs</span><button id="refreshJobsBtn" class="btn" type="button">Refresh</button></div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>Job ID</th><th>Action</th><th>Status</th><th>Duration</th><th>Summary / Error</th></tr></thead>
          <tbody id="jobsBody"><tr><td colspan="5" class="muted">No background jobs dispatched yet</td></tr></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3: BLUEPILOT & OSM SYNC -->
  <section id="tab-sync" class="tab-panel">
    <div class="grid-eq">
      <div class="card">
        <div class="card-h">
          <span>Upstream BluePilot (bp-current) Sync</span>
          <button class="btn btn-accent" data-action="check-bluepilot" type="button">Check Upstream Now</button>
        </div>
        <div class="banner-safe">
          Human Approval Gate: Upstream BluePilot code is tested in an isolated worktree and NEVER auto-deployed to the truck.
        </div>
        <div class="kv-row">
          <div class="kv"><div class="k">Upstream Ref</div><div id="syncRef" class="v">--</div></div>
          <div class="kv"><div class="k">Test Branch</div><div id="syncBranch" class="v" style="font-size:14px">--</div></div>
        </div>
        <div class="toolbar" id="syncBadges">
          <span class="pill">Safety &amp; Unit Tests: --</span>
          <span class="pill">Hooks: --</span>
          <span class="pill">4-Gate Replay: --</span>
        </div>
        <div class="card-h">
          <span>Copy-Ready Safe Deploy Command</span>
          <button id="copyDeployBtn" class="btn" type="button">Copy</button>
        </div>
        <div id="deployCmdBox" class="code-box">--</div>
        <table>
          <thead><tr><th>Run</th><th>Ref / SHA</th><th>Checks</th><th>Status</th></tr></thead>
          <tbody id="syncBody"><tr><td colspan="4" class="muted">No sync runs yet</td></tr></tbody>
        </table>
      </div>

      <div class="card">
        <div class="card-h">
          <span>Monthly Washington OSM Index Refresh</span>
          <button class="btn btn-ok" data-action="refresh-osm" type="button">Refresh WA OSM</button>
        </div>
        <div class="kv-row">
          <div class="kv"><div class="k">WA Nodes</div><div id="osmNodes" class="v">--</div></div>
          <div class="kv"><div class="k">Query Latency</div><div id="osmMs" class="v">-- ms</div></div>
          <div class="kv"><div class="k">Device Sync</div><div id="osmPushed" class="v">--</div></div>
        </div>
        <table>
          <thead><tr><th>Run</th><th>Nodes</th><th>Latency</th><th>SHA256</th><th>Pushed</th><th>Status</th></tr></thead>
          <tbody id="osmBody"><tr><td colspan="6" class="muted">No OSM refresh runs yet</td></tr></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 4: MAVERICK HEALTH -->
  <section id="tab-health" class="tab-panel">
    <div class="card">
      <div class="card-h">
        <span>Maverick 12V Resting Voltage Trend (OBD Guard: 11.95V / Pull: 11.95V / Push: 12.00V)</span>
        <span id="voltMeta" class="muted">No samples yet</span>
      </div>
      <svg id="voltageSvg" viewBox="0 0 860 220" width="100%" height="220"
           style="background:#05080d;border:1px solid var(--border);border-radius:10px"></svg>
    </div>

    <div class="grid-eq">
      <div class="card">
        <div class="card-h"><span>Fleet Mileage &amp; Storage</span></div>
        <div class="kv-row">
          <div class="kv"><div class="k">Synced Miles</div><div id="hMiles" class="v">0.0</div></div>
          <div class="kv"><div class="k">Segments</div><div id="hSegs" class="v">0</div></div>
          <div class="kv"><div class="k">Hard Cases</div><div id="hCases" class="v">0</div></div>
          <div class="kv"><div class="k">Archived / Pruned</div><div id="hArch" class="v">0 / 0</div></div>
        </div>
        <div>
          <div class="card-h"><span id="hotDiskLbl">Hot Storage (F:\MaverickPilot / Y:\MaverickPilot)</span><span id="hotDiskVal">--</span></div>
          <div class="bar-track" style="margin-top:4px"><div id="hotDiskBar" class="bar-fill" style="width:0%"></div></div>
        </div>
        <div>
          <div class="card-h"><span id="coldDiskLbl">Cold Archive (E:\MaverickPilot\routes / Z:\MaverickPilot\routes)</span><span id="coldDiskVal">--</span></div>
          <div class="bar-track" style="margin-top:4px"><div id="coldDiskBar" class="bar-fill" style="width:0%"></div></div>
        </div>
      </div>

      <div class="card">
        <div class="card-h">
          <span>GPU Guard &amp; Night Owl Schedule (gpu_work.lock / Doomsday Miner)</span>
          <span id="gpuWindowPill" class="pill">--</span>
        </div>
        <div class="kv-row">
          <div class="kv"><div class="k">GPU Status</div><div id="gpuAvail" class="v">--</div></div>
          <div class="kv"><div class="k">Lock Active</div><div id="gpuLock" class="v">--</div></div>
          <div class="kv"><div class="k">Miner Guard</div><div id="gpuMiner" class="v">--</div></div>
        </div>
        <div id="gpuDetailsBox" class="code-box">{}</div>
      </div>
    </div>
  </section>
</div>
<div id="toast" class="toast"></div>
<script>
(function(){
  const CLASS_COLORS = {
    stop_sign: "#ef4444",
    stop_ahead_w3_1: "#f59e0b",
    traffic_light_red: "#f43f5e",
    traffic_light_yellow: "#eab308",
    traffic_light_green: "#22c55e",
    traffic_light_left: "#06b6d4",
    speed_limit_sign: "#e2e8f0",
    vehicle_rear: "#94a3b8"
  };

  let activeTab = "review";
  let reviewOffset = 0;
  let currentItem = null;
  let currentMediaUrl = null;
  let workingBoxes = [];
  let waClasses = Object.keys(CLASS_COLORS);
  let currentTotalPending = 0;
  let toastTimer = null;
  const undoStack = [];

  function syncUndoButton(){
    const btn = document.getElementById("btnUndo");
    if (btn) btn.disabled = undoStack.length === 0;
  }

  function showToast(msg){
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.style.display = "block";
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.style.display = "none"; }, 2600);
  }

  function esc(s){
    return String(s ?? "").replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  }

  async function api(path, opts){
    const res = await fetch(path, Object.assign({cache: "no-store"}, opts || {}));
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || ("HTTP " + res.status));
    return data;
  }

  // Tab switching
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.onclick = () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + activeTab));
      refreshTab(activeTab);
    };
  });

  function drawReviewCanvas(mediaUrl, boxes){
    const canvas = document.getElementById("reviewCanvas");
    const ctx = canvas.getContext("2d");
    const empty = document.getElementById("revEmpty");
    if (!mediaUrl) {
      canvas.style.display = "none";
      empty.style.display = "block";
      return;
    }
    canvas.style.display = "block";
    empty.style.display = "none";
    const img = new Image();
    img.onload = () => {
      canvas.width = img.naturalWidth || 960;
      canvas.height = img.naturalHeight || 540;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      drawBoxes(ctx, canvas.width, canvas.height, boxes || []);
    };
    img.onerror = () => {
      ctx.fillStyle = "#0b1118";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "16px sans-serif";
      ctx.fillText("Image unavailable: " + mediaUrl, 24, 48);
      drawBoxes(ctx, canvas.width, canvas.height, boxes || []);
    };
    img.src = mediaUrl + (mediaUrl.includes("?") ? "&" : "?") + "t=" + Date.now();
  }

  function boxRectPx(b, w, h){
    let x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    if (Array.isArray(b.bbox_norm) && b.bbox_norm.length === 4) {
      x1 = b.bbox_norm[0] * w; y1 = b.bbox_norm[1] * h;
      x2 = b.bbox_norm[2] * w; y2 = b.bbox_norm[3] * h;
    } else if (Array.isArray(b.bbox_px) && b.bbox_px.length === 4) {
      [x1, y1, x2, y2] = b.bbox_px;
    } else if (Array.isArray(b.bbox) && b.bbox.length === 4) {
      const [a, c, d, e] = b.bbox;
      if (d <= 1.0 && e <= 1.0) { x1 = a * w; y1 = c * h; x2 = d * w; y2 = e * h; }
      else { x1 = a; y1 = c; x2 = d; y2 = e; }
    }
    return [x1, y1, x2, y2];
  }

  function drawBoxes(ctx, w, h, boxes){
    boxes.forEach(b => {
      const cls = b.cls || b.class || "object";
      const color = CLASS_COLORS[cls] || "#38bdf8";
      const [x1, y1, x2, y2] = boxRectPx(b, w, h);
      const bw = Math.max(2, x2 - x1), bh = Math.max(2, y2 - y1);
      if (b._dropped) {
        ctx.save();
        ctx.strokeStyle = "rgba(148,163,184,0.35)";
        ctx.lineWidth = Math.max(1, Math.round(w / 480));
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(x1, y1, bw, bh);
        ctx.restore();
        return;
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, Math.round(w / 320));
      ctx.strokeRect(x1, y1, bw, bh);
      const conf = typeof b.confidence === "number" ? " " + Math.round(b.confidence * 100) + "%" : "";
      const label = cls + conf;
      ctx.font = "bold 14px sans-serif";
      const tw = ctx.measureText(label).width + 10;
      const ty = Math.max(0, y1 - 20);
      ctx.fillStyle = color;
      ctx.fillRect(x1, ty, tw, 20);
      ctx.fillStyle = "#080c10";
      ctx.fillText(label, x1 + 5, ty + 14);
    });
  }

  function renderBoxTable(){
    const tbody = document.getElementById("boxTable");
    if (!workingBoxes.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="muted">No teacher boxes (candidate hard negative)</td></tr>';
      return;
    }
    tbody.innerHTML = workingBoxes.map((b, idx) => {
      const dropped = !!b._dropped;
      const opts = waClasses.map(c =>
        '<option value="' + esc(c) + '"' + (c === b.cls ? " selected" : "") + ">" + esc(c) + "</option>"
      ).join("");
      const conf = typeof b.confidence === "number" ? Math.round(b.confidence * 100) + "%" : "--";
      const coords = Array.isArray(b.bbox_norm)
        ? "[" + b.bbox_norm.map(v => Number(v).toFixed(2)).join(",") + "]"
        : JSON.stringify(b.bbox_px || []);
      const rowStyle = dropped ? ' style="opacity:0.42;text-decoration:line-through"' : "";
      const btnLabel = dropped ? "Restore" : "&times;";
      return "<tr" + rowStyle + "><td><select data-box-cls=\"" + idx + "\">" + opts + "</select></td><td>" +
        conf + "</td><td><code>" + esc(coords) + "</code></td><td>" +
        '<button class="btn" style="padding:2px 8px" data-box-toggle="' + idx + '" type="button">' + btnLabel + "</button></td></tr>";
    }).join("");
    tbody.querySelectorAll("select[data-box-cls]").forEach(sel => {
      sel.onchange = () => {
        const i = Number(sel.dataset.boxCls);
        if (workingBoxes[i]) {
          workingBoxes[i].cls = sel.value;
          workingBoxes[i].source = "human_relabel";
          drawReviewCanvas(currentMediaUrl, workingBoxes);
        }
      };
    });
    tbody.querySelectorAll("button[data-box-toggle]").forEach(btn => {
      btn.onclick = () => {
        const i = Number(btn.dataset.boxToggle);
        if (workingBoxes[i]) {
          workingBoxes[i]._dropped = !workingBoxes[i]._dropped;
          renderBoxTable();
          drawReviewCanvas(currentMediaUrl, workingBoxes);
        }
      };
    });
  }

  function dropAllCarBoxes(){
    if (!workingBoxes.length) return;
    let count = 0;
    workingBoxes.forEach(b => {
      if (b.cls === "vehicle_rear" && !b._dropped) {
        b._dropped = true;
        count++;
      }
    });
    renderBoxTable();
    drawReviewCanvas(currentMediaUrl, workingBoxes);
    showToast(count ? ("Dropped " + count + " vehicle_rear box(es)") : "No active vehicle_rear boxes");
  }

  function approveWorkingBoxes(){
    if (!currentItem) return;
    const activeBoxes = workingBoxes.filter(b => !b._dropped).map(b => {
      const copy = Object.assign({}, b);
      delete copy._dropped;
      return copy;
    });
    if (workingBoxes.length > 0 && activeBoxes.length === 0) {
      showToast("All boxes dropped — press [N] to save as Hard Negative");
      return;
    }
    decideCurrent({status: "approved", approved_boxes: activeBoxes});
  }

  document.getElementById("reviewCanvas").onclick = ev => {
    if (!workingBoxes.length) return;
    const canvas = ev.currentTarget;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const cx = (ev.clientX - rect.left) * (canvas.width / rect.width);
    const cy = (ev.clientY - rect.top) * (canvas.height / rect.height);
    let bestIdx = -1;
    let bestArea = Infinity;
    workingBoxes.forEach((b, idx) => {
      const [x1, y1, x2, y2] = boxRectPx(b, canvas.width, canvas.height);
      if (cx >= x1 && cx <= x2 && cy >= y1 && cy <= y2) {
        const area = Math.max(1, (x2 - x1) * (y2 - y1));
        if (area < bestArea) {
          bestArea = area;
          bestIdx = idx;
        }
      }
    });
    if (bestIdx >= 0) {
      workingBoxes[bestIdx]._dropped = !workingBoxes[bestIdx]._dropped;
      renderBoxTable();
      drawReviewCanvas(currentMediaUrl, workingBoxes);
    }
  };

  async function loadReview(){
    try {
      const data = await api("/api/review/next?offset=" + reviewOffset);
      const c = data.counts || {};
      currentTotalPending = c.pending || 0;
      document.getElementById("hdrPending").textContent = "Pending: " + currentTotalPending;
      document.getElementById("cntPending").textContent = c.pending || 0;
      document.getElementById("cntApproved").textContent = c.approved || 0;
      document.getElementById("cntHardNeg").textContent = c.hard_negative || 0;
      document.getElementById("cntRejected").textContent = c.rejected || 0;

      currentItem = data.item;
      currentMediaUrl = data.media_url || null;
      if (Array.isArray(data.wa_mutcd_classes) && data.wa_mutcd_classes.length) {
        waClasses = data.wa_mutcd_classes.slice();
      }
      if (!currentItem) {
        workingBoxes = [];
        document.getElementById("revMeta").textContent = "0 pending";
        document.getElementById("revReasonPill").textContent = "CLEAR";
        document.getElementById("boxTable").innerHTML = '<tr><td colspan="4" class="muted">No pending frames</td></tr>';
        document.getElementById("clipMetaBox").textContent = "{}";
        drawReviewCanvas(null, []);
        return;
      }
      document.getElementById("revMeta").textContent =
        "Item " + (reviewOffset + 1) + " / " + Math.max(1, currentTotalPending) + " · " + currentItem.item_id;
      document.getElementById("revReasonPill").textContent = currentItem.reason || "hard_case";
      workingBoxes = (currentItem.proposed_boxes || []).map(b => Object.assign({}, b, {_dropped: false}));
      renderBoxTable();
      document.getElementById("clipMetaBox").textContent = JSON.stringify(data.clip_meta || {}, null, 2);
      drawReviewCanvas(currentMediaUrl, workingBoxes);
    } catch (err) {
      showToast("Review load failed: " + err.message);
    }
  }

  async function decideCurrent(payload){
    if (!currentItem) return;
    const itemId = currentItem.item_id;
    try {
      await api("/api/review/" + encodeURIComponent(itemId) + "/decide", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload)
      });
      undoStack.push(itemId);
      if (undoStack.length > 50) undoStack.shift();
      syncUndoButton();
      if (reviewOffset > 0 && reviewOffset >= currentTotalPending - 1) {
        reviewOffset = Math.max(0, currentTotalPending - 2);
      }
      showToast("Saved " + payload.status + (payload.relabel_class ? " (" + payload.relabel_class + ")" : ""));
      await loadReview();
      loadHealth();
    } catch (err) {
      showToast("Decision error: " + err.message);
    }
  }

  async function undoLastDecision(){
    if (!undoStack.length) return;
    const itemId = undoStack.pop();
    syncUndoButton();
    try {
      await api("/api/review/" + encodeURIComponent(itemId) + "/undo", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({})
      });
      reviewOffset = 0;
      showToast("Undid review for " + itemId);
      await loadReview();
      loadHealth();
    } catch (err) {
      showToast("Undo error: " + err.message);
    }
  }

  document.getElementById("btnApprove").onclick = () => approveWorkingBoxes();
  document.getElementById("btnReject").onclick = () => decideCurrent({status: "rejected"});
  document.getElementById("btnHardNeg").onclick = () => decideCurrent({status: "hard_negative", approved_boxes: []});
  document.getElementById("btnStopAhead").onclick = () => decideCurrent({status: "approved", relabel_class: "stop_ahead_w3_1"});
  document.getElementById("btnDropCars").onclick = () => dropAllCarBoxes();
  document.getElementById("btnUndo").onclick = () => undoLastDecision();
  document.getElementById("btnPrev").onclick = () => {
    reviewOffset = Math.max(0, reviewOffset - 1);
    loadReview();
  };
  document.getElementById("btnNext").onclick = () => {
    if (reviewOffset + 1 < currentTotalPending) reviewOffset += 1;
    loadReview();
  };

  document.addEventListener("keydown", ev => {
    if (activeTab !== "review") return;
    if (ev.target && ["INPUT", "TEXTAREA", "SELECT"].includes(ev.target.tagName)) return;
    const k = ev.key.toLowerCase();
    if (k === "a") { ev.preventDefault(); approveWorkingBoxes(); }
    else if (k === "r") { ev.preventDefault(); decideCurrent({status: "rejected"}); }
    else if (k === "n") { ev.preventDefault(); decideCurrent({status: "hard_negative", approved_boxes: []}); }
    else if (k === "s") { ev.preventDefault(); decideCurrent({status: "approved", relabel_class: "stop_ahead_w3_1"}); }
    else if (k === "c") { ev.preventDefault(); dropAllCarBoxes(); }
    else if (k === "z") { ev.preventDefault(); undoLastDecision(); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); reviewOffset = Math.max(0, reviewOffset - 1); loadReview(); }
    else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      if (reviewOffset + 1 < currentTotalPending) reviewOffset += 1;
      loadReview();
    }
  });

  const CONFIRM_ACTIONS = {
    "hot-push": "Hot-push this green ONNX model to Jared's comma four now?",
    "rollback": "Rollback the ONNX model on Jared's comma four to the previous known-good version?"
  };

  async function dispatchAction(action, body){
    if (CONFIRM_ACTIONS[action]) {
      const target = body && body.version_id ? (" (" + body.version_id + ")") : "";
      if (!window.confirm(CONFIRM_ACTIONS[action] + target)) return;
    }
    try {
      const res = await api("/api/actions/" + action, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body || {})
      });
      showToast("Queued " + action + " (" + res.job_id + ")");
      await loadModels();
      await loadSync();
    } catch (err) {
      showToast("Action failed: " + err.message);
    }
  }

  document.querySelectorAll("[data-action]").forEach(btn => {
    btn.onclick = () => dispatchAction(btn.dataset.action, {});
  });
  document.getElementById("refreshJobsBtn").onclick = () => loadModels();

  async function enqueueTrainJob(task){
    try {
      const res = await api("/api/train/jobs", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({task: task, requested_by: "ui", force_now: true})
      });
      showToast("Queued RTX 5080 job: " + task + " (" + res.job_id + ")");
      await loadFleetAndTrainJobs();
    } catch (err) {
      showToast("Train queue error: " + err.message);
    }
  }

  document.querySelectorAll("[data-train-task]").forEach(btn => {
    btn.onclick = () => enqueueTrainJob(btn.dataset.trainTask);
  });
  document.getElementById("refreshTrainJobsBtn").onclick = () => loadFleetAndTrainJobs();

  document.querySelectorAll("[data-copy-host]").forEach(btn => {
    btn.onclick = async () => {
      const url = window.location.protocol + "//" + btn.dataset.copyHost;
      try {
        await navigator.clipboard.writeText(url);
        showToast("Copied " + url);
      } catch (_e) {
        showToast("URL: " + url);
      }
    };
  });

  function renderFleetBar(workers, trainJobs){
    const list = workers || [];
    const w4060 = list.find(w => (w.worker_id || "").includes("4060") || (w.worker_id || "").includes("teacher"));
    const w5080 = list.find(w => (w.worker_id || "").includes("5080") || (w.worker_id || "").includes("trainer"));

    const p4 = document.getElementById("fleet4060Pill");
    const m4 = document.getElementById("fleet4060Meta");
    if (w4060) {
      const on = Boolean(w4060.online);
      p4.textContent = on ? String(w4060.status || "ONLINE").toUpperCase() : "OFFLINE";
      p4.className = "pill " + (on ? (w4060.status === "error" ? "p-bad" : "p-ok") : "p-warn");
      const age = w4060.age_s != null ? Math.round(w4060.age_s) + "s ago" : w4060.last_seen_at;
      m4.textContent = (w4060.gpu_name || "RTX 4060") + " · " + (w4060.hostname || "nr200") + " · seen " + age;
    } else {
      p4.textContent = "OFFLINE";
      p4.className = "pill";
      m4.textContent = "No nr200-rtx4060-teacher heartbeat yet";
    }

    const p5 = document.getElementById("fleet5080Pill");
    const m5 = document.getElementById("fleet5080Meta");
    const b5 = document.getElementById("fleet5080Bar");
    const gHdr = document.getElementById("hdrGpu");
    const activeJob = (trainJobs || []).find(j => j.status === "running");
    if (w5080) {
      const on = Boolean(w5080.online);
      const stUpper = String(w5080.status || "ONLINE").toUpperCase();
      p5.textContent = on ? stUpper : "OFFLINE";
      p5.className = "pill " + (on ? (w5080.status === "error" ? "p-bad" : (w5080.status === "deferred" ? "p-warn" : "p-ok")) : "p-warn");
      const age = w5080.age_s != null ? Math.round(w5080.age_s) + "s ago" : w5080.last_seen_at;
      const pct = activeJob ? Number(activeJob.progress_pct || 0) : Number((w5080.meta || {}).progress_pct || 0);
      const stage = activeJob ? (" · " + activeJob.task + " (" + activeJob.stage_label + " " + Math.round(pct) + "%)") : "";
      m5.textContent = (w5080.gpu_name || "RTX 5080") + " · " + (w5080.hostname || "gaming-pc") + " · seen " + age + stage;
      b5.style.width = Math.max(0, Math.min(100, pct)) + "%";
      if (gHdr) {
        gHdr.textContent = "RTX 5080: " + (on ? stUpper : "OFFLINE");
        gHdr.className = "pill " + (on ? (w5080.status === "error" ? "p-bad" : (w5080.status === "deferred" ? "p-warn" : "p-ok")) : "p-warn");
      }
    } else {
      p5.textContent = "OFFLINE";
      p5.className = "pill";
      m5.textContent = "No pc-rtx5080-trainer heartbeat yet";
      b5.style.width = "0%";
      if (gHdr) {
        gHdr.textContent = "RTX 5080: OFFLINE";
        gHdr.className = "pill p-warn";
      }
    }
  }

  function renderTrainJobs(jobs){
    const list = jobs || [];
    const activeCnt = list.filter(j => j.status === "queued" || j.status === "running").length;
    document.getElementById("trainQueuePill").textContent = "Active / Queued: " + activeCnt;
    const tbody = document.getElementById("trainJobsBody");
    if (!list.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted">No RTX 5080 training jobs queued yet</td></tr>';
      return;
    }
    tbody.innerHTML = list.map(j => {
      const cls = j.status === "succeeded" ? "p-ok" : j.status === "failed" ? "p-bad" : (j.status === "running" ? "p-purple" : "p-info");
      const pct = Math.max(0, Math.min(100, Number(j.progress_pct || 0)));
      const detail = j.error ? esc(j.error) : esc(JSON.stringify(j.metrics || {}));
      return "<tr><td><code>" + esc(j.job_id) + "</code></td><td><strong>" + esc(j.task) + "</strong></td><td>" +
        '<span class="pill ' + cls + '">' + esc(j.status) + "</span></td><td>" + esc(j.worker_id || "--") + "</td><td>" +
        Math.round(pct) + '%<div class="bar-track" style="height:5px;margin-top:2px"><div class="bar-fill" style="width:' +
        pct + '%"></div></div></td><td>' + esc(j.stage_label || "--") + "</td><td>" + detail + "</td></tr>";
    }).join("");
  }

  async function loadFleetAndTrainJobs(){
    try {
      const [wData, jData] = await Promise.all([api("/api/workers"), api("/api/train/jobs")]);
      renderFleetBar(wData.workers, jData.jobs);
      renderTrainJobs(jData.jobs);
    } catch (_err) {
      // ignore transient poll errors
    }
  }

  function renderJobs(jobs){
    const tbody = document.getElementById("jobsBody");
    if (!jobs || !jobs.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">No background jobs dispatched yet</td></tr>';
      return;
    }
    tbody.innerHTML = jobs.map(j => {
      const cls = j.status === "succeeded" ? "p-ok" : j.status === "failed" ? "p-bad" : "p-info";
      const detail = j.error ? esc(j.error) : esc(JSON.stringify(j.result || {}));
      return "<tr><td><code>" + esc(j.job_id) + "</code></td><td>" + esc(j.action) + "</td><td>" +
        '<span class="pill ' + cls + '">' + esc(j.status) + "</span></td><td>" +
        (j.duration_s != null ? j.duration_s + "s" : "--") + "</td><td>" + detail + "</td></tr>";
    }).join("");
  }

  async function loadModels(){
    try {
      const data = await api("/api/models");
      const active = data.active_model;
      document.getElementById("hdrModel").textContent = "Model: " + (active ? active.version_id : "none");
      const usable = (data.review_counts.approved || 0) + (data.review_counts.hard_negative || 0);
      const pill = document.getElementById("retrainReadyPill");
      pill.textContent = "Approved Dataset: " + usable + " / " + data.min_approved_for_retrain;
      pill.className = "pill " + (data.ready_for_retrain ? "p-ok" : "p-warn");

      const tbody = document.getElementById("modelsBody");
      const versions = data.versions || [];
      if (!versions.length) {
        tbody.innerHTML = '<tr><td colspan="9" class="muted">No model versions recorded yet</td></tr>';
      } else {
        tbody.innerHTML = versions.map(v => {
          const m = v.metrics || {};
          const map50 = m.map50 != null ? Number(m.map50).toFixed(3) : "--";
          const rec = m.recall != null ? Number(m.recall).toFixed(3) : "--";
          const fp = m.fp_per_100mi != null ? Number(m.fp_per_100mi).toFixed(2) : "--";
          const gPill = v.gates_passed ? '<span class="pill p-ok">4/4 PASS</span>' : '<span class="pill p-bad">FAIL</span>';
          const stPill = v.active_on_device
            ? '<span class="pill p-ok">ACTIVE ON DEVICE</span>'
            : (v.promoted ? '<span class="pill p-info">PROMOTED</span>' : '<span class="pill">CANDIDATE</span>');
          const pushBtn = v.gates_passed
            ? '<button class="btn btn-warn" onclick="window._pushVer(\'' + esc(v.version_id) + '\')">Push</button>'
            : '<button class="btn" disabled title="Blocked: failed 4-gate replay">Blocked</button>';
          return "<tr><td><strong>" + esc(v.version_id) + "</strong></td><td>" + esc(v.created_at) + "</td><td><code>" +
            esc(String(v.sha256 || "").slice(0, 12)) + "</code></td><td>" + map50 + "</td><td>" + rec + "</td><td>" +
            fp + "</td><td>" + gPill + "</td><td>" + stPill + "</td><td>" + pushBtn + "</td></tr>";
        }).join("");
      }
      renderJobs(data.jobs);
    } catch (err) {
      showToast("Models load failed: " + err.message);
    }
  }
  window._pushVer = vid => dispatchAction("hot-push", {version_id: vid});

  async function loadSync(){
    try {
      const data = await api("/api/sync");
      const s = data.latest_sync;
      document.getElementById("syncRef").textContent = s ? s.upstream_ref : "Not checked";
      document.getElementById("syncBranch").textContent = s ? s.test_branch : "--";
      document.getElementById("deployCmdBox").textContent = data.safe_deploy_command || "--";
      if (s) {
        const testCnt = s.summary && s.summary.tests ? (s.summary.tests + " Tests: ") : "Safety & Unit Tests: ";
        document.getElementById("syncBadges").innerHTML =
          '<span class="pill ' + (s.tests_passed ? "p-ok" : "p-bad") + '">' + esc(testCnt) + (s.tests_passed ? "PASS" : "FAIL") + "</span>" +
          '<span class="pill ' + (s.hooks_ok ? "p-ok" : "p-bad") + '">Hooks: ' + (s.hooks_ok ? "OK" : "FAIL") + "</span>" +
          '<span class="pill ' + (s.gates_passed ? "p-ok" : "p-bad") + '">4-Gate Replay: ' + (s.gates_passed ? "PASS" : "FAIL") + "</span>";
      }
      const sBody = document.getElementById("syncBody");
      const sRuns = data.sync_runs || [];
      sBody.innerHTML = sRuns.length ? sRuns.map(r =>
        "<tr><td>" + esc(r.run_id) + "</td><td>" + esc(r.upstream_ref) + " <code>" + esc(String(r.upstream_sha).slice(0, 8)) +
        "</code></td><td>" + (r.tests_passed && r.hooks_ok && r.gates_passed ? '<span class="pill p-ok">ALL GREEN</span>' :
        '<span class="pill p-warn">CHECK</span>') + "</td><td>" + esc(r.status) + "</td></tr>"
      ).join("") : '<tr><td colspan="4" class="muted">No sync runs yet</td></tr>';

      const o = data.latest_osm;
      document.getElementById("osmNodes").textContent = o ? Number(o.node_count).toLocaleString() : "--";
      document.getElementById("osmMs").textContent = o ? Number(o.query_ms).toFixed(1) + " ms" : "-- ms";
      document.getElementById("osmPushed").textContent = o ? (o.pushed_to_device ? "PUSHED" : "STAGED") : "--";
      const oBody = document.getElementById("osmBody");
      const oRuns = data.osm_runs || [];
      oBody.innerHTML = oRuns.length ? oRuns.map(r =>
        "<tr><td>" + esc(r.run_id) + "</td><td>" + Number(r.node_count).toLocaleString() + "</td><td>" +
        Number(r.query_ms).toFixed(1) + " ms</td><td><code>" + esc(String(r.sha256).slice(0, 10)) + "</code></td><td>" +
        (r.pushed_to_device ? '<span class="pill p-ok">YES</span>' : '<span class="pill">NO</span>') + "</td><td>" +
        esc(r.status) + "</td></tr>"
      ).join("") : '<tr><td colspan="6" class="muted">No OSM refresh runs yet</td></tr>';
    } catch (err) {
      showToast("Sync load failed: " + err.message);
    }
  }

  document.getElementById("copyDeployBtn").onclick = async () => {
    const txt = document.getElementById("deployCmdBox").textContent;
    try {
      await navigator.clipboard.writeText(txt);
      showToast("Deploy command copied");
    } catch (_e) {
      showToast("Select and copy command manually");
    }
  };

  function renderVoltageSvg(series){
    const svg = document.getElementById("voltageSvg");
    const W = 860, H = 220, padL = 52, padR = 18, padT = 18, padB = 28;
    const minV = 11.8, maxV = 14.6;
    const yOf = v => padT + (1 - (Math.max(minV, Math.min(maxV, v)) - minV) / (maxV - minV)) * (H - padT - padB);
    let out = "";
    [11.8, 11.95, 12.0, 12.4, 13.0, 14.0].forEach(v => {
      const y = yOf(v).toFixed(1);
      const isFloor = (v === 11.95 || v === 12.0);
      const col = v === 11.95 ? "#f59e0b" : v === 12.0 ? "#22c55e" : "#1e293b";
      out += '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y +
        '" stroke="' + col + '" stroke-dasharray="' + (isFloor ? "5,4" : "2,4") + '" stroke-width="1"/>';
      if (v !== 12.0) {
        out += '<text x="6" y="' + (Number(y) + 4) + '" fill="#8b9bb0" font-size="11">' + v.toFixed(2) + "V</text>";
      }
    });
    if (!series || !series.length) {
      out += '<text x="430" y="112" text-anchor="middle" fill="#8b9bb0" font-size="14">No 12V readings logged yet</text>';
      svg.innerHTML = out;
      return;
    }
    const n = series.length;
    const xOf = i => padL + (n === 1 ? (W - padL - padR) / 2 : (i / (n - 1)) * (W - padL - padR));
    const pts = series.map((r, i) => xOf(i).toFixed(1) + "," + yOf(r.voltage_v).toFixed(1)).join(" ");
    out += '<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="' + pts + '"/>';
    series.forEach((r, i) => {
      const col = r.voltage_v < 12.35 ? "#ef4444" : r.voltage_v < 12.45 ? "#f59e0b" : "#22c55e";
      out += '<circle cx="' + xOf(i).toFixed(1) + '" cy="' + yOf(r.voltage_v).toFixed(1) + '" r="3.5" fill="' + col + '"/>';
    });
    svg.innerHTML = out;
  }

  async function loadHealth(){
    try {
      const data = await api("/api/health");
      const s = data.summary || {};
      const lv = s.latest_voltage;
      const vPill = document.getElementById("hdrVolt");
      if (lv) {
        vPill.textContent = "12V: " + lv.voltage_v.toFixed(2) + "V";
        vPill.className = "pill " + (lv.voltage_v >= 12.45 ? "p-ok" : lv.voltage_v >= 12.35 ? "p-warn" : "p-bad");
        document.getElementById("voltMeta").textContent =
          "Latest " + lv.voltage_v.toFixed(2) + "V (" + (lv.ignition ? "IGN ON" : "Resting") + ") · " + lv.ts;
      } else {
        vPill.textContent = "12V: --";
      }
      renderVoltageSvg(data.voltage_series || []);
      document.getElementById("hMiles").textContent = Number(s.total_miles || 0).toFixed(1);
      document.getElementById("hSegs").textContent = s.total_segments || 0;
      document.getElementById("hCases").textContent = s.total_hard_cases || 0;
      document.getElementById("hArch").textContent = (s.archived_segments || 0) + " / " + (s.pruned_segments || 0);

      const grad = s.shadow_graduation || {};
      const gGates = grad.gates || {};
      const rt = grad.rt_telemetry || {};
      const hil = grad.hil_soak || {};
      const gPill = document.getElementById("gradStatusPill");
      if (gPill) {
        gPill.textContent = grad.status_label || "SHADOW REQUIRED";
        gPill.className = "pill " + (grad.active_ready ? "p-ok" : "p-warn");

        const bPill = document.getElementById("gateBaselinePill");
        if (bPill) {
          const baseSha = String(grad.min_baseline_commit || "").trim();
          if (baseSha) {
            const exclSegs = Number(grad.pre_baseline_segments_excluded || 0);
            const exclMi = Number(grad.pre_baseline_miles_excluded || 0);
            bPill.textContent = "Baseline: " + baseSha.slice(0, 7) +
              (exclSegs > 0 ? (" (" + exclSegs + " pre-fix / " + exclMi.toFixed(1) + " mi excl.)") : "");
            bPill.style.display = "inline-flex";
          } else {
            bPill.style.display = "none";
          }
        }

        const mPill = document.getElementById("gateMilesPill");
        const legMi = Number(grad.legacy_non_anticipate_miles || 0);
        mPill.textContent = "Miles: " + Number(grad.real_wa_miles || 0).toFixed(1) + " / " + Number(grad.required_miles || 100).toFixed(0) + (legMi > 0 ? (" (+" + legMi.toFixed(1) + " legacy excl.)") : "");
        mPill.className = "pill " + (gGates.real_wa_miles ? "p-ok" : "p-warn");

        const rtPill = document.getElementById("gateRtPill");
        const rtTotal = (rt.selfdrived_lag_count || 0) + (rt.modeld_lag_count || 0) + (rt.controls_mismatch_count || 0) + (rt.process_not_running_count || 0);
        if ((grad.anticipate_segment_count || 0) === 0) {
          rtPill.textContent = "RT Lag: No Anticipate Segs";
          rtPill.className = "pill p-warn";
        } else {
          rtPill.textContent = "RT Faults: " + rtTotal;
          rtPill.className = "pill " + (gGates.rt_health_clean ? "p-ok" : "p-bad");
        }

        const sPill = document.getElementById("gateSafetyPill");
        const totalTrips = (grad.safety_invariant_trips || 0) + (grad.watchdog_drops || 0);
        sPill.textContent = "Safety/WD: " + totalTrips;
        sPill.className = "pill " + (gGates.safety_and_watchdog_clean ? "p-ok" : "p-bad");

        const pPill = document.getElementById("gatePhantomPill");
        const phCnt = grad.phantom_stop_count || 0;
        const pendCnt = grad.pending_review_count || 0;
        if (phCnt > 0) {
          pPill.textContent = "Phantom: " + phCnt + (pendCnt > 0 ? (" · Pending: " + pendCnt) : "");
          pPill.className = "pill p-bad";
        } else if (pendCnt > 0) {
          pPill.textContent = "Queue Pending: " + pendCnt;
          pPill.className = "pill p-warn";
        } else {
          pPill.textContent = "Phantom/Queue: 0";
          pPill.className = "pill " + (gGates.zero_phantom_stops ? "p-ok" : "p-warn");
        }

        const rPill = document.getElementById("gateRecallPill");
        const minGold = grad.min_golden_clips_required || 20;
        const goldCnt = grad.golden_clip_count || 0;
        rPill.textContent = "WA Recall: " + (typeof grad.stop_and_red_recall === "number"
          ? ((grad.stop_and_red_recall * 100).toFixed(1) + "% (" + goldCnt + "/" + minGold + ")")
          : (goldCnt + "/" + minGold + " golden"));
        rPill.className = "pill " + (gGates.stop_and_red_recall ? "p-ok" : "p-warn");

        const hilPill = document.getElementById("gateHilPill");
        hilPill.textContent = gGates.hil_soak_passed
          ? ("HIL Soak: PASS (" + Math.round(hil.duration_s || 0) + "s)")
          : "HIL Soak: REQUIRED";
        hilPill.className = "pill " + (gGates.hil_soak_passed ? "p-ok" : "p-bad");

        document.getElementById("gradMilesBar").style.width = Math.max(0, Math.min(100, Number(grad.miles_progress_pct || 0))) + "%";

        const blkEl = document.getElementById("gradBlockers");
        const blockers = grad.blockers || [];
        if (grad.active_ready) {
          blkEl.textContent = "All 6 Shadow-to-Active release gates PASSED.";
          blkEl.style.color = "#86efac";
        } else if (blockers.length) {
          blkEl.textContent = "Blockers (" + blockers.length + "): " + blockers.join(" | ");
          blkEl.style.color = "#fcd34d";
        } else {
          blkEl.textContent = "Shadow Mode required until all 6 gates pass.";
          blkEl.style.color = "";
        }
      }

      if (data.workers) {
        renderFleetBar(data.workers, data.train_jobs || []);
      }

      const hot = (data.disks || {}).hot || {};
      const cold = (data.disks || {}).cold || {};
      document.getElementById("hotDiskLbl").textContent = "Hot SSD (" + (hot.path || "") + ")";
      document.getElementById("hotDiskVal").textContent = hot.available
        ? hot.free_gb + " GB free / " + hot.total_gb + " GB (" + hot.used_pct + "%)" : "Unavailable";
      document.getElementById("hotDiskBar").style.width = (hot.used_pct || 0) + "%";
      document.getElementById("coldDiskLbl").textContent = "Cold Archive (" + (cold.path || "") + ")";
      document.getElementById("coldDiskVal").textContent = cold.available
        ? cold.free_gb + " GB free / " + cold.total_gb + " GB (" + cold.used_pct + "%)" : "Unavailable";
      document.getElementById("coldDiskBar").style.width = (cold.used_pct || 0) + "%";

      const g = data.gpu || {};
      const gw = document.getElementById("gpuWindowPill");
      gw.textContent = g.in_night_owl_window ? "Night Owl OPEN" : ("Night Owl: " + (g.night_owl_window_pt || "01-06 PT"));
      gw.className = "pill " + (g.in_night_owl_window ? "p-ok" : "p-info");
      document.getElementById("gpuAvail").textContent = g.available ? "IDLE" : "BUSY";
      document.getElementById("gpuLock").textContent = g.lock_active ? "LOCKED" : "FREE";
      document.getElementById("gpuMiner").textContent = g.miner_guard_available ? "CONNECTED" : "STANDALONE";
      document.getElementById("gpuDetailsBox").textContent = JSON.stringify(g, null, 2);
    } catch (err) {
      showToast("Health load failed: " + err.message);
    }
  }

  function refreshTab(tab){
    loadFleetAndTrainJobs();
    if (tab === "review") loadReview();
    else if (tab === "models") loadModels();
    else if (tab === "sync") loadSync();
    else if (tab === "health") loadHealth();
  }

  loadFleetAndTrainJobs();
  loadReview();
  loadModels();
  loadHealth();

  // 5-second live auto-refresh for fleet, graduation gates, and background jobs
  setInterval(() => {
    if (document.hidden) return;
    loadFleetAndTrainJobs();
    loadHealth();
    if (activeTab === "models") loadModels();
    else if (activeTab === "sync") loadSync();
  }, 5000);
})();
</script>
</body>
</html>
"""


class _ControlCenterHTTPServer(ThreadingHTTPServer):
  allow_reuse_address = True
  daemon_threads = True

  def __init__(
    self,
    server_address: tuple[str, int],
    handler_class: type[BaseHTTPRequestHandler],
    control_center: FlywheelControlCenter,
  ) -> None:
    self.control_center = control_center
    super().__init__(server_address, handler_class)


class _ControlCenterHandler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
    return

  def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
    self.send_response(int(status))
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
    self.send_header("Connection", "close")
    self.end_headers()
    self.wfile.write(body)

  def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
    body = json.dumps(_json_safe(payload), separators=(",", ":"), allow_nan=False).encode("utf-8")
    self._send_bytes(status, "application/json; charset=utf-8", body)

  def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None]:
    raw_len = self.headers.get("Content-Length", "0")
    try:
      length = int(raw_len)
    except ValueError:
      return None, "invalid Content-Length"
    if length < 0 or length > MAX_JSON_BODY_BYTES:
      return None, "request body too large"
    if length == 0:
      return {}, None
    raw = self.rfile.read(length)
    try:
      parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
      return None, f"invalid JSON: {exc}"
    if not isinstance(parsed, dict):
      return None, "JSON body must be an object"
    return parsed, None

  def do_GET(self) -> None:
    srv: _ControlCenterHTTPServer = self.server  # type: ignore[assignment]
    cc = srv.control_center
    parsed = urlparse(self.path)
    route = parsed.path
    qs = parse_qs(parsed.query)

    if route in ("/", "/index.html"):
      self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", CONTROL_CENTER_HTML.encode("utf-8"))
      return

    if route == "/health":
      self._send_json(
        HTTPStatus.OK,
        {
          "status": "ok",
          "service": "maverick_flywheel_control_center",
          "port": srv.server_port,
        },
      )
      return

    if route == "/api/review/next":
      try:
        offset = max(0, int(qs.get("offset", ["0"])[0]))
      except ValueError:
        offset = 0
      self._send_json(HTTPStatus.OK, cc.get_next_review_payload(offset=offset))
      return

    if route == "/api/review/list":
      status_filter = qs.get("status", [None])[0]
      if status_filter is not None and status_filter not in VALID_REVIEW_STATUSES:
        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid status: {status_filter}"})
        return
      try:
        limit = max(1, min(500, int(qs.get("limit", ["100"])[0])))
      except ValueError:
        limit = 100
      self._send_json(
        HTTPStatus.OK,
        {
          "ok": True,
          "items": cc.db.list_review_items(status=status_filter, limit=limit),
          "counts": cc.db.count_review_items(),
        },
      )
      return

    if route.startswith("/media/"):
      clip_ref = route[len("/media/"):]
      media_path = resolve_media_path(clip_ref, cc.db, cc.cfg)
      if media_path is None:
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "media_not_found"})
        return
      mime, _ = mimetypes.guess_type(str(media_path))
      try:
        data = media_path.read_bytes()
      except OSError:
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "media_unreadable"})
        return
      self._send_bytes(HTTPStatus.OK, mime or "application/octet-stream", data)
      return

    if route == "/api/graduation":
      self._send_json(
        HTTPStatus.OK,
        {
          "ok": True,
          "graduation": evaluate_shadow_graduation(
            cc.db,
            min_baseline_commit=cc.cfg.graduation_min_baseline_commit or None,
          ),
        },
      )
      return

    if route == "/api/models":
      self._send_json(HTTPStatus.OK, cc.get_models_payload())
      return

    if route == "/api/train/jobs":
      status_filter = qs.get("status", [None])[0]
      if status_filter is not None and status_filter not in VALID_TRAIN_JOB_STATUSES:
        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid status: {status_filter}"})
        return
      try:
        limit = max(1, min(200, int(qs.get("limit", ["50"])[0])))
      except ValueError:
        limit = 50
      self._send_json(HTTPStatus.OK, cc.get_train_jobs_payload(status=status_filter, limit=limit))
      return

    if route == "/api/train/jobs/next":
      worker_id = str(qs.get("worker_id", ["pc-rtx5080-trainer"])[0]).strip() or "pc-rtx5080-trainer"
      raw_tasks = qs.get("tasks", [None])[0]
      allowed_tasks = [t.strip() for t in raw_tasks.split(",") if t.strip()] if raw_tasks else None
      self._send_json(HTTPStatus.OK, cc.claim_next_train_job_payload(worker_id=worker_id, allowed_tasks=allowed_tasks))
      return

    if route == "/api/workers":
      self._send_json(HTTPStatus.OK, cc.get_workers_payload())
      return

    if route == "/api/dataset/approved":
      split_filter = qs.get("split", [None])[0]
      if split_filter is not None and split_filter not in VALID_REVIEW_SPLITS:
        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid split: {split_filter}"})
        return
      try:
        limit = max(1, min(50_000, int(qs.get("limit", ["5000"])[0])))
      except ValueError:
        limit = 5000
      self._send_json(HTTPStatus.OK, cc.get_approved_dataset_payload(split=split_filter, limit=limit))
      return

    if route == "/api/sync":
      self._send_json(HTTPStatus.OK, cc.get_sync_payload())
      return

    if route == "/api/health":
      self._send_json(HTTPStatus.OK, cc.get_health_payload())
      return

    if route == "/api/jobs":
      self._send_json(HTTPStatus.OK, {"ok": True, "jobs": cc.jobs.list_jobs()})
      return

    if route.startswith("/api/jobs/"):
      job_id = unquote(route[len("/api/jobs/"):])
      job = cc.jobs.get_job(job_id)
      if job is None:
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "job_not_found"})
        return
      self._send_json(HTTPStatus.OK, {"ok": True, "job": job})
      return

    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found", "path": route})

  def do_POST(self) -> None:
    srv: _ControlCenterHTTPServer = self.server  # type: ignore[assignment]
    cc = srv.control_center
    parsed = urlparse(self.path)
    route = parsed.path

    body, err = self._read_json_body()
    if err is not None or body is None:
      self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": err or "invalid request"})
      return

    # POST /api/models/register (remote RTX 5080 trainer registers ONNX without touching SQLite over SMB)
    if route == "/api/models/register":
      status_code, payload = cc.register_model(body)
      self._send_json(status_code, payload)
      return

    # POST /api/train/jobs/clear-failed (purge duplicate failed rows from Tab 2)
    if route == "/api/train/jobs/clear-failed":
      self._send_json(HTTPStatus.OK, cc.clear_failed_train_jobs())
      return

    # POST /api/train/jobs (1-click UI or Night Owl enqueue for RTX 5080 worker)
    if route == "/api/train/jobs":
      status_code, payload = cc.enqueue_train_job(body)
      self._send_json(status_code, payload)
      return

    # POST /api/train/jobs/<id>/heartbeat
    if route.startswith("/api/train/jobs/") and route.endswith("/heartbeat"):
      job_id = unquote(route[len("/api/train/jobs/"):-len("/heartbeat")])
      if not job_id or "/" in job_id:
        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
        return
      status_code, payload = cc.heartbeat_train_job(job_id, body)
      self._send_json(status_code, payload)
      return

    # POST /api/train/jobs/<id>/complete
    if route.startswith("/api/train/jobs/") and route.endswith("/complete"):
      job_id = unquote(route[len("/api/train/jobs/"):-len("/complete")])
      if not job_id or "/" in job_id:
        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid job_id"})
        return
      status_code, payload = cc.complete_train_job(job_id, body)
      self._send_json(status_code, payload)
      return

    # POST /api/workers/heartbeat (Dual-GPU fleet heartbeat from nr200 RTX 4060 or PC RTX 5080)
    if route == "/api/workers/heartbeat":
      status_code, payload = cc.record_worker_heartbeat(body)
      self._send_json(status_code, payload)
      return

    # POST /api/review/curate-golden (deterministically promote approved boxed items into frozen golden split)
    if route == "/api/review/curate-golden":
      status_code, payload = cc.curate_golden_split(body)
      self._send_json(status_code, payload)
      return

    # POST /api/review/clean-vehicle-boxes (scrub false ego-hood/front/side/oncoming vehicle_rear proposals)
    if route == "/api/review/clean-vehicle-boxes":
      payload = cc.clean_pending_vehicle_boxes()
      self._send_json(HTTPStatus.OK, payload)
      return

    # POST /api/review/<id>/decide
    if route.startswith("/api/review/") and route.endswith("/decide"):
      item_id = unquote(route[len("/api/review/"):-len("/decide")])
      if not item_id or "/" in item_id:
        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid item_id"})
        return
      status_code, payload = cc.decide_review(item_id, body)
      self._send_json(status_code, payload)
      return

    # POST /api/review/<id>/undo
    if route.startswith("/api/review/") and route.endswith("/undo"):
      item_id = unquote(route[len("/api/review/"):-len("/undo")])
      if not item_id or "/" in item_id:
        self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid item_id"})
        return
      status_code, payload = cc.undo_review(item_id)
      self._send_json(status_code, payload)
      return

    # POST /api/actions/<action>
    if route.startswith("/api/actions/"):
      action = unquote(route[len("/api/actions/"):])
      if action not in ACTION_NAMES:
        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"unknown action: {action}"})
        return
      if action == "hot-push":
        err_msg = cc.validate_hot_push(body)
        if err_msg is not None:
          self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": err_msg})
          return
      job = cc.jobs.submit(action, body)
      self._send_json(
        HTTPStatus.ACCEPTED,
        {"ok": True, "job_id": job["job_id"], "action": action, "status": job["status"], "job": job},
      )
      return

    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found", "path": route})


class FlywheelControlCenter:
  """Local Web Control Center & REST API for the Maverick Continuous Flywheel (:8095)."""

  def __init__(
    self,
    cfg: FlywheelConfig | None = None,
    *,
    db: FlywheelDB | None = None,
    gpu_guard: PoliteGpuGuard | None = None,
    host: str = DEFAULT_CONTROL_CENTER_HOST,
    port: int | None = None,
    action_handlers: dict[str, Callable[[dict[str, Any]], Any]] | None = None,
    disk_usage_fn: Callable[[Path], dict[str, Any]] = get_disk_usage,
  ) -> None:
    self.cfg = cfg or FlywheelConfig()
    self._owns_db = db is None
    self.db = db if db is not None else FlywheelDB(self.cfg.db_path)
    self.gpu_guard = gpu_guard if gpu_guard is not None else PoliteGpuGuard(self.cfg)
    self._host = host
    self._requested_port = int(port) if port is not None else int(self.cfg.control_center_port)
    self._disk_usage_fn = disk_usage_fn

    handlers = _default_action_handlers(self.db, self.cfg, self.gpu_guard)
    if action_handlers:
      handlers.update(action_handlers)
    self.jobs = BackgroundJobManager(handlers)

    self._lifecycle_lock = threading.Lock()
    self._undo_lock = threading.Lock()
    self._review_undo_history: dict[str, dict[str, Any]] = {}
    self._httpd: _ControlCenterHTTPServer | None = None
    self._thread: threading.Thread | None = None

  @property
  def host(self) -> str:
    return self._host

  @property
  def port(self) -> int:
    if self._httpd is not None:
      return int(self._httpd.server_port)
    return self._requested_port

  @property
  def is_running(self) -> bool:
    return self._thread is not None and self._thread.is_alive()

  # --- Payload builders ---

  def get_next_review_payload(self, *, offset: int = 0) -> dict[str, Any]:
    counts = self.db.count_review_items()
    item = self.db.get_next_pending_review(offset=offset)
    media_url: str | None = None
    clip_meta: dict[str, Any] = {}
    if item is not None:
      media_url = f"/media/{item['item_id']}"
      clip = self.db.get_mined_clip(item["clip_id"])
      if clip is not None:
        clip_meta = dict(clip.get("clip_meta") or {})
        clip_meta.setdefault("segment_id", clip.get("segment_id"))
        clip_meta.setdefault("frame_idx", clip.get("frame_idx"))
    return {
      "ok": True,
      "item": item,
      "media_url": media_url,
      "clip_meta": clip_meta,
      "counts": counts,
      "offset": offset,
      "total_pending": counts.get("pending", 0),
      "wa_mutcd_classes": list(self.cfg.wa_mutcd_classes),
    }

  def decide_review(self, item_id: str, body: dict[str, Any]) -> tuple[HTTPStatus, dict[str, Any]]:
    status = str(body.get("status", "")).strip()
    if status not in VALID_REVIEW_STATUSES:
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid status: {status!r}"}

    split = body.get("split")
    if split is not None and str(split) not in VALID_REVIEW_SPLITS:
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"invalid split: {split!r}"}

    existing = self.db.get_review_item(item_id)
    if existing is None:
      return HTTPStatus.NOT_FOUND, {"ok": False, "error": f"review item not found: {item_id}"}

    approved_boxes = body.get("approved_boxes")
    relabel_class = body.get("relabel_class")
    if relabel_class is not None:
      cls_name = str(relabel_class).strip()
      if cls_name not in self.cfg.wa_mutcd_classes:
        return HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"unknown class: {cls_name!r}"}
      base_boxes = approved_boxes if isinstance(approved_boxes, list) else existing.get("proposed_boxes", [])
      if not base_boxes:
        return HTTPStatus.BAD_REQUEST, {
          "ok": False,
          "error": "cannot relabel item with no proposed boxes (would fabricate fake geometry)",
        }
      approved_boxes = _relabel_boxes(base_boxes, cls_name)

    if status == "hard_negative":
      approved_boxes = []

    with self._undo_lock:
      self._review_undo_history[item_id] = {
        "status": str(existing.get("status", "pending")),
        "approved_boxes": list(existing.get("approved_boxes") or []),
        "split": str(existing.get("split", "train")),
      }
      if len(self._review_undo_history) > 200:
        oldest_key = next(iter(self._review_undo_history))
        self._review_undo_history.pop(oldest_key, None)

    updated = self.db.decide_review_item(
      item_id,
      status,
      approved_boxes=approved_boxes,
      split=str(split) if split is not None else None,
    )
    return HTTPStatus.OK, {
      "ok": True,
      "item": updated,
      "counts": self.db.count_review_items(),
      "next_item": self.db.get_next_pending_review(offset=0),
    }

  def clear_failed_train_jobs(self) -> dict[str, Any]:
    """Delete all failed rows from `train_jobs` and return count removed."""
    deleted = self.db.clear_failed_train_jobs()
    return {"ok": True, "deleted": deleted}

  def curate_golden_split(self, body: dict[str, Any]) -> tuple[HTTPStatus, dict[str, Any]]:
    """Deterministically promote approved boxed items from train/val into frozen ``golden``."""
    raw_target = body.get("target_count", 25)
    try:
      target_count = int(raw_target)
    except (TypeError, ValueError):
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "target_count must be an integer"}
    if isinstance(raw_target, bool) or target_count < 1 or target_count > 1000:
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "target_count must be between 1 and 1000"}

    raw_priority = body.get("priority_classes")
    if raw_priority is not None:
      if not isinstance(raw_priority, list) or not raw_priority or not all(isinstance(c, str) and c.strip() for c in raw_priority):
        return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "priority_classes must be a non-empty list of strings"}
      result = self.db.curate_golden_split(target_count=target_count, priority_classes=raw_priority)
    else:
      result = self.db.curate_golden_split(target_count=target_count)
    return HTTPStatus.OK, result

  def clean_pending_vehicle_boxes(self) -> dict[str, Any]:
    """Sanitize `vehicle_rear` proposals across all pending review items using geometry & light checks."""
    sanitize_fn = _resolve_callable("flywheel.teacher_trainer", ("sanitize_review_proposals",))
    pending_items = self.db.list_review_items(status="pending", limit=10000)
    items_cleaned = 0
    boxes_removed = 0
    reasons: dict[str, int] = {}

    for item in pending_items:
      props = list(item.get("proposed_boxes") or [])
      if not props:
        continue
      img_path = Path(str(item.get("image_path", "")))
      kept, dropped = sanitize_fn(props, img_path if img_path.is_file() else None)
      if len(kept) != len(props):
        removed = len(props) - len(kept)
        items_cleaned += 1
        boxes_removed += removed
        for rk, rv in dropped.items():
          reasons[rk] = reasons.get(rk, 0) + int(rv)
        self.db.add_review_item(
          item["item_id"],
          item["clip_id"],
          item["image_path"],
          item["reason"],
          kept,
          approved_boxes=[],
          status="pending",
          reviewed_at=None,
          split=str(item.get("split", "train")),
        )

    return {
      "ok": True,
      "items_scanned": len(pending_items),
      "items_cleaned": items_cleaned,
      "boxes_removed": boxes_removed,
      "reasons": reasons,
      "counts": self.db.count_review_items(),
    }

  def undo_review(self, item_id: str) -> tuple[HTTPStatus, dict[str, Any]]:
    """Revert a recently decided review item back to its prior state (or pending)."""
    existing = self.db.get_review_item(item_id)
    if existing is None:
      return HTTPStatus.NOT_FOUND, {"ok": False, "error": f"review item not found: {item_id}"}

    with self._undo_lock:
      prev = self._review_undo_history.pop(item_id, None)

    prev_status = prev["status"] if prev is not None else "pending"
    prev_boxes = prev["approved_boxes"] if prev is not None else []
    prev_split = prev["split"] if prev is not None else str(existing.get("split", "train"))
    restored = self.db.decide_review_item(
      item_id,
      prev_status,
      approved_boxes=prev_boxes,
      split=prev_split,
    )
    return HTTPStatus.OK, {
      "ok": True,
      "undone_item_id": item_id,
      "item": restored,
      "counts": self.db.count_review_items(),
      "next_item": self.db.get_next_pending_review(offset=0),
    }

  def validate_hot_push(self, body: dict[str, Any]) -> str | None:
    """Block hot-pushing any registered model version that failed 4-gate replay or is not stage1."""
    version_id = body.get("version_id")
    if not version_id:
      return None
    versions = self.db.list_model_versions(limit=200)
    match = next((v for v in versions if v.get("version_id") == str(version_id)), None)
    if match is not None:
      stage = match.get("stage") or infer_model_stage(
        str(match.get("version_id") or ""),
        str(match.get("onnx_path") or ""),
        match.get("metrics"),
      )
      if stage != "stage1":
        return (
          f"Refusing to hot-push {version_id}: stage is {stage!r}, "
          f"expected 'stage1' for {self.cfg.device_model_filename}"
        )
      if not match.get("gates_passed"):
        return f"Refusing to hot-push {version_id}: failed 4-gate replay"
    return None

  def get_models_payload(self) -> dict[str, Any]:
    counts = self.db.count_review_items()
    usable = counts.get("approved", 0) + counts.get("hard_negative", 0)
    return {
      "ok": True,
      "active_model": self.db.get_active_model_version(stage="stage1"),
      "versions": self.db.list_model_versions(limit=100),
      "review_counts": counts,
      "min_approved_for_retrain": int(self.cfg.min_approved_for_retrain),
      "ready_for_retrain": usable >= int(self.cfg.min_approved_for_retrain),
      "gpu": self.gpu_guard.get_gpu_status(),
      "jobs": self.jobs.list_jobs(limit=20),
      "train_jobs": self.db.list_train_jobs(limit=30),
      "workers": self._enriched_workers(),
    }

  def _enriched_workers(self) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    out: list[dict[str, Any]] = []
    for row in self.db.list_workers(limit=50):
      item = dict(row)
      age_s: float | None = None
      online = False
      raw_ts = item.get("last_seen_at")
      if isinstance(raw_ts, str) and raw_ts:
        try:
          seen_dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
          if seen_dt.tzinfo is None:
            seen_dt = seen_dt.replace(tzinfo=timezone.utc)
          age_s = max(0.0, round((now - seen_dt).total_seconds(), 1))
          online = age_s <= WORKER_ONLINE_TTL_S
        except ValueError:
          age_s = None
      item["age_s"] = age_s
      item["online"] = online
      out.append(item)
    return out

  def enqueue_train_job(self, body: dict[str, Any]) -> tuple[HTTPStatus, dict[str, Any]]:
    task = str(body.get("task", "all")).strip()
    if task not in VALID_TRAIN_TASKS:
      return HTTPStatus.BAD_REQUEST, {
        "ok": False,
        "error": f"invalid task: {task!r} (expected one of {sorted(VALID_TRAIN_TASKS)})",
      }
    requested_by = str(body.get("requested_by", "ui")).strip() or "ui"
    force_now = bool(body.get("force_now", False))
    job = self.db.enqueue_train_job(task=task, requested_by=requested_by, force_now=force_now)
    return HTTPStatus.CREATED, {"ok": True, "job_id": job["job_id"], "job": job}

  def get_train_jobs_payload(self, *, status: str | None = None, limit: int = 50) -> dict[str, Any]:
    return {
      "ok": True,
      "jobs": self.db.list_train_jobs(status=status, limit=limit),
      "workers": self._enriched_workers(),
    }

  def claim_next_train_job_payload(
    self,
    *,
    worker_id: str,
    allowed_tasks: list[str] | None = None,
  ) -> dict[str, Any]:
    job = self.db.claim_next_train_job(worker_id, allowed_tasks=allowed_tasks)
    return {"ok": True, "job": job}

  def heartbeat_train_job(self, job_id: str, body: dict[str, Any]) -> tuple[HTTPStatus, dict[str, Any]]:
    progress_raw = body.get("progress_pct")
    progress_pct: float | None = None
    if progress_raw is not None:
      try:
        progress_pct = float(progress_raw)
      except (TypeError, ValueError):
        return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "progress_pct must be numeric"}
    stage_label = body.get("stage_label")
    metrics = body.get("metrics")
    if metrics is not None and not isinstance(metrics, dict):
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "metrics must be a JSON object"}
    worker_id = body.get("worker_id")
    updated = self.db.update_train_job_progress(
      job_id,
      progress_pct=progress_pct,
      stage_label=str(stage_label) if stage_label is not None else None,
      metrics=metrics,
      worker_id=str(worker_id) if worker_id is not None else None,
    )
    if updated is None:
      return HTTPStatus.NOT_FOUND, {"ok": False, "error": f"train job not found: {job_id}"}
    return HTTPStatus.OK, {"ok": True, "job": updated}

  def complete_train_job(self, job_id: str, body: dict[str, Any]) -> tuple[HTTPStatus, dict[str, Any]]:
    status = str(body.get("status", "succeeded")).strip()
    if status not in VALID_TRAIN_COMPLETE_STATUSES:
      return HTTPStatus.BAD_REQUEST, {
        "ok": False,
        "error": f"invalid completion status: {status!r} (expected succeeded|failed|cancelled)",
      }
    metrics = body.get("metrics")
    if metrics is not None and not isinstance(metrics, dict):
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "metrics must be a JSON object"}
    error = body.get("error")
    stage_label = body.get("stage_label")
    updated = self.db.complete_train_job(
      job_id,
      status=status,
      metrics=metrics,
      error=str(error) if error is not None else None,
      stage_label=str(stage_label) if stage_label is not None else None,
    )
    if updated is None:
      return HTTPStatus.NOT_FOUND, {"ok": False, "error": f"train job not found: {job_id}"}
    return HTTPStatus.OK, {"ok": True, "job": updated}

  def record_worker_heartbeat(self, body: dict[str, Any]) -> tuple[HTTPStatus, dict[str, Any]]:
    worker_id = body.get("worker_id")
    if not isinstance(worker_id, str) or not worker_id.strip():
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "worker_id must be a non-empty string"}
    meta = body.get("meta")
    if meta is not None and not isinstance(meta, dict):
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "meta must be a JSON object"}
    current_job_id = body.get("current_job_id")
    worker = self.db.upsert_worker_heartbeat(
      worker_id.strip(),
      hostname=str(body.get("hostname", "")),
      gpu_name=str(body.get("gpu_name", "")),
      status=str(body.get("status", "idle")),
      current_job_id=str(current_job_id) if current_job_id is not None else None,
      meta=meta,
    )
    return HTTPStatus.OK, {"ok": True, "worker": worker}

  def get_workers_payload(self) -> dict[str, Any]:
    return {"ok": True, "workers": self._enriched_workers()}

  def register_model(self, body: dict[str, Any]) -> tuple[HTTPStatus, dict[str, Any]]:
    """Validate and register a newly trained ONNX model version over HTTP (no SMB SQLite)."""
    version_id = body.get("version_id")
    onnx_path = body.get("onnx_path")
    sha256 = body.get("sha256")

    if not isinstance(version_id, str) or not version_id.strip():
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "version_id must be a non-empty string"}
    if not isinstance(onnx_path, str) or not onnx_path.strip():
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "onnx_path must be a non-empty string"}
    if not isinstance(sha256, str) or not sha256.strip():
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "sha256 must be a non-empty hex string"}

    sha_clean = sha256.strip().lower()
    if len(sha_clean) < 8 or any(ch not in "0123456789abcdef" for ch in sha_clean):
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "sha256 must be a valid hex digest"}

    metrics = body.get("metrics")
    if metrics is None:
      metrics = {}
    elif not isinstance(metrics, dict):
      return HTTPStatus.BAD_REQUEST, {"ok": False, "error": "metrics must be a JSON object"}

    gates_passed = bool(body.get("gates_passed", False))
    promoted = bool(body.get("promoted", False))
    active_on_device = bool(body.get("active_on_device", False))

    model = self.db.add_model_version(
      version_id.strip(),
      onnx_path.strip(),
      sha_clean,
      metrics=metrics,
      gates_passed=gates_passed,
      promoted=promoted,
      active_on_device=active_on_device,
    )
    return HTTPStatus.CREATED, {
      "ok": True,
      "model": model,
      "active_model": self.db.get_active_model_version(),
    }

  def get_approved_dataset_payload(
    self,
    *,
    split: str | None = None,
    limit: int = 5000,
  ) -> dict[str, Any]:
    """Export approved + hard-negative review records over HTTP for remote RTX 5080 training."""
    approved = self.db.list_review_items(status="approved", split=split, limit=limit)
    hard_negs = self.db.list_review_items(status="hard_negative", split=split, limit=limit)
    hot_resolved = self.cfg.hot_root.resolve()

    by_split = {"train": 0, "val": 0, "golden": 0}
    items: list[dict[str, Any]] = []
    for raw in (*approved, *hard_negs):
      rec = dict(raw)
      rec["media_url"] = f"/media/{rec['item_id']}"
      rel_path: str | None = None
      img_str = rec.get("image_path")
      if img_str:
        try:
          resolved = Path(img_str).resolve()
          if resolved.is_relative_to(hot_resolved):
            rel_path = resolved.relative_to(hot_resolved).as_posix()
        except (OSError, ValueError):
          rel_path = None
      rec["relative_image_path"] = rel_path
      sp = str(rec.get("split", "train"))
      if sp in by_split:
        by_split[sp] += 1
      items.append(rec)

    return {
      "ok": True,
      "wa_mutcd_classes": list(self.cfg.wa_mutcd_classes),
      "class_to_id": self.cfg.class_to_id,
      "counts": {
        "approved": len(approved),
        "hard_negative": len(hard_negs),
        "total": len(items),
        "by_split": by_split,
      },
      "items": items,
    }

  def get_sync_payload(self) -> dict[str, Any]:
    latest_sync = self.db.get_latest_sync_run()
    return {
      "ok": True,
      "auto_deploy_code": False,
      "latest_sync": latest_sync,
      "sync_runs": self.db.list_sync_runs(limit=30),
      "safe_deploy_command": _build_safe_deploy_command(self.cfg, latest_sync),
      "latest_osm": self.db.get_latest_osm_run(),
      "osm_runs": self.db.list_osm_runs(limit=30),
      "jobs": self.jobs.list_jobs(limit=20),
    }

  def get_health_payload(self) -> dict[str, Any]:
    return {
      "ok": True,
      "summary": self.db.get_health_summary(
        min_baseline_commit=self.cfg.graduation_min_baseline_commit or None,
      ),
      "voltage_series": self.db.list_voltage_log(limit=120, ascending=True),
      "segments": self.db.list_segments(limit=50),
      "disks": {
        "hot": self._disk_usage_fn(self.cfg.hot_root),
        "cold": self._disk_usage_fn(self.cfg.cold_routes_root),
      },
      "gpu": self.gpu_guard.get_gpu_status(),
      "workers": self._enriched_workers(),
      "train_jobs": self.db.list_train_jobs(limit=20),
      "config": {
        "comma_ip": self.cfg.comma_ip,
        "min_pull_voltage_v": self.cfg.min_pull_voltage_v,
        "min_push_voltage_v": self.cfg.min_push_voltage_v,
        "hot_root": str(self.cfg.hot_root),
        "cold_routes_root": str(self.cfg.cold_routes_root),
        "control_center_port": self.port,
        "nr200_url": self.cfg.nr200_url,
        "nr200_mdns_url": self.cfg.nr200_mdns_url,
        "nr200_meshnet_url": self.cfg.nr200_meshnet_url,
      },
      "jobs": self.jobs.list_jobs(limit=20),
    }

  # --- Server lifecycle ---

  def start(self) -> None:
    with self._lifecycle_lock:
      if self._httpd is not None:
        return
      self.jobs.start()
      httpd = _ControlCenterHTTPServer((self._host, self._requested_port), _ControlCenterHandler, self)
      self._httpd = httpd
      self._thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": 0.1},
        name="maverick_flywheel_control_center",
        daemon=True,
      )
      self._thread.start()

  def stop(self, timeout_s: float = 3.0) -> None:
    with self._lifecycle_lock:
      httpd = self._httpd
      thread = self._thread
      self._httpd = None
      self._thread = None

    if httpd is not None:
      try:
        httpd.shutdown()
      finally:
        httpd.server_close()
    if thread is not None and thread.is_alive():
      thread.join(timeout=timeout_s)
    self.jobs.stop(timeout_s=timeout_s)
    if self._owns_db:
      self.db.close()

  def __enter__(self) -> FlywheelControlCenter:
    self.start()
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.stop()


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Maverick Flywheel Local Web Control Center (:8095)")
  parser.add_argument("--host", default=DEFAULT_CONTROL_CENTER_HOST, help="Bind address (default 127.0.0.1)")
  parser.add_argument("--port", type=int, default=None, help="HTTP port (default cfg.control_center_port=8095)")
  parser.add_argument("--hot-root", type=Path, default=None, help="Override hot storage root (default Y:\\MaverickPilot)")
  parser.add_argument("--init-dirs", action="store_true", help="Create Flywheel hot/cold directories before launch")
  args = parser.parse_args(argv)

  overrides: dict[str, Any] = {}
  if args.hot_root is not None:
    overrides["hot_root"] = args.hot_root
  if args.port is not None:
    overrides["control_center_port"] = args.port

  cfg = FlywheelConfig.from_env(**overrides)
  if args.init_dirs:
    ensure_directories(cfg, include_cold=True)

  with FlywheelControlCenter(cfg, host=args.host, port=cfg.control_center_port) as center:
    print(f"Maverick Flywheel Control Center running at http://{center.host}:{center.port}", flush=True)
    try:
      while center.is_running:
        time.sleep(0.5)
    except KeyboardInterrupt:
      pass
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
