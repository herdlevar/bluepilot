"""Outbound-only Windows RTX 5080 Training Worker for the Maverick Dual-GPU Flywheel.

CRITICAL ARCHITECTURAL INVARIANT:
  This worker runs on the gaming PC (RTX 5080 16 GB) and NEVER opens `flywheel.sqlite`
  over SMB (`Y:\\` or `Z:\\`). All state queries, job claims, heartbeats, and model
  registrations go exclusively over outbound HTTP REST calls to `nr200` (`:8095`),
  reading only immutable static PNG images from `Y:\\MaverickPilot` (with `/media/`
  HTTP fallback) and copying winning `.onnx` binaries to `Y:\\MaverickPilot\\models\\`.

Features:
  1. Sends worker heartbeats to `POST <nr200_url>/api/workers/heartbeat`.
  2. Polls `GET <nr200_url>/api/train/jobs/next` every 60 s for 1-click UI jobs.
  3. Auto-triggers training during Night Owl (`00:30–06:30 PT`) when >= 20 new
     approved clips exist since the last completed training run.
  4. Acquires shared `PoliteGpuGuard` (`gpu_work.lock` + Doomsday `miner_guard.py`
     pause/resume, backing off cleanly if `Wow.exe` or `ffmpeg.exe` is running).
  5. Trains Stage-1 `YOLO11n` (`192x384` opset 12 ONNX) and/or Stage-2 (`tl`/`sl`)
     classifiers (`flywheel/train_stage2.py`), runs 4-Gate Golden WA eval, copies
     winning `.onnx` to `Y:\\MaverickPilot\\models\\`, and registers models over
     `POST <nr200_url>/api/models/register`.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from bluepilot.selfdrive.anticipate.model_tools import COMMA4_STAGE1_INPUT_HW, compute_sha256
from flywheel.config import FlywheelConfig
from flywheel.gpu_lock import GpuGuardError, PoliteGpuGuard, _resolve_timezone
from flywheel.teacher_trainer import (
  DEFAULT_STAGE1_EPOCHS,
  DatasetExportResult,
  _default_ultralytics_student_train,
  box_norm_to_yolo_line,
  crop_image_to_horizon_roi,
  evaluate_golden_wa_onnx,
  evaluate_promotion_decision,
  oversample_rare_train_split,
  remap_box_to_horizon_crop,
)

logger = logging.getLogger(__name__)

DEFAULT_RTX5080_WORKER_ID = "pc-rtx5080-trainer"
DEFAULT_AUTO_TRAIN_MIN_NEW = 20

HttpRequestFn = Callable[[str, str, bytes | None, dict[str, str], float], tuple[int, bytes]]
Stage1TrainFn = Callable[[DatasetExportResult, Path, FlywheelConfig, tuple[int, int], int], tuple[Path, dict[str, Any]]]
Stage1EvalFn = Callable[[Path, DatasetExportResult, FlywheelConfig], dict[str, Any]]
Stage2TrainFn = Callable[[str, Path, Path | None, FlywheelConfig, int], dict[str, Any]]


def _utc_now_iso() -> str:
  return datetime.now(timezone.utc).isoformat()


def is_in_night_owl_window_precise(
  now: datetime | None = None,
  *,
  start_hour: int = 0,
  start_minute: int = 30,
  end_hour: int = 6,
  end_minute: int = 30,
  tz_name: str = "America/Los_Angeles",
) -> bool:
  """Minute-accurate Night Owl window check (default `00:30–06:30 PT`)."""
  tz = _resolve_timezone(tz_name)
  if now is None:
    local_now = datetime.now(tz)
  elif now.tzinfo is None:
    local_now = now.replace(tzinfo=tz)
  else:
    local_now = now.astimezone(tz)

  cur_min = local_now.hour * 60 + local_now.minute
  start_min = int(start_hour) * 60 + int(start_minute)
  end_min = int(end_hour) * 60 + int(end_minute)
  if start_min == end_min:
    return True
  if start_min < end_min:
    return start_min <= cur_min < end_min
  return cur_min >= start_min or cur_min < end_min


def detect_rtx5080_gpu_name() -> str:
  """Return CUDA GPU display name if PyTorch CUDA is active, else a clear fallback label."""
  try:
    import torch  # type: ignore[import-not-found]
    if torch.cuda.is_available():
      return str(torch.cuda.get_device_name(0))
  except Exception:
    pass
  return "RTX 5080 (CPU fallback)"


def _default_http_request(
  method: str,
  url: str,
  body: bytes | None,
  headers: dict[str, str],
  timeout_s: float,
) -> tuple[int, bytes]:
  req = Request(url, data=body, headers=headers, method=method)
  try:
    with urlopen(req, timeout=timeout_s) as resp:
      return int(resp.status), resp.read()
  except HTTPError as exc:
    raw = exc.read()
    return int(exc.code), raw


class HttpControlCenterClient:
  """Outbound-only stdlib HTTP REST client for `nr200` Control Center (`:8095`)."""

  def __init__(
    self,
    base_url: str,
    *,
    fallback_urls: Sequence[str] = (),
    timeout_s: float = 15.0,
    request_fn: HttpRequestFn | None = None,
  ) -> None:
    urls = [base_url.rstrip("/")]
    for u in fallback_urls:
      clean = str(u).strip().rstrip("/")
      if clean and clean not in urls:
        urls.append(clean)
    self.urls = urls
    self.active_url = urls[0]
    self.timeout_s = float(timeout_s)
    self._request_fn = request_fn or _default_http_request

  def _request_json(
    self,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if body_bytes is not None:
      headers["Content-Type"] = "application/json"

    last_exc: Exception | None = None
    ordered_urls = [self.active_url] + [u for u in self.urls if u != self.active_url]
    for base in ordered_urls:
      url = f"{base}{path}"
      try:
        status, raw = self._request_fn(method, url, body_bytes, headers, self.timeout_s)
        self.active_url = base
        data = json.loads(raw.decode("utf-8")) if raw else {}
        if status >= 400:
          err_msg = data.get("error") if isinstance(data, dict) else f"HTTP {status}"
          raise RuntimeError(f"Control Center {method} {path} failed ({status}): {err_msg}")
        return data if isinstance(data, dict) else {"ok": True, "data": data}
      except (URLError, OSError, TimeoutError) as exc:
        last_exc = exc
        continue
    raise RuntimeError(f"Unable to reach nr200 Control Center ({', '.join(ordered_urls)}): {last_exc}")

  def post_worker_heartbeat(self, payload: dict[str, Any]) -> dict[str, Any]:
    return self._request_json("POST", "/api/workers/heartbeat", payload)

  def enqueue_train_job(
    self,
    task: str,
    *,
    requested_by: str = "night_owl_auto",
    force_now: bool = False,
  ) -> dict[str, Any]:
    return self._request_json(
      "POST",
      "/api/train/jobs",
      {"task": task, "requested_by": requested_by, "force_now": bool(force_now)},
    )

  def claim_next_train_job(self, worker_id: str) -> dict[str, Any] | None:
    qs = urlencode({"worker_id": worker_id})
    resp = self._request_json("GET", f"/api/train/jobs/next?{qs}")
    job = resp.get("job")
    return dict(job) if isinstance(job, dict) else None

  def post_job_heartbeat(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return self._request_json("POST", f"/api/train/jobs/{quote(job_id, safe='')}/heartbeat", payload)

  def post_job_complete(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return self._request_json("POST", f"/api/train/jobs/{quote(job_id, safe='')}/complete", payload)

  def get_approved_dataset(self, *, split: str | None = None, limit: int = 5000) -> dict[str, Any]:
    params: dict[str, Any] = {"limit": int(limit)}
    if split is not None:
      params["split"] = split
    return self._request_json("GET", f"/api/dataset/approved?{urlencode(params)}")

  def register_model(self, payload: dict[str, Any]) -> dict[str, Any]:
    return self._request_json("POST", "/api/models/register", payload)

  def download_media(self, media_url: str, dst_path: Path) -> bool:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    path = media_url if media_url.startswith("/") else f"/{media_url}"
    url = f"{self.active_url}{path}"
    try:
      status, raw = self._request_fn("GET", url, None, {}, self.timeout_s)
      if status == 200 and raw:
        dst_path.write_bytes(raw)
        return True
    except Exception as exc:
      logger.warning("Media download failed for %s: %s", url, exc)
    return False


def _deterministic_is_val(item_id: str, val_ratio: float, seed: int) -> bool:
  if val_ratio <= 0.0:
    return False
  if val_ratio >= 1.0:
    return True
  digest = hashlib.sha256(f"{seed}:{item_id}".encode()).digest()
  unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
  return unit < val_ratio


def materialize_dataset_from_manifest(
  manifest: dict[str, Any],
  cfg: FlywheelConfig,
  work_dir: Path,
  *,
  http_client: HttpControlCenterClient | None = None,
  val_ratio: float = 0.15,
  seed: int = 42,
  crop_to_horizon_roi: bool = True,
  oversample_rare_classes: bool = True,
  oversample_target_per_class: int = 80,
) -> DatasetExportResult:
  """Materialize YOLO dataset locally from `/api/dataset/approved` + static `Y:\\` PNGs."""
  ds_dir = Path(work_dir) / "dataset"
  img_splits = {sp: ds_dir / "images" / sp for sp in ("train", "val", "golden")}
  lbl_splits = {sp: ds_dir / "labels" / sp for sp in ("train", "val", "golden")}
  for sp in ("train", "val", "golden"):
    for folder in (img_splits[sp], lbl_splits[sp]):
      if folder.exists():
        shutil.rmtree(folder)
      folder.mkdir(parents=True, exist_ok=True)

  raw_items = manifest.get("items") or []
  train_candidates: list[dict[str, Any]] = []
  val_items: list[dict[str, Any]] = []
  golden_items: list[dict[str, Any]] = []
  for item in raw_items:
    if not isinstance(item, dict):
      continue
    sp = str(item.get("split", "train"))
    if sp == "golden":
      golden_items.append(item)
    elif sp == "val":
      val_items.append(item)
    else:
      train_candidates.append(item)

  train_items: list[dict[str, Any]] = []
  for item in train_candidates:
    if _deterministic_is_val(str(item.get("item_id", "")), val_ratio, seed):
      val_items.append(item)
    else:
      train_items.append(item)
  if not val_items and len(train_items) >= 5:
    val_items.append(train_items.pop())

  counts = {"train": 0, "val": 0, "golden": 0}
  approved_exported = 0
  hard_neg_exported = 0
  total_boxes = 0
  skipped_missing = 0

  for split_name, items in (("train", train_items), ("val", val_items), ("golden", golden_items)):
    for item in items:
      item_id = str(item.get("item_id", "item"))
      rel = item.get("relative_image_path")
      src_img: Path | None = None
      if rel:
        cand = cfg.hot_root / Path(str(rel))
        if cand.is_file():
          src_img = cand
      if src_img is None and item.get("image_path"):
        cand_abs = Path(str(item["image_path"]))
        if cand_abs.is_file():
          src_img = cand_abs

      suffix = src_img.suffix if src_img is not None else ".png"
      stem = f"{item_id}_{src_img.stem}" if src_img is not None else item_id
      dst_img = img_splits[split_name] / f"{stem}{suffix or '.png'}"
      dst_lbl = lbl_splits[split_name] / f"{stem}.txt"

      if src_img is not None:
        shutil.copy2(src_img, dst_img)
      elif http_client is not None and item.get("media_url"):
        if not http_client.download_media(str(item["media_url"]), dst_img):
          skipped_missing += 1
          continue
      else:
        skipped_missing += 1
        continue

      # Keep golden split strictly full-frame (never cropped or oversampled) so
      # evaluate_golden_wa_onnx exercises the exact on-device HorizonCropper pipeline.
      use_crop = bool(crop_to_horizon_roi and split_name in ("train", "val"))
      cropped_ok = crop_image_to_horizon_roi(dst_img, dst_img, target_hw=COMMA4_STAGE1_INPUT_HW) if use_crop else False

      status = str(item.get("status", "approved"))
      if status == "hard_negative":
        dst_lbl.write_text("", encoding="utf-8")
        hard_neg_exported += 1
      else:
        boxes = item.get("approved_boxes") or []
        lines: list[str] = []
        for b in boxes:
          eff_box = remap_box_to_horizon_crop(b, cfg) if cropped_ok else b
          if eff_box is None:
            continue
          line = box_norm_to_yolo_line(eff_box, cfg)
          if line is not None:
            lines.append(line)
        dst_lbl.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        total_boxes += len(lines)
        approved_exported += 1
      counts[split_name] += 1

  if oversample_rare_classes:
    os_stats = oversample_rare_train_split(
      img_splits["train"],
      lbl_splits["train"],
      cfg,
      target_per_class=oversample_target_per_class,
    )
    counts["train"] += int(os_stats["added_copies"])

  yaml_path = ds_dir / "dataset.yaml"
  yaml_lines = [
    f"path: {ds_dir.resolve().as_posix()}",
    "train: images/train",
    "val: images/val",
    "test: images/golden",
    f"nc: {len(cfg.wa_mutcd_classes)}",
    "names:",
  ]
  for idx, cls_name in enumerate(cfg.wa_mutcd_classes):
    yaml_lines.append(f"  {idx}: {cls_name}")
  yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

  return DatasetExportResult(
    dataset_dir=str(ds_dir),
    dataset_yaml=str(yaml_path),
    train_count=counts["train"],
    val_count=counts["val"],
    golden_count=counts["golden"],
    approved_count=approved_exported,
    hard_negative_count=hard_neg_exported,
    replay_buffer_count=0,
    total_boxes=total_boxes,
    skipped_missing_images=skipped_missing,
  )


def copy_onnx_atomically(src_onnx: Path, dst_path: Path) -> tuple[Path, str]:
  """Copy an ONNX binary atomically to destination (e.g. `Y:\\MaverickPilot\\models\\`) and compute SHA256."""
  dst_path.parent.mkdir(parents=True, exist_ok=True)
  tmp = dst_path.with_suffix(".onnx.tmp")
  shutil.copy2(src_onnx, tmp)
  tmp.replace(dst_path)
  return dst_path, compute_sha256(dst_path)


def _default_stage2_train(
  stage2_task: str,
  output_dir: Path,
  crops_dir: Path | None,
  cfg: FlywheelConfig,
  epochs: int,
) -> dict[str, Any]:
  """Invoke `python -m flywheel.train_stage2` to train and export Stage-2 ONNX classifier(s)."""
  output_dir.mkdir(parents=True, exist_ok=True)
  cmd = [
    sys.executable,
    "-m",
    "flywheel.train_stage2",
    "--task",
    stage2_task,
    "--bootstrap-synthetic",
    "--output-dir",
    str(output_dir),
    "--device",
    "auto",
    "--epochs",
    str(int(epochs)),
  ]
  if crops_dir is not None and crops_dir.is_dir():
    cmd.extend(["--crops-dir", str(crops_dir)])

  env = dict(os.environ)
  env["PYTHONPATH"] = str(cfg.repo_root)
  no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
  proc = subprocess.run(
    cmd,
    cwd=str(cfg.repo_root),
    env=env,
    capture_output=True,
    text=True,
    timeout=1800,
    check=False,
    creationflags=no_window,
  )
  if proc.returncode != 0:
    raise RuntimeError(f"train_stage2 ({stage2_task}) failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
  try:
    parsed = json.loads(proc.stdout)
  except Exception:
    try:
      parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
      return {"raw_stdout": proc.stdout.strip()[-500:]}

  if isinstance(parsed, dict):
    stage_key = f"stage2_{stage2_task}" if not stage2_task.startswith("stage2_") else stage2_task
    task_rep = (parsed.get("tasks") or {}).get(stage_key)
    if isinstance(task_rep, dict):
      val_info = task_rep.get("validation") or {}
      return {
        **task_rep,
        "onnx_path": str(task_rep.get("model_path", "")),
        "val_acc": task_rep.get("best_val_acc"),
        "gates_passed": bool(val_info.get("ok", True)),
        "cv2_ok": bool(val_info.get("cv2_dnn_ok", val_info.get("ok", True))),
      }
    return parsed
  return {"raw_stdout": proc.stdout.strip()[-500:]}


@dataclass(slots=True)
class WorkerCycleResult:
  """Structured outcome of one `Rtx5080Worker.run_once()` poll/train iteration."""

  status: str
  worker_id: str
  job_id: str | None = None
  task: str | None = None
  models_registered: list[str] = field(default_factory=list)
  auto_triggered: bool = False
  reason: str = ""
  error: str = ""
  metrics: dict[str, Any] = field(default_factory=dict)

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


class Rtx5080Worker:
  """Outbound-only RTX 5080 training worker coordinating strictly via HTTP with `nr200`."""

  def __init__(
    self,
    cfg: FlywheelConfig,
    *,
    worker_id: str = DEFAULT_RTX5080_WORKER_ID,
    nr200_url: str | None = None,
    http_client: HttpControlCenterClient | None = None,
    gpu_guard: PoliteGpuGuard | None = None,
    work_dir: str | Path | None = None,
    stage1_train_fn: Stage1TrainFn | None = None,
    stage1_eval_fn: Stage1EvalFn | None = None,
    stage2_train_fn: Stage2TrainFn | None = None,
    gpu_name_fn: Callable[[], str] | None = None,
    now_fn: Callable[[], datetime] | None = None,
    hostname: str | None = None,
    auto_train_min_new: int | None = None,
    auto_fail_cooldown_s: float = 3600.0,
    stage1_epochs: int = DEFAULT_STAGE1_EPOCHS,
    stage2_epochs: int = 10,
    sleep_fn: Callable[[float], None] = time.sleep,
  ) -> None:
    self.cfg = cfg
    self.worker_id = str(worker_id)
    primary_url = (nr200_url or cfg.nr200_url).rstrip("/")
    self.http = http_client if http_client is not None else HttpControlCenterClient(
      primary_url,
      fallback_urls=(cfg.nr200_mdns_url, cfg.nr200_meshnet_url),
    )
    self.gpu_guard = gpu_guard if gpu_guard is not None else PoliteGpuGuard(cfg)
    self.work_dir = Path(work_dir) if work_dir is not None else (Path(tempfile.gettempdir()) / "maverick_rtx5080_worker")
    self.work_dir.mkdir(parents=True, exist_ok=True)
    self._state_path = self.work_dir / "worker_state.json"

    self._stage1_train_fn = stage1_train_fn
    self._stage1_eval_fn = stage1_eval_fn
    self._stage2_train_fn = stage2_train_fn or _default_stage2_train
    self._gpu_name_fn = gpu_name_fn or detect_rtx5080_gpu_name
    self._now_fn = now_fn
    self.hostname = hostname or socket.gethostname()
    self.auto_train_min_new = (
      int(auto_train_min_new) if auto_train_min_new is not None else int(cfg.rtx5080_auto_train_min_new)
    )
    self.auto_fail_cooldown_s = float(auto_fail_cooldown_s)
    self.stage1_epochs = int(stage1_epochs)
    self.stage2_epochs = int(stage2_epochs)
    self._sleep = sleep_fn
    self._state = self._load_state()

  def _load_state(self) -> dict[str, Any]:
    if self._state_path.is_file():
      try:
        data = json.loads(self._state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
          return data
      except Exception:
        pass
    return {"last_trained_approved_count": 0}

  def _save_state(self) -> None:
    self._state_path.parent.mkdir(parents=True, exist_ok=True)
    self._state_path.write_text(json.dumps(self._state, indent=2) + "\n", encoding="utf-8")

  @property
  def last_trained_approved_count(self) -> int:
    return int(self._state.get("last_trained_approved_count", 0))

  @last_trained_approved_count.setter
  def last_trained_approved_count(self, value: int) -> None:
    self._state["last_trained_approved_count"] = max(0, int(value))
    self._save_state()

  def _now_local(self) -> datetime:
    tz = _resolve_timezone(self.cfg.timezone_name)
    if self._now_fn is not None:
      dt = self._now_fn()
      return dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)
    return datetime.now(tz)

  def is_night_owl_active(self) -> bool:
    return is_in_night_owl_window_precise(
      self._now_local(),
      start_hour=self.cfg.night_owl_start_hour,
      start_minute=self.cfg.night_owl_start_minute,
      end_hour=self.cfg.night_owl_end_hour,
      end_minute=self.cfg.night_owl_end_minute,
      tz_name=self.cfg.timezone_name,
    )

  def send_heartbeat(
    self,
    status: str = "idle",
    *,
    current_job_id: str | None = None,
    progress_pct: float | None = None,
    stage_label: str = "",
    extra_meta: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    gpu_status = self.gpu_guard.get_gpu_status()
    meta: dict[str, Any] = {
      "role": "rtx5080_heavy_trainer",
      "in_night_owl": self.is_night_owl_active(),
      "night_owl_window_pt": (
        f"{self.cfg.night_owl_start_hour:02d}:{self.cfg.night_owl_start_minute:02d}-"
        f"{self.cfg.night_owl_end_hour:02d}:{self.cfg.night_owl_end_minute:02d} PT"
      ),
      "gpu_available": bool(gpu_status.get("available", False)),
      "gpu_reason": str(gpu_status.get("reason", "")),
      "last_trained_approved_count": self.last_trained_approved_count,
      "auto_train_min_new": self.auto_train_min_new,
    }
    if progress_pct is not None:
      meta["progress_pct"] = round(float(progress_pct), 1)
    if stage_label:
      meta["stage_label"] = stage_label
    if extra_meta:
      meta.update(extra_meta)
    return self.http.post_worker_heartbeat(
      {
        "worker_id": self.worker_id,
        "hostname": self.hostname,
        "gpu_name": self._gpu_name_fn(),
        "status": status,
        "current_job_id": current_job_id,
        "meta": meta,
      }
    )

  def _report_job_progress(
    self,
    job_id: str,
    progress_pct: float,
    stage_label: str,
    *,
    metrics: dict[str, Any] | None = None,
  ) -> None:
    payload: dict[str, Any] = {
      "worker_id": self.worker_id,
      "progress_pct": round(float(progress_pct), 2),
      "stage_label": stage_label,
    }
    if metrics is not None:
      payload["metrics"] = metrics
    self.http.post_job_heartbeat(job_id, payload)
    self.send_heartbeat("training", current_job_id=job_id, progress_pct=progress_pct, stage_label=stage_label)

  def _maybe_auto_enqueue_night_owl(self) -> tuple[bool, int]:
    if not self.is_night_owl_active():
      return False, 0
    last_fail_ts = float(self._state.get("last_auto_fail_ts", 0.0) or 0.0)
    if last_fail_ts > 0.0 and (self._now_local().timestamp() - last_fail_ts) < self.auto_fail_cooldown_s:
      return False, 0
    manifest = self.http.get_approved_dataset()
    counts = manifest.get("counts") or {}
    usable = int(counts.get("approved", 0)) + int(counts.get("hard_negative", 0))
    new_clips = usable - self.last_trained_approved_count
    if new_clips >= self.auto_train_min_new:
      self.http.enqueue_train_job("all", requested_by="night_owl_auto", force_now=False)
      return True, usable
    return False, usable

  def _run_stage1_task(
    self,
    job_id: str,
    dataset: DatasetExportResult,
    job_work_dir: Path,
  ) -> tuple[str | None, dict[str, Any]]:
    if dataset.train_count == 0:
      return None, {"status": "skipped_empty_dataset", "train_count": 0}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    version_id = f"stage1_rtx5080_{stamp}"
    local_ver_dir = job_work_dir / version_id
    local_ver_dir.mkdir(parents=True, exist_ok=True)

    self._report_job_progress(job_id, 25.0, "training_stage1_yolo11n")
    if self._stage1_train_fn is not None:
      onnx_path, train_metrics = self._stage1_train_fn(
        dataset,
        local_ver_dir,
        self.cfg,
        COMMA4_STAGE1_INPUT_HW,
        self.stage1_epochs,
      )
    else:
      onnx_path, train_metrics = _default_ultralytics_student_train(
        dataset,
        local_ver_dir,
        self.cfg,
        COMMA4_STAGE1_INPUT_HW,
        self.stage1_epochs,
      )
    onnx_path = Path(onnx_path)
    if not onnx_path.is_file():
      raise FileNotFoundError(f"Stage-1 trainer did not produce ONNX file at {onnx_path}")

    self._report_job_progress(job_id, 50.0, "evaluating_stage1_4_gates")
    if self._stage1_eval_fn is not None:
      eval_metrics = dict(self._stage1_eval_fn(onnx_path, dataset, self.cfg))
    else:
      eval_metrics = evaluate_golden_wa_onnx(onnx_path, dataset, self.cfg, input_hw=COMMA4_STAGE1_INPUT_HW)

    combined = {**train_metrics, **eval_metrics, "stage": "stage1", "input_hw": list(COMMA4_STAGE1_INPUT_HW)}
    should_promote, gates_passed, _, _, promo_reason = evaluate_promotion_decision(combined, None)
    combined["promotion_reason"] = promo_reason

    # Copy winning ONNX to Y:\MaverickPilot\models\<version_id>\yolo11n_192x384_fp32.onnx
    shared_dst = self.cfg.models_dir / version_id / self.cfg.device_model_filename
    _, sha256 = copy_onnx_atomically(onnx_path, shared_dst)

    # Register via HTTP POST /api/models/register (never writes SQLite over SMB!)
    self.http.register_model(
      {
        "version_id": version_id,
        "onnx_path": f"/data/maverick/models/{version_id}/{self.cfg.device_model_filename}",
        "sha256": sha256,
        "metrics": combined,
        "gates_passed": bool(gates_passed),
        "promoted": bool(should_promote),
        "active_on_device": False,
      }
    )
    return version_id, {"version_id": version_id, "sha256": sha256, "gates_passed": gates_passed, "promoted": should_promote, **combined}

  def _run_stage2_head(
    self,
    job_id: str,
    head: str,
    job_work_dir: Path,
    progress_pct: float,
  ) -> tuple[str, dict[str, Any]]:
    assert head in ("tl", "sl")
    filename = self.cfg.stage2_tl_model_filename if head == "tl" else self.cfg.stage2_sl_model_filename
    self._report_job_progress(job_id, progress_pct, f"training_stage2_{head}")

    out_dir = job_work_dir / f"stage2_{head}"
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = job_work_dir / "crops"
    summary = self._stage2_train_fn(
      head,
      out_dir,
      crops_dir if crops_dir.is_dir() else None,
      self.cfg,
      self.stage2_epochs,
    )

    candidate_onnx = Path(str(summary.get("onnx_path", ""))) if summary.get("onnx_path") else (out_dir / filename)
    if not candidate_onnx.is_file():
      alt = out_dir / filename
      if alt.is_file():
        candidate_onnx = alt
      else:
        raise FileNotFoundError(f"Stage-2 ({head}) trainer did not produce {filename} under {out_dir}")

    # Copy both canonical filename and timestamped version into Y:\MaverickPilot\models\
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    version_id = f"stage2_{head}_{stamp}"
    _, sha256 = copy_onnx_atomically(candidate_onnx, self.cfg.models_dir / filename)
    copy_onnx_atomically(candidate_onnx, self.cfg.models_dir / version_id / filename)

    gates_ok = bool(summary.get("gates_passed", summary.get("cv2_ok", True)))
    metrics = {
      **summary,
      "stage": f"stage2_{head}",
      "filename": filename,
      "gates_passed": gates_ok,
    }
    self.http.register_model(
      {
        "version_id": version_id,
        "onnx_path": f"/data/maverick/models/{filename}",
        "sha256": sha256,
        "metrics": metrics,
        "gates_passed": gates_ok,
        "promoted": gates_ok,
        "active_on_device": False,
      }
    )
    return version_id, {"version_id": version_id, "sha256": sha256, "gates_passed": gates_ok, **summary}

  def execute_job(self, job: dict[str, Any]) -> WorkerCycleResult:
    """Execute a claimed training job under `PoliteGpuGuard` and report progress/completion."""
    job_id = str(job["job_id"])
    task = str(job.get("task", "all"))
    force_now = bool(job.get("force_now", False))
    force_manual = force_now or self.is_night_owl_active()

    job_work_dir = self.work_dir / job_id
    job_work_dir.mkdir(parents=True, exist_ok=True)
    registered_versions: list[str] = []
    combined_metrics: dict[str, Any] = {"task": task, "worker_id": self.worker_id}

    try:
      self._report_job_progress(job_id, 5.0, "fetching_approved_dataset")
      manifest = self.http.get_approved_dataset()
      counts = manifest.get("counts") or {}
      total_usable = int(counts.get("approved", 0)) + int(counts.get("hard_negative", 0))

      dataset: DatasetExportResult | None = None
      if task in ("stage1", "all"):
        self._report_job_progress(job_id, 12.0, "materializing_dataset")
        dataset = materialize_dataset_from_manifest(manifest, self.cfg, job_work_dir, http_client=self.http)
        combined_metrics["dataset"] = dataset.to_dict()

      self._report_job_progress(job_id, 18.0, "acquiring_rtx5080_lock")
      with self.gpu_guard.acquire(f"maverick_rtx5080_{job_id}", force_manual=force_manual):
        if task in ("stage1", "all"):
          assert dataset is not None
          vid, s1_metrics = self._run_stage1_task(job_id, dataset, job_work_dir)
          combined_metrics["stage1"] = s1_metrics
          if vid is not None:
            registered_versions.append(vid)

        if task in ("stage2_tl", "all"):
          vid_tl, tl_metrics = self._run_stage2_head(job_id, "tl", job_work_dir, 65.0)
          combined_metrics["stage2_tl"] = tl_metrics
          registered_versions.append(vid_tl)

        if task in ("stage2_sl", "all"):
          vid_sl, sl_metrics = self._run_stage2_head(job_id, "sl", job_work_dir, 85.0)
          combined_metrics["stage2_sl"] = sl_metrics
          registered_versions.append(vid_sl)

      combined_metrics["models_registered"] = list(registered_versions)
      if self._state.pop("last_auto_fail_ts", None) is not None:
        self._save_state()
      if total_usable > self.last_trained_approved_count:
        self.last_trained_approved_count = total_usable

      self.http.post_job_complete(
        job_id,
        {
          "status": "succeeded",
          "stage_label": "completed",
          "metrics": combined_metrics,
        },
      )
      self.send_heartbeat("idle", current_job_id=None, extra_meta={"last_job_id": job_id, "last_job_status": "succeeded"})
      return WorkerCycleResult(
        status="succeeded",
        worker_id=self.worker_id,
        job_id=job_id,
        task=task,
        models_registered=registered_versions,
        metrics=combined_metrics,
      )
    except GpuGuardError as exc:
      err = f"{type(exc).__name__}: {exc}"
      self.http.post_job_complete(
        job_id,
        {"status": "failed", "stage_label": "deferred_gpu_guard", "metrics": combined_metrics, "error": err},
      )
      self.send_heartbeat("deferred", current_job_id=None, extra_meta={"last_error": err})
      return WorkerCycleResult(
        status="deferred",
        worker_id=self.worker_id,
        job_id=job_id,
        task=task,
        reason=err,
        error=err,
        metrics=combined_metrics,
      )
    except Exception as exc:
      err = f"{type(exc).__name__}: {exc}"
      logger.exception("RTX 5080 training job %s failed: %s", job_id, exc)
      if str(job.get("requested_by", "")) == "night_owl_auto":
        self._state["last_auto_fail_ts"] = self._now_local().timestamp()
        self._save_state()
      try:
        self.http.post_job_complete(
          job_id,
          {"status": "failed", "stage_label": "failed", "metrics": combined_metrics, "error": err},
        )
      except Exception:
        pass
      try:
        self.send_heartbeat("error", current_job_id=None, extra_meta={"last_job_id": job_id, "last_error": err})
      except Exception:
        pass
      return WorkerCycleResult(
        status="failed",
        worker_id=self.worker_id,
        job_id=job_id,
        task=task,
        models_registered=registered_versions,
        error=err,
        metrics=combined_metrics,
      )

  def run_once(self) -> WorkerCycleResult:
    """Run one outbound heartbeat -> Night Owl auto-check -> poll -> execute cycle."""
    gpu_status = self.gpu_guard.get_gpu_status()
    if not gpu_status.get("available", False):
      reason = str(gpu_status.get("reason", "gpu_busy"))
      try:
        self.send_heartbeat("deferred", current_job_id=None, extra_meta={"defer_reason": reason})
      except Exception as exc:
        return WorkerCycleResult(status="unreachable", worker_id=self.worker_id, reason=reason, error=str(exc))
      return WorkerCycleResult(status="deferred", worker_id=self.worker_id, reason=reason)

    try:
      self.send_heartbeat("idle")
    except Exception as exc:
      return WorkerCycleResult(status="unreachable", worker_id=self.worker_id, error=str(exc))

    auto_triggered = False
    try:
      auto_triggered, _ = self._maybe_auto_enqueue_night_owl()
    except Exception as exc:
      logger.warning("Night Owl auto-trigger check failed: %s", exc)

    try:
      job = self.http.claim_next_train_job(self.worker_id)
    except Exception as exc:
      return WorkerCycleResult(status="unreachable", worker_id=self.worker_id, error=str(exc))

    if job is None:
      return WorkerCycleResult(status="idle", worker_id=self.worker_id, auto_triggered=auto_triggered)

    res = self.execute_job(job)
    res.auto_triggered = auto_triggered
    return res

  def run_forever(self, interval_s: float | None = None, *, max_cycles: int | None = None) -> int:
    """Poll `nr200` continuously every `rtx5080_worker_poll_s` seconds (default 60 s)."""
    poll_s = float(interval_s) if interval_s is not None else float(self.cfg.rtx5080_worker_poll_s)
    cycles = 0
    while max_cycles is None or cycles < max_cycles:
      t0 = time.monotonic()
      self.run_once()
      cycles += 1
      if max_cycles is not None and cycles >= max_cycles:
        break
      remaining = poll_s - (time.monotonic() - t0)
      if remaining > 0.0:
        self._sleep(remaining)
    return cycles


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    prog="rtx5080_worker",
    description="Outbound-only Windows RTX 5080 Training Worker for Maverick Dual-GPU Flywheel.",
  )
  parser.add_argument("--once", action="store_true", help="Run one heartbeat/poll/train cycle and exit")
  parser.add_argument("--nr200-url", type=str, default=None, help="Control Center URL (default http://192.168.86.58:8095)")
  parser.add_argument("--hot-root", type=Path, default=None, help="Shared hot root for static PNGs & models (default Y:\\MaverickPilot)")
  parser.add_argument("--worker-id", type=str, default=DEFAULT_RTX5080_WORKER_ID, help="Worker ID for heartbeats & job claims")
  parser.add_argument("--poll-interval", type=float, default=None, help="Poll interval in seconds (default 60)")
  parser.add_argument("--min-new-approved", type=int, default=None, help="Minimum new approved clips for Night Owl auto-train (default 20)")
  parser.add_argument("--work-dir", type=Path, default=None, help="Local scratch directory for dataset staging")
  args = parser.parse_args(argv)

  overrides: dict[str, Any] = {}
  if args.nr200_url:
    overrides["nr200_url"] = args.nr200_url.rstrip("/")
  if args.hot_root is not None:
    overrides["hot_root"] = args.hot_root
  cfg = FlywheelConfig.from_env(**overrides)

  worker = Rtx5080Worker(
    cfg,
    worker_id=args.worker_id,
    nr200_url=args.nr200_url,
    work_dir=args.work_dir,
    auto_train_min_new=args.min_new_approved,
  )
  if args.once:
    result = worker.run_once()
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.status not in ("failed",) else 1
  try:
    worker.run_forever(interval_s=args.poll_interval)
  except KeyboardInterrupt:
    pass
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
