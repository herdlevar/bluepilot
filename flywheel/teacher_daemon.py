"""Continuous RTX 4060 Teacher Auto-Labeling Daemon for `nr200` (`maverick-teacher-gpu`).

Polls `FlywheelDB` every 60 seconds for newly mined hard-case clips not yet queued
in `review_items`, runs `run_teacher_pass` on CUDA (`YOLO11x` with safe CPU fallback
when GPU is busy/OOM/unavailable), and records live worker heartbeats as
`nr200-rtx4060-teacher` for the `:8095` Control Center Dual-GPU Fleet bar.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import socket
import time
from typing import Any

from flywheel.config import FlywheelConfig
from flywheel.gpu_lock import PoliteGpuGuard
from flywheel.storage import FlywheelDB, ensure_directories, utc_now_iso
from flywheel.teacher_trainer import (
  TeacherBackendFn,
  UltralyticsTeacherBackend,
  VisualQaHookFn,
  run_teacher_pass,
)

logger = logging.getLogger(__name__)

DEFAULT_TEACHER_WORKER_ID = "nr200-rtx4060-teacher"
DEFAULT_TEACHER_POLL_INTERVAL_S = 60.0


def detect_gpu_info() -> dict[str, Any]:
  """Detect CUDA GPU availability and device name safely (no crash if torch absent)."""
  try:
    import torch  # type: ignore[import-not-found]
    if torch.cuda.is_available():
      name = str(torch.cuda.get_device_name(0))
      return {"cuda_available": True, "gpu_name": name, "device": "0"}
  except Exception:
    pass
  return {"cuda_available": False, "gpu_name": "CPU fallback", "device": "cpu"}


class CudaFallbackTeacherBackend:
  """YOLO11x Teacher wrapper that prefers CUDA and falls back safely to CPU if GPU is busy."""

  def __init__(
    self,
    weights: str | Path = "yolo11x.pt",
    *,
    conf_threshold: float = 0.20,
    inner_backend: Any | None = None,
  ) -> None:
    self.weights = str(weights)
    self.conf_threshold = float(conf_threshold)
    self._inner = inner_backend if inner_backend is not None else UltralyticsTeacherBackend(
      weights=self.weights,
      conf_threshold=self.conf_threshold,
    )
    self.used_cpu_fallback: bool = False
    self.active_device: str = "auto"

  def __call__(self, image_path: Path, clip: dict[str, Any], cfg: FlywheelConfig) -> list[dict[str, Any]]:
    try:
      res = self._inner(image_path, clip, cfg)
      self.active_device = str(getattr(self._inner, "_device", self.active_device))
      return res
    except RuntimeError as exc:
      msg = str(exc).lower()
      cuda_related = any(tok in msg for tok in ("cuda", "out of memory", "cudnn", "gpu", "cublas", "busy"))
      if not cuda_related or self.used_cpu_fallback:
        raise
      logger.warning("Teacher CUDA error on %s (%s); falling back safely to CPU", image_path.name, exc)
      self.used_cpu_fallback = True
      self.active_device = "cpu"
      if hasattr(self._inner, "_device"):
        self._inner._device = "cpu"
      if hasattr(self._inner, "_model") and self._inner._model is not None:
        try:
          self._inner._model.to("cpu")
        except Exception:
          pass
      return self._inner(image_path, clip, cfg)


@dataclass(slots=True)
class TeacherCycleResult:
  """Structured report from one `TeacherDaemon.run_once()` poll cycle."""

  status: str
  worker_id: str
  clips_seen: int = 0
  items_queued: int = 0
  qa_refined_clips: int = 0
  skipped_missing_images: int = 0
  device: str = "cpu"
  used_cpu_fallback: bool = False
  error: str = ""
  timestamp: str = ""

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


class TeacherDaemon:
  """Always-on `nr200` RTX 4060 Teacher labeling daemon updating `FlywheelDB.workers`."""

  def __init__(
    self,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    *,
    worker_id: str = DEFAULT_TEACHER_WORKER_ID,
    teacher_weights: str | Path = "yolo11x.pt",
    limit: int = 200,
    min_conf: float = 0.20,
    gpu_guard: PoliteGpuGuard | None = None,
    teacher_backend: TeacherBackendFn | None = None,
    visual_qa_hook: VisualQaHookFn | None = None,
    gpu_info_fn: Callable[[], dict[str, Any]] | None = None,
    hostname: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
  ) -> None:
    self.db = db
    self.cfg = cfg
    self.worker_id = str(worker_id)
    self.teacher_weights = str(teacher_weights)
    self.limit = max(1, int(limit))
    self.min_conf = float(min_conf)
    self._gpu_info_fn = gpu_info_fn or detect_gpu_info
    self.hostname = hostname or socket.gethostname()
    self._sleep = sleep_fn
    self._visual_qa_hook = visual_qa_hook
    self._teacher_backend = teacher_backend
    self._total_labeled = 0

    if gpu_guard is not None:
      self._gpu_guard = gpu_guard
    else:
      # Container-local lock on nr200 (never contends with PC Doomsday miner_guard)
      self._gpu_guard = PoliteGpuGuard(
        cfg,
        lock_file=cfg.logs_dir / "teacher_gpu.lock",
        use_miner_guard=False,
        process_lister=lambda: [],
      )

  def _resolve_backend(self) -> Any:
    if self._teacher_backend is not None:
      return self._teacher_backend
    return CudaFallbackTeacherBackend(weights=self.teacher_weights, conf_threshold=self.min_conf)

  def send_heartbeat(
    self,
    status: str = "idle",
    *,
    current_job_id: str | None = None,
    extra_meta: dict[str, Any] | None = None,
  ) -> dict[str, Any]:
    gpu_info = self._gpu_info_fn()
    meta: dict[str, Any] = {
      "role": "teacher_auto_labeler",
      "cuda_available": bool(gpu_info.get("cuda_available", False)),
      "device": str(gpu_info.get("device", "cpu")),
      "teacher_weights": self.teacher_weights,
      "total_labeled": self._total_labeled,
    }
    if extra_meta:
      meta.update(extra_meta)
    return self.db.upsert_worker_heartbeat(
      self.worker_id,
      hostname=self.hostname,
      gpu_name=str(gpu_info.get("gpu_name", "RTX 4060")),
      status=status,
      current_job_id=current_job_id,
      meta=meta,
    )

  def run_once(self) -> TeacherCycleResult:
    """Poll for unqueued mined clips, auto-label via Teacher, and update heartbeat."""
    ensure_directories(self.cfg, include_cold=False)
    gpu_info = self._gpu_info_fn()
    device = str(gpu_info.get("device", "cpu"))
    now_iso = utc_now_iso()

    unqueued = self.db.list_mined_clips(unqueued_only=True, limit=self.limit)
    if not unqueued:
      self.send_heartbeat("idle", extra_meta={"clips_pending_teacher": 0, "last_cycle_items": 0})
      return TeacherCycleResult(
        status="noop",
        worker_id=self.worker_id,
        clips_seen=0,
        items_queued=0,
        device=device,
        timestamp=now_iso,
      )

    self.send_heartbeat(
      "labeling",
      current_job_id=f"teacher-batch-{len(unqueued)}",
      extra_meta={"clips_pending_teacher": len(unqueued)},
    )
    backend = self._resolve_backend()
    try:
      res = run_teacher_pass(
        self.db,
        self.cfg,
        force_manual=True,
        gpu_guard=self._gpu_guard,
        teacher_backend=backend,
        visual_qa_hook=self._visual_qa_hook,
        teacher_weights=self.teacher_weights,
        limit=self.limit,
        min_conf=self.min_conf,
      )
      self._total_labeled += int(res.items_queued)
      used_fallback = bool(getattr(backend, "used_cpu_fallback", False))
      eff_device = "cpu" if used_fallback else str(getattr(backend, "active_device", device))
      self.send_heartbeat(
        "idle",
        current_job_id=None,
        extra_meta={
          "clips_pending_teacher": 0,
          "last_cycle_items": res.items_queued,
          "used_cpu_fallback": used_fallback,
          "device": eff_device,
        },
      )
      return TeacherCycleResult(
        status=res.status,
        worker_id=self.worker_id,
        clips_seen=res.clips_seen,
        items_queued=res.items_queued,
        qa_refined_clips=res.qa_refined_clips,
        skipped_missing_images=res.skipped_missing_images,
        device=eff_device,
        used_cpu_fallback=used_fallback,
        timestamp=utc_now_iso(),
      )
    except Exception as exc:
      logger.exception("TeacherDaemon cycle failed: %s", exc)
      self.send_heartbeat(
        "error",
        current_job_id=None,
        extra_meta={"last_error": f"{type(exc).__name__}: {exc}"},
      )
      return TeacherCycleResult(
        status="error",
        worker_id=self.worker_id,
        clips_seen=len(unqueued),
        device=device,
        used_cpu_fallback=bool(getattr(backend, "used_cpu_fallback", False)),
        error=f"{type(exc).__name__}: {exc}",
        timestamp=utc_now_iso(),
      )

  def run_forever(self, interval_s: float = DEFAULT_TEACHER_POLL_INTERVAL_S, *, max_cycles: int | None = None) -> int:
    """Continuously poll every `interval_s` seconds (default 60 s)."""
    cycles = 0
    while max_cycles is None or cycles < max_cycles:
      t0 = time.monotonic()
      self.run_once()
      cycles += 1
      if max_cycles is not None and cycles >= max_cycles:
        break
      remaining = float(interval_s) - (time.monotonic() - t0)
      if remaining > 0.0:
        self._sleep(remaining)
    return cycles


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    prog="teacher_daemon",
    description="Continuous RTX 4060 Teacher auto-labeling daemon for nr200.",
  )
  parser.add_argument("--once", action="store_true", help="Run one poll/label cycle and exit")
  parser.add_argument("--interval", type=float, default=DEFAULT_TEACHER_POLL_INTERVAL_S, help="Poll interval in seconds (default 60)")
  parser.add_argument("--hot-root", type=Path, default=None, help="Override Flywheel hot root")
  parser.add_argument("--worker-id", type=str, default=DEFAULT_TEACHER_WORKER_ID, help="Worker ID for heartbeat reporting")
  parser.add_argument("--teacher-weights", type=str, default="yolo11x.pt", help="YOLO11x teacher checkpoint path")
  parser.add_argument("--limit", type=int, default=200, help="Max unqueued clips to label per cycle")
  parser.add_argument("--min-conf", type=float, default=0.20, help="Minimum teacher box confidence")
  args = parser.parse_args(argv)

  overrides: dict[str, Any] = {}
  if args.hot_root is not None:
    overrides["hot_root"] = args.hot_root
  cfg = FlywheelConfig.from_env(**overrides)
  ensure_directories(cfg, include_cold=False)

  with FlywheelDB(cfg.db_path) as db:
    daemon = TeacherDaemon(
      db,
      cfg,
      worker_id=args.worker_id,
      teacher_weights=args.teacher_weights,
      limit=args.limit,
      min_conf=args.min_conf,
    )
    if args.once:
      result = daemon.run_once()
      print(json.dumps(result.to_dict(), indent=2))
      return 0 if result.status != "error" else 1
    try:
      daemon.run_forever(interval_s=args.interval)
    except KeyboardInterrupt:
      pass
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
