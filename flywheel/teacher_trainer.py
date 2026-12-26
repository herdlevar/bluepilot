#!/usr/bin/env python3
"""Teacher labeling, YOLO11n student fine-tuning, 4-Gate Golden WA eval, and atomic hot-push.

Part of the Maverick Continuous Self-Improving Flywheel (`flywheel/`):
  1. `run_teacher_pass`: acquires `PoliteGpuGuard` (shared `gpu_work.lock` + Night Owl
     window), runs large Teacher (`YOLO11x` + optional multimodal visual QA hook for
     night/glare & `stop_ahead_w3_1`), and queues proposals into `review_items`.
  2. `export_approved_dataset`: exports `approved` + `hard_negative` (empty `.txt`
     labels) into YOLO `dataset.yaml` train/val splits while preserving the frozen
     `golden` validation set and optional replay buffer.
  3. `train_and_evaluate_student`: acquires `PoliteGpuGuard`, fine-tunes `yolo11n`
     at `192x384`, exports `opset 12` FP32 ONNX via `model_tools`, runs Golden WA
     eval + 4-Gate Replay Bench vs active model, and enforces strict promotion
     (`strictly_better AND zero_fp_regression AND all_4_gates_pass`).
  4. `hot_push_model` & `rollback_model`: checks `V_batt >= 12.45 V` via SSH, stages
     `.onnx.new`, verifies SHA256 on comma four, backs up `.prev.onnx`, atomically
     swaps, and updates `model_manifest.json` + `FlywheelDB`.
"""
from __future__ import annotations

import argparse
import base64
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any
import urllib.request

import numpy as np

from bluepilot.selfdrive.anticipate.model_tools import (
  COMMA4_STAGE1_INPUT_HW,
  ModelArtifactEntry,
  ModelManifest,
  compute_sha256,
  export_yolo_to_onnx,
  save_manifest,
)
from bluepilot.selfdrive.anticipate.replay_bench import run_synthetic_suite
from bluepilot.selfdrive.anticipate.types import TrafficLightState
from bluepilot.selfdrive.anticipate.vision_daemon import (
  HorizonCropper,
  Stage1Config,
  Stage1Detector,
  analyze_traffic_light_hsv,
  compute_iou_xyxy,
)
from flywheel.config import FlywheelConfig
from flywheel.gpu_lock import GpuGuardError, PoliteGpuGuard
from flywheel.storage import FlywheelDB, ensure_directories, utc_now_iso

logger = logging.getLogger(__name__)

# COCO 80-class -> WA MUTCD base mapping for pretrained YOLO11x Teacher
TEACHER_COCO80_BASE_MAP: dict[int, str] = {
  2: "vehicle_rear",
  5: "vehicle_rear",
  7: "vehicle_rear",
  9: "traffic_light",
  11: "stop_sign",
}

_AMBIGUOUS_REASONS: frozenset[str] = frozenset({
  "osm_hit_vision_miss",
  "yellow_transition",
  "borderline_or_hard_negative",
  "night_glare",
})

STOP_AND_RED_CLASSES: frozenset[str] = frozenset({
  "stop_sign",
  "traffic_light_red",
  "traffic_light_red_left",
})

RARE_SAFETY_CLASSES: tuple[str, ...] = (
  "stop_sign",
  "traffic_light_red",
  "traffic_light_red_left",
  "traffic_light_yellow",
  "traffic_light_green",
  "speed_limit_sign",
  "stop_ahead_w3_1",
)
DEFAULT_STAGE1_EPOCHS: int = 60
DEFAULT_MIN_STOP_AND_RED_RECALL_PROMOTE: float = 0.50


def remap_box_to_horizon_crop(
  box: dict[str, Any],
  cfg: FlywheelConfig,
  *,
  x_min: float = 0.05,
  x_max: float = 0.95,
  y_min: float = 0.22,
  y_max: float = 0.68,
  min_visible_frac: float = 0.25,
) -> dict[str, Any] | None:
  """Clip and remap a full-frame normalized box dict into `HorizonCropper` crop coordinates."""
  norm = normalize_box_dict(box, cfg)
  if norm is None:
    return None
  bx1, by1, bx2, by2 = (float(v) for v in norm["bbox_norm"])
  orig_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
  if orig_area <= 0.0:
    return None

  cx1 = max(float(x_min), bx1)
  cy1 = max(float(y_min), by1)
  cx2 = min(float(x_max), bx2)
  cy2 = min(float(y_max), by2)
  inter_w = cx2 - cx1
  inter_h = cy2 - cy1
  if inter_w <= 0.0 or inter_h <= 0.0:
    return None
  if (inter_w * inter_h) / orig_area < float(min_visible_frac):
    return None

  crop_w = max(1e-6, float(x_max) - float(x_min))
  crop_h = max(1e-6, float(y_max) - float(y_min))
  rx1 = max(0.0, min(1.0, (cx1 - float(x_min)) / crop_w))
  ry1 = max(0.0, min(1.0, (cy1 - float(y_min)) / crop_h))
  rx2 = max(0.0, min(1.0, (cx2 - float(x_min)) / crop_w))
  ry2 = max(0.0, min(1.0, (cy2 - float(y_min)) / crop_h))
  if (rx2 - rx1) < 0.004 or (ry2 - ry1) < 0.004:
    return None

  out = dict(norm)
  out["bbox_norm"] = [round(rx1, 6), round(ry1, 6), round(rx2, 6), round(ry2, 6)]
  return out


def crop_image_to_horizon_roi(
  src_img: Path,
  dst_img: Path,
  *,
  target_hw: tuple[int, int] = COMMA4_STAGE1_INPUT_HW,
) -> bool:
  """Crop an image with `HorizonCropper` and resize directly to `target_hw` (H, W) matching `Stage1Detector`."""
  src = Path(src_img)
  dst = Path(dst_img)
  dst.parent.mkdir(parents=True, exist_ok=True)
  rgb = _load_rgb_array(src)
  if rgb is None:
    if src.resolve() != dst.resolve():
      shutil.copy2(src, dst)
    return False

  crop, _meta = HorizonCropper().crop(rgb)
  out_h, out_w = int(target_hw[0]), int(target_hw[1])
  try:
    import cv2  # type: ignore[import-not-found]
    resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(dst), bgr):
      raise RuntimeError(f"cv2.imwrite failed for {dst}")
    return True
  except ImportError:
    pass

  from PIL import Image  # type: ignore[import-not-found]
  im = Image.fromarray(crop).resize((out_w, out_h), Image.Resampling.BILINEAR)
  im.save(dst)
  return True


def oversample_rare_train_split(
  img_dir: Path,
  lbl_dir: Path,
  cfg: FlywheelConfig,
  *,
  target_per_class: int = 80,
  max_repeat_per_image: int = 15,
  rare_classes: Sequence[str] = RARE_SAFETY_CLASSES,
) -> dict[str, Any]:
  """Duplicate rare safety-class images strictly inside `train` to counter vehicle_rear imbalance."""
  rare_cids = {cfg.class_to_id[c] for c in rare_classes if c in cfg.class_to_id}
  if not rare_cids or not lbl_dir.is_dir() or not img_dir.is_dir():
    return {"added_copies": 0, "rare_class_counts_before": {}, "rare_class_counts_after": {}}

  img_by_stem: dict[str, Path] = {}
  for p in sorted(img_dir.iterdir()):
    if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
      img_by_stem[p.stem] = p

  class_counts_before: dict[int, int] = {}
  img_rare_cids: dict[str, set[int]] = {}
  for lbl_path in sorted(lbl_dir.glob("*.txt")):
    stem = lbl_path.stem
    if stem not in img_by_stem:
      continue
    present: set[int] = set()
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
      parts = line.strip().split()
      if len(parts) != 5:
        continue
      try:
        cid = int(parts[0])
      except ValueError:
        continue
      if cid in rare_cids:
        present.add(cid)
    if present:
      img_rare_cids[stem] = present
      for cid in present:
        class_counts_before[cid] = class_counts_before.get(cid, 0) + 1

  repeat_by_cid: dict[int, int] = {}
  for cid, cnt in class_counts_before.items():
    if 0 < cnt < int(target_per_class):
      repeat_by_cid[cid] = min(
        int(max_repeat_per_image),
        max(0, int(math.ceil(float(target_per_class) / float(cnt))) - 1),
      )

  class_counts_after = dict(class_counts_before)
  added_copies = 0
  for stem, present in sorted(img_rare_cids.items()):
    repeats = max((repeat_by_cid.get(cid, 0) for cid in present), default=0)
    if repeats <= 0:
      continue
    src_img = img_by_stem[stem]
    src_lbl = lbl_dir / f"{stem}.txt"
    for k in range(1, repeats + 1):
      copy_stem = f"{stem}_os{k}"
      dst_img = img_dir / f"{copy_stem}{src_img.suffix}"
      dst_lbl = lbl_dir / f"{copy_stem}.txt"
      if not dst_img.exists():
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)
        added_copies += 1
        for cid in present:
          class_counts_after[cid] = class_counts_after.get(cid, 0) + 1

  def _named(counts: dict[int, int]) -> dict[str, int]:
    return {cfg.wa_mutcd_classes[cid]: cnt for cid, cnt in sorted(counts.items()) if 0 <= cid < len(cfg.wa_mutcd_classes)}

  return {
    "added_copies": added_copies,
    "rare_class_counts_before": _named(class_counts_before),
    "rare_class_counts_after": _named(class_counts_after),
  }

# Type aliases for pluggable backends (enables deterministic offline unit testing)
TeacherBackendFn = Callable[[Path, dict[str, Any], FlywheelConfig], list[dict[str, Any]]]
VisualQaHookFn = Callable[[Path, dict[str, Any], list[dict[str, Any]], FlywheelConfig], list[dict[str, Any]]]
TrainBackendFn = Callable[["DatasetExportResult", Path, FlywheelConfig, tuple[int, int], int], tuple[Path, dict[str, Any]]]
EvalBackendFn = Callable[[Path, "DatasetExportResult", FlywheelConfig], dict[str, Any]]
SshRunnerFn = Callable[[FlywheelConfig, str], tuple[int, str, str]]
ScpRunnerFn = Callable[[FlywheelConfig, Path, str], tuple[int, str, str]]
VoltageProbeFn = Callable[[FlywheelConfig], float | None]


@dataclass
class TeacherPassResult:
  status: str
  clips_seen: int = 0
  items_queued: int = 0
  qa_refined_clips: int = 0
  skipped_missing_images: int = 0
  item_ids: list[str] = field(default_factory=list)
  reason: str = ""

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


@dataclass
class DatasetExportResult:
  dataset_dir: str
  dataset_yaml: str
  train_count: int = 0
  val_count: int = 0
  golden_count: int = 0
  approved_count: int = 0
  hard_negative_count: int = 0
  replay_buffer_count: int = 0
  total_boxes: int = 0
  skipped_missing_images: int = 0

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


@dataclass
class StudentTrainResult:
  status: str
  version_id: str = ""
  onnx_path: str = ""
  sha256: str = ""
  dataset: dict[str, Any] = field(default_factory=dict)
  metrics: dict[str, Any] = field(default_factory=dict)
  active_metrics: dict[str, Any] = field(default_factory=dict)
  gates_passed: bool = False
  strictly_better: bool = False
  zero_fp_regression: bool = False
  should_promote: bool = False
  reason: str = ""

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


@dataclass
class HotPushResult:
  ok: bool
  action: str
  version_id: str = ""
  remote_path: str = ""
  backup_path: str = ""
  sha256: str = ""
  device_sha256: str = ""
  voltage_v: float | None = None
  reason: str = ""

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


def _clamp01(value: float) -> float:
  return max(0.0, min(1.0, float(value)))


def normalize_box_dict(box: dict[str, Any], cfg: FlywheelConfig) -> dict[str, Any] | None:
  """Normalize a teacher/human box dict to canonical WA MUTCD normalized `[x1, y1, x2, y2]` schema."""
  class_map = cfg.class_to_id
  cls_name = str(box.get("cls", "")).strip()
  if cls_name not in class_map:
    cid_raw = box.get("class_id")
    if isinstance(cid_raw, int) and 0 <= cid_raw < len(cfg.wa_mutcd_classes):
      cls_name = cfg.wa_mutcd_classes[cid_raw]
    else:
      return None

  coords = box.get("bbox_norm")
  if coords is not None and len(coords) == 4:
    x1, y1, x2, y2 = (_clamp01(coords[0]), _clamp01(coords[1]), _clamp01(coords[2]), _clamp01(coords[3]))
  elif "yolo_xywh" in box and len(box["yolo_xywh"]) == 4:
    cx, cy, bw, bh = (float(v) for v in box["yolo_xywh"])
    x1, y1 = _clamp01(cx - 0.5 * bw), _clamp01(cy - 0.5 * bh)
    x2, y2 = _clamp01(cx + 0.5 * bw), _clamp01(cy + 0.5 * bh)
  else:
    return None

  if x2 <= x1 + 1e-5 or y2 <= y1 + 1e-5:
    return None

  return {
    "cls": cls_name,
    "class_id": class_map[cls_name],
    "confidence": round(_clamp01(float(box.get("confidence", 1.0))), 4),
    "bbox_norm": [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)],
    "source": str(box.get("source", "teacher")),
    "qa_note": str(box.get("qa_note", "")),
  }


def box_norm_to_yolo_line(box: dict[str, Any], cfg: FlywheelConfig) -> str | None:
  """Convert a normalized box dict to one YOLO label line `cls cx cy w h`."""
  norm = normalize_box_dict(box, cfg)
  if norm is None:
    return None
  x1, y1, x2, y2 = norm["bbox_norm"]
  cx = 0.5 * (x1 + x2)
  cy = 0.5 * (y1 + y2)
  bw = x2 - x1
  bh = y2 - y1
  return f"{norm['class_id']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _load_rgb_array(image_path: Path) -> np.ndarray | None:
  try:
    from PIL import Image  # type: ignore[import-not-found]
    with Image.open(image_path) as im:
      return np.asarray(im.convert("RGB"), dtype=np.uint8)
  except ImportError:
    pass
  try:
    import cv2  # type: ignore[import-not-found]
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
      return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  except ImportError:
    return None


def _classify_traffic_light_crop_to_wa_class(rgb: np.ndarray, bbox_norm: Sequence[float]) -> str:
  """Refine generic COCO `traffic_light` box into WA MUTCD color class via raw-crop HSV."""
  h, w = rgb.shape[:2]
  x1 = max(0, min(w - 1, int(bbox_norm[0] * w)))
  y1 = max(0, min(h - 1, int(bbox_norm[1] * h)))
  x2 = max(x1 + 1, min(w, int(bbox_norm[2] * w)))
  y2 = max(y1 + 1, min(h, int(bbox_norm[3] * h)))
  state, conf, _ = analyze_traffic_light_hsv(rgb[y1:y2, x1:x2])
  if conf >= 0.40:
    if state == TrafficLightState.RED:
      return "traffic_light_red"
    if state == TrafficLightState.YELLOW:
      return "traffic_light_yellow"
    if state == TrafficLightState.GREEN:
      return "traffic_light_green"
    if state in (TrafficLightState.RED_LEFT, TrafficLightState.GREEN_LEFT):
      return "traffic_light_left"
  return "traffic_light_red"


def is_ego_hood_box(bbox_norm: Sequence[float]) -> bool:
  """Return True if a normalized `[x1, y1, x2, y2]` box matches the Maverick's own hood/dash."""
  if len(bbox_norm) != 4:
    return False
  x1, y1, x2, y2 = (_clamp01(bbox_norm[0]), _clamp01(bbox_norm[1]), _clamp01(bbox_norm[2]), _clamp01(bbox_norm[3]))
  w = x2 - x1
  if y2 >= 0.88 and w >= 0.50:
    return True
  if y2 >= 0.88 and y1 >= 0.58 and w >= 0.35:
    return True
  if y1 >= 0.72 and y2 >= 0.93:
    return True
  return False


def _analyze_vehicle_crop_lights(rgb: np.ndarray, bbox_norm: Sequence[float]) -> tuple[float, float]:
  """Return `(white_headlight_frac, red_taillight_frac)` in the lower edge light strips."""
  h, w = rgb.shape[:2]
  x1 = max(0, min(w - 1, int(bbox_norm[0] * w)))
  y1 = max(0, min(h - 1, int(bbox_norm[1] * h)))
  x2 = max(x1 + 1, min(w, int(bbox_norm[2] * w)))
  y2 = max(y1 + 1, min(h, int(bbox_norm[3] * h)))
  crop = rgb[y1:y2, x1:x2]
  ch, cw = crop.shape[:2]
  if ch < 20 or cw < 20:
    return 0.0, 0.0

  ry1, ry2 = int(0.35 * ch), int(0.85 * ch)
  lw = max(1, int(0.34 * cw))
  rw = min(cw - 1, int(0.66 * cw))
  left_strip = crop[ry1:ry2, :lw]
  right_strip = crop[ry1:ry2, rw:]
  pixels = np.concatenate([left_strip.reshape(-1, 3), right_strip.reshape(-1, 3)], axis=0)
  if pixels.size == 0:
    return 0.0, 0.0

  r = pixels[:, 0].astype(np.int16)
  g = pixels[:, 1].astype(np.int16)
  b = pixels[:, 2].astype(np.int16)
  c_max = np.maximum(np.maximum(r, g), b)
  c_min = np.minimum(np.minimum(r, g), b)
  white_hl_mask = (r > 215) & (g > 215) & (b > 205) & ((c_max - c_min) < 45)
  red_tl_mask = (r > 130) & ((r - g) > 42) & ((r - b) > 42)
  total = float(pixels.shape[0])
  return float(np.count_nonzero(white_hl_mask) / total), float(np.count_nonzero(red_tl_mask) / total)


def filter_vehicle_rear_proposal(
  bbox_norm: Sequence[float],
  rgb: np.ndarray | None = None,
  *,
  default_img_wh: tuple[int, int] = (1344, 760),
) -> tuple[bool, str]:
  """Filter out ego-hood, side-profile, headlight-front, and oncoming left-lane car false positives."""
  if len(bbox_norm) != 4:
    return False, "invalid_box"
  x1, y1, x2, y2 = (_clamp01(bbox_norm[0]), _clamp01(bbox_norm[1]), _clamp01(bbox_norm[2]), _clamp01(bbox_norm[3]))
  w = x2 - x1
  h = y2 - y1
  if w <= 0.0 or h <= 0.0:
    return False, "invalid_box"

  if is_ego_hood_box((x1, y1, x2, y2)):
    return False, "ego_hood"

  img_w, img_h = (int(rgb.shape[1]), int(rgb.shape[0])) if rgb is not None else default_img_wh
  ar_px = (w * max(1, img_w)) / max(1e-6, h * max(1, img_h))
  if ar_px > 1.85:
    return False, "side_profile"

  white_hl_frac, red_tl_frac = _analyze_vehicle_crop_lights(rgb, (x1, y1, x2, y2)) if rgb is not None else (0.0, 0.0)
  if white_hl_frac >= 0.012 and white_hl_frac > red_tl_frac * 2.5:
    return False, "headlights_front"

  x_center = 0.5 * (x1 + x2)
  if x_center < 0.40:
    if not (red_tl_frac >= 0.015 and red_tl_frac > white_hl_frac * 1.5):
      return False, "oncoming_left_lane"

  if x_center > 0.88 and w < 0.14:
    return False, "far_right_parked"

  return True, "ok"


def sanitize_review_proposals(
  proposals: Sequence[dict[str, Any]],
  image_path: Path | None = None,
  *,
  load_image: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
  """Keep non-vehicle boxes untouched while dropping invalid/non-rear `vehicle_rear` proposals."""
  kept: list[dict[str, Any]] = []
  dropped: dict[str, int] = {}
  rgb: np.ndarray | None = None
  rgb_loaded = False

  for box in proposals:
    cls_name = str(box.get("cls", "")).strip()
    coords = box.get("bbox_norm")
    if cls_name != "vehicle_rear" or not isinstance(coords, (list, tuple)) or len(coords) != 4:
      kept.append(box)
      continue
    if load_image and not rgb_loaded and image_path is not None and image_path.is_file():
      rgb = _load_rgb_array(image_path)
      rgb_loaded = True
    keep, reason = filter_vehicle_rear_proposal(coords, rgb)
    if keep:
      kept.append(box)
    else:
      dropped[reason] = dropped.get(reason, 0) + 1
  return kept, dropped


class UltralyticsTeacherBackend:
  """Default RTX 5080 Teacher detector wrapping `ultralytics.YOLO('yolo11x.pt')`."""

  def __init__(self, weights: str | Path = "yolo11x.pt", conf_threshold: float = 0.20) -> None:
    self.weights = str(weights)
    self.conf_threshold = float(conf_threshold)
    self._model: Any = None
    self._device: str = "cpu"

  def _ensure_loaded(self) -> None:
    if self._model is not None:
      return
    try:
      from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
      raise RuntimeError(
        "ultralytics is required for the default YOLO11x teacher backend. "
        "Install with `pip install ultralytics` or pass a custom `teacher_backend`."
      ) from exc

    device = "cpu"
    try:
      import torch  # type: ignore[import-not-found]
      if torch.cuda.is_available():
        device = "0"
    except ImportError:
      pass
    self._device = device
    self._model = YOLO(self.weights)

  def __call__(self, image_path: Path, clip: dict[str, Any], cfg: FlywheelConfig) -> list[dict[str, Any]]:
    del clip
    self._ensure_loaded()
    assert self._model is not None
    results = self._model.predict(
      source=str(image_path),
      conf=self.conf_threshold,
      device=self._device,
      verbose=False,
    )
    if not results:
      return []

    rgb = _load_rgb_array(image_path)
    res0 = results[0]
    boxes = getattr(res0, "boxes", None)
    if boxes is None or len(boxes) == 0:
      return []

    xyxyn = boxes.xyxyn.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    cids = boxes.cls.cpu().numpy().astype(int)
    names = getattr(res0, "names", {}) or {}

    proposals: list[dict[str, Any]] = []
    for box_xyxy, conf, cid in zip(xyxyn, confs, cids, strict=True):
      raw_name = str(names.get(int(cid), "")).strip()
      if raw_name in cfg.class_to_id:
        wa_cls = raw_name
      else:
        mapped = TEACHER_COCO80_BASE_MAP.get(int(cid))
        if mapped is None:
          continue
        if mapped == "traffic_light":
          wa_cls = _classify_traffic_light_crop_to_wa_class(rgb, box_xyxy) if rgb is not None else "traffic_light_red"
        elif mapped == "vehicle_rear":
          keep, _ = filter_vehicle_rear_proposal(box_xyxy, rgb)
          if not keep:
            continue
          wa_cls = mapped
        else:
          wa_cls = mapped

      norm = normalize_box_dict(
        {
          "cls": wa_cls,
          "confidence": float(conf),
          "bbox_norm": [float(v) for v in box_xyxy],
          "source": "yolo11x",
        },
        cfg,
      )
      if norm is not None:
        proposals.append(norm)
    return proposals


class GeminiVisualQaHook:
  """Optional stdlib Gemini multimodal visual QA hook for ambiguous night/glare & W3-1 signs.

  Only contacts the network when explicitly instantiated and passed as `visual_qa_hook`.
  Degrades cleanly (returning original proposals untouched) on network or parse errors.
  """

  def __init__(
    self,
    api_key: str | None = None,
    model: str = "gemini-2.5-flash",
    timeout_s: float = 20.0,
  ) -> None:
    self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
    self.model = model
    self.timeout_s = float(timeout_s)

  def __call__(
    self,
    image_path: Path,
    clip: dict[str, Any],
    proposals: list[dict[str, Any]],
    cfg: FlywheelConfig,
  ) -> list[dict[str, Any]]:
    if not self.api_key or not image_path.is_file():
      return proposals

    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = (
      "You are auditing a Washington State road frame for Ford Maverick ADAS training. "
      f"Allowed classes: {', '.join(cfg.wa_mutcd_classes)}. "
      "Distinguish true traffic signals from OM-3 yellow/black hazard markers or reflective mailboxes, "
      "and label yellow diamond 'Stop Ahead' signs as stop_ahead_w3_1. "
      f"Existing proposals: {json.dumps(proposals)}. "
      f"Clip reason: {clip.get('reason', '')}. "
      "Return strictly a JSON array of objects with keys cls, confidence, bbox_norm ([x1,y1,x2,y2] in 0..1), qa_note."
    )
    body = {
      "contents": [{
        "parts": [
          {"text": prompt},
          {"inline_data": {"mime_type": "image/png", "data": img_b64}},
        ],
      }],
      "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
    req = urllib.request.Request(
      url,
      data=json.dumps(body).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    try:
      with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
      text = payload["candidates"][0]["content"]["parts"][0]["text"]
      parsed = json.loads(text)
      if not isinstance(parsed, list):
        return proposals
      refined: list[dict[str, Any]] = []
      for item in parsed:
        if isinstance(item, dict):
          item.setdefault("source", "gemini_qa")
          norm = normalize_box_dict(item, cfg)
          if norm is not None:
            refined.append(norm)
      return refined
    except Exception as exc:
      logger.warning("GeminiVisualQaHook failed for %s: %s", image_path.name, exc)
      return proposals


def _should_invoke_visual_qa(
  clip: dict[str, Any],
  proposals: Sequence[dict[str, Any]],
  ambiguous_conf_range: tuple[float, float],
) -> bool:
  reason = str(clip.get("reason", "")).lower()
  if any(tag in reason for tag in _AMBIGUOUS_REASONS):
    return True
  if not proposals and "miss" in reason:
    return True
  lo, hi = ambiguous_conf_range
  return any(lo <= float(p.get("confidence", 1.0)) <= hi for p in proposals)


def run_teacher_pass(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  *,
  force_manual: bool = False,
  gpu_guard: PoliteGpuGuard | None = None,
  teacher_backend: TeacherBackendFn | None = None,
  visual_qa_hook: VisualQaHookFn | None = None,
  teacher_weights: str | Path = "yolo11x.pt",
  limit: int = 200,
  ambiguous_conf_range: tuple[float, float] = (0.20, 0.65),
  min_conf: float = 0.20,
) -> TeacherPassResult:
  """Run RTX 5080 Teacher labeling over unqueued mined clips and populate `review_items`."""
  ensure_directories(cfg, include_cold=False)
  clips = db.list_mined_clips(unqueued_only=True, limit=limit)
  if not clips:
    return TeacherPassResult(status="noop", clips_seen=0, items_queued=0, reason="no_unqueued_clips")

  guard = gpu_guard or PoliteGpuGuard(cfg)
  backend = teacher_backend or UltralyticsTeacherBackend(weights=teacher_weights, conf_threshold=min_conf)

  queued_ids: list[str] = []
  qa_refined = 0
  skipped_missing = 0

  with guard.acquire("maverick_flywheel_teacher", force_manual=force_manual):
    for clip in clips:
      clip_id = str(clip["clip_id"])
      img_path = Path(str(clip["image_path"]))
      if not img_path.is_file():
        skipped_missing += 1
        continue

      raw_proposals = backend(img_path, clip, cfg)
      proposals = [
        norm for raw in raw_proposals
        if (norm := normalize_box_dict(raw, cfg)) is not None and norm["confidence"] >= min_conf
      ]

      if visual_qa_hook is not None and _should_invoke_visual_qa(clip, proposals, ambiguous_conf_range):
        qa_raw = visual_qa_hook(img_path, clip, proposals, cfg)
        proposals = [
          norm for raw in qa_raw
          if (norm := normalize_box_dict(raw, cfg)) is not None
        ]
        qa_refined += 1

      item_id = f"rev_{clip_id}"
      db.add_review_item(
        item_id=item_id,
        clip_id=clip_id,
        image_path=img_path,
        reason=str(clip.get("reason", "")),
        proposed_boxes=proposals,
        status="pending",
        split="train",
      )
      queued_ids.append(item_id)

  return TeacherPassResult(
    status="completed",
    clips_seen=len(clips),
    items_queued=len(queued_ids),
    qa_refined_clips=qa_refined,
    skipped_missing_images=skipped_missing,
    item_ids=queued_ids,
    reason="ok",
  )


def _deterministic_is_val(item_id: str, val_ratio: float, seed: int) -> bool:
  if val_ratio <= 0.0:
    return False
  if val_ratio >= 1.0:
    return True
  digest = hashlib.sha256(f"{seed}:{item_id}".encode()).digest()
  unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
  return unit < val_ratio


def export_approved_dataset(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  *,
  val_ratio: float = 0.15,
  seed: int = 42,
  replay_buffer_dir: Path | None = None,
  max_replay_samples: int = 200,
  crop_to_horizon_roi: bool = False,
  oversample_rare_classes: bool = False,
  oversample_target_per_class: int = 80,
) -> DatasetExportResult:
  """Export `approved` + `hard_negative` reviews into YOLO `dataset.yaml` preserving frozen `golden`."""
  ensure_directories(cfg, include_cold=False)
  ds_dir = cfg.dataset_dir
  img_splits = {sp: ds_dir / "images" / sp for sp in ("train", "val", "golden")}
  lbl_splits = {sp: ds_dir / "labels" / sp for sp in ("train", "val", "golden")}

  # Clean train & val splits on re-export while preserving golden files (and syncing golden from DB)
  for sp in ("train", "val"):
    for folder in (img_splits[sp], lbl_splits[sp]):
      if folder.exists():
        shutil.rmtree(folder)
      folder.mkdir(parents=True, exist_ok=True)
  for folder in (img_splits["golden"], lbl_splits["golden"]):
    folder.mkdir(parents=True, exist_ok=True)

  approved_items = db.list_review_items(status="approved", limit=100_000)
  hard_neg_items = db.list_review_items(status="hard_negative", limit=100_000)
  all_items = approved_items + hard_neg_items

  train_candidates: list[dict[str, Any]] = []
  val_items: list[dict[str, Any]] = []
  golden_items: list[dict[str, Any]] = []

  for item in all_items:
    sp = str(item.get("split", "train"))
    if sp == "golden":
      golden_items.append(item)
    elif sp == "val":
      val_items.append(item)
    else:
      train_candidates.append(item)

  # Deterministically assign train vs val for non-golden items
  train_items: list[dict[str, Any]] = []
  for item in train_candidates:
    if _deterministic_is_val(str(item["item_id"]), val_ratio, seed):
      val_items.append(item)
    else:
      train_items.append(item)

  # Ensure at least one val sample if >= 5 non-golden samples exist and val is empty
  if not val_items and len(train_items) >= 5:
    val_items.append(train_items.pop())

  counts = {"train": 0, "val": 0, "golden": 0}
  approved_exported = 0
  hard_neg_exported = 0
  total_boxes = 0
  skipped_missing = 0

  for split_name, items in (("train", train_items), ("val", val_items), ("golden", golden_items)):
    for item in items:
      src_img = Path(str(item["image_path"]))
      if not src_img.is_file():
        skipped_missing += 1
        continue
      stem = f"{item['item_id']}_{src_img.stem}"
      dst_img = img_splits[split_name] / f"{stem}{src_img.suffix or '.png'}"
      dst_lbl = lbl_splits[split_name] / f"{stem}.txt"

      use_crop = bool(crop_to_horizon_roi and split_name in ("train", "val"))
      cropped_ok = crop_image_to_horizon_roi(src_img, dst_img, target_hw=COMMA4_STAGE1_INPUT_HW) if use_crop else False
      if not use_crop:
        shutil.copy2(src_img, dst_img)
      status = str(item["status"])
      if status == "hard_negative":
        # Empty .txt label file explicitly trains YOLO negative suppression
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

  # Mix optional replay-buffer samples into train split to prevent catastrophic forgetting
  replay_dir = Path(replay_buffer_dir) if replay_buffer_dir is not None else (ds_dir / "replay_buffer")
  replay_count = 0
  replay_imgs = replay_dir / "images"
  replay_lbls = replay_dir / "labels"
  if replay_imgs.is_dir():
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    for img_file in sorted(p for p in replay_imgs.iterdir() if p.suffix.lower() in exts)[:max_replay_samples]:
      stem = f"replay_{img_file.stem}"
      shutil.copy2(img_file, img_splits["train"] / f"{stem}{img_file.suffix}")
      src_lbl = replay_lbls / f"{img_file.stem}.txt"
      dst_lbl = lbl_splits["train"] / f"{stem}.txt"
      if src_lbl.is_file():
        shutil.copy2(src_lbl, dst_lbl)
      else:
        dst_lbl.write_text("", encoding="utf-8")
      replay_count += 1
      counts["train"] += 1

  # Also mirror frozen golden items under cfg.golden_dir if distinct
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
    replay_buffer_count=replay_count,
    total_boxes=total_boxes,
    skipped_missing_images=skipped_missing,
  )


def _next_version_id(db: FlywheelDB) -> str:
  versions = db.list_model_versions(limit=1000)
  max_num = 0
  for row in versions:
    vid = str(row.get("version_id", ""))
    if vid.startswith("v") and vid[1:].isdigit():
      max_num = max(max_num, int(vid[1:]))
  return f"v{max_num + 1:03d}"


def _default_ultralytics_student_train(
  dataset: DatasetExportResult,
  version_dir: Path,
  cfg: FlywheelConfig,
  imgsz: tuple[int, int],
  epochs: int,
  *,
  base_weights: str | Path = "yolo11n.pt",
  batch: int = 16,
  workers: int | None = None,
) -> tuple[Path, dict[str, Any]]:
  """Fine-tune `yolo11n.pt` on RTX 5080 and export `opset 12` FP32 ONNX for comma four cv2.dnn."""
  try:
    from ultralytics import YOLO  # type: ignore[import-not-found]
  except ImportError as exc:
    raise RuntimeError(
      "ultralytics is required for student training. Install with `pip install ultralytics onnx` "
      "or pass a custom `train_backend`."
    ) from exc

  device = "cpu"
  try:
    import torch  # type: ignore[import-not-found]
    if torch.cuda.is_available():
      device = "0"
  except ImportError:
    pass

  # Use workers=0 on Windows to prevent pythonw.exe multiprocessing.spawn deadlocks.
  num_workers = (0 if os.name == "nt" else 4) if workers is None else int(workers)
  close_mosaic = min(15, max(1, int(epochs) // 4))

  model = YOLO(str(base_weights))
  train_res = model.train(
    data=dataset.dataset_yaml,
    imgsz=max(int(imgsz[0]), int(imgsz[1])),
    rect=True,
    fliplr=0.0,
    cos_lr=True,
    close_mosaic=close_mosaic,
    epochs=int(epochs),
    batch=int(batch),
    workers=num_workers,
    device=device,
    project=str(version_dir),
    name="train",
    exist_ok=True,
    verbose=False,
  )

  best_pt = version_dir / "train" / "weights" / "best.pt"
  if not best_pt.is_file():
    best_pt = version_dir / "train" / "weights" / "last.pt"
  if not best_pt.is_file():
    raise FileNotFoundError(f"Trained YOLO weights not found under {version_dir / 'train' / 'weights'}")

  # Export opset 12 FP32 ONNX via model_tools for guaranteed OpenCV 4.11 cv2.dnn compatibility on AGNOS 16
  onnx_out = version_dir / cfg.device_model_filename
  export_yolo_to_onnx(best_pt, onnx_out, input_hw=imgsz, opset=12, simplify=True, dynamic_batch=False)

  train_metrics: dict[str, Any] = {}
  results_dict = getattr(train_res, "results_dict", None)
  if isinstance(results_dict, dict):
    for key, val in results_dict.items():
      try:
        train_metrics[str(key)] = float(val)
      except (TypeError, ValueError):
        pass
  return onnx_out, train_metrics


def evaluate_golden_wa_onnx(
  onnx_path: Path,
  dataset: DatasetExportResult,
  cfg: FlywheelConfig,
  *,
  iou_threshold: float = 0.50,
  input_hw: tuple[int, int] = COMMA4_STAGE1_INPUT_HW,
  run_replay_gates: bool = True,
) -> dict[str, Any]:
  """Evaluate a candidate Student ONNX on frozen Golden WA images + 4-Gate Replay Bench."""
  ds_dir = Path(dataset.dataset_dir)
  golden_imgs = ds_dir / "images" / "golden"
  golden_lbls = ds_dir / "labels" / "golden"

  tp = 0
  fp = 0
  fn = 0
  sr_tp = 0
  sr_fn = 0
  gt_outside_roi = 0
  eval_frames = 0

  detector = Stage1Detector(Stage1Config(
    model_path=onnx_path,
    input_hw=input_hw,
    classes=cfg.wa_mutcd_classes,
    phase=3,
    active_classes=frozenset(cfg.wa_mutcd_classes),
    conf_threshold=0.30,
  ))
  cropper = HorizonCropper()
  roi_x1, roi_y1, roi_x2, roi_y2 = (
    cropper.x_min_norm,
    cropper.y_min_norm,
    cropper.x_max_norm,
    cropper.y_max_norm,
  )

  if golden_imgs.is_dir() and detector.model_loaded:
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    for img_path in sorted(p for p in golden_imgs.iterdir() if p.suffix.lower() in exts):
      rgb = _load_rgb_array(img_path)
      if rgb is None:
        continue
      eval_frames += 1
      crop, meta = cropper.crop(rgb)
      preds = detector.detect(crop, meta)

      lbl_path = golden_lbls / f"{img_path.stem}.txt"
      gt_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
      if lbl_path.is_file():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
          parts = line.strip().split()
          if len(parts) == 5:
            cid = int(parts[0])
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            if 0 <= cid < len(cfg.wa_mutcd_classes):
              g_box = (
                _clamp01(cx - 0.5 * bw),
                _clamp01(cy - 0.5 * bh),
                _clamp01(cx + 0.5 * bw),
                _clamp01(cy + 0.5 * bh),
              )
              if g_box[2] <= roi_x1 or g_box[0] >= roi_x2 or g_box[3] <= roi_y1 or g_box[1] >= roi_y2:
                gt_outside_roi += 1
              gt_boxes.append((cfg.wa_mutcd_classes[cid], g_box))

      matched_gt: set[int] = set()
      for pred in sorted(preds, key=lambda d: d.confidence, reverse=True):
        best_iou = 0.0
        best_idx = -1
        for gi, (g_cls, g_box) in enumerate(gt_boxes):
          if gi in matched_gt or g_cls != pred.cls:
            continue
          iou = compute_iou_xyxy(pred.bbox_norm, g_box)
          if iou > best_iou:
            best_iou = iou
            best_idx = gi
        if best_idx >= 0 and best_iou >= iou_threshold:
          matched_gt.add(best_idx)
          tp += 1
          if gt_boxes[best_idx][0] in STOP_AND_RED_CLASSES:
            sr_tp += 1
        else:
          fp += 1
      for gi, (g_cls, _g_box) in enumerate(gt_boxes):
        if gi not in matched_gt:
          fn += 1
          if g_cls in STOP_AND_RED_CLASSES:
            sr_fn += 1

  model_loaded = bool(detector.model_loaded)
  if not model_loaded or eval_frames == 0:
    precision = 0.0
    recall = 0.0
    stop_and_red_recall: float | None = None
    map50 = 0.0
    fp_per_frame = 0.0
    all_gates_passed = False
    gates_dict: dict[str, Any] = {}
    replay_fp_rate = 0.0
    eval_error = "model_not_loaded" if not model_loaded else "no_golden_frames"
  else:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    sr_total = sr_tp + sr_fn
    stop_and_red_recall = round(sr_tp / sr_total, 4) if sr_total > 0 else None
    map50 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fp_per_frame = fp / eval_frames
    eval_error = ""

    gates_dict = {}
    all_gates_passed = True
    replay_fp_rate = 0.0
    if run_replay_gates:
      report, _ = run_synthetic_suite()
      gates_dict = {k: asdict(v) for k, v in report.gates.items()}
      all_gates_passed = report.all_gates_passed
      replay_fp_rate = float(report.gates["false_positive_rate"].metric_value)

  result: dict[str, Any] = {
    "golden_frames": eval_frames,
    "model_loaded": model_loaded,
    "tp": tp,
    "fp": fp,
    "fn": fn,
    "gt_outside_roi": gt_outside_roi,
    "stop_and_red_tp": sr_tp,
    "stop_and_red_fn": sr_fn,
    "stop_and_red_recall": stop_and_red_recall,
    "precision": round(precision, 4),
    "recall": round(recall, 4),
    "map50": round(map50, 4),
    "fp_per_frame": round(fp_per_frame, 4),
    "fp_rate": round(max(replay_fp_rate, fp_per_frame), 4),
    "gates_passed": bool(all_gates_passed),
    "gates": gates_dict,
  }
  if eval_error:
    result["eval_error"] = eval_error
  return result


def evaluate_promotion_decision(
  candidate_metrics: dict[str, Any],
  active_metrics: dict[str, Any] | None,
  *,
  min_stop_and_red_recall: float = DEFAULT_MIN_STOP_AND_RED_RECALL_PROMOTE,
) -> tuple[bool, bool, bool, bool, str]:
  """Decide promotion: `strictly_better AND zero_fp_regression AND all_4_gates_pass`.

  When ``stop_and_red_recall`` is explicitly present in ``candidate_metrics``, also
  requires a valid numeric value ``>= min_stop_and_red_recall`` so a 0% or missing
  stop/red model can never auto-promote.

  Returns `(should_promote, gates_passed, strictly_better, zero_fp_regression, reason)`.
  """
  gates_passed = bool(candidate_metrics.get("gates_passed", False))
  cand_map = float(candidate_metrics.get("map50", 0.0))
  cand_recall = float(candidate_metrics.get("recall", 0.0))
  cand_fp = float(candidate_metrics.get("fp_rate", candidate_metrics.get("fp_per_frame", 0.0)))

  if not gates_passed:
    return False, False, False, False, "replay_gates_failed"

  if "stop_and_red_recall" in candidate_metrics:
    sr_raw = candidate_metrics.get("stop_and_red_recall")
    if isinstance(sr_raw, bool) or not isinstance(sr_raw, (int, float)):
      return False, gates_passed, False, True, "stop_and_red_recall_below_min (missing)"
    sr_val = float(sr_raw)
    if sr_val < float(min_stop_and_red_recall):
      return (
        False,
        gates_passed,
        False,
        True,
        f"stop_and_red_recall_below_min ({sr_val:.4f} < {float(min_stop_and_red_recall):.4f})",
      )

  if not active_metrics:
    zero_fp_reg = cand_fp < 1.0
    strictly_better = cand_map > 0.0 or cand_recall > 0.0
    ok = gates_passed and strictly_better and zero_fp_reg
    reason = "initial_promoted" if ok else ("fp_rate_too_high" if not zero_fp_reg else "zero_baseline_score")
    return ok, gates_passed, strictly_better, zero_fp_reg, reason

  act_map = float(active_metrics.get("map50", 0.0))
  act_recall = float(active_metrics.get("recall", 0.0))
  act_fp = float(active_metrics.get("fp_rate", active_metrics.get("fp_per_frame", 0.0)))

  zero_fp_reg = cand_fp <= (act_fp + 1e-9)
  strictly_better = (cand_map > act_map + 1e-6) or (
    cand_recall > act_recall + 1e-6 and cand_map >= act_map - 1e-6
  )

  if not zero_fp_reg:
    return False, gates_passed, strictly_better, False, f"fp_regression ({cand_fp:.4f} > {act_fp:.4f})"
  if not strictly_better:
    return False, gates_passed, False, True, f"not_strictly_better (map50 {cand_map:.4f} vs {act_map:.4f})"
  return True, gates_passed, True, True, f"promoted (map50 {act_map:.4f} -> {cand_map:.4f}, fp {cand_fp:.4f})"


def _write_local_model_manifest(cfg: FlywheelConfig, version_id: str, onnx_path: Path, sha256: str, input_hw: tuple[int, int]) -> Path:
  entry = ModelArtifactEntry(
    name=f"maverick_stage1_{version_id}",
    stage="stage1_detector",
    architecture="yolo11n",
    precision="fp32_opset12",
    relative_path=cfg.device_model_filename,
    input_shape=[1, 3, int(input_hw[0]), int(input_hw[1])],
    classes=list(cfg.wa_mutcd_classes),
    sha256=sha256,
    size_bytes=onnx_path.stat().st_size if onnx_path.is_file() else 0,
    expected_latency_ms_cpu=64.0,
    notes=f"Flywheel trained version {version_id} ({utc_now_iso()})",
  )
  manifest = ModelManifest(artifacts=[entry])
  manifest_path = cfg.models_dir / "model_manifest.json"
  save_manifest(manifest, manifest_path)
  return manifest_path


def train_and_evaluate_student(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  *,
  force_manual: bool = False,
  gpu_guard: PoliteGpuGuard | None = None,
  train_backend: TrainBackendFn | None = None,
  eval_backend: EvalBackendFn | None = None,
  base_weights: str | Path = "yolo11n.pt",
  epochs: int = 25,
  imgsz: tuple[int, int] = COMMA4_STAGE1_INPUT_HW,
  batch: int = 16,
  min_approved: int | None = None,
  replay_buffer_dir: Path | None = None,
  run_replay_gates: bool = True,
) -> StudentTrainResult:
  """Fine-tune Student YOLO11n (192x384 opset 12 ONNX), evaluate 4 gates, and record version."""
  ensure_directories(cfg, include_cold=False)
  counts = db.count_review_items()
  ready_count = counts["approved"] + counts["hard_negative"]
  needed = cfg.min_approved_for_retrain if min_approved is None else int(min_approved)
  if ready_count < needed:
    return StudentTrainResult(
      status="skipped_insufficient_data",
      reason=f"need_at_least_{needed}_reviewed_samples (have {ready_count})",
    )

  dataset = export_approved_dataset(db, cfg, replay_buffer_dir=replay_buffer_dir)
  if dataset.train_count == 0:
    return StudentTrainResult(
      status="skipped_empty_train_split",
      dataset=dataset.to_dict(),
      reason="no_valid_training_images_exported",
    )

  version_id = _next_version_id(db)
  version_dir = cfg.models_dir / version_id
  version_dir.mkdir(parents=True, exist_ok=True)
  guard = gpu_guard or PoliteGpuGuard(cfg)

  with guard.acquire(f"maverick_flywheel_train_{version_id}", force_manual=force_manual):
    if train_backend is not None:
      onnx_path, train_metrics = train_backend(dataset, version_dir, cfg, imgsz, epochs)
    else:
      onnx_path, train_metrics = _default_ultralytics_student_train(
        dataset,
        version_dir,
        cfg,
        imgsz,
        epochs,
        base_weights=base_weights,
        batch=batch,
      )

  onnx_path = Path(onnx_path)
  if not onnx_path.is_file():
    raise FileNotFoundError(f"Expected exported student ONNX at {onnx_path}")

  sha256 = compute_sha256(onnx_path)
  if eval_backend is not None:
    eval_metrics = dict(eval_backend(onnx_path, dataset, cfg))
  else:
    eval_metrics = evaluate_golden_wa_onnx(
      onnx_path,
      dataset,
      cfg,
      input_hw=imgsz,
      run_replay_gates=run_replay_gates,
    )

  combined_metrics = {**train_metrics, **eval_metrics, "input_hw": [int(imgsz[0]), int(imgsz[1])]}
  active_row = db.get_active_model_version(stage="stage1")
  active_metrics = dict(active_row["metrics"]) if (active_row and isinstance(active_row.get("metrics"), dict)) else None

  should_promote, gates_passed, strictly_better, zero_fp_reg, reason = evaluate_promotion_decision(
    combined_metrics,
    active_metrics,
  )

  db.add_model_version(
    version_id=version_id,
    onnx_path=onnx_path,
    sha256=sha256,
    metrics=combined_metrics,
    gates_passed=gates_passed,
    promoted=should_promote,
    active_on_device=False,
  )
  _write_local_model_manifest(cfg, version_id, onnx_path, sha256, imgsz)

  return StudentTrainResult(
    status="completed",
    version_id=version_id,
    onnx_path=str(onnx_path),
    sha256=sha256,
    dataset=dataset.to_dict(),
    metrics=combined_metrics,
    active_metrics=active_metrics or {},
    gates_passed=gates_passed,
    strictly_better=strictly_better,
    zero_fp_regression=zero_fp_reg,
    should_promote=should_promote,
    reason=reason,
  )


# --- SSH / SCP helpers (Windows PowerShell-safe Base64-over-SSH LF execution) ---

def _default_ssh_run(cfg: FlywheelConfig, bash_script: str) -> tuple[int, str, str]:
  normalized = bash_script.replace("\r\n", "\n").replace("\r", "\n")
  b64 = base64.b64encode(normalized.encode("utf-8")).decode("ascii")
  cmd = [
    "ssh",
    "-o",
    f"ConnectTimeout={max(2, int(round(cfg.ssh_timeout_s * 3)))}",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    "BatchMode=yes",
    cfg.comma_target,
    f"echo {b64} | base64 -d | bash",
  ]
  res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
  return res.returncode, res.stdout, res.stderr


def _default_scp_upload(cfg: FlywheelConfig, local_path: Path, remote_path: str) -> tuple[int, str, str]:
  cmd = [
    "scp",
    "-o",
    f"ConnectTimeout={max(2, int(round(cfg.ssh_timeout_s * 3)))}",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    "BatchMode=yes",
    str(local_path),
    f"{cfg.comma_target}:{remote_path}",
  ]
  res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
  return res.returncode, res.stdout, res.stderr


def probe_device_voltage_v(cfg: FlywheelConfig, *, ssh_runner: SshRunnerFn | None = None) -> float | None:
  """Read live comma four 12V battery voltage (Volts) via AGNOS 16 `/usr/local/venv/bin/python`."""
  runner = ssh_runner or _default_ssh_run
  script = (
    'PY="/usr/local/venv/bin/python"; [ -x "$PY" ] || PY="python3"\n'
    'REPO="/data/openpilot"\n'
    'PYTHONPATH="$REPO:$REPO/msgq_repo:$REPO/opendbc_repo" "$PY" - <<\'PYEOF\'\n'
    'import time\n'
    'try:\n'
    '  import openpilot.cereal.messaging as messaging\n'
    'except ImportError:\n'
    '  import cereal.messaging as messaging\n'
    'sm = messaging.SubMaster(["peripheralState"])\n'
    'for _ in range(8):\n'
    '  sm.update(100)\n'
    '  if sm.updated["peripheralState"]:\n'
    '    print(f"VOLTAGE_MV={int(sm[\'peripheralState\'].voltage)}")\n'
    '    break\n'
    '  time.sleep(0.05)\n'
    'PYEOF\n'
  )
  rc, stdout, _ = runner(cfg, script)
  if rc != 0:
    return None
  for line in stdout.splitlines():
    if line.startswith("VOLTAGE_MV="):
      try:
        mv = int(line.split("=", 1)[1].strip())
        return round(mv / 1000.0, 3)
      except ValueError:
        return None
  return None


def _backup_model_path(device_model_path: str) -> str:
  if device_model_path.endswith(".onnx"):
    return f"{device_model_path[:-5]}.prev.onnx"
  return f"{device_model_path}.prev.onnx"


def hot_push_model(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  version_id: str,
  *,
  ssh_runner: SshRunnerFn | None = None,
  scp_runner: ScpRunnerFn | None = None,
  voltage_probe: VoltageProbeFn | None = None,
  force_unpromoted: bool = False,
) -> HotPushResult:
  """Safely hot-push a promoted ONNX model to comma four with V_batt >= 12.45V & SHA256 verification."""
  model = db.get_model_version(version_id)
  if model is None:
    return HotPushResult(ok=False, action="hot_push", version_id=version_id, reason="version_not_found")

  if not model["gates_passed"]:
    return HotPushResult(ok=False, action="hot_push", version_id=version_id, reason="model_failed_gates")
  if not model["promoted"] and not force_unpromoted:
    return HotPushResult(ok=False, action="hot_push", version_id=version_id, reason="model_not_promoted")

  local_onnx = Path(str(model["onnx_path"]))
  if not local_onnx.is_file():
    return HotPushResult(ok=False, action="hot_push", version_id=version_id, reason=f"local_onnx_missing:{local_onnx}")

  expected_sha = str(model["sha256"]).strip().lower()
  actual_local_sha = compute_sha256(local_onnx)
  if actual_local_sha != expected_sha:
    return HotPushResult(
      ok=False,
      action="hot_push",
      version_id=version_id,
      sha256=expected_sha,
      reason=f"local_sha256_mismatch:{actual_local_sha[:12]}",
    )

  run_ssh = ssh_runner or _default_ssh_run
  run_scp = scp_runner or _default_scp_upload
  voltage_v = voltage_probe(cfg) if voltage_probe is not None else probe_device_voltage_v(cfg, ssh_runner=run_ssh)
  if voltage_v is None:
    return HotPushResult(ok=False, action="hot_push", version_id=version_id, reason="device_unreachable_or_voltage_unknown")

  db.log_voltage(int(round(voltage_v * 1000.0)), on_home_wifi=True)
  if voltage_v < cfg.min_push_voltage_v:
    return HotPushResult(
      ok=False,
      action="hot_push",
      version_id=version_id,
      voltage_v=voltage_v,
      reason=f"battery_too_low:{voltage_v:.3f}V<{cfg.min_push_voltage_v:.2f}V",
    )

  remote_active = cfg.device_model_path
  remote_new = f"{remote_active}.new"
  remote_prev = _backup_model_path(remote_active)

  rc_mkdir, _, err_mkdir = run_ssh(cfg, f"mkdir -p '{cfg.device_models_dir}'\n")
  if rc_mkdir != 0:
    return HotPushResult(
      ok=False,
      action="hot_push",
      version_id=version_id,
      voltage_v=voltage_v,
      reason=f"remote_mkdir_failed:{err_mkdir.strip()}",
    )

  rc_scp, _, err_scp = run_scp(cfg, local_onnx, remote_new)
  if rc_scp != 0:
    return HotPushResult(
      ok=False,
      action="hot_push",
      version_id=version_id,
      remote_path=remote_new,
      voltage_v=voltage_v,
      reason=f"scp_failed:{err_scp.strip()}",
    )

  # Verify SHA256 on device before touching the active model
  rc_sha, out_sha, err_sha = run_ssh(cfg, f"sha256sum '{remote_new}'\n")
  device_sha = out_sha.strip().split()[0].lower() if (rc_sha == 0 and out_sha.strip()) else ""
  if device_sha != expected_sha:
    run_ssh(cfg, f"rm -f '{remote_new}'\n")
    return HotPushResult(
      ok=False,
      action="hot_push",
      version_id=version_id,
      remote_path=remote_active,
      sha256=expected_sha,
      device_sha256=device_sha,
      voltage_v=voltage_v,
      reason=f"device_sha256_mismatch:{err_sha.strip() or device_sha[:12]}",
    )

  # Atomic backup (.prev.onnx) + swap (.new -> active)
  swap_script = (
    "set -euo pipefail\n"
    f"if [ -f '{remote_active}' ]; then cp -f '{remote_active}' '{remote_prev}'; fi\n"
    f"mv -f '{remote_new}' '{remote_active}'\n"
    "sync\n"
  )
  rc_swap, _, err_swap = run_ssh(cfg, swap_script)
  if rc_swap != 0:
    return HotPushResult(
      ok=False,
      action="hot_push",
      version_id=version_id,
      remote_path=remote_active,
      sha256=expected_sha,
      device_sha256=device_sha,
      voltage_v=voltage_v,
      reason=f"atomic_swap_failed:{err_swap.strip()}",
    )

  # Update local & device model_manifest.json + FlywheelDB active marker
  metrics = model.get("metrics") or {}
  hw = metrics.get("input_hw") or list(COMMA4_STAGE1_INPUT_HW)
  manifest_path = _write_local_model_manifest(cfg, version_id, local_onnx, expected_sha, (int(hw[0]), int(hw[1])))
  run_scp(cfg, manifest_path, f"{cfg.device_models_dir}/model_manifest.json")
  db.set_active_model_version(version_id, promoted=True)

  return HotPushResult(
    ok=True,
    action="hot_push",
    version_id=version_id,
    remote_path=remote_active,
    backup_path=remote_prev,
    sha256=expected_sha,
    device_sha256=device_sha,
    voltage_v=voltage_v,
    reason="ok",
  )


def rollback_model(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  *,
  target_version_id: str | None = None,
  ssh_runner: SshRunnerFn | None = None,
  voltage_probe: VoltageProbeFn | None = None,
) -> HotPushResult:
  """Atomically roll back comma four's active model from `.prev.onnx` and update DB."""
  run_ssh = ssh_runner or _default_ssh_run
  voltage_v = voltage_probe(cfg) if voltage_probe is not None else probe_device_voltage_v(cfg, ssh_runner=run_ssh)
  if voltage_v is None:
    return HotPushResult(ok=False, action="rollback", reason="device_unreachable_or_voltage_unknown")

  db.log_voltage(int(round(voltage_v * 1000.0)), on_home_wifi=True)
  if voltage_v < cfg.min_push_voltage_v:
    return HotPushResult(
      ok=False,
      action="rollback",
      voltage_v=voltage_v,
      reason=f"battery_too_low:{voltage_v:.3f}V<{cfg.min_push_voltage_v:.2f}V",
    )

  remote_active = cfg.device_model_path
  remote_prev = _backup_model_path(remote_active)
  rollback_script = (
    "set -euo pipefail\n"
    f"if [ ! -f '{remote_prev}' ]; then echo 'MISSING_PREV' >&2; exit 2; fi\n"
    f"cp -f '{remote_prev}' '{remote_active}.rollback'\n"
    f"mv -f '{remote_active}.rollback' '{remote_active}'\n"
    f"sha256sum '{remote_active}'\n"
    "sync\n"
  )
  rc, stdout, stderr = run_ssh(cfg, rollback_script)
  if rc != 0:
    return HotPushResult(
      ok=False,
      action="rollback",
      remote_path=remote_active,
      backup_path=remote_prev,
      voltage_v=voltage_v,
      reason=f"rollback_failed:{stderr.strip()}",
    )

  restored_sha = stdout.strip().split()[0].lower() if stdout.strip() else ""
  chosen_vid = target_version_id or ""
  versions = db.list_model_versions(limit=200)
  if not chosen_vid:
    for row in versions:
      if restored_sha and str(row["sha256"]).lower() == restored_sha:
        chosen_vid = str(row["version_id"])
        break
    if not chosen_vid:
      for row in versions:
        if not row["active_on_device"] and row["promoted"]:
          chosen_vid = str(row["version_id"])
          break

  if chosen_vid:
    db.set_active_model_version(chosen_vid, promoted=True)

  return HotPushResult(
    ok=True,
    action="rollback",
    version_id=chosen_vid,
    remote_path=remote_active,
    backup_path=remote_prev,
    sha256=restored_sha,
    device_sha256=restored_sha,
    voltage_v=voltage_v,
    reason="ok",
  )


def run_night_owl_cycle(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  *,
  force_manual: bool = False,
  gpu_guard: PoliteGpuGuard | None = None,
  teacher_backend: TeacherBackendFn | None = None,
  visual_qa_hook: VisualQaHookFn | None = None,
  train_backend: TrainBackendFn | None = None,
  eval_backend: EvalBackendFn | None = None,
  ssh_runner: SshRunnerFn | None = None,
  scp_runner: ScpRunnerFn | None = None,
  voltage_probe: VoltageProbeFn | None = None,
  auto_push: bool = True,
) -> dict[str, Any]:
  """Run full polite Night Owl cycle: Teacher -> Student Train/Eval -> Gated Hot-Push."""
  summary: dict[str, Any] = {"status": "completed", "teacher": None, "train": None, "push": None}
  try:
    teacher_res = run_teacher_pass(
      db,
      cfg,
      force_manual=force_manual,
      gpu_guard=gpu_guard,
      teacher_backend=teacher_backend,
      visual_qa_hook=visual_qa_hook,
    )
    summary["teacher"] = teacher_res.to_dict()

    train_res = train_and_evaluate_student(
      db,
      cfg,
      force_manual=force_manual,
      gpu_guard=gpu_guard,
      train_backend=train_backend,
      eval_backend=eval_backend,
    )
    summary["train"] = train_res.to_dict()

    if auto_push and train_res.status == "completed" and train_res.should_promote:
      push_res = hot_push_model(
        db,
        cfg,
        train_res.version_id,
        ssh_runner=ssh_runner,
        scp_runner=scp_runner,
        voltage_probe=voltage_probe,
      )
      summary["push"] = push_res.to_dict()
  except GpuGuardError as exc:
    summary["status"] = "deferred"
    summary["reason"] = str(exc)
  return summary


def _build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="teacher_trainer",
    description="Maverick Flywheel Teacher-Student Distillation, 4-Gate Eval & Atomic Hot-Push CLI.",
  )
  parser.add_argument(
    "--mode",
    choices=("teacher", "train", "promote", "rollback", "night-owl"),
    required=True,
    help="Pipeline mode to execute",
  )
  parser.add_argument("--force-manual", action="store_true", help="Bypass Night Owl 1-6 AM PT window")
  parser.add_argument("--version", default=None, help="Model version ID for promote/rollback")
  parser.add_argument("--hot-root", type=Path, default=None, help="Override Flywheel hot SSD root")
  parser.add_argument("--comma-ip", default=None, help="Override comma four LAN IP")
  parser.add_argument("--base-weights", default="yolo11n.pt", help="Base student YOLO checkpoint")
  parser.add_argument("--teacher-weights", default="yolo11x.pt", help="Teacher YOLO checkpoint")
  parser.add_argument("--epochs", type=int, default=25, help="Student fine-tune epochs")
  parser.add_argument("--min-approved", type=int, default=None, help="Override minimum reviewed samples for retrain")
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = _build_arg_parser()
  args = parser.parse_args(argv)

  overrides: dict[str, Any] = {}
  if args.hot_root is not None:
    overrides["hot_root"] = args.hot_root
  if args.comma_ip is not None:
    overrides["comma_ip"] = args.comma_ip
  cfg = FlywheelConfig.from_env(**overrides)
  ensure_directories(cfg, include_cold=False)

  with FlywheelDB(cfg.db_path) as db:
    if args.mode == "teacher":
      try:
        res = run_teacher_pass(db, cfg, force_manual=args.force_manual, teacher_weights=args.teacher_weights)
        print(json.dumps(res.to_dict(), indent=2))
        return 0
      except GpuGuardError as exc:
        print(json.dumps({"status": "deferred", "reason": str(exc)}, indent=2))
        return 0

    if args.mode == "train":
      try:
        res = train_and_evaluate_student(
          db,
          cfg,
          force_manual=args.force_manual,
          base_weights=args.base_weights,
          epochs=args.epochs,
          min_approved=args.min_approved,
        )
        print(json.dumps(res.to_dict(), indent=2))
        return 0
      except GpuGuardError as exc:
        print(json.dumps({"status": "deferred", "reason": str(exc)}, indent=2))
        return 0

    if args.mode == "promote":
      vid = args.version
      if not vid:
        versions = db.list_model_versions(limit=10)
        promoted = [v for v in versions if v["promoted"] and v["gates_passed"]]
        if not promoted:
          print(json.dumps({"ok": False, "reason": "no_promoted_version_available"}, indent=2))
          return 1
        vid = str(promoted[0]["version_id"])
      res = hot_push_model(db, cfg, vid)
      print(json.dumps(res.to_dict(), indent=2))
      return 0 if res.ok else 1

    if args.mode == "rollback":
      res = rollback_model(db, cfg, target_version_id=args.version)
      print(json.dumps(res.to_dict(), indent=2))
      return 0 if res.ok else 1

    if args.mode == "night-owl":
      summary = run_night_owl_cycle(db, cfg, force_manual=args.force_manual)
      print(json.dumps(summary, indent=2))
      return 0

  return 1


if __name__ == "__main__":
  sys.exit(main())
