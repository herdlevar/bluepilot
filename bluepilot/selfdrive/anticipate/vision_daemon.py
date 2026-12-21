#!/usr/bin/env python3
"""CPU-isolated 2-stage narrow-camera vision pipeline (`signvisiond`) for comma four.

Safety & Hardware Architecture (Snapdragon 845 MAX):
  - `modeld` runs at 20 Hz on the Adreno 630 GPU and is safety-critical.
  - This pipeline NEVER uses the GPU: Stage 1 and Stage 2 execute strictly on
    CPU cores via ONNX Runtime (`CPUExecutionProvider`, `intra_op_num_threads=2`,
    `inter_op_num_threads=1`) or OpenCV DNN CPU (`cv2.dnn.DNN_BACKEND_OPENCV`,
    `cv2.dnn.DNN_TARGET_CPU`, `cv2.setNumThreads(2)`) with Linux CPU affinity
    pinning + `os.nice(10)`.
  - `ComputeWatchdog` monitors `modeld` frame drops / execution time, CPU thermal
    load (`deviceState.cpuTempC`), and own inference latency, smoothly stepping
    `FULL_10HZ -> THROTTLED_4HZ -> DISABLED` so driving control cleanly falls back
    to Chill/ACC + OSM when compute or thermal headroom is tight.
  - Degrades cleanly on PC/CI hosts without `visionipc`, `cereal`, `onnxruntime`,
    or `cv2` installed.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

# Allow AGNOS persistent user-space packages (e.g. ARM64 onnxruntime in /data/media/0/pydeps)
# to survive AGNOS OTA rootfs updates without modifying read-only /usr/local/venv.
_PERSISTENT_PYDEPS_DIR = "/data/media/0/pydeps"
if os.path.isdir(_PERSISTENT_PYDEPS_DIR) and _PERSISTENT_PYDEPS_DIR not in sys.path:
  sys.path.append(_PERSISTENT_PYDEPS_DIR)

import numpy as np

from .model_tools import (
  COMMA4_FAST_STAGE1_INPUT_HW as COMMA4_FAST_STAGE1_INPUT_HW,
  COMMA4_STAGE1_INPUT_HW as COMMA4_STAGE1_INPUT_HW,
  DEFAULT_STAGE2_SL_INPUT_HW,
  DEFAULT_STAGE2_SL_MODEL_NAME,
  DEFAULT_STAGE2_TL_INPUT_HW,
  DEFAULT_STAGE2_TL_MODEL_NAME,
  STAGE1_MUTCD_CLASSES,
  STAGE2_SPEED_LIMIT_CLASSES_MPH,
  STAGE2_TRAFFIC_LIGHT_CLASSES,
  preprocess_image_nchw,
)
from .types import (
  VISION_CLASS_TO_STOP_KIND,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogMode,
  WatchdogStatus,
)

logger = logging.getLogger(__name__)

# Narrow telephoto camera presets (verified in openpilot/common/transformations/camera.py):
# - tici / comma 3X (ar0231 / ox03c10): 1928x1208, focal_length = 2648.0 px
# - mici / comma four (os04c10):        1344x760 (2688//2 x 1520//2), focal_length = 1141.5 px (1522.0 * 3 / 4)
DEFAULT_FRAME_WIDTH: int = 1928
DEFAULT_FRAME_HEIGHT: int = 1208
DEFAULT_FOCAL_LENGTH_PX: float = 2648.0

COMMA4_FRAME_WIDTH: int = 1344
COMMA4_FRAME_HEIGHT: int = 760
COMMA4_FOCAL_LENGTH_PX: float = 1141.5

# Default on-device directory scanned for Stage-2 FP32 ONNX classifiers
DEFAULT_STAGE2_MODELS_DIR: str = "/data/media/0/models"

# Standard US MUTCD physical object dimensions (meters) for monocular distance estimation
MUTCD_STOP_SIGN_SIZE_M: float = 0.75       # 30-inch R1-1 standard octagon
MUTCD_STOP_AHEAD_SIZE_M: float = 0.76      # 30-inch W3-1 yellow diamond warning sign
MUTCD_TRAFFIC_LIGHT_HEIGHT_M: float = 0.90  # Standard 3-lens 12-inch signal housing
MUTCD_SPEED_LIMIT_HEIGHT_M: float = 0.76   # 30-inch tall R2-1 speed limit sign
TYPICAL_VEHICLE_REAR_WIDTH_M: float = 1.85  # Standard US passenger vehicle width

PHASE_ACTIVE_CLASSES: dict[int, frozenset[str]] = {
  1: frozenset({"stop_sign"}),
  2: frozenset({"stop_sign", "stop_ahead_w3_1", "traffic_light", "vehicle_rear"}),
  3: frozenset(STAGE1_MUTCD_CLASSES) | frozenset({"stop_ahead_w3_1", "speed_limit", "speed_limit_sign"}),
}


def _resolve_stop_kind(cls: str) -> StopKind:
  """Map a Stage-1 class name to `StopKind` with graceful fallback for v2 enum members."""
  mapped = VISION_CLASS_TO_STOP_KIND.get(cls)
  if mapped is not None:
    return mapped
  if cls == "stop_ahead_w3_1":
    return getattr(StopKind, "STOP_AHEAD", StopKind.NONE)
  if cls in ("speed_limit", "speed_limit_sign"):
    return getattr(StopKind, "SPEED_LIMIT", StopKind.NONE)
  return StopKind.NONE

# Pretrained COCO 80-class YOLO11n/YOLOv8n index -> canonical Maverick MUTCD class mapping
COCO80_TO_MUTCD_CLASS_MAP: dict[int, str] = {
  0: "pedestrian",     # COCO person
  2: "vehicle_rear",   # COCO car
  5: "vehicle_rear",   # COCO bus
  7: "vehicle_rear",   # COCO truck
  9: "traffic_light",  # COCO traffic light
  11: "stop_sign",     # COCO stop sign
}


def infer_focal_length_px(frame_w: int, frame_h: int | None = None) -> float:
  """Auto-select exact narrow-cam focal length from frame resolution.

  - `width <= 1400`: comma four (`mici` / `os04c10`, 1344x760) -> `1141.5 px`
  - `width >= 1800`: comma 3X (`tici` / `ar0231`/`ox03c10`, 1928x1208) -> `2648.0 px`
  - Otherwise: proportional fallback scaled from comma four `os04c10` width.
  """
  del frame_h  # reserved for future aspect-ratio validation
  w = max(1, int(frame_w))
  if w <= 1400:
    return COMMA4_FOCAL_LENGTH_PX
  if w >= 1800:
    return DEFAULT_FOCAL_LENGTH_PX
  return COMMA4_FOCAL_LENGTH_PX * (float(w) / float(COMMA4_FRAME_WIDTH))

_TL_NAME_TO_ENUM: dict[str, TrafficLightState] = {
  "UNKNOWN": TrafficLightState.UNKNOWN,
  "OFF": TrafficLightState.OFF,
  "RED": TrafficLightState.RED,
  "YELLOW": TrafficLightState.YELLOW,
  "GREEN": TrafficLightState.GREEN,
  "RED_LEFT": TrafficLightState.RED_LEFT,
  "GREEN_LEFT": TrafficLightState.GREEN_LEFT,
}


def _align_up(val: int, alignment: int) -> int:
  return ((val + alignment - 1) // alignment) * alignment


def nv12_to_rgb(
  nv12_bytes: bytes | bytearray | memoryview | np.ndarray,
  width: int,
  height: int,
  stride: int | None = None,
  y_height: int | None = None,
) -> np.ndarray:
  """Convert a Qualcomm/Venus NV12 frame buffer to HxWx3 uint8 RGB.

  Uses OpenCV when installed and falls back to vectorized pure-NumPy BT.601 decoding.
  """
  eff_stride = stride if stride is not None and stride >= width else width
  eff_y_height = y_height if y_height is not None and y_height >= height else height
  uv_height = height // 2

  buf = np.frombuffer(nv12_bytes, dtype=np.uint8) if not isinstance(nv12_bytes, np.ndarray) else nv12_bytes.reshape(-1)
  y_plane_size = eff_stride * eff_y_height
  required = y_plane_size + eff_stride * uv_height
  if buf.size < required:
    raise ValueError(f"NV12 buffer too small: got {buf.size} bytes, need at least {required}")

  y_2d = buf[:y_plane_size].reshape(eff_y_height, eff_stride)[:height, :width]
  uv_2d = buf[y_plane_size:y_plane_size + eff_stride * uv_height].reshape(uv_height, eff_stride)[:, :width]

  try:
    import cv2  # type: ignore[import-not-found]
    packed = np.vstack((y_2d, uv_2d))
    return cv2.cvtColor(packed, cv2.COLOR_YUV2RGB_NV12)
  except ImportError:
    pass

  # Pure-NumPy BT.601 YUV420 NV12 -> RGB conversion
  u_half = uv_2d[:, 0::2].astype(np.float32) - 128.0
  v_half = uv_2d[:, 1::2].astype(np.float32) - 128.0
  u_full = np.repeat(np.repeat(u_half, 2, axis=0), 2, axis=1)[:height, :width]
  v_full = np.repeat(np.repeat(v_half, 2, axis=0), 2, axis=1)[:height, :width]
  y_f = y_2d.astype(np.float32)

  r = np.clip(y_f + 1.402 * v_full, 0.0, 255.0)
  g = np.clip(y_f - 0.344136 * u_full - 0.714136 * v_full, 0.0, 255.0)
  b = np.clip(y_f + 1.772 * u_full, 0.0, 255.0)
  return np.stack((r, g, b), axis=-1).astype(np.uint8)


@dataclass(slots=True)
class HorizonCropMeta:
  """Metadata recording exact pixel ROI bounds for lossless coordinate remapping."""
  frame_w: int
  frame_h: int
  roi_x1: int
  roi_y1: int
  roi_x2: int
  roi_y2: int

  @property
  def roi_w(self) -> int:
    return max(1, self.roi_x2 - self.roi_x1)

  @property
  def roi_h(self) -> int:
    return max(1, self.roi_y2 - self.roi_y1)


class HorizonCropper:
  """Calibrated horizon-band ROI extractor for comma four's 1928x1208 narrow road camera.

  Trims upper sky and lower Maverick hood/dash to preserve angular pixel resolution on
  distant 100-180 m stop signs and overhead traffic signals before Stage-1 inference.
  """

  def __init__(
    self,
    frame_width: int = DEFAULT_FRAME_WIDTH,
    frame_height: int = DEFAULT_FRAME_HEIGHT,
    x_min_norm: float = 0.05,
    x_max_norm: float = 0.95,
    y_min_norm: float = 0.22,
    y_max_norm: float = 0.68,
    pitch_offset_norm: float = 0.0,
  ) -> None:
    if not (0.0 <= x_min_norm < x_max_norm <= 1.0):
      raise ValueError(f"Invalid x bounds: [{x_min_norm}, {x_max_norm}]")
    if not (0.0 <= y_min_norm < y_max_norm <= 1.0):
      raise ValueError(f"Invalid y bounds: [{y_min_norm}, {y_max_norm}]")
    self.frame_width = int(frame_width)
    self.frame_height = int(frame_height)
    self.x_min_norm = float(x_min_norm)
    self.x_max_norm = float(x_max_norm)
    self.y_min_norm = float(y_min_norm)
    self.y_max_norm = float(y_max_norm)
    self.pitch_offset_norm = float(pitch_offset_norm)

  def set_pitch_offset(self, pitch_rad: float, focal_length_px: float | None = None) -> None:
    """Adjust vertical crop window using calibrated camera pitch (positive = pitched up)."""
    f_px = float(focal_length_px) if focal_length_px is not None else infer_focal_length_px(self.frame_width, self.frame_height)
    pixel_shift = math.tan(max(-0.15, min(0.15, float(pitch_rad)))) * f_px
    self.pitch_offset_norm = max(-0.15, min(0.15, pixel_shift / max(1, self.frame_height)))

  def compute_meta(self, frame_w: int | None = None, frame_h: int | None = None) -> HorizonCropMeta:
    fw = int(frame_w) if frame_w is not None else self.frame_width
    fh = int(frame_h) if frame_h is not None else self.frame_height
    band_h = self.y_max_norm - self.y_min_norm
    y_min = max(0.0, min(1.0 - band_h, self.y_min_norm + self.pitch_offset_norm))
    y_max = min(1.0, y_min + band_h)

    x1 = max(0, min(fw - 2, round(self.x_min_norm * fw)))
    x2 = max(x1 + 1, min(fw, round(self.x_max_norm * fw)))
    y1 = max(0, min(fh - 2, round(y_min * fh)))
    y2 = max(y1 + 1, min(fh, round(y_max * fh)))
    return HorizonCropMeta(frame_w=fw, frame_h=fh, roi_x1=x1, roi_y1=y1, roi_x2=x2, roi_y2=y2)

  def crop(self, rgb_frame: np.ndarray) -> tuple[np.ndarray, HorizonCropMeta]:
    if rgb_frame.ndim != 3 or rgb_frame.shape[2] < 3:
      raise ValueError(f"Expected HxWx3 RGB frame, got shape {rgb_frame.shape}")
    fh, fw = int(rgb_frame.shape[0]), int(rgb_frame.shape[1])
    meta = self.compute_meta(frame_w=fw, frame_h=fh)
    return rgb_frame[meta.roi_y1:meta.roi_y2, meta.roi_x1:meta.roi_x2], meta

  @staticmethod
  def remap_box_to_full_px(
    crop_box_xyxy: Sequence[float],
    meta: HorizonCropMeta,
    input_hw: tuple[int, int] | None = None,
  ) -> tuple[float, float, float, float]:
    """Remap box from crop pixels (or resized model input pixels) to full-frame pixels."""
    bx1, by1, bx2, by2 = (float(crop_box_xyxy[0]), float(crop_box_xyxy[1]), float(crop_box_xyxy[2]), float(crop_box_xyxy[3]))
    if input_hw is not None:
      in_h, in_w = float(input_hw[0]), float(input_hw[1])
      sx = meta.roi_w / max(in_w, 1.0)
      sy = meta.roi_h / max(in_h, 1.0)
      bx1 *= sx
      bx2 *= sx
      by1 *= sy
      by2 *= sy

    fx1 = max(0.0, min(float(meta.frame_w), bx1 + meta.roi_x1))
    fy1 = max(0.0, min(float(meta.frame_h), by1 + meta.roi_y1))
    fx2 = max(fx1, min(float(meta.frame_w), bx2 + meta.roi_x1))
    fy2 = max(fy1, min(float(meta.frame_h), by2 + meta.roi_y1))
    return (fx1, fy1, fx2, fy2)

  @staticmethod
  def full_px_to_norm(
    full_box_xyxy: Sequence[float],
    frame_w: int,
    frame_h: int,
  ) -> tuple[float, float, float, float]:
    inv_w = 1.0 / max(1.0, float(frame_w))
    inv_h = 1.0 / max(1.0, float(frame_h))
    nx1 = max(0.0, min(1.0, float(full_box_xyxy[0]) * inv_w))
    ny1 = max(0.0, min(1.0, float(full_box_xyxy[1]) * inv_h))
    nx2 = max(nx1, min(1.0, float(full_box_xyxy[2]) * inv_w))
    ny2 = max(ny1, min(1.0, float(full_box_xyxy[3]) * inv_h))
    return (nx1, ny1, nx2, ny2)

  @staticmethod
  def full_px_to_crop_px(
    full_box_xyxy: Sequence[float],
    meta: HorizonCropMeta,
    input_hw: tuple[int, int] | None = None,
  ) -> tuple[float, float, float, float]:
    """Inverse projection from full-frame pixel box back to crop (or resized model input) pixels."""
    cx1 = float(full_box_xyxy[0]) - meta.roi_x1
    cy1 = float(full_box_xyxy[1]) - meta.roi_y1
    cx2 = float(full_box_xyxy[2]) - meta.roi_x1
    cy2 = float(full_box_xyxy[3]) - meta.roi_y1
    if input_hw is not None:
      in_h, in_w = float(input_hw[0]), float(input_hw[1])
      sx = in_w / max(float(meta.roi_w), 1.0)
      sy = in_h / max(float(meta.roi_h), 1.0)
      cx1 *= sx
      cx2 *= sx
      cy1 *= sy
      cy2 *= sy
    return (cx1, cy1, cx2, cy2)


@dataclass(slots=True)
class RawDetection:
  """Single-frame Stage-1 detection in full-frame pixel & normalized coordinates."""
  cls: str
  confidence: float
  bbox_px: tuple[float, float, float, float]
  bbox_norm: tuple[float, float, float, float]
  light_state: TrafficLightState = TrafficLightState.UNKNOWN
  light_confidence: float = 0.0
  speed_limit_mph: int = 0
  brake_lights_on: bool = False


def compute_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
  """Compute Intersection-over-Union between two `[x1, y1, x2, y2]` boxes."""
  ix1 = max(float(box_a[0]), float(box_b[0]))
  iy1 = max(float(box_a[1]), float(box_b[1]))
  ix2 = min(float(box_a[2]), float(box_b[2]))
  iy2 = min(float(box_a[3]), float(box_b[3]))
  inter_w = max(0.0, ix2 - ix1)
  inter_h = max(0.0, iy2 - iy1)
  inter = inter_w * inter_h
  if inter <= 0.0:
    return 0.0
  area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
  area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
  union = area_a + area_b - inter
  return inter / union if union > 1e-9 else 0.0


def nms_boxes(
  boxes: np.ndarray,
  scores: np.ndarray,
  class_ids: np.ndarray,
  iou_threshold: float = 0.45,
  max_detections: int = 32,
) -> list[int]:
  """Class-aware pure-NumPy Non-Maximum Suppression."""
  if boxes.shape[0] == 0:
    return []

  order = np.argsort(scores)[::-1]
  kept: list[int] = []

  x1 = boxes[:, 0]
  y1 = boxes[:, 1]
  x2 = boxes[:, 2]
  y2 = boxes[:, 3]
  areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

  while order.size > 0 and len(kept) < max_detections:
    i = int(order[0])
    kept.append(i)
    if order.size == 1:
      break
    rest = order[1:]
    same_class = class_ids[rest] == class_ids[i]
    xx1 = np.maximum(x1[i], x1[rest])
    yy1 = np.maximum(y1[i], y1[rest])
    xx2 = np.minimum(x2[i], x2[rest])
    yy2 = np.minimum(y2[i], y2[rest])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    union = areas[i] + areas[rest] - inter
    iou = np.where(union > 1e-9, inter / union, 0.0)
    suppress = same_class & (iou > iou_threshold)
    order = rest[~suppress]

  return kept


@dataclass
class Stage1Config:
  model_path: str | Path | None = None
  input_hw: tuple[int, int] = COMMA4_STAGE1_INPUT_HW
  classes: tuple[str, ...] = STAGE1_MUTCD_CLASSES
  phase: int = 2
  active_classes: frozenset[str] | None = None
  conf_threshold: float = 0.35
  iou_threshold: float = 0.45
  max_detections: int = 32
  intra_op_threads: int = 4
  inter_op_threads: int = 1
  has_objectness: bool = False
  preferred_backend: str = "auto"
  class_id_map: dict[int, str] | None = None
  auto_coco80_mapping: bool = True
  include_speed_limit: bool = False

  def resolved_active_classes(self) -> frozenset[str]:
    if self.active_classes is not None:
      return self.active_classes
    base = PHASE_ACTIVE_CLASSES.get(int(self.phase), PHASE_ACTIVE_CLASSES[3])
    if self.include_speed_limit:
      return base | frozenset({"speed_limit", "speed_limit_sign"})
    return base


class _CpuOnnxRunner:
  """Strictly CPU-only ONNX inference wrapper supporting `onnxruntime` -> `cv2.dnn`."""

  def __init__(
    self,
    backend_name: str,
    *,
    ort_session: Any = None,
    ort_input_name: str = "",
    cv2_module: Any = None,
    cv2_net: Any = None,
  ) -> None:
    self.backend_name = backend_name
    self._ort_session = ort_session
    self._ort_input_name = ort_input_name
    self._cv2 = cv2_module
    self._cv2_net = cv2_net

  def run(self, img_rgb: np.ndarray, input_hw: tuple[int, int]) -> np.ndarray | None:
    if self.backend_name == "onnxruntime" and self._ort_session is not None:
      tensor = preprocess_image_nchw(img_rgb, input_hw)
      outputs = self._ort_session.run(None, {self._ort_input_name: tensor})
      if not outputs:
        return None
      return np.asarray(outputs[0], dtype=np.float32)

    if self.backend_name == "opencv_dnn" and self._cv2_net is not None and self._cv2 is not None:
      in_h, in_w = int(input_hw[0]), int(input_hw[1])
      # Input frames are already RGB; swapRB=False keeps exact RGB channel order for YOLO/classifiers.
      blob = self._cv2.dnn.blobFromImage(
        img_rgb,
        scalefactor=1.0 / 255.0,
        size=(in_w, in_h),
        mean=(0.0, 0.0, 0.0),
        swapRB=False,
        crop=False,
      )
      self._cv2_net.setInput(blob)
      out = self._cv2_net.forward()
      if out is None:
        return None
      return np.asarray(out, dtype=np.float32)

    return None


def _load_cpu_onnx_runner(
  model_path: Path,
  *,
  intra_op_threads: int = 2,
  inter_op_threads: int = 1,
  preferred_backend: str = "auto",
  stage_label: str = "ONNX",
) -> tuple[_CpuOnnxRunner | None, bool, bool]:
  """Load an ONNX model strictly on CPU: `onnxruntime` -> `cv2.dnn` -> None.

  Returns `(runner, ort_available, cv2_dnn_available)`.
  """
  ort_available = False
  cv2_dnn_available = False

  if not model_path.is_file():
    logger.warning("%s model file missing (%s); running in degraded no-op mode", stage_label, model_path)
    return None, False, False

  pref = preferred_backend.strip().lower()
  if pref not in ("auto", "onnxruntime", "opencv_dnn"):
    raise ValueError(f"Unsupported preferred_backend '{preferred_backend}'. Use 'auto', 'onnxruntime', or 'opencv_dnn'.")

  # 1. Try ONNX Runtime CPUExecutionProvider first (when preferred is 'auto' or 'onnxruntime')
  if pref in ("auto", "onnxruntime"):
    try:
      import onnxruntime as ort  # type: ignore[import-not-found]
      ort_available = True
      opts = ort.SessionOptions()
      opts.intra_op_num_threads = int(intra_op_threads)
      opts.inter_op_num_threads = int(inter_op_threads)
      opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
      opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
      # Disable OpenMP busy-spinning so oversubscribed mobile cores never stall (6x faster on SD845)
      if hasattr(opts, "add_session_config_entry"):
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
      # Strictly CPUExecutionProvider: NEVER touch Adreno 630 GPU (owned by modeld)
      session = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
      )
      input_name = session.get_inputs()[0].name
      return _CpuOnnxRunner("onnxruntime", ort_session=session, ort_input_name=input_name), True, False
    except ImportError:
      pass
    except Exception as exc:
      logger.warning("%s onnxruntime load failed (%s): %s", stage_label, model_path, exc)

  # 2. Fallback to OpenCV DNN CPU backend (preinstalled on AGNOS 16 comma four: cv2 4.11+)
  if pref in ("auto", "opencv_dnn"):
    try:
      import cv2  # type: ignore[import-not-found]
      if hasattr(cv2, "dnn") and hasattr(cv2.dnn, "readNetFromONNX"):
        cv2_dnn_available = True
        if hasattr(cv2, "setNumThreads"):
          cv2.setNumThreads(int(intra_op_threads))
        net = cv2.dnn.readNetFromONNX(str(model_path))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        return _CpuOnnxRunner("opencv_dnn", cv2_module=cv2, cv2_net=net), ort_available, True
    except ImportError:
      pass
    except Exception as exc:
      logger.warning("%s cv2.dnn load failed (%s): %s", stage_label, model_path, exc)

  logger.warning("%s running without ONNX backend (neither onnxruntime nor cv2.dnn loaded)", stage_label)
  return None, ort_available, cv2_dnn_available


class Stage1Detector:
  """CPU-only Stage-1 YOLO11n / YOLOv8n detector (`onnxruntime` -> `cv2.dnn` -> mock/no-op).

  Supports a pluggable `backend` callable `(crop_rgb, crop_meta) -> list[RawDetection]`
  for deterministic unit tests and PC synthetic replay without `.onnx` weights.
  """

  def __init__(
    self,
    config: Stage1Config | None = None,
    backend: Callable[[np.ndarray, HorizonCropMeta], list[RawDetection]] | None = None,
  ) -> None:
    self.config = config or Stage1Config()
    self._backend = backend
    self._runner: _CpuOnnxRunner | None = None
    self._session: Any = None
    self._input_name: str = ""
    self.ort_available: bool = False
    self.cv2_dnn_available: bool = False
    self.active_backend_name: str = "custom" if backend is not None else "none"
    self.model_loaded: bool = False

    if self._backend is None and self.config.model_path:
      self._load_onnx_session(Path(self.config.model_path))

  def _load_onnx_session(self, model_path: Path) -> None:
    runner, ort_ok, cv2_ok = _load_cpu_onnx_runner(
      model_path,
      intra_op_threads=self.config.intra_op_threads,
      inter_op_threads=self.config.inter_op_threads,
      preferred_backend=self.config.preferred_backend,
      stage_label="Stage1",
    )
    self.ort_available = ort_ok
    self.cv2_dnn_available = cv2_ok
    self._runner = runner
    if runner is not None:
      self._session = runner._ort_session if runner.backend_name == "onnxruntime" else runner._cv2_net
      self._input_name = runner._ort_input_name
      self.active_backend_name = runner.backend_name
      self.model_loaded = True
    else:
      self._session = None
      self._input_name = ""
      self.active_backend_name = "none"
      self.model_loaded = False

  def set_backend(self, backend: Callable[[np.ndarray, HorizonCropMeta], list[RawDetection]] | None) -> None:
    self._backend = backend
    if backend is not None:
      self.active_backend_name = "custom"
    elif self._runner is not None:
      self.active_backend_name = self._runner.backend_name
    else:
      self.active_backend_name = "none"

  def decode_yolo_output(
    self,
    raw_output: np.ndarray,
    crop_meta: HorizonCropMeta,
    input_hw: tuple[int, int] | None = None,
  ) -> list[RawDetection]:
    """Decode YOLO11n / YOLOv8n (and optional YOLOv5 objectness) output tensor to full-frame detections.

    Supports both custom 7-class MUTCD models (`4 + 7 = 11` ch) and pretrained COCO 80-class
    models (`4 + 80 = 84` ch or YOLOv5 `5 + 80 = 85` ch, automatically mapping COCO `stop_sign`,
    `traffic_light`, `vehicle_rear`, and `pedestrian`).
    """
    eff_hw = input_hw or self.config.input_hw
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
      arr = arr[0]
    if arr.ndim != 2:
      return []

    header_ch = 5 if self.config.has_objectness else 4
    expected_custom_ch = header_ch + len(self.config.classes)
    expected_coco_ch = header_ch + 80

    # YOLO11n / YOLOv8n ONNX export is typically [4 + C, N]; transpose to [N, 4 + C]
    if arr.shape[0] in (expected_custom_ch, expected_coco_ch) and arr.shape[1] != arr.shape[0]:
      preds = arr.T
    elif arr.shape[1] in (expected_custom_ch, expected_coco_ch):
      preds = arr
    elif arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5:
      preds = arr.T
    else:
      preds = arr

    if preds.shape[1] <= header_ch:
      return []

    num_out_classes = int(preds.shape[1] - header_ch)
    if self.config.class_id_map is not None:
      id_to_name: dict[int, str] = {int(k): str(v) for k, v in self.config.class_id_map.items()}
      cls_cols = num_out_classes
    elif self.config.auto_coco80_mapping and num_out_classes == 80:
      id_to_name = COCO80_TO_MUTCD_CLASS_MAP
      cls_cols = 80
    else:
      cls_cols = min(len(self.config.classes), num_out_classes)
      id_to_name = {i: self.config.classes[i] for i in range(cls_cols)}

    cx = preds[:, 0]
    cy = preds[:, 1]
    bw = preds[:, 2]
    bh = preds[:, 3]

    if self.config.has_objectness:
      obj = preds[:, 4:5]
      cls_probs = preds[:, 5:5 + cls_cols] * obj
    else:
      cls_probs = preds[:, 4:4 + cls_cols]

    if cls_probs.shape[1] == 0:
      return []

    raw_class_ids = np.argmax(cls_probs, axis=1)
    scores = cls_probs[np.arange(cls_probs.shape[0]), raw_class_ids]

    keep_mask = scores >= float(self.config.conf_threshold)
    if not np.any(keep_mask):
      return []

    cx = cx[keep_mask]
    cy = cy[keep_mask]
    bw = bw[keep_mask]
    bh = bh[keep_mask]
    scores = scores[keep_mask]
    raw_class_ids = raw_class_ids[keep_mask]

    # Map surviving detections to canonical active MUTCD classes before NMS so overlapping
    # COCO vehicle classes (car/bus/truck -> vehicle_rear) deduplicate cleanly and unmapped
    # COCO classes are skipped early.
    active = self.config.resolved_active_classes()
    canonical_order: dict[str, int] = {name: i for i, name in enumerate(self.config.classes)}
    mapped_indices: list[int] = []
    mapped_names: list[str] = []
    mapped_cids: list[int] = []
    for i, raw_cid in enumerate(raw_class_ids):
      cls_name = id_to_name.get(int(raw_cid))
      if cls_name is None or cls_name not in active:
        continue
      mapped_indices.append(i)
      mapped_names.append(cls_name)
      mapped_cids.append(canonical_order.setdefault(cls_name, len(canonical_order)))

    if not mapped_indices:
      return []

    idx_arr = np.asarray(mapped_indices, dtype=np.intp)
    cx = cx[idx_arr]
    cy = cy[idx_arr]
    bw = bw[idx_arr]
    bh = bh[idx_arr]
    scores = scores[idx_arr]
    canon_cids = np.asarray(mapped_cids, dtype=np.int32)

    # Handle models that emit normalized [0..1] coords vs input-pixel coords
    if np.max(np.maximum(bw, bh)) <= 1.5 and np.max(np.maximum(cx, cy)) <= 1.5:
      cx = cx * float(eff_hw[1])
      cy = cy * float(eff_hw[0])
      bw = bw * float(eff_hw[1])
      bh = bh * float(eff_hw[0])

    boxes = np.stack((cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5), axis=1)
    kept_indices = nms_boxes(
      boxes,
      scores,
      canon_cids,
      iou_threshold=float(self.config.iou_threshold),
      max_detections=int(self.config.max_detections),
    )

    detections: list[RawDetection] = []
    for idx in kept_indices:
      cls_name = mapped_names[idx]
      full_px = HorizonCropper.remap_box_to_full_px(boxes[idx], crop_meta, input_hw=eff_hw)
      full_norm = HorizonCropper.full_px_to_norm(full_px, crop_meta.frame_w, crop_meta.frame_h)
      detections.append(RawDetection(
        cls=cls_name,
        confidence=float(scores[idx]),
        bbox_px=full_px,
        bbox_norm=full_norm,
      ))
    return detections

  def detect(self, crop_rgb: np.ndarray, crop_meta: HorizonCropMeta) -> list[RawDetection]:
    """Run Stage-1 detection on the horizon crop and apply phase gating."""
    active = self.config.resolved_active_classes()
    if self._backend is not None:
      raw = self._backend(crop_rgb, crop_meta)
      filtered: list[RawDetection] = []
      for det in raw:
        if det.cls not in active or det.confidence < self.config.conf_threshold:
          continue
        filtered.append(det)
      return filtered

    if self._runner is None:
      return []

    raw_out = self._runner.run(crop_rgb, self.config.input_hw)
    if raw_out is None:
      return []
    return self.decode_yolo_output(raw_out, crop_meta, input_hw=self.config.input_hw)


def rgb_to_hsv_numpy(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Vectorized pure-NumPy uint8/float RGB -> (H_deg [0, 360), S [0, 1], V [0, 1])."""
  arr = rgb.astype(np.float32) * (1.0 / 255.0)
  r = arr[..., 0]
  g = arr[..., 1]
  b = arr[..., 2]

  cmax = np.maximum(np.maximum(r, g), b)
  cmin = np.minimum(np.minimum(r, g), b)
  delta = cmax - cmin

  hue = np.zeros_like(cmax)
  nonzero = delta > 1e-6

  r_max = nonzero & (cmax == r)
  g_max = nonzero & (cmax == g) & (~r_max)
  b_max = nonzero & (~r_max) & (~g_max)

  hue[r_max] = (60.0 * (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0))
  hue[g_max] = (60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0))
  hue[b_max] = (60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0))

  sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
  return hue, sat, cmax


def analyze_traffic_light_hsv(crop_rgb: np.ndarray) -> tuple[TrafficLightState, float, dict[str, float]]:
  """Lightweight HSV + vertical-lens luminance heuristic on a raw high-res traffic-light crop."""
  if crop_rgb.size == 0 or crop_rgb.ndim != 3 or crop_rgb.shape[0] < 3 or crop_rgb.shape[1] < 3:
    return TrafficLightState.UNKNOWN, 0.0, {"red": 0.0, "yellow": 0.0, "green": 0.0}

  h_deg, sat, val = rgb_to_hsv_numpy(crop_rgb)
  rows, cols = h_deg.shape
  total_px = float(max(1, rows * cols))

  lit = (sat >= 0.32) & (val >= 0.42)
  # Also capture very bright nearly-saturated lens cores (bloomed LED bulbs)
  bright_core = (sat >= 0.18) & (val >= 0.80)
  active = lit | bright_core

  red_mask = active & ((h_deg < 18.0) | (h_deg >= 340.0))
  yellow_mask = active & (h_deg >= 18.0) & (h_deg < 62.0)
  green_mask = active & (h_deg >= 80.0) & (h_deg <= 185.0)

  # Standard US MUTCD 3-lens housing priors:
  # - Vertical:   top=red, middle=yellow, bottom=green
  # - Horizontal (WA mast-arm): left=red, middle=yellow, right=green
  is_vertical = rows >= int(cols * 1.15)
  is_horizontal = cols >= int(rows * 1.15)
  if is_vertical and rows >= 6:
    r1 = rows // 3
    r2 = (2 * rows) // 3
    w_red = np.full((rows, cols), 0.65, dtype=np.float32)
    w_red[:r1, :] = 1.35
    w_yel = np.full((rows, cols), 0.65, dtype=np.float32)
    w_yel[r1:r2, :] = 1.35
    w_grn = np.full((rows, cols), 0.65, dtype=np.float32)
    w_grn[r2:, :] = 1.35
  elif is_horizontal and cols >= 6:
    c1 = cols // 3
    c2 = (2 * cols) // 3
    w_red = np.full((rows, cols), 0.65, dtype=np.float32)
    w_red[:, :c1] = 1.35
    w_yel = np.full((rows, cols), 0.65, dtype=np.float32)
    w_yel[:, c1:c2] = 1.35
    w_grn = np.full((rows, cols), 0.65, dtype=np.float32)
    w_grn[:, c2:] = 1.35
  else:
    w_red = w_yel = w_grn = np.ones((rows, cols), dtype=np.float32)

  # Weight by luminance * saturation so bright active LEDs dominate dull painted housing
  intensity = val * (0.4 + 0.6 * sat)
  red_score = float(np.sum(intensity * red_mask * w_red)) / total_px
  yellow_score = float(np.sum(intensity * yellow_mask * w_yel)) / total_px
  green_score = float(np.sum(intensity * green_mask * w_grn)) / total_px

  scores = {"red": red_score, "yellow": yellow_score, "green": green_score}
  best_color, best_score = max(scores.items(), key=lambda kv: kv[1])
  total_score = red_score + yellow_score + green_score

  if best_score < 0.015:
    mean_v = float(np.mean(val))
    if mean_v < 0.35:
      return TrafficLightState.OFF, 0.55, scores
    return TrafficLightState.UNKNOWN, 0.0, scores

  dominance = best_score / max(total_score, 1e-6)
  confidence = float(min(0.95, max(0.30, 0.45 * dominance + 0.55 * min(1.0, best_score / 0.12))))
  color_to_state = {
    "red": TrafficLightState.RED,
    "yellow": TrafficLightState.YELLOW,
    "green": TrafficLightState.GREEN,
  }
  return color_to_state[best_color], confidence, scores


def analyze_vehicle_brake_lights(crop_rgb: np.ndarray) -> tuple[bool, float]:
  """Analyze a `vehicle_rear` RGB crop for illuminated brake lights (redness + luminance + body contrast).

  Designed for both close vehicles and distant 95..220 m stopped-queue vehicles on comma four's narrow cam:
  - Captures saturated red taillights and bright bloomed LED cores along the outer left/right flanks
    plus optional center high-mount stop lamp (CHMSL).
  - Rejects uniformly red-painted vehicles in daylight when the center trunk/body is equally red & bright.
  Returns `(brake_lights_on, redness_luminance_score)` with score in `[0.0, 1.0]`.
  """
  if crop_rgb.size == 0 or crop_rgb.ndim != 3 or crop_rgb.shape[2] < 3 or crop_rgb.shape[0] < 4 or crop_rgb.shape[1] < 6:
    return False, 0.0

  rgb = crop_rgb[..., :3]
  h, w, _ = rgb.shape
  arr = rgb.astype(np.float32) * (1.0 / 255.0)
  hue, sat, val = rgb_to_hsv_numpy(rgb)
  r = arr[..., 0]
  g = arr[..., 1]
  b = arr[..., 2]
  red_excess = np.maximum(0.0, r - np.maximum(g, b))

  hsv_red = ((hue < 18.0) | (hue >= 342.0)) & (sat >= 0.45) & (val >= 0.55)
  bloom_red = (r >= 0.80) & (red_excess >= 0.22)
  red_mask = hsv_red | bloom_red
  intensity = (0.5 * val + 0.5 * np.clip(red_excess * 1.4, 0.0, 1.0)) * red_mask

  y1 = max(0, int(h * 0.22))
  y2 = max(y1 + 1, min(h, int(math.ceil(h * 0.78))))
  side_w = max(2, int(round(w * 0.28)))
  side_w = min(side_w, max(1, w // 2))

  left_mask = red_mask[y1:y2, :side_w]
  right_mask = red_mask[y1:y2, w - side_w:]
  left_frac = float(np.mean(left_mask)) if left_mask.size else 0.0
  right_frac = float(np.mean(right_mask)) if right_mask.size else 0.0

  left_int = float(np.mean(intensity[y1:y2, :side_w])) if left_mask.size else 0.0
  right_int = float(np.mean(intensity[y1:y2, w - side_w:])) if right_mask.size else 0.0

  # Center high-mount stop lamp (CHMSL) near rear window / roofline
  cy1 = max(0, int(h * 0.08))
  cy2 = max(cy1 + 1, min(h, int(math.ceil(h * 0.42))))
  cx1 = max(0, int(w * 0.32))
  cx2 = max(cx1 + 1, min(w, int(math.ceil(w * 0.68))))
  chmsl_mask = red_mask[cy1:cy2, cx1:cx2]
  chmsl_frac = float(np.mean(chmsl_mask)) if chmsl_mask.size else 0.0

  # Contrast check against center vehicle body to suppress uniformly red-painted cars
  body_red_frac = 0.0
  is_uniform_red_paint = False
  if w > 2 * side_w + 1:
    body_mask = red_mask[y1:y2, side_w:w - side_w]
    body_r = r[y1:y2, side_w:w - side_w]
    if body_mask.size:
      body_red_frac = float(np.mean(body_mask))
      body_mean_r = float(np.mean(body_r))
      left_r_slice = r[y1:y2, :side_w]
      right_r_slice = r[y1:y2, w - side_w:]
      lit_r_vals: list[float] = []
      if np.any(left_mask):
        lit_r_vals.append(float(np.mean(left_r_slice[left_mask])))
      if np.any(right_mask):
        lit_r_vals.append(float(np.mean(right_r_slice[right_mask])))
      side_lit_r = max(lit_r_vals) if lit_r_vals else 0.0
      if body_red_frac >= 0.55 and (side_lit_r - body_mean_r) < 0.12:
        is_uniform_red_paint = True

  dual_taillights = left_frac >= 0.08 and right_frac >= 0.08
  side_plus_chmsl = max(left_frac, right_frac) >= 0.10 and chmsl_frac >= 0.06 and body_red_frac < 0.45
  active = (not is_uniform_red_paint) and (dual_taillights or side_plus_chmsl)

  raw_score = 0.5 * (left_int + right_int) + 0.25 * chmsl_frac
  score = 0.0 if is_uniform_red_paint else float(min(1.0, max(0.0, raw_score * 3.5)))
  return bool(active), score


def detect_vehicle_brake_lights(crop_rgb: np.ndarray) -> bool:
  """Detect illuminated rear brake lights on a `vehicle_rear` RGB crop."""
  active, _ = analyze_vehicle_brake_lights(crop_rgb)
  return active


def detect_brake_lights_hsv(crop_rgb: np.ndarray) -> bool:
  """Backwards-compatible alias for `detect_vehicle_brake_lights`."""
  return detect_vehicle_brake_lights(crop_rgb)


def estimate_frame_visibility_flags(rgb_u8: np.ndarray) -> dict[str, bool]:
  """Lightweight pure-NumPy CPU camera visibility heuristic returning `{'snow_glare': bool, 'wet_glare': bool}`.

  Uses strided subsampling (`< 0.5 ms` on SD845) across upper sky and lower road bands:
  - `snow_glare`: high lower-road snow luminance + low contrast + low chromatic saturation.
  - `wet_glare`: dark/overcast sky + bright specular reflection streaks on darker lower road.
  """
  if rgb_u8.size == 0 or rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3 or rgb_u8.shape[0] < 16 or rgb_u8.shape[1] < 16:
    return {"snow_glare": False, "wet_glare": False}

  h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
  step_y = max(1, h // 96)
  step_x = max(1, w // 128)
  sub = rgb_u8[::step_y, ::step_x, :3].astype(np.float32) * (1.0 / 255.0)
  sh, sw = sub.shape[0], sub.shape[1]
  if sh < 8 or sw < 8:
    return {"snow_glare": False, "wet_glare": False}

  luma = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
  cmax = np.maximum(np.maximum(sub[..., 0], sub[..., 1]), sub[..., 2])
  cmin = np.minimum(np.minimum(sub[..., 0], sub[..., 1]), sub[..., 2])
  sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)

  sky_y1, sky_y2 = max(0, int(sh * 0.05)), max(1, int(sh * 0.35))
  sky_x1, sky_x2 = max(0, int(sw * 0.10)), max(1, int(sw * 0.90))
  road_y1, road_y2 = max(0, int(sh * 0.58)), max(1, int(sh * 0.92))
  road_x1, road_x2 = max(0, int(sw * 0.15)), max(1, int(sw * 0.85))

  sky_luma = luma[sky_y1:sky_y2, sky_x1:sky_x2]
  road_luma = luma[road_y1:road_y2, road_x1:road_x2]
  road_sat = sat[road_y1:road_y2, road_x1:road_x2]
  if sky_luma.size == 0 or road_luma.size == 0:
    return {"snow_glare": False, "wet_glare": False}

  sky_mean = float(np.mean(sky_luma))
  road_mean = float(np.mean(road_luma))
  road_std = float(np.std(road_luma))
  road_sat_mean = float(np.mean(road_sat))
  road_bright_frac = float(np.mean(road_luma >= 0.65))

  snow_glare = (
    road_mean >= 0.68
    and road_bright_frac >= 0.55
    and road_std <= 0.16
    and road_sat_mean <= 0.22
  )

  road_p50 = float(np.percentile(road_luma, 50))
  road_p95 = float(np.percentile(road_luma, 95))
  road_specular_frac = float(np.mean(road_luma >= 0.72))

  wet_glare = (
    (not snow_glare)
    and sky_mean <= 0.42
    and road_p95 >= 0.72
    and (road_p95 - road_p50) >= 0.30
    and road_std >= 0.12
    and 0.015 <= road_specular_frac <= 0.55
  )

  return {"snow_glare": bool(snow_glare), "wet_glare": bool(wet_glare)}


def discover_stage2_models(models_dir: str | Path = DEFAULT_STAGE2_MODELS_DIR) -> dict[str, Path | None]:
  """Auto-discover Stage-2 FP32 ONNX models in `models_dir` without crashing when missing."""
  root = Path(models_dir)
  tl_candidate = root / DEFAULT_STAGE2_TL_MODEL_NAME
  sl_candidate = root / DEFAULT_STAGE2_SL_MODEL_NAME
  return {
    "tl": tl_candidate if tl_candidate.is_file() else None,
    "sl": sl_candidate if sl_candidate.is_file() else None,
  }


@dataclass
class Stage2Config:
  """Configuration for CPU-isolated Stage-2 crop classifiers (Traffic Lights + US Speed Limits)."""
  tl_model_path: str | Path | None = None
  sl_model_path: str | Path | None = None
  models_dir: str | Path | None = DEFAULT_STAGE2_MODELS_DIR
  auto_discover: bool = True
  tl_input_hw: tuple[int, int] = DEFAULT_STAGE2_TL_INPUT_HW
  sl_input_hw: tuple[int, int] = DEFAULT_STAGE2_SL_INPUT_HW
  tl_min_confidence: float = 0.55
  sl_min_confidence: float = 0.65
  crop_pad_ratio: float = 0.12
  intra_op_threads: int = 2
  inter_op_threads: int = 1
  preferred_backend: str = "auto"
  enable_hsv_sanity_check: bool = True


class Stage2CropClassifier:
  """Raw high-resolution crop classifier for traffic lights, speed limits, and brake lights.

  Extracts un-downscaled crops directly from the native narrow camera frame so distant
  100-180 m traffic signals, turn arrows, and US speed limit signs retain every raw sensor pixel.
  Loads real CPU FP32 ONNX models via `onnxruntime` (preferred) or `cv2.dnn` (AGNOS comma four
  fallback), auto-discovering `/data/media/0/models/stage2_*_fp32.onnx` when present.
  """

  def __init__(
    self,
    tl_model_path: str | Path | None = None,
    sl_model_path: str | Path | None = None,
    *,
    config: Stage2Config | None = None,
    tl_input_hw: tuple[int, int] | None = None,
    sl_input_hw: tuple[int, int] | None = None,
    tl_min_confidence: float | None = None,
    sl_min_confidence: float | None = None,
    crop_pad_ratio: float | None = None,
    intra_op_threads: int | None = None,
    inter_op_threads: int | None = None,
    preferred_backend: str | None = None,
    models_dir: str | Path | None = None,
    auto_discover: bool | None = None,
    tl_backend: Callable[[np.ndarray], tuple[TrafficLightState, float]] | None = None,
    sl_backend: Callable[[np.ndarray], tuple[int, float]] | None = None,
    enable_hsv_sanity_check: bool | None = None,
  ) -> None:
    cfg = config or Stage2Config()
    eff_tl_path = tl_model_path if tl_model_path is not None else cfg.tl_model_path
    eff_sl_path = sl_model_path if sl_model_path is not None else cfg.sl_model_path
    eff_models_dir = models_dir if models_dir is not None else cfg.models_dir
    eff_auto_discover = cfg.auto_discover if auto_discover is None else bool(auto_discover)

    self.tl_input_hw: tuple[int, int] = tl_input_hw if tl_input_hw is not None else cfg.tl_input_hw
    self.sl_input_hw: tuple[int, int] = sl_input_hw if sl_input_hw is not None else cfg.sl_input_hw
    self.tl_min_confidence: float = float(tl_min_confidence if tl_min_confidence is not None else cfg.tl_min_confidence)
    self.sl_min_confidence: float = float(sl_min_confidence if sl_min_confidence is not None else cfg.sl_min_confidence)
    self.crop_pad_ratio: float = float(crop_pad_ratio if crop_pad_ratio is not None else cfg.crop_pad_ratio)
    self.intra_op_threads: int = int(intra_op_threads if intra_op_threads is not None else cfg.intra_op_threads)
    self.inter_op_threads: int = int(inter_op_threads if inter_op_threads is not None else cfg.inter_op_threads)
    self.preferred_backend: str = preferred_backend if preferred_backend is not None else cfg.preferred_backend
    self.enable_hsv_sanity_check: bool = (
      cfg.enable_hsv_sanity_check if enable_hsv_sanity_check is None else bool(enable_hsv_sanity_check)
    )
    self._tl_backend = tl_backend
    self._sl_backend = sl_backend

    # Auto-discover Stage-2 models from models_dir (default /data/media/0/models/) when not explicitly set
    if eff_auto_discover and eff_models_dir is not None:
      discovered = discover_stage2_models(eff_models_dir)
      if eff_tl_path is None and tl_backend is None:
        eff_tl_path = discovered["tl"]
      if eff_sl_path is None and sl_backend is None:
        eff_sl_path = discovered["sl"]

    self.tl_model_path: Path | None = Path(eff_tl_path) if eff_tl_path is not None else None
    self.sl_model_path: Path | None = Path(eff_sl_path) if eff_sl_path is not None else None
    self.config = Stage2Config(
      tl_model_path=self.tl_model_path,
      sl_model_path=self.sl_model_path,
      models_dir=eff_models_dir,
      auto_discover=eff_auto_discover,
      tl_input_hw=self.tl_input_hw,
      sl_input_hw=self.sl_input_hw,
      tl_min_confidence=self.tl_min_confidence,
      sl_min_confidence=self.sl_min_confidence,
      crop_pad_ratio=self.crop_pad_ratio,
      intra_op_threads=self.intra_op_threads,
      inter_op_threads=self.inter_op_threads,
      preferred_backend=self.preferred_backend,
      enable_hsv_sanity_check=self.enable_hsv_sanity_check,
    )

    self._tl_runner = (
      self._try_load_runner(self.tl_model_path, "Stage2-TL")
      if (self.tl_model_path is not None and tl_backend is None)
      else None
    )
    self._sl_runner = (
      self._try_load_runner(self.sl_model_path, "Stage2-SL")
      if (self.sl_model_path is not None and sl_backend is None)
      else None
    )
    # Keep `_tl_session` / `_sl_session` aliases for backwards-compatible introspection
    self._tl_session: Any = self._tl_runner
    self._sl_session: Any = self._sl_runner
    self.tl_model_loaded: bool = self._tl_runner is not None
    self.sl_model_loaded: bool = self._sl_runner is not None
    self.tl_backend_name: str = "custom" if tl_backend is not None else (
      self._tl_runner.backend_name if self._tl_runner is not None else "hsv_fallback"
    )
    self.sl_backend_name: str = "custom" if sl_backend is not None else (
      self._sl_runner.backend_name if self._sl_runner is not None else "none"
    )

  @property
  def has_speed_limit_classifier(self) -> bool:
    return self._sl_backend is not None or self._sl_runner is not None

  def _try_load_runner(self, path: Path, stage_label: str) -> _CpuOnnxRunner | None:
    runner, _, _ = _load_cpu_onnx_runner(
      path,
      intra_op_threads=self.intra_op_threads,
      inter_op_threads=self.inter_op_threads,
      preferred_backend=self.preferred_backend,
      stage_label=stage_label,
    )
    return runner

  def extract_raw_crop(self, full_rgb: np.ndarray, bbox_px: Sequence[float]) -> np.ndarray:
    """Slice an un-downscaled crop around `bbox_px` from the native high-res frame."""
    fh, fw = int(full_rgb.shape[0]), int(full_rgb.shape[1])
    x1, y1, x2, y2 = (float(bbox_px[0]), float(bbox_px[1]), float(bbox_px[2]), float(bbox_px[3]))
    pad_x = (x2 - x1) * self.crop_pad_ratio
    pad_y = (y2 - y1) * self.crop_pad_ratio

    ix1 = max(0, min(fw - 1, int(math.floor(x1 - pad_x))))
    iy1 = max(0, min(fh - 1, int(math.floor(y1 - pad_y))))
    ix2 = max(ix1 + 1, min(fw, int(math.ceil(x2 + pad_x))))
    iy2 = max(iy1 + 1, min(fh, int(math.ceil(y2 + pad_y))))
    return full_rgb[iy1:iy2, ix1:ix2]

  @staticmethod
  def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps), 1e-12)

  def classify_traffic_light(self, raw_crop: np.ndarray) -> tuple[TrafficLightState, float]:
    """Classify traffic-light state + arrows via Stage-2 ONNX with `< 0.55` HSV fallback & red safety check."""
    hsv_state, hsv_conf, hsv_scores = analyze_traffic_light_hsv(raw_crop)

    pred_state: TrafficLightState | None = None
    pred_conf: float = 0.0

    if self._tl_backend is not None:
      b_state, b_conf = self._tl_backend(raw_crop)
      if float(b_conf) >= self.tl_min_confidence:
        pred_state, pred_conf = b_state, float(b_conf)
    elif self._tl_runner is not None:
      raw_logits = self._tl_runner.run(raw_crop, self.tl_input_hw)
      if raw_logits is not None:
        probs = self._softmax(raw_logits.ravel())
        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        if best_prob >= self.tl_min_confidence and 0 <= best_idx < len(STAGE2_TRAFFIC_LIGHT_CLASSES):
          pred_state = _TL_NAME_TO_ENUM.get(STAGE2_TRAFFIC_LIGHT_CLASSES[best_idx], TrafficLightState.UNKNOWN)
          pred_conf = best_prob

    if pred_state is None:
      return hsv_state, hsv_conf

    # Safety sanity check: never let a marginal GREEN prediction override a strong raw RED crop
    if self.enable_hsv_sanity_check:
      is_green_pred = pred_state in (TrafficLightState.GREEN, TrafficLightState.GREEN_LEFT)
      strong_hsv_red = (
        hsv_state == TrafficLightState.RED
        and hsv_conf >= 0.55
        and hsv_scores["red"] > max(0.03, hsv_scores["green"] * 2.5)
      )
      if is_green_pred and strong_hsv_red and pred_conf < 0.85:
        return TrafficLightState.UNKNOWN, min(pred_conf * 0.4, 0.35)

    return pred_state, pred_conf

  def classify_speed_limit(self, raw_crop: np.ndarray) -> tuple[int, float]:
    """Classify US MUTCD speed-limit sign (mph) from a raw full-resolution crop (`conf >= 0.65`)."""
    if self._sl_backend is not None:
      mph, conf = self._sl_backend(raw_crop)
      conf_f = float(conf)
      return (int(mph), conf_f) if (int(mph) > 0 and conf_f >= self.sl_min_confidence) else (0, conf_f)
    if self._sl_runner is None:
      return 0, 0.0

    raw_logits = self._sl_runner.run(raw_crop, self.sl_input_hw)
    if raw_logits is None:
      return 0, 0.0
    probs = self._softmax(raw_logits.ravel())
    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])

    # Standard 14-class output: (0, 15, 20, ..., 75); also gracefully supports legacy 13-class (15..75)
    classes = (
      STAGE2_SPEED_LIMIT_CLASSES_MPH[1:]
      if probs.size == (len(STAGE2_SPEED_LIMIT_CLASSES_MPH) - 1)
      else STAGE2_SPEED_LIMIT_CLASSES_MPH
    )
    if 0 <= best_idx < len(classes):
      mph = int(classes[best_idx])
      if mph > 0 and best_prob >= self.sl_min_confidence:
        return mph, best_prob
      return 0, best_prob
    return 0, 0.0

  def refine_detections(self, full_rgb: np.ndarray, raw_detections: list[RawDetection]) -> list[RawDetection]:
    """Enrich Stage-1 boxes with Stage-2 raw-crop classifications."""
    for det in raw_detections:
      raw_crop = self.extract_raw_crop(full_rgb, det.bbox_px)
      if det.cls == "traffic_light":
        if det.light_state == TrafficLightState.UNKNOWN or self._tl_backend is not None or self._tl_session is not None:
          state, conf = self.classify_traffic_light(raw_crop)
          if state != TrafficLightState.UNKNOWN or det.light_state == TrafficLightState.UNKNOWN:
            det.light_state = state
            det.light_confidence = conf
      elif det.cls in ("speed_limit_sign", "speed_limit"):
        mph, conf = self.classify_speed_limit(raw_crop)
        if mph > 0 and conf >= self.sl_min_confidence:
          det.speed_limit_mph = mph
      elif det.cls == "vehicle_rear":
        if not det.brake_lights_on:
          det.brake_lights_on = detect_vehicle_brake_lights(raw_crop)
    return raw_detections


@dataclass
class TrackerConfig:
  frame_width: int = DEFAULT_FRAME_WIDTH
  frame_height: int = DEFAULT_FRAME_HEIGHT
  focal_length_px: float | None = None
  stop_sign_size_m: float = MUTCD_STOP_SIGN_SIZE_M
  stop_ahead_size_m: float = MUTCD_STOP_AHEAD_SIZE_M
  traffic_light_height_m: float = MUTCD_TRAFFIC_LIGHT_HEIGHT_M
  speed_limit_height_m: float = MUTCD_SPEED_LIMIT_HEIGHT_M
  vehicle_width_m: float = TYPICAL_VEHICLE_REAR_WIDTH_M
  iou_match_threshold: float = 0.20
  max_center_dist_px: float = 110.0
  max_missed_frames: int = 3
  conf_ema_alpha: float = 0.40
  dist_ema_alpha: float = 0.45
  rate_ema_alpha: float = 0.45
  rate_window_s: float = 0.50
  forward_cone_half_width_m: float = 8.5
  forward_cone_half_angle_deg: float = 22.0
  right_of_path_min_lateral_m: float = -0.6
  right_of_path_max_lateral_m: float = 8.5
  filter_receding_when_moving: bool = True
  receding_growth_threshold: float = -0.06
  min_speed_for_receding_filter_mps: float = 2.0
  close_range_coast_dist_m: float = 24.0
  close_range_coast_min_hits: int = 5
  close_range_coast_max_s: float = 10.0
  _explicit_focal_length: bool = field(default=False, init=False, repr=False)

  def __post_init__(self) -> None:
    if self.focal_length_px is not None:
      self._explicit_focal_length = True
      self.focal_length_px = float(self.focal_length_px)
    else:
      self._explicit_focal_length = False
      self.focal_length_px = infer_focal_length_px(self.frame_width, self.frame_height)

  def effective_focal_length_px(self, frame_w: int | None = None, frame_h: int | None = None) -> float:
    if self._explicit_focal_length and self.focal_length_px is not None:
      return float(self.focal_length_px)
    if frame_w is not None:
      return infer_focal_length_px(frame_w, frame_h)
    return float(self.focal_length_px) if self.focal_length_px is not None else infer_focal_length_px(self.frame_width, self.frame_height)


@dataclass
class _TrackState:
  track_id: int
  cls: str
  bbox_px: tuple[float, float, float, float]
  bbox_norm: tuple[float, float, float, float]
  confidence: float
  light_state: TrafficLightState
  light_confidence: float
  distance_m: float
  lateral_offset_m: float
  in_forward_cone: bool
  right_of_path: bool
  hits: int
  missed: int
  closing_rate_mps: float
  bbox_growth_rate: float
  brake_lights_on: bool
  speed_limit_mph: int
  last_timestamp_s: float
  prev_box_size_px: float
  coasting_s: float = 0.0
  last_observed_ts: float = 0.0
  obs_history: list[tuple[float, float, float]] = field(default_factory=list)


class MultiFrameTracker:
  """Ego-motion compensated multi-frame tracker + US MUTCD monocular distance estimator."""

  def __init__(self, config: TrackerConfig | None = None) -> None:
    self.config = config or TrackerConfig()
    self._tracks: dict[int, _TrackState] = {}
    self._next_track_id: int = 1
    self._last_timestamp_s: float | None = None

  def reset(self) -> None:
    self._tracks.clear()
    self._next_track_id = 1
    self._last_timestamp_s = None

  def sync_camera_intrinsics(self, frame_w: int, frame_h: int) -> float:
    """Update frame size and auto-select focal length (preserving explicit overrides)."""
    self.config.frame_width = int(frame_w)
    self.config.frame_height = int(frame_h)
    if not self.config._explicit_focal_length:
      self.config.focal_length_px = infer_focal_length_px(frame_w, frame_h)
    return self.config.effective_focal_length_px(frame_w, frame_h)

  def estimate_distance_m(self, cls: str, bbox_px: Sequence[float], frame_w: int | None = None) -> float:
    """Monocular pinhole distance `d = (real_size_m * f_px) / observed_px`."""
    bw = max(1.0, float(bbox_px[2]) - float(bbox_px[0]))
    bh = max(1.0, float(bbox_px[3]) - float(bbox_px[1]))
    f = self.config.effective_focal_length_px(frame_w)

    if cls == "stop_sign":
      # Vertical height resists horizontal yaw foreshortening on roadside signs;
      # for a front-facing octagon bw == bh, yielding exact 0.75 * f_px / bh.
      obs_px = bh if (0.60 <= (bw / bh) <= 1.45) else math.sqrt(bw * bh)
      dist = (self.config.stop_sign_size_m * f) / max(obs_px, 1.0)
    elif cls == "stop_ahead_w3_1":
      obs_px = bh if (0.60 <= (bw / bh) <= 1.45) else math.sqrt(bw * bh)
      dist = (self.config.stop_ahead_size_m * f) / max(obs_px, 1.0)
    elif cls == "traffic_light":
      obs_px = bh if bh >= bw else bw
      dist = (self.config.traffic_light_height_m * f) / max(obs_px, 1.0)
    elif cls == "vehicle_rear":
      dist = (self.config.vehicle_width_m * f) / max(bw, 1.0)
    elif cls in ("speed_limit_sign", "speed_limit"):
      dist = (self.config.speed_limit_height_m * f) / max(bh, 1.0)
    else:
      return -1.0

    return float(max(1.0, min(260.0, dist)))

  def _project_geometry(
    self,
    bbox_px: Sequence[float],
    distance_m: float,
    frame_w: int,
  ) -> tuple[float, bool, bool]:
    """Compute lateral offset (m, +right), forward-cone membership, and right-of-path flag."""
    f = self.config.effective_focal_length_px(frame_w)
    cx = 0.5 * (float(bbox_px[0]) + float(bbox_px[2]))
    dx_px = cx - (0.5 * float(frame_w))
    angle_deg = math.degrees(math.atan2(dx_px, f))
    lateral_m = (dx_px / f) * distance_m if distance_m > 0.0 else 0.0

    in_cone = (
      abs(angle_deg) <= self.config.forward_cone_half_angle_deg
      and (distance_m <= 0.0 or abs(lateral_m) <= self.config.forward_cone_half_width_m)
    )
    if distance_m > 0.0:
      right_of_path = self.config.right_of_path_min_lateral_m <= lateral_m <= self.config.right_of_path_max_lateral_m
    else:
      right_of_path = (cx / max(1.0, float(frame_w))) >= 0.48
    return float(lateral_m), bool(in_cone), bool(right_of_path)

  def _predict_box(
    self,
    track: _TrackState,
    dt: float,
    v_ego: float,
    yaw_rate: float,
  ) -> tuple[float, float, float, float]:
    """Predict next-frame bounding box using ego speed expansion and yaw rotation."""
    x1, y1, x2, y2 = track.bbox_px
    if dt <= 0.0:
      return (x1, y1, x2, y2)

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    bw = x2 - x1
    bh = y2 - y1

    # Positive yaw_rate (left turn) shifts world features rightward (+x) in image
    dx_yaw = self.config.effective_focal_length_px() * float(yaw_rate) * dt
    cx_pred = cx + dx_yaw

    # Forward motion radially expands box around image principal point
    scale = 1.0
    if track.distance_m > 2.0 and v_ego > 0.1:
      d_next = max(1.5, track.distance_m - v_ego * dt)
      scale = max(0.85, min(1.35, track.distance_m / d_next))
      px_center_x = 0.5 * float(self.config.frame_width)
      px_center_y = 0.5 * float(self.config.frame_height)
      cx_pred = px_center_x + (cx_pred - px_center_x) * scale
      cy = px_center_y + (cy - px_center_y) * scale
      bw *= scale
      bh *= scale

    return (cx_pred - 0.5 * bw, cy - 0.5 * bh, cx_pred + 0.5 * bw, cy + 0.5 * bh)

  @staticmethod
  def _box_size_px(cls: str, bbox_px: Sequence[float]) -> float:
    bw = max(1.0, float(bbox_px[2]) - float(bbox_px[0]))
    bh = max(1.0, float(bbox_px[3]) - float(bbox_px[1]))
    if cls == "vehicle_rear":
      return bw
    return bh

  def update(
    self,
    raw_detections: Sequence[RawDetection],
    *,
    v_ego: float,
    yaw_rate: float,
    timestamp_s: float,
    frame_w: int | None = None,
    frame_h: int | None = None,
  ) -> list[VisionDetection]:
    """Associate detections to tracks, update monocular range & closing rate, and return tracked objects."""
    fw = int(frame_w) if frame_w is not None else self.config.frame_width
    fh = int(frame_h) if frame_h is not None else self.config.frame_height
    self.sync_camera_intrinsics(fw, fh)
    dt = max(0.0, timestamp_s - self._last_timestamp_s) if self._last_timestamp_s is not None else 0.1
    if dt > 2.0:
      # Long gap (e.g. watchdog disable -> recovery): start fresh tracks
      self._tracks.clear()
      dt = 0.1
    self._last_timestamp_s = timestamp_s

    predicted_boxes: dict[int, tuple[float, float, float, float]] = {
      tid: self._predict_box(tr, dt, v_ego, yaw_rate) for tid, tr in self._tracks.items()
    }

    # Greedy best-score association by class (IoU primary, normalized center distance secondary)
    candidates: list[tuple[float, int, int]] = []
    for det_idx, det in enumerate(raw_detections):
      det_cx = 0.5 * (det.bbox_px[0] + det.bbox_px[2])
      det_cy = 0.5 * (det.bbox_px[1] + det.bbox_px[3])
      for tid, tr in self._tracks.items():
        if tr.cls != det.cls:
          continue
        pbox = predicted_boxes[tid]
        iou = compute_iou_xyxy(pbox, det.bbox_px)
        p_cx = 0.5 * (pbox[0] + pbox[2])
        p_cy = 0.5 * (pbox[1] + pbox[3])
        cdist = math.hypot(det_cx - p_cx, det_cy - p_cy)
        if iou >= self.config.iou_match_threshold or cdist <= self.config.max_center_dist_px:
          score = iou + max(0.0, 1.0 - cdist / max(self.config.max_center_dist_px, 1.0)) * 0.5
          candidates.append((score, tid, det_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for _, tid, det_idx in candidates:
      if tid in matched_tracks or det_idx in matched_dets:
        continue
      matched_tracks.add(tid)
      matched_dets.add(det_idx)

      tr = self._tracks[tid]
      det = raw_detections[det_idx]
      raw_dist = self.estimate_distance_m(det.cls, det.bbox_px)
      raw_size = self._box_size_px(det.cls, det.bbox_px)

      prev_dist = tr.distance_m
      # Append un-lagged raw observation to short sliding window for accurate rate estimation
      # (avoids the 1/dist_ema_alpha inflation when differentiating lagged EMA distance vs raw_dist)
      tr.obs_history.append((timestamp_s, raw_dist, raw_size))
      cutoff_ts = timestamp_s - max(0.15, float(self.config.rate_window_s))
      while len(tr.obs_history) > 2 and tr.obs_history[0][0] < cutoff_ts:
        tr.obs_history.pop(0)
      if len(tr.obs_history) > 8:
        tr.obs_history = tr.obs_history[-8:]

      ref_ts, ref_dist, ref_size = tr.obs_history[0]
      win_dt = timestamp_s - ref_ts

      if raw_dist > 0.0 and prev_dist > 0.0:
        if win_dt >= 0.02 and ref_dist > 0.0:
          inst_closing = (ref_dist - raw_dist) / win_dt
          if tr.hits == 1:
            tr.closing_rate_mps = inst_closing
          else:
            tr.closing_rate_mps = (
              self.config.rate_ema_alpha * inst_closing + (1.0 - self.config.rate_ema_alpha) * tr.closing_rate_mps
            )
        tr.distance_m = self.config.dist_ema_alpha * raw_dist + (1.0 - self.config.dist_ema_alpha) * prev_dist
      elif raw_dist > 0.0:
        tr.distance_m = raw_dist

      if win_dt >= 0.02 and ref_size > 0.0:
        inst_growth = (raw_size - ref_size) / max(ref_size * win_dt, 1e-6)
        if tr.hits == 1:
          tr.bbox_growth_rate = inst_growth
        else:
          tr.bbox_growth_rate = (
            self.config.rate_ema_alpha * inst_growth + (1.0 - self.config.rate_ema_alpha) * tr.bbox_growth_rate
          )

      tr.bbox_px = det.bbox_px
      tr.bbox_norm = det.bbox_norm
      tr.confidence = self.config.conf_ema_alpha * det.confidence + (1.0 - self.config.conf_ema_alpha) * tr.confidence
      tr.hits += 1
      tr.missed = 0
      tr.coasting_s = 0.0
      tr.last_timestamp_s = timestamp_s
      tr.last_observed_ts = timestamp_s
      tr.prev_box_size_px = raw_size
      tr.brake_lights_on = det.brake_lights_on
      if det.speed_limit_mph > 0:
        tr.speed_limit_mph = det.speed_limit_mph

      if det.light_state != TrafficLightState.UNKNOWN:
        if det.light_state == tr.light_state:
          tr.light_confidence = (
            self.config.conf_ema_alpha * det.light_confidence + (1.0 - self.config.conf_ema_alpha) * tr.light_confidence
          )
        elif det.light_state == TrafficLightState.RED or det.light_confidence >= tr.light_confidence * 0.85:
          tr.light_state = det.light_state
          tr.light_confidence = det.light_confidence

      tr.lateral_offset_m, tr.in_forward_cone, tr.right_of_path = self._project_geometry(
        tr.bbox_px, tr.distance_m, fw,
      )

    # Spawn new tracks for unmatched detections
    for det_idx, det in enumerate(raw_detections):
      if det_idx in matched_dets:
        continue
      tid = self._next_track_id
      self._next_track_id += 1
      dist = self.estimate_distance_m(det.cls, det.bbox_px)
      lat_m, in_cone, right_of_path = self._project_geometry(det.bbox_px, dist, fw)
      self._tracks[tid] = _TrackState(
        track_id=tid,
        cls=det.cls,
        bbox_px=det.bbox_px,
        bbox_norm=det.bbox_norm,
        confidence=det.confidence,
        light_state=det.light_state,
        light_confidence=det.light_confidence,
        distance_m=dist,
        lateral_offset_m=lat_m,
        in_forward_cone=in_cone,
        right_of_path=right_of_path,
        hits=1,
        missed=0,
        closing_rate_mps=0.0,
        bbox_growth_rate=0.0,
        brake_lights_on=det.brake_lights_on,
        speed_limit_mph=det.speed_limit_mph,
        last_timestamp_s=timestamp_s,
        prev_box_size_px=self._box_size_px(det.cls, det.bbox_px),
        coasting_s=0.0,
        last_observed_ts=timestamp_s,
        obs_history=[(timestamp_s, dist, self._box_size_px(det.cls, det.bbox_px))],
      )

    # Age, close-range FOV-exit coast, and prune unmatched tracks
    to_delete: list[int] = []
    for tid, tr in self._tracks.items():
      if tid not in matched_tracks and tr.last_timestamp_s < timestamp_s:
        tr.missed += 1
        eligible_close_coast = (
          tr.hits >= self.config.close_range_coast_min_hits
          and tr.distance_m > 1.2
          and tr.distance_m <= self.config.close_range_coast_dist_m
          and tr.in_forward_cone
          and (
            tr.cls == "stop_sign"
            or (
              tr.cls == "traffic_light"
              and tr.light_state in (TrafficLightState.RED, TrafficLightState.RED_LEFT, TrafficLightState.YELLOW)
            )
          )
        )
        if eligible_close_coast and (tr.coasting_s + dt) <= self.config.close_range_coast_max_s:
          # Confirmed stop/signal exited narrow telephoto camera's ~40 deg HFOV close to the
          # stop line: dead-reckon remaining distance cleanly via ego odometry.
          tr.coasting_s += dt
          tr.distance_m = max(1.0, tr.distance_m - max(0.0, float(v_ego)) * dt)
          tr.closing_rate_mps = max(0.15, float(v_ego))
          tr.bbox_growth_rate = max(0.01, float(v_ego) / max(tr.distance_m, 2.0))
          tr.bbox_norm = (0.0, 0.0, 0.0, 0.0)
          tr.bbox_px = (0.0, 0.0, 0.0, 0.0)
          tr.last_timestamp_s = timestamp_s
          if tr.distance_m <= 1.2 and v_ego > 2.5:
            to_delete.append(tid)
        elif tr.missed > self.config.max_missed_frames:
          to_delete.append(tid)
    for tid in to_delete:
      del self._tracks[tid]

    # Emit currently observed active tracks (and close-range FOV-exit dead-reckoned tracks)
    outputs: list[VisionDetection] = []
    for tr in self._tracks.values():
      if tr.missed > 0 and tr.coasting_s <= 0.0:
        continue
      if (
        self.config.filter_receding_when_moving
        and tr.hits >= 3
        and v_ego >= self.config.min_speed_for_receding_filter_mps
        and tr.bbox_growth_rate < self.config.receding_growth_threshold
        and tr.closing_rate_mps < -0.5
        and tr.cls in ("stop_sign", "stop_ahead_w3_1", "traffic_light", "speed_limit_sign", "speed_limit")
      ):
        continue

      outputs.append(VisionDetection(
        track_id=tr.track_id,
        cls=tr.cls,
        stop_kind=_resolve_stop_kind(tr.cls),
        light_state=tr.light_state,
        confidence=tr.confidence,
        light_confidence=tr.light_confidence,
        bbox_norm=tr.bbox_norm,
        bbox_px=tr.bbox_px,
        distance_m=tr.distance_m,
        lateral_offset_m=tr.lateral_offset_m,
        in_forward_cone=tr.in_forward_cone,
        right_of_path=tr.right_of_path,
        hits=tr.hits,
        closing_rate_mps=tr.closing_rate_mps,
        bbox_growth_rate=tr.bbox_growth_rate,
        brake_lights_on=tr.brake_lights_on,
        speed_limit_mph=tr.speed_limit_mph,
        timestamp_s=timestamp_s,
      ))

    outputs.sort(key=lambda d: (d.distance_m if d.distance_m > 0 else 9999.0, -d.confidence))
    return outputs


@dataclass(slots=True)
class HealthSnapshot:
  """Device thermal and `modeld` health telemetry fed into `ComputeWatchdog`."""
  cpu_temp_c: float = 55.0
  modeld_dropped_frames: int = 0
  modeld_frame_drop_perc: float = 0.0
  modeld_exec_ms: float = 18.0
  timestamp_s: float = 0.0


@dataclass
class WatchdogConfig:
  # Pin to Silver cores (0-3) on Snapdragon 845: AGNOS 19.9 runs safety-critical
  # modeld/ui/card/controlsd/locationd on Gold cores (4-7); Silver cores stay idle
  # and deliver ~4.6-6.2 Hz with allow_spinning=0 and zero Gold-core contention.
  cpu_cores: tuple[int, ...] = (0, 1, 2, 3)
  nice_increment: int = 10
  repin_interval_s: float = 5.0
  sysfs_cpu_online_path: str = "/sys/devices/system/cpu/online"
  full_hz: float = 10.0
  throttled_hz: float = 4.0
  temp_warn_c: float = 78.0
  temp_warn_clear_c: float = 74.0
  temp_disable_c: float = 85.0
  temp_disable_clear_c: float = 79.0
  infer_throttle_ms: float = 240.0
  infer_recover_ms: float = 200.0
  infer_disable_ms: float = 360.0
  sustained_disable_frames: int = 3
  modeld_exec_warn_ms: float = 40.0
  modeld_exec_disable_ms: float = 48.0
  modeld_drop_perc_warn: float = 2.0
  modeld_drop_perc_disable: float = 5.0
  modeld_drops_warn: int = 2
  modeld_drops_disable: int = 5
  recovery_hold_s: float = 5.0
  disable_recovery_hold_s: float = 10.0


def _parse_linux_cpu_list(spec: str) -> set[int]:
  """Parse a Linux sysfs CPU range list such as `'0-3'`, `'0-7'`, or `'0-3,5,7'`."""
  cpus: set[int] = set()
  for token in spec.strip().split(","):
    part = token.strip()
    if not part:
      continue
    if "-" in part:
      bounds = part.split("-", 1)
      try:
        lo, hi = int(bounds[0]), int(bounds[1])
      except ValueError:
        continue
      if 0 <= lo <= hi <= 1024:
        cpus.update(range(lo, hi + 1))
    else:
      try:
        val = int(part)
      except ValueError:
        continue
      if 0 <= val <= 1024:
        cpus.add(val)
  return cpus


class ComputeWatchdog:
  """CPU isolation + thermal, `modeld`, and latency throttle watchdog (`FULL_10HZ -> THROTTLED_4HZ -> DISABLED`)."""

  def __init__(self, config: WatchdogConfig | None = None) -> None:
    self.config = config or WatchdogConfig()
    self._mode: WatchdogMode = WatchdogMode.FULL_10HZ
    self._reason: str = "nominal"
    self._last_run_ts: float | None = None
    self._high_infer_streak: int = 0
    self._healthy_since_ts: float | None = None
    self._last_infer_ms: float = 0.0
    self._last_health: HealthSnapshot = HealthSnapshot()
    self.isolation_applied: bool = False
    self.isolation_detail: str = "not_applied"
    self.pinned_cores: tuple[int, ...] = ()
    self._preferred_cores_pinned: bool = False
    self._isolation_requested: bool = False
    self._last_repin_check_ts: float = -1e9

  @property
  def mode(self) -> WatchdogMode:
    return self._mode

  @property
  def target_hz(self) -> float:
    if self._mode == WatchdogMode.FULL_10HZ:
      return self.config.full_hz
    if self._mode == WatchdogMode.THROTTLED_4HZ:
      return self.config.throttled_hz
    return 0.0

  def _read_sysfs_online_cpus(self) -> set[int]:
    try:
      p = Path(self.config.sysfs_cpu_online_path)
      if p.is_file():
        return _parse_linux_cpu_list(p.read_text(encoding="utf-8"))
    except OSError:
      pass
    return set()

  def _select_available_cores(self, *, allow_sysfs_expansion: bool = False) -> list[int]:
    """Select preferred Kryo 385 cores intersected with actually online CPUs (never raising EINVAL)."""
    allowed = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    sysfs_online = self._read_sysfs_online_cpus()

    if allow_sysfs_expansion and sysfs_online:
      # When Gold cores 4-7 hotplug online onroad, `sched_getaffinity(0)` still reflects our
      # earlier Silver-core mask; check sysfs online CPUs so we can promote back onto Gold cores.
      available = sysfs_online
    elif allowed and sysfs_online:
      available = (allowed & sysfs_online) or allowed
    else:
      available = allowed or sysfs_online

    if not available:
      return []

    requested = set(self.config.cpu_cores)
    chosen = sorted(available & requested)
    if not chosen:
      # Avoid core 7 (reserved for modeld SCHED_FIFO on SDM845) when other online cores exist
      non_modeld = sorted(c for c in available if c != 7)
      pool = non_modeld if non_modeld else sorted(available)
      chosen = pool[-min(2, len(pool)):]
    return chosen

  def _try_pin_cores(self, chosen: list[int], fallback_pool: set[int]) -> tuple[bool, tuple[int, ...], str]:
    """Apply `os.sched_setaffinity` safely, falling back gracefully on hotplug race `OSError`."""
    if not chosen or not hasattr(os, "sched_setaffinity"):
      return False, (), "affinity=unsupported_os"

    try:
      os.sched_setaffinity(0, set(chosen))
      return True, tuple(chosen), f"affinity={chosen}"
    except OSError as exc:
      # Hotplug race: a core may have just gone offline; retry with remaining online cores
      remaining = sorted(c for c in fallback_pool if c not in chosen and c != 7)
      if remaining:
        retry = remaining[-min(2, len(remaining)):]
        try:
          os.sched_setaffinity(0, set(retry))
          return True, tuple(retry), f"affinity_fallback={retry}"
        except OSError as retry_exc:
          return False, (), f"affinity_err={retry_exc}"
      return False, (), f"affinity_err={exc}"

  def repin_cpu_cores(self, timestamp_s: float | None = None) -> bool:
    """Re-attempt pinning to preferred Gold cores (e.g. when AGNOS brings cores 4-7 online onroad)."""
    now_s = timestamp_s if timestamp_s is not None else time.monotonic()
    self._last_repin_check_ts = now_s
    if not hasattr(os, "sched_setaffinity") or not hasattr(os, "sched_getaffinity"):
      return False

    try:
      chosen = self._select_available_cores(allow_sysfs_expansion=True)
    except OSError:
      return False
    if not chosen or tuple(chosen) == self.pinned_cores:
      return False

    requested = set(self.config.cpu_cores)
    # Only promote if the new selection improves overlap with preferred Gold cores
    cur_overlap = len(set(self.pinned_cores) & requested)
    new_overlap = len(set(chosen) & requested)
    if self.pinned_cores and new_overlap <= cur_overlap:
      return False

    sysfs_online = self._read_sysfs_online_cpus()
    fallback_pool = sysfs_online or set(os.sched_getaffinity(0))
    ok, pinned_tuple, detail = self._try_pin_cores(chosen, fallback_pool)
    if ok:
      self.pinned_cores = pinned_tuple
      self._preferred_cores_pinned = bool(requested) and requested.issubset(set(pinned_tuple))
      self.isolation_applied = True
      self.isolation_detail = detail
    return ok

  def apply_cpu_isolation(self) -> tuple[bool, str]:
    """Pin process to online non-modeld Kryo 385 CPU cores and lower priority (`os.nice(10)`)."""
    self._isolation_requested = True
    notes: list[str] = []
    pinned = False
    niced = False

    if hasattr(os, "sched_setaffinity") and hasattr(os, "sched_getaffinity"):
      try:
        allowed = set(os.sched_getaffinity(0))
        sysfs_online = self._read_sysfs_online_cpus()
        fallback_pool = (allowed & sysfs_online) if (allowed and sysfs_online) else (allowed or sysfs_online)
        chosen = self._select_available_cores(allow_sysfs_expansion=False)
        pinned, pinned_tuple, pin_note = self._try_pin_cores(chosen, fallback_pool)
        notes.append(pin_note)
        if pinned:
          self.pinned_cores = pinned_tuple
          requested = set(self.config.cpu_cores)
          self._preferred_cores_pinned = bool(requested) and requested.issubset(set(pinned_tuple))
      except OSError as exc:
        notes.append(f"affinity_err={exc}")
    else:
      notes.append("affinity=unsupported_os")

    if hasattr(os, "nice"):
      try:
        current_nice = os.nice(0)
        delta = max(0, int(self.config.nice_increment) - current_nice)
        if delta > 0:
          new_nice = os.nice(delta)
        else:
          new_nice = current_nice
        niced = True
        notes.append(f"nice={new_nice}")
      except OSError as exc:
        notes.append(f"nice_err={exc}")
    else:
      notes.append("nice=unsupported_os")

    self.isolation_applied = pinned or niced
    self.isolation_detail = ", ".join(notes)
    return self.isolation_applied, self.isolation_detail

  def should_run_frame(self, timestamp_s: float) -> bool:
    """Rate-limit inference strictly to the watchdog's active frequency."""
    if self._mode == WatchdogMode.DISABLED:
      return False
    hz = self.target_hz
    if hz <= 0.0:
      return False
    if self._last_run_ts is None:
      return True
    min_dt = 1.0 / hz
    return (timestamp_s - self._last_run_ts) >= (min_dt - 1e-4)

  def mark_frame_started(self, timestamp_s: float) -> None:
    self._last_run_ts = timestamp_s

  def update(
    self,
    *,
    health: HealthSnapshot | None = None,
    infer_ms: float | None = None,
    timestamp_s: float | None = None,
  ) -> WatchdogStatus:
    """Evaluate thermal, `modeld`, and latency signals to update the throttle state machine."""
    now_s = timestamp_s if timestamp_s is not None else (
      health.timestamp_s if (health is not None and health.timestamp_s > 0.0) else time.monotonic()
    )
    if (
      self._isolation_requested
      and not self._preferred_cores_pinned
      and (now_s - self._last_repin_check_ts) >= self.config.repin_interval_s
    ):
      self.repin_cpu_cores(now_s)
    if health is not None:
      self._last_health = health
    if infer_ms is not None:
      self._last_infer_ms = float(infer_ms)
      if self._last_infer_ms > self.config.infer_disable_ms:
        self._high_infer_streak += 1
      else:
        self._high_infer_streak = 0

    h = self._last_health
    disable_reasons: list[str] = []
    throttle_reasons: list[str] = []

    if h.cpu_temp_c >= self.config.temp_disable_c:
      disable_reasons.append(f"cpu_temp={h.cpu_temp_c:.1f}C>={self.config.temp_disable_c:.0f}C")
    elif h.cpu_temp_c >= self.config.temp_warn_c:
      throttle_reasons.append(f"cpu_temp={h.cpu_temp_c:.1f}C>={self.config.temp_warn_c:.0f}C")

    if (
      h.modeld_dropped_frames >= self.config.modeld_drops_disable
      or h.modeld_frame_drop_perc >= self.config.modeld_drop_perc_disable
      or h.modeld_exec_ms >= self.config.modeld_exec_disable_ms
    ):
      disable_reasons.append(
        f"modeld_overload(drops={h.modeld_dropped_frames},drop%={h.modeld_frame_drop_perc:.1f},exec={h.modeld_exec_ms:.1f}ms)"
      )
    elif (
      h.modeld_dropped_frames >= self.config.modeld_drops_warn
      or h.modeld_frame_drop_perc >= self.config.modeld_drop_perc_warn
      or h.modeld_exec_ms >= self.config.modeld_exec_warn_ms
    ):
      throttle_reasons.append(
        f"modeld_pressure(drops={h.modeld_dropped_frames},drop%={h.modeld_frame_drop_perc:.1f},exec={h.modeld_exec_ms:.1f}ms)"
      )

    if self._high_infer_streak >= self.config.sustained_disable_frames:
      disable_reasons.append(
        f"sustained_infer={self._last_infer_ms:.1f}ms>{self.config.infer_disable_ms:.0f}ms(x{self._high_infer_streak})"
      )
    elif self._last_infer_ms > self.config.infer_throttle_ms:
      throttle_reasons.append(f"infer={self._last_infer_ms:.1f}ms>{self.config.infer_throttle_ms:.0f}ms")

    if disable_reasons:
      self._mode = WatchdogMode.DISABLED
      self._reason = "; ".join(disable_reasons)
      self._healthy_since_ts = None
    elif throttle_reasons:
      if self._mode != WatchdogMode.DISABLED:
        self._mode = WatchdogMode.THROTTLED_4HZ
        self._reason = "; ".join(throttle_reasons)
      self._healthy_since_ts = None
    else:
      # Hysteresis recovery checks
      if self._mode == WatchdogMode.DISABLED:
        can_recover_from_disable = (
          h.cpu_temp_c <= self.config.temp_disable_clear_c
          and h.modeld_dropped_frames < self.config.modeld_drops_warn
          and h.modeld_frame_drop_perc < self.config.modeld_drop_perc_warn
          and h.modeld_exec_ms < self.config.modeld_exec_warn_ms
        )
        if can_recover_from_disable:
          if self._healthy_since_ts is None:
            self._healthy_since_ts = now_s
          elif (now_s - self._healthy_since_ts) >= self.config.disable_recovery_hold_s:
            self._mode = WatchdogMode.THROTTLED_4HZ
            self._reason = "recovering_from_disable"
            self._high_infer_streak = 0
            self._last_infer_ms = 0.0
            self._healthy_since_ts = now_s
        else:
          self._healthy_since_ts = None
      elif self._mode == WatchdogMode.THROTTLED_4HZ:
        can_recover_full = (
          h.cpu_temp_c <= self.config.temp_warn_clear_c
          and self._last_infer_ms <= self.config.infer_recover_ms
          and h.modeld_dropped_frames < self.config.modeld_drops_warn
          and h.modeld_frame_drop_perc < self.config.modeld_drop_perc_warn
          and h.modeld_exec_ms < self.config.modeld_exec_warn_ms
        )
        if can_recover_full:
          if self._healthy_since_ts is None:
            self._healthy_since_ts = now_s
          elif (now_s - self._healthy_since_ts) >= self.config.recovery_hold_s:
            self._mode = WatchdogMode.FULL_10HZ
            self._reason = "nominal"
            self._healthy_since_ts = None
        else:
          self._healthy_since_ts = None
      else:
        self._reason = "nominal"
        self._healthy_since_ts = None

    return WatchdogStatus(
      mode=self._mode,
      target_hz=self.target_hz,
      cpu_temp_c=h.cpu_temp_c,
      infer_ms=self._last_infer_ms,
      modeld_dropped_frames=h.modeld_dropped_frames,
      modeld_exec_ms=h.modeld_exec_ms,
      healthy=self._mode == WatchdogMode.FULL_10HZ,
      reason=self._reason,
      timestamp_s=now_s,
    )


class SignVisionPipeline:
  """Unified CPU-isolated 2-stage sign & traffic-light perception pipeline."""

  def __init__(
    self,
    *,
    cropper: HorizonCropper | None = None,
    stage1: Stage1Detector | None = None,
    stage2: Stage2CropClassifier | None = None,
    tracker: MultiFrameTracker | None = None,
    watchdog: ComputeWatchdog | None = None,
    apply_isolation: bool = False,
  ) -> None:
    self.cropper = cropper or HorizonCropper()
    self.stage1 = stage1 or Stage1Detector()
    self.stage2 = stage2 or Stage2CropClassifier()
    self.tracker = tracker or MultiFrameTracker()
    self.watchdog = watchdog or ComputeWatchdog()
    self._last_detections: list[VisionDetection] = []
    self._last_status: WatchdogStatus = WatchdogStatus()
    self._last_visibility_flags: dict[str, bool] = {"snow_glare": False, "wet_glare": False}

    if (
      self.stage1.config.active_classes is None
      and self.stage1.config.phase >= 2
      and self.stage2.has_speed_limit_classifier
    ):
      self.stage1.config.include_speed_limit = True

    if apply_isolation:
      self.watchdog.apply_cpu_isolation()

  @property
  def last_detections(self) -> list[VisionDetection]:
    return list(self._last_detections)

  @property
  def last_status(self) -> WatchdogStatus:
    return self._last_status

  @property
  def last_visibility_flags(self) -> dict[str, bool]:
    return dict(self._last_visibility_flags)

  def reset(self) -> None:
    self.tracker.reset()
    self._last_detections = []
    self._last_visibility_flags = {"snow_glare": False, "wet_glare": False}

  def process_frame(
    self,
    rgb_frame: np.ndarray,
    v_ego: float,
    yaw_rate: float = 0.0,
    timestamp: float | None = None,
    health: HealthSnapshot | None = None,
    *,
    force_run: bool = False,
  ) -> tuple[list[VisionDetection], WatchdogStatus]:
    """Process one narrow-camera RGB frame through watchdog, horizon crop, Stage 1/2, and tracker."""
    ts = float(timestamp) if timestamp is not None else time.monotonic()

    # Pre-check watchdog health/thermals BEFORE consuming CPU inference cycles
    pre_status = self.watchdog.update(health=health, timestamp_s=ts)
    if pre_status.mode == WatchdogMode.DISABLED:
      self._last_detections = []
      self._last_status = pre_status
      return [], pre_status

    if not force_run and not self.watchdog.should_run_frame(ts):
      self._last_status = pre_status
      return list(self._last_detections), pre_status

    self.watchdog.mark_frame_started(ts)
    t0 = time.perf_counter()

    self._last_visibility_flags = estimate_frame_visibility_flags(rgb_frame)
    crop_rgb, crop_meta = self.cropper.crop(rgb_frame)
    self.cropper.frame_width = crop_meta.frame_w
    self.cropper.frame_height = crop_meta.frame_h
    self.tracker.sync_camera_intrinsics(crop_meta.frame_w, crop_meta.frame_h)
    raw_dets = self.stage1.detect(crop_rgb, crop_meta)
    refined_dets = self.stage2.refine_detections(rgb_frame, raw_dets)
    tracked = self.tracker.update(
      refined_dets,
      v_ego=float(v_ego),
      yaw_rate=float(yaw_rate),
      timestamp_s=ts,
      frame_w=crop_meta.frame_w,
      frame_h=crop_meta.frame_h,
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    post_status = self.watchdog.update(health=health, infer_ms=elapsed_ms, timestamp_s=ts)
    if post_status.mode == WatchdogMode.DISABLED:
      self._last_detections = []
      self._last_status = post_status
      return [], post_status

    self._last_detections = tracked
    self._last_status = post_status
    return tracked, post_status


def resolve_narrow_road_stream_type() -> Any:
  """Resolve BluePilot/openpilot VisionStreamType for narrow telephoto road camera cleanly."""
  try:
    from openpilot.cereal.visionipc import VisionStreamType  # type: ignore[import-not-found]
    if hasattr(VisionStreamType, "VISION_STREAM_NARROW_ROAD"):
      return VisionStreamType.VISION_STREAM_NARROW_ROAD
    if hasattr(VisionStreamType, "VISION_STREAM_ROAD"):
      return VisionStreamType.VISION_STREAM_ROAD
    return VisionStreamType(0)
  except ImportError:
    return 0


class VisionIpcRunner:
  """On-device VisionIPC subscriber for `camerad` narrow road camera (`VISION_STREAM_NARROW_ROAD`).

  Degrades cleanly when `msgq.visionipc` is absent (Windows/PC development & CI).
  """

  def __init__(
    self,
    pipeline: SignVisionPipeline | None = None,
    server_name: str = "camerad",
    conflate: bool = True,
  ) -> None:
    self.pipeline = pipeline or SignVisionPipeline(apply_isolation=True)
    self.server_name = server_name
    self.conflate = bool(conflate)
    self._client: Any = None
    self._connected: bool = False
    self.frame_width: int = DEFAULT_FRAME_WIDTH
    self.frame_height: int = DEFAULT_FRAME_HEIGHT

  @staticmethod
  def is_visionipc_available() -> bool:
    try:
      import msgq.visionipc  # type: ignore[import-not-found]  # noqa: F401
      return True
    except ImportError:
      return False

  @property
  def connected(self) -> bool:
    return self._connected

  def connect(self, timeout_s: float = 5.0) -> bool:
    """Connect to `camerad`'s narrow telephoto VisionIPC stream (`VISION_STREAM_NARROW_ROAD`)."""
    try:
      from msgq.visionipc import VisionIpcClient  # type: ignore[import-not-found]
    except ImportError:
      logger.warning("msgq.visionipc unavailable; VisionIpcRunner cannot connect on this host")
      self._connected = False
      return False

    stream_type = resolve_narrow_road_stream_type()
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    self._client = VisionIpcClient(self.server_name, stream_type, self.conflate)
    while time.monotonic() < deadline:
      if self._client.connect(False):
        self._connected = True
        self.frame_width = int(getattr(self._client, "width", DEFAULT_FRAME_WIDTH))
        self.frame_height = int(getattr(self._client, "height", DEFAULT_FRAME_HEIGHT))
        self.pipeline.cropper.frame_width = self.frame_width
        self.pipeline.cropper.frame_height = self.frame_height
        self.pipeline.tracker.sync_camera_intrinsics(self.frame_width, self.frame_height)
        return True
      time.sleep(0.05)

    self._connected = False
    return False

  def recv_rgb(self) -> tuple[np.ndarray | None, float]:
    """Receive one NV12 narrow-road frame from VisionIPC and convert to RGB."""
    if not self._connected or self._client is None:
      return None, time.monotonic()
    buf = self._client.recv()
    if buf is None:
      return None, time.monotonic()

    ts_eof = getattr(self._client, "timestamp_eof", 0)
    ts_s = float(ts_eof) * 1e-9 if ts_eof else time.monotonic()
    stride = int(getattr(buf, "stride", 0)) or _align_up(self.frame_width, 128)
    y_height = int(getattr(buf, "uv_offset", 0)) // max(1, stride) if getattr(buf, "uv_offset", 0) else _align_up(self.frame_height, 32)
    raw = buf.data if hasattr(buf, "data") else buf
    rgb = nv12_to_rgb(raw, self.frame_width, self.frame_height, stride=stride, y_height=y_height)
    return rgb, ts_s

  def step(
    self,
    *,
    v_ego: float,
    yaw_rate: float = 0.0,
    health: HealthSnapshot | None = None,
    return_frame: bool = False,
  ) -> tuple[list[VisionDetection], WatchdogStatus, np.ndarray | None]:
    """Poll one frame from VisionIPC and run the CPU-isolated sign pipeline."""
    rgb, ts_s = self.recv_rgb()
    if rgb is None:
      status = self.pipeline.watchdog.update(health=health, timestamp_s=ts_s)
      return self.pipeline.last_detections, status, None
    dets, status = self.pipeline.process_frame(rgb, v_ego=v_ego, yaw_rate=yaw_rate, timestamp=ts_s, health=health)
    return dets, status, (rgb if return_frame else None)


def _is_valid_drawable_box(bbox_px: Sequence[float], frame_w: int, frame_h: int) -> bool:
  """Return False for zero-area, non-finite, off-screen, or clamped/degenerate `(0, 0)` boxes."""
  if len(bbox_px) < 4:
    return False
  x1, y1, x2, y2 = (float(bbox_px[0]), float(bbox_px[1]), float(bbox_px[2]), float(bbox_px[3]))
  if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
    return False
  if x2 <= x1 or y2 <= y1:
    return False
  if x2 <= 0.0 or y2 <= 0.0 or x1 >= float(frame_w) or y1 >= float(frame_h):
    return False
  # Guard against degenerate/clamped boxes stuck at (0, 0) (e.g., close-range FOV-exit dead-reckoning)
  if x1 <= 1.0 and y1 <= 1.0 and x2 <= 2.0 and y2 <= 2.0:
    return False
  cx1 = max(0.0, min(float(frame_w), x1))
  cy1 = max(0.0, min(float(frame_h), y1))
  cx2 = max(0.0, min(float(frame_w), x2))
  cy2 = max(0.0, min(float(frame_h), y2))
  return (cx2 - cx1) >= 1.0 and (cy2 - cy1) >= 1.0


def render_annotated_frame(
  rgb_frame: np.ndarray,
  detections: Sequence[VisionDetection],
  status: WatchdogStatus,
  crop_meta: HorizonCropMeta | None = None,
) -> np.ndarray:
  """Draw crisp detection boxes & horizon ROI rectangle onto a copy of `rgb_frame` (pure-NumPy safe)."""
  out = rgb_frame.copy()
  h, w = out.shape[:2]

  def _draw_rect(x1: int, y1: int, x2: int, y2: int, color: tuple[int, int, int], thickness: int = 2) -> None:
    if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
      return
    rx1 = max(0, min(w - 1, x1))
    ry1 = max(0, min(h - 1, y1))
    rx2 = max(rx1 + 1, min(w - 1, x2))
    ry2 = max(ry1 + 1, min(h - 1, y2))
    t = max(1, thickness)
    out[ry1:min(h, ry1 + t), rx1:rx2] = color
    out[max(0, ry2 - t):ry2, rx1:rx2] = color
    out[ry1:ry2, rx1:min(w, rx1 + t)] = color
    out[ry1:ry2, max(0, rx2 - t):rx2] = color

  if crop_meta is not None:
    _draw_rect(crop_meta.roi_x1, crop_meta.roi_y1, crop_meta.roi_x2, crop_meta.roi_y2, (70, 130, 180), thickness=2)

  for det in detections:
    if not _is_valid_drawable_box(det.bbox_px, w, h):
      continue
    if det.cls == "stop_sign":
      color = (235, 55, 55)
    elif det.cls == "stop_ahead_w3_1":
      color = (250, 205, 30)
    elif det.cls in ("speed_limit", "speed_limit_sign"):
      color = (230, 240, 255)
    elif det.cls == "traffic_light":
      if det.light_state in (TrafficLightState.RED, TrafficLightState.RED_LEFT):
        color = (240, 40, 40)
      elif det.light_state == TrafficLightState.YELLOW:
        color = (245, 195, 30)
      elif det.light_state in (TrafficLightState.GREEN, TrafficLightState.GREEN_LEFT):
        color = (50, 220, 90)
      else:
        color = (200, 200, 200)
    elif det.cls == "vehicle_rear" and det.brake_lights_on:
      color = (255, 60, 80)
    else:
      color = (240, 160, 40)
    _draw_rect(int(det.bbox_px[0]), int(det.bbox_px[1]), int(det.bbox_px[2]), int(det.bbox_px[3]), color, thickness=3)

  # Top-left watchdog status bar indicator (green=FULL, amber=THROTTLED, red=DISABLED)
  bar_color = (45, 210, 95) if status.mode == WatchdogMode.FULL_10HZ else (
    (245, 180, 35) if status.mode == WatchdogMode.THROTTLED_4HZ else (235, 45, 45)
  )
  out[8:22, 8:88] = bar_color
  return out
