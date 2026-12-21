"""Unit tests for CPU-isolated 2-stage narrow-camera vision pipeline & model tools."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from bluepilot.selfdrive.anticipate.model_tools import (
  COMMA4_FAST_STAGE1_INPUT_HW,
  COMMA4_STAGE1_INPUT_HW,
  DEFAULT_STAGE1_INPUT_HW,
  DEFAULT_STAGE2_SL_INPUT_HW,
  DEFAULT_STAGE2_SL_MODEL_NAME,
  DEFAULT_STAGE2_TL_INPUT_HW,
  DEFAULT_STAGE2_TL_MODEL_NAME,
  STAGE1_MUTCD_CLASSES,
  STAGE2_SPEED_LIMIT_CLASSES_MPH,
  STAGE2_TRAFFIC_LIGHT_CLASSES,
  ModelManifest,
  compute_sha256,
  create_manifest_entry,
  default_maverick_manifest_template,
  iter_calibration_tensors,
  load_manifest,
  preprocess_image_nchw,
  save_manifest,
  verify_manifest,
)
from bluepilot.selfdrive.anticipate.types import StopKind, TrafficLightState, VisionDetection, WatchdogMode
from bluepilot.selfdrive.anticipate.vision_daemon import (
  COCO80_TO_MUTCD_CLASS_MAP,
  COMMA4_FOCAL_LENGTH_PX,
  COMMA4_FRAME_HEIGHT,
  COMMA4_FRAME_WIDTH,
  DEFAULT_FOCAL_LENGTH_PX,
  DEFAULT_FRAME_HEIGHT,
  DEFAULT_FRAME_WIDTH,
  MUTCD_STOP_SIGN_SIZE_M,
  PHASE_ACTIVE_CLASSES,
  TYPICAL_VEHICLE_REAR_WIDTH_M,
  ComputeWatchdog,
  HealthSnapshot,
  HorizonCropMeta,
  HorizonCropper,
  MultiFrameTracker,
  RawDetection,
  SignVisionPipeline,
  Stage1Config,
  Stage1Detector,
  Stage2Config,
  Stage2CropClassifier,
  TrackerConfig,
  VisionIpcRunner,
  WatchdogConfig,
  analyze_traffic_light_hsv,
  analyze_vehicle_brake_lights,
  detect_brake_lights_hsv,
  detect_vehicle_brake_lights,
  discover_stage2_models,
  estimate_frame_visibility_flags,
  infer_focal_length_px,
  nv12_subrect_to_rgb,
  nv12_to_rgb,
  render_annotated_frame,
  resolve_narrow_road_stream_type,
)


def _make_traffic_light_crop(lit_color: str, height: int = 36, width: int = 16) -> np.ndarray:
  """Synthesize a crisp vertical 3-lens US traffic-light RGB crop."""
  crop = np.full((height, width, 3), 24, dtype=np.uint8)
  r1 = height // 3
  r2 = (2 * height) // 3
  pad_x = max(2, width // 4)
  if lit_color == "RED":
    crop[2:r1 - 1, pad_x:width - pad_x] = (250, 22, 22)
  elif lit_color == "YELLOW":
    crop[r1 + 1:r2 - 1, pad_x:width - pad_x] = (250, 210, 20)
  elif lit_color == "GREEN":
    crop[r2 + 1:height - 2, pad_x:width - pad_x] = (25, 240, 120)
  elif lit_color == "OFF":
    pass
  return crop


def _make_stop_sign_box(
  distance_m: float,
  lateral_m: float = 3.2,
  frame_w: int = DEFAULT_FRAME_WIDTH,
  frame_h: int = DEFAULT_FRAME_HEIGHT,
  focal_px: float = DEFAULT_FOCAL_LENGTH_PX,
  sign_size_m: float = MUTCD_STOP_SIGN_SIZE_M,
) -> tuple[float, float, float, float]:
  """Project a physical 0.75 m US MUTCD stop sign at (distance_m, lateral_m) to pixel xyxy."""
  size_px = (sign_size_m * focal_px) / distance_m
  cx = (frame_w * 0.5) + (lateral_m / distance_m) * focal_px
  cy = frame_h * 0.48
  return (cx - 0.5 * size_px, cy - 0.5 * size_px, cx + 0.5 * size_px, cy + 0.5 * size_px)


class TestHorizonCropper(unittest.TestCase):
  def test_crop_bounds_and_roundtrip_exact(self) -> None:
    cropper = HorizonCropper(
      frame_width=1928,
      frame_height=1208,
      x_min_norm=0.05,
      x_max_norm=0.95,
      y_min_norm=0.22,
      y_max_norm=0.68,
    )
    frame = np.zeros((1208, 1928, 3), dtype=np.uint8)
    crop, meta = cropper.crop(frame)

    self.assertEqual(crop.shape[0], meta.roi_h)
    self.assertEqual(crop.shape[1], meta.roi_w)
    self.assertGreater(meta.roi_y1, 200)   # upper sky trimmed
    self.assertLess(meta.roi_y2, 900)      # lower truck hood trimmed

    # Round-trip in raw crop coordinates
    orig_box = (1040.5, 512.25, 1082.75, 554.5)
    crop_box = cropper.full_px_to_crop_px(orig_box, meta)
    remapped = cropper.remap_box_to_full_px(crop_box, meta)
    for a, b in zip(orig_box, remapped, strict=True):
      self.assertAlmostEqual(a, b, places=5)

    # Round-trip through resized model input coordinates (384x640)
    model_box = cropper.full_px_to_crop_px(orig_box, meta, input_hw=DEFAULT_STAGE1_INPUT_HW)
    remapped_model = cropper.remap_box_to_full_px(model_box, meta, input_hw=DEFAULT_STAGE1_INPUT_HW)
    for a, b in zip(orig_box, remapped_model, strict=True):
      self.assertAlmostEqual(a, b, places=4)

    norm_box = cropper.full_px_to_norm(remapped_model, meta.frame_w, meta.frame_h)
    self.assertAlmostEqual(norm_box[0], orig_box[0] / 1928.0, places=5)
    self.assertAlmostEqual(norm_box[1], orig_box[1] / 1208.0, places=5)
    self.assertAlmostEqual(norm_box[2], orig_box[2] / 1928.0, places=5)
    self.assertAlmostEqual(norm_box[3], orig_box[3] / 1208.0, places=5)

  def test_pitch_offset_shifts_band_within_frame(self) -> None:
    cropper = HorizonCropper()
    base = cropper.compute_meta()
    cropper.set_pitch_offset(0.03)
    shifted = cropper.compute_meta()
    self.assertGreater(shifted.roi_y1, base.roi_y1)
    self.assertLessEqual(shifted.roi_y2, 1208)


class TestNv12Conversion(unittest.TestCase):
  def test_nv12_neutral_gray_and_aligned_stride(self) -> None:
    w, h = 64, 32
    stride, y_h = 128, 32
    y_plane = np.full((y_h, stride), 128, dtype=np.uint8)
    uv_plane = np.full((h // 2, stride), 128, dtype=np.uint8)
    buf = np.concatenate((y_plane.ravel(), uv_plane.ravel()))
    rgb = nv12_to_rgb(buf, w, h, stride=stride, y_height=y_h)
    self.assertEqual(rgb.shape, (h, w, 3))
    self.assertTrue(np.allclose(rgb, 128, atol=2))


class TestStage1Detector(unittest.TestCase):
  def _build_yolo11_tensor(self, entries: list[tuple[float, float, float, float, int, float]]) -> np.ndarray:
    num_classes = len(STAGE1_MUTCD_CLASSES)
    n = max(4, len(entries))
    tensor = np.zeros((1, 4 + num_classes, n), dtype=np.float32)
    for idx, (cx, cy, bw, bh, cid, conf) in enumerate(entries):
      tensor[0, 0, idx] = cx
      tensor[0, 1, idx] = cy
      tensor[0, 2, idx] = bw
      tensor[0, 3, idx] = bh
      tensor[0, 4 + cid, idx] = conf
    return tensor

  def test_yolo_decode_nms_and_phase_gating(self) -> None:
    cropper = HorizonCropper()
    meta = cropper.compute_meta()
    # 0=stop_sign, 1=traffic_light, 2=vehicle_rear, 3=speed_limit_sign (in 384x192 input coords)
    raw_out = self._build_yolo11_tensor([
      (192.0, 96.0, 18.0, 18.0, 0, 0.91),   # stop_sign high conf
      (193.0, 97.0, 18.0, 18.0, 0, 0.72),   # duplicate overlapping stop_sign -> suppressed by NMS
      (150.0, 56.0, 10.0, 22.0, 1, 0.88),   # traffic_light
      (260.0, 110.0, 14.0, 18.0, 3, 0.85),  # speed_limit_sign
    ])

    det_p1 = Stage1Detector(Stage1Config(phase=1))
    res_p1 = det_p1.decode_yolo_output(raw_out, meta)
    self.assertEqual([d.cls for d in res_p1], ["stop_sign"])
    self.assertAlmostEqual(res_p1[0].confidence, 0.91, places=4)

    det_p2 = Stage1Detector(Stage1Config(phase=2))
    res_p2 = det_p2.decode_yolo_output(raw_out, meta)
    self.assertEqual({d.cls for d in res_p2}, {"stop_sign", "traffic_light"})

    det_p3 = Stage1Detector(Stage1Config(phase=3))
    res_p3 = det_p3.decode_yolo_output(raw_out, meta)
    self.assertEqual({d.cls for d in res_p3}, {"stop_sign", "traffic_light", "speed_limit_sign"})

  def test_missing_model_degrades_gracefully(self) -> None:
    det = Stage1Detector(Stage1Config(model_path="/nonexistent/path/model_int8.onnx"))
    self.assertFalse(det.model_loaded)
    self.assertEqual(det.active_backend_name, "none")
    frame = np.zeros((1208, 1928, 3), dtype=np.uint8)
    crop, meta = HorizonCropper().crop(frame)
    self.assertEqual(det.detect(crop, meta), [])

  def test_coco80_auto_mapping_phase_gating_and_vehicle_nms(self) -> None:
    cropper = HorizonCropper(frame_width=COMMA4_FRAME_WIDTH, frame_height=COMMA4_FRAME_HEIGHT)
    meta = cropper.compute_meta()
    # Pretrained YOLO11n COCO 80-class output: [1, 4 + 80, N] = [1, 84, 8]
    tensor = np.zeros((1, 84, 8), dtype=np.float32)
    entries = [
      (192.0, 96.0, 16.0, 16.0, 11, 0.91),  # COCO 11 -> stop_sign
      (150.0, 56.0, 10.0, 20.0, 9, 0.88),   # COCO 9  -> traffic_light
      (240.0, 110.0, 36.0, 28.0, 2, 0.84),  # COCO 2  -> vehicle_rear (car)
      (241.0, 111.0, 36.0, 28.0, 7, 0.72),  # COCO 7  -> vehicle_rear (truck overlapping car -> NMS suppressed)
      (96.0, 118.0, 12.0, 28.0, 0, 0.81),   # COCO 0  -> pedestrian
      (310.0, 104.0, 20.0, 20.0, 58, 0.95), # COCO 58 -> potted plant (unmapped -> ignored)
    ]
    for idx, (cx, cy, bw, bh, cid, conf) in enumerate(entries):
      tensor[0, 0, idx] = cx
      tensor[0, 1, idx] = cy
      tensor[0, 2, idx] = bw
      tensor[0, 3, idx] = bh
      tensor[0, 4 + cid, idx] = conf

    self.assertEqual(COCO80_TO_MUTCD_CLASS_MAP[11], "stop_sign")
    self.assertEqual(COCO80_TO_MUTCD_CLASS_MAP[9], "traffic_light")

    # Phase 1: only stop_sign (COCO 11)
    res_p1 = Stage1Detector(Stage1Config(phase=1)).decode_yolo_output(tensor, meta)
    self.assertEqual([d.cls for d in res_p1], ["stop_sign"])
    self.assertAlmostEqual(res_p1[0].confidence, 0.91, places=4)

    # Phase 2: stop_sign, traffic_light, and single NMS-merged vehicle_rear (no pedestrian, no potted plant)
    res_p2 = Stage1Detector(Stage1Config(phase=2)).decode_yolo_output(tensor, meta)
    self.assertEqual(sorted(d.cls for d in res_p2), ["stop_sign", "traffic_light", "vehicle_rear"])

    # Phase 3: adds pedestrian (COCO 0) while still ignoring unmapped COCO 58
    res_p3 = Stage1Detector(Stage1Config(phase=3)).decode_yolo_output(tensor, meta)
    self.assertEqual(sorted(d.cls for d in res_p3), ["pedestrian", "stop_sign", "traffic_light", "vehicle_rear"])

    # Explicit custom class_id_map override works cleanly too
    custom_det = Stage1Detector(Stage1Config(phase=3, class_id_map={58: "stop_sign"}))
    res_custom = custom_det.decode_yolo_output(tensor, meta)
    self.assertEqual([d.cls for d in res_custom], ["stop_sign"])
    self.assertAlmostEqual(res_custom[0].confidence, 0.95, places=4)


def _make_fake_cv2(
  forward_output: np.ndarray | None = None,
  *,
  raise_on_load: bool = False,
) -> tuple[types.ModuleType, dict[str, object]]:
  """Build a lightweight fake `cv2` module recording DNN CPU calls and blob preprocessing."""
  recorded: dict[str, object] = {
    "threads": [],
    "loaded_paths": [],
    "backends": [],
    "targets": [],
    "blob_calls": [],
    "inputs": [],
  }

  class _FakeNet:
    def setPreferableBackend(self, backend_id: int) -> None:
      recorded["backends"].append(backend_id)  # type: ignore[union-attr]

    def setPreferableTarget(self, target_id: int) -> None:
      recorded["targets"].append(target_id)  # type: ignore[union-attr]

    def setInput(self, blob: np.ndarray) -> None:
      recorded["inputs"].append(blob)  # type: ignore[union-attr]

    def forward(self) -> np.ndarray:
      assert forward_output is not None
      return forward_output

  def _read_net_from_onnx(path: str) -> _FakeNet:
    recorded["loaded_paths"].append(path)  # type: ignore[union-attr]
    if raise_on_load:
      raise RuntimeError("corrupt onnx graph")
    return _FakeNet()

  def _blob_from_image(
    image: np.ndarray,
    scalefactor: float = 1.0,
    size: tuple[int, int] = (0, 0),
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0),
    swapRB: bool = False,
    crop: bool = False,
  ) -> np.ndarray:
    recorded["blob_calls"].append({  # type: ignore[union-attr]
      "image_shape": image.shape,
      "scalefactor": scalefactor,
      "size": size,
      "mean": mean,
      "swapRB": swapRB,
      "crop": crop,
    })
    out_w, out_h = int(size[0]), int(size[1])
    y_idx = np.linspace(0, image.shape[0] - 1, out_h).astype(np.int32)
    x_idx = np.linspace(0, image.shape[1] - 1, out_w).astype(np.int32)
    resized = image[np.ix_(y_idx, x_idx)].astype(np.float32)
    if swapRB:
      resized = resized[..., ::-1]
    resized = (resized - np.asarray(mean, dtype=np.float32)) * float(scalefactor)
    return np.transpose(resized, (2, 0, 1))[None, ...]

  def _set_num_threads(n: int) -> None:
    recorded["threads"].append(n)  # type: ignore[union-attr]

  fake_dnn = types.SimpleNamespace(
    DNN_BACKEND_OPENCV=3,
    DNN_TARGET_CPU=0,
    readNetFromONNX=_read_net_from_onnx,
    blobFromImage=_blob_from_image,
  )
  fake_cv2 = types.ModuleType("cv2")
  fake_cv2.dnn = fake_dnn  # type: ignore[attr-defined]
  fake_cv2.setNumThreads = _set_num_threads  # type: ignore[attr-defined]
  return fake_cv2, recorded


def _make_fake_ort(output: np.ndarray) -> tuple[types.ModuleType, dict[str, object]]:
  """Build a lightweight fake `onnxruntime` module verifying CPUExecutionProvider priority."""
  recorded: dict[str, object] = {"providers": [], "intra": [], "inter": [], "runs": 0}

  class _SessionOptions:
    def __init__(self) -> None:
      self.intra_op_num_threads = 0
      self.inter_op_num_threads = 0
      self.execution_mode = None
      self.graph_optimization_level = None

  class _InferenceSession:
    def __init__(self, _path: str, sess_options: _SessionOptions, providers: list[str]) -> None:
      recorded["providers"].append(list(providers))  # type: ignore[union-attr]
      recorded["intra"].append(sess_options.intra_op_num_threads)  # type: ignore[union-attr]
      recorded["inter"].append(sess_options.inter_op_num_threads)  # type: ignore[union-attr]

    def get_inputs(self) -> list[types.SimpleNamespace]:
      return [types.SimpleNamespace(name="images")]

    def run(self, _outs: object, _feed: dict[str, np.ndarray]) -> list[np.ndarray]:
      recorded["runs"] = int(recorded["runs"]) + 1  # type: ignore[arg-type]
      return [output]

  fake_ort = types.ModuleType("onnxruntime")
  fake_ort.SessionOptions = _SessionOptions  # type: ignore[attr-defined]
  fake_ort.InferenceSession = _InferenceSession  # type: ignore[attr-defined]
  fake_ort.ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL=0)  # type: ignore[attr-defined]
  fake_ort.GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=99)  # type: ignore[attr-defined]
  return fake_ort, recorded


class TestOpenCvDnnCpuBackend(unittest.TestCase):
  def _build_yolo_stop_and_tl(self) -> np.ndarray:
    num_classes = len(STAGE1_MUTCD_CLASSES)
    tensor = np.zeros((1, 4 + num_classes, 4), dtype=np.float32)
    # Candidate 0: stop_sign at center of 384x192 (COMMA4_STAGE1_INPUT_HW) model input
    tensor[0, 0, 0] = 192.0
    tensor[0, 1, 0] = 96.0
    tensor[0, 2, 0] = 18.0
    tensor[0, 3, 0] = 18.0
    tensor[0, 4 + 0, 0] = 0.92
    # Candidate 1: traffic_light
    tensor[0, 0, 1] = 140.0
    tensor[0, 1, 1] = 56.0
    tensor[0, 2, 1] = 10.0
    tensor[0, 3, 1] = 22.0
    tensor[0, 4 + 1, 1] = 0.87
    return tensor

  def test_stage1_falls_back_to_cv2_dnn_cpu_and_decodes_yolo(self) -> None:
    yolo_out = self._build_yolo_stop_and_tl()
    fake_cv2, rec = _make_fake_cv2(forward_output=yolo_out)

    with tempfile.TemporaryDirectory() as tmp:
      model_path = Path(tmp) / "stage1_yolo11n_int8.onnx"
      model_path.write_bytes(b"FAKE_ONNX")

      with mock.patch.dict(sys.modules, {"onnxruntime": None, "cv2": fake_cv2}):
        detector = Stage1Detector(Stage1Config(model_path=model_path, phase=2, intra_op_threads=2))
        self.assertTrue(detector.model_loaded)
        self.assertFalse(detector.ort_available)
        self.assertTrue(detector.cv2_dnn_available)
        self.assertEqual(detector.active_backend_name, "opencv_dnn")

        # Strict CPU thread cap + OpenCV CPU target verified
        self.assertEqual(rec["threads"], [2])
        self.assertEqual(rec["backends"], [fake_cv2.dnn.DNN_BACKEND_OPENCV])  # type: ignore[attr-defined]
        self.assertEqual(rec["targets"], [fake_cv2.dnn.DNN_TARGET_CPU])  # type: ignore[attr-defined]

        frame = np.full((1208, 1928, 3), 128, dtype=np.uint8)
        crop, meta = HorizonCropper().crop(frame)
        dets = detector.detect(crop, meta)

        # Verify blobFromImage preprocessing params (size=(W, H)=(384, 192), 1/255, RGB swapRB=False)
        blob_calls = rec["blob_calls"]
        assert isinstance(blob_calls, list) and len(blob_calls) == 1
        self.assertEqual(blob_calls[0]["size"], (384, 192))
        self.assertAlmostEqual(blob_calls[0]["scalefactor"], 1.0 / 255.0, places=6)
        self.assertFalse(blob_calls[0]["swapRB"])
        self.assertFalse(blob_calls[0]["crop"])

        inputs = rec["inputs"]
        assert isinstance(inputs, list) and len(inputs) == 1
        self.assertEqual(inputs[0].shape, (1, 3, 192, 384))
        self.assertAlmostEqual(float(np.mean(inputs[0])), 128.0 / 255.0, places=3)

        # Verify YOLO detections decoded and remapped back into full-frame coordinates
        self.assertEqual({d.cls for d in dets}, {"stop_sign", "traffic_light"})
        stop_det = [d for d in dets if d.cls == "stop_sign"][0]
        self.assertAlmostEqual(stop_det.confidence, 0.92, places=4)
        self.assertGreater(stop_det.bbox_px[0], meta.roi_x1)
        self.assertGreater(stop_det.bbox_px[1], meta.roi_y1)

  def test_backend_priority_prefers_onnxruntime_over_cv2_dnn(self) -> None:
    yolo_out = self._build_yolo_stop_and_tl()
    fake_cv2, cv2_rec = _make_fake_cv2(forward_output=yolo_out)
    fake_ort, ort_rec = _make_fake_ort(output=yolo_out)

    with tempfile.TemporaryDirectory() as tmp:
      model_path = Path(tmp) / "stage1.onnx"
      model_path.write_bytes(b"FAKE_ONNX")

      with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort, "cv2": fake_cv2}):
        # Auto mode: onnxruntime wins over cv2.dnn
        det_auto = Stage1Detector(Stage1Config(model_path=model_path, phase=1))
        self.assertEqual(det_auto.active_backend_name, "onnxruntime")
        self.assertEqual(ort_rec["providers"], [["CPUExecutionProvider"]])
        self.assertEqual(cv2_rec["loaded_paths"], [])

        # Explicit selector: opencv_dnn works even when onnxruntime is installed
        det_cv2 = Stage1Detector(Stage1Config(model_path=model_path, phase=1, preferred_backend="opencv_dnn"))
        self.assertEqual(det_cv2.active_backend_name, "opencv_dnn")
        self.assertEqual(len(cv2_rec["loaded_paths"]), 1)  # type: ignore[arg-type]

  def test_stage2_cv2_dnn_cpu_fallback_for_tl_and_speed_limit(self) -> None:
    # 7-class Traffic Light logits: index 2 = YELLOW ("OFF", "RED", "YELLOW", "GREEN", "RED_LEFT", "GREEN_LEFT", "UNKNOWN")
    tl_logits = np.array([[0.1, 0.2, 4.5, 0.1, 0.0, 0.0, 0.0]], dtype=np.float32)
    fake_cv2_tl, rec_tl = _make_fake_cv2(forward_output=tl_logits)

    with tempfile.TemporaryDirectory() as tmp:
      tl_path = Path(tmp) / DEFAULT_STAGE2_TL_MODEL_NAME
      tl_path.write_bytes(b"FAKE_TL")
      sl_path = Path(tmp) / DEFAULT_STAGE2_SL_MODEL_NAME
      sl_path.write_bytes(b"FAKE_SL")

      with mock.patch.dict(sys.modules, {"onnxruntime": None, "cv2": fake_cv2_tl}):
        clf = Stage2CropClassifier(tl_model_path=tl_path, auto_discover=False, intra_op_threads=2)
        self.assertEqual(clf.tl_backend_name, "opencv_dnn")
        self.assertEqual(rec_tl["threads"], [2])
        self.assertEqual(rec_tl["backends"], [fake_cv2_tl.dnn.DNN_BACKEND_OPENCV])  # type: ignore[attr-defined]
        self.assertEqual(rec_tl["targets"], [fake_cv2_tl.dnn.DNN_TARGET_CPU])  # type: ignore[attr-defined]

        yellow_crop = _make_traffic_light_crop("YELLOW")
        state, conf = clf.classify_traffic_light(yellow_crop)
        self.assertEqual(state, TrafficLightState.YELLOW)
        self.assertGreater(conf, 0.90)
        blob_calls = rec_tl["blob_calls"]
        assert isinstance(blob_calls, list) and len(blob_calls) == 1
        # DEFAULT_STAGE2_TL_INPUT_HW = (64, 32) -> cv2 blobFromImage size=(W, H)=(32, 64)
        self.assertEqual(blob_calls[0]["size"], (DEFAULT_STAGE2_TL_INPUT_HW[1], DEFAULT_STAGE2_TL_INPUT_HW[0]))

      # 14-class Speed Limit logits: index 7 -> 45 mph (0, 15, 20, 25, 30, 35, 40, 45, ...)
      sl_logits = np.zeros((1, len(STAGE2_SPEED_LIMIT_CLASSES_MPH)), dtype=np.float32)
      sl_logits[0, 7] = 5.0
      fake_cv2_sl, rec_sl = _make_fake_cv2(forward_output=sl_logits)
      with mock.patch.dict(sys.modules, {"onnxruntime": None, "cv2": fake_cv2_sl}):
        clf_sl = Stage2CropClassifier(sl_model_path=sl_path, auto_discover=False, intra_op_threads=2)
        self.assertEqual(clf_sl.sl_backend_name, "opencv_dnn")
        mph, conf_sl = clf_sl.classify_speed_limit(np.full((48, 36, 3), 230, dtype=np.uint8))
        self.assertEqual(mph, 45)
        self.assertGreater(conf_sl, 0.90)
        self.assertEqual(rec_sl["threads"], [2])
        sl_blobs = rec_sl["blob_calls"]
        assert isinstance(sl_blobs, list) and len(sl_blobs) == 1
        self.assertEqual(sl_blobs[0]["size"], (DEFAULT_STAGE2_SL_INPUT_HW[1], DEFAULT_STAGE2_SL_INPUT_HW[0]))

      # Legacy 13-class speed limit output (15..75 without leading 0) still decodes gracefully
      legacy_sl_logits = np.zeros((1, 13), dtype=np.float32)
      legacy_sl_logits[0, 6] = 5.0  # 45 mph in legacy 13-class indexing
      fake_cv2_legacy, _ = _make_fake_cv2(forward_output=legacy_sl_logits)
      with mock.patch.dict(sys.modules, {"onnxruntime": None, "cv2": fake_cv2_legacy}):
        clf_legacy = Stage2CropClassifier(sl_model_path=sl_path, auto_discover=False)
        mph_leg, conf_leg = clf_legacy.classify_speed_limit(np.full((48, 36, 3), 230, dtype=np.uint8))
        self.assertEqual(mph_leg, 45)
        self.assertGreater(conf_leg, 0.90)

  def test_cv2_dnn_load_error_degrades_gracefully(self) -> None:
    fake_cv2_bad, _ = _make_fake_cv2(raise_on_load=True)
    with tempfile.TemporaryDirectory() as tmp:
      bad_model = Path(tmp) / "corrupt.onnx"
      bad_model.write_bytes(b"BAD")
      with mock.patch.dict(sys.modules, {"onnxruntime": None, "cv2": fake_cv2_bad}):
        det = Stage1Detector(Stage1Config(model_path=bad_model))
        self.assertFalse(det.model_loaded)
        self.assertEqual(det.active_backend_name, "none")
        frame = np.zeros((1208, 1928, 3), dtype=np.uint8)
        crop, meta = HorizonCropper().crop(frame)
        self.assertEqual(det.detect(crop, meta), [])


class TestStage2CropClassifier(unittest.TestCase):
  def test_hsv_traffic_light_colors_and_off(self) -> None:
    for expected_name, expected_enum in (
      ("RED", TrafficLightState.RED),
      ("YELLOW", TrafficLightState.YELLOW),
      ("GREEN", TrafficLightState.GREEN),
      ("OFF", TrafficLightState.OFF),
    ):
      crop = _make_traffic_light_crop(expected_name)
      state, conf, _ = analyze_traffic_light_hsv(crop)
      self.assertEqual(state, expected_enum, f"Failed HSV classification for {expected_name}")
      self.assertGreater(conf, 0.45)

  def test_stage2_raw_crop_and_hsv_red_safety_sanity_check(self) -> None:
    full_frame = np.full((1208, 1928, 3), 60, dtype=np.uint8)
    red_crop = _make_traffic_light_crop("RED", height=36, width=16)
    x1, y1 = 940, 380
    full_frame[y1:y1 + 36, x1:x1 + 16] = red_crop

    # Backend falsely guesses GREEN at moderate confidence (0.68) on a bright RED lens
    clf = Stage2CropClassifier(
      tl_backend=lambda _crop: (TrafficLightState.GREEN, 0.68),
      enable_hsv_sanity_check=True,
    )
    det = RawDetection(
      cls="traffic_light",
      confidence=0.90,
      bbox_px=(float(x1), float(y1), float(x1 + 16), float(y1 + 36)),
      bbox_norm=(x1 / 1928.0, y1 / 1208.0, (x1 + 16) / 1928.0, (y1 + 36) / 1208.0),
    )
    refined = clf.refine_detections(full_frame, [det])
    self.assertEqual(refined[0].light_state, TrafficLightState.UNKNOWN)

    # Without backend, HSV fallback detects RED directly from the un-downscaled raw crop
    clf_fallback = Stage2CropClassifier()
    det2 = RawDetection(
      cls="traffic_light",
      confidence=0.90,
      bbox_px=det.bbox_px,
      bbox_norm=det.bbox_norm,
    )
    refined2 = clf_fallback.refine_detections(full_frame, [det2])
    self.assertEqual(refined2[0].light_state, TrafficLightState.RED)

  def test_vehicle_brake_light_hsv_detection(self) -> None:
    car_crop = np.full((40, 80, 3), 50, dtype=np.uint8)
    self.assertFalse(detect_brake_lights_hsv(car_crop))
    self.assertFalse(detect_vehicle_brake_lights(car_crop))
    # Illuminate left and right brake lights
    car_crop[14:26, 2:16] = (245, 20, 20)
    car_crop[14:26, 64:78] = (245, 20, 20)
    self.assertTrue(detect_brake_lights_hsv(car_crop))
    self.assertTrue(detect_vehicle_brake_lights(car_crop))
    active, score = analyze_vehicle_brake_lights(car_crop)
    self.assertTrue(active)
    self.assertGreater(score, 0.25)

    # Distant 160m rear crop (10x14 px) with lit brake lights
    far_car = np.full((10, 14, 3), 42, dtype=np.uint8)
    far_car[3:7, 0:3] = (250, 25, 25)
    far_car[3:7, 11:14] = (250, 25, 25)
    self.assertTrue(detect_vehicle_brake_lights(far_car))

    # Uniform red-painted car WITHOUT lit brake lights must NOT false-trigger
    red_car = np.full((40, 80, 3), (185, 32, 32), dtype=np.uint8)
    self.assertFalse(detect_vehicle_brake_lights(red_car))

    # Red-painted car WITH bright glowing brake lights MUST trigger
    red_car_braking = np.full((40, 80, 3), (155, 28, 28), dtype=np.uint8)
    red_car_braking[14:26, 2:16] = (255, 50, 42)
    red_car_braking[14:26, 64:78] = (255, 50, 42)
    self.assertTrue(detect_vehicle_brake_lights(red_car_braking))

  def test_horizontal_wa_housing_and_stage2_low_conf_hsv_fallback(self) -> None:
    # Horizontal 3-lens WA housing: left=RED, mid=YELLOW, right=GREEN
    for lit_name, expected in (("RED", TrafficLightState.RED), ("YELLOW", TrafficLightState.YELLOW), ("GREEN", TrafficLightState.GREEN)):
      h_crop = np.full((18, 54, 3), 24, dtype=np.uint8)
      if lit_name == "RED":
        h_crop[4:14, 3:15] = (250, 22, 22)
      elif lit_name == "YELLOW":
        h_crop[4:14, 21:33] = (250, 210, 20)
      else:
        h_crop[4:14, 39:51] = (25, 240, 120)
      st, conf, _ = analyze_traffic_light_hsv(h_crop)
      self.assertEqual(st, expected)
      self.assertGreater(conf, 0.45)

    # Low-confidence (< 0.55) ONNX logits must fall back cleanly to HSV
    flat_logits = np.array([[0.1, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0]], dtype=np.float32)  # top softmax ~0.27 < 0.55
    fake_ort_low, _ = _make_fake_ort(output=flat_logits)
    with tempfile.TemporaryDirectory() as tmp:
      tl_path = Path(tmp) / DEFAULT_STAGE2_TL_MODEL_NAME
      tl_path.write_bytes(b"FAKE_TL")
      with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_low}):
        clf = Stage2CropClassifier(config=Stage2Config(models_dir=tmp, preferred_backend="onnxruntime"))
        self.assertEqual(clf.tl_backend_name, "onnxruntime")
        red_crop = _make_traffic_light_crop("RED")
        state, conf = clf.classify_traffic_light(red_crop)
        self.assertEqual(state, TrafficLightState.RED)
        self.assertGreater(conf, 0.50)

      # High-confidence RED_LEFT and GREEN_LEFT arrow logits map cleanly
      arrow_logits = np.zeros((1, len(STAGE2_TRAFFIC_LIGHT_CLASSES)), dtype=np.float32)
      arrow_logits[0, STAGE2_TRAFFIC_LIGHT_CLASSES.index("RED_LEFT")] = 5.0
      fake_ort_arrow, _ = _make_fake_ort(output=arrow_logits)
      with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_arrow}):
        clf_arrow = Stage2CropClassifier(config=Stage2Config(tl_model_path=tl_path, auto_discover=False))
        st_arr, conf_arr = clf_arrow.classify_traffic_light(_make_traffic_light_crop("RED"))
        self.assertEqual(st_arr, TrafficLightState.RED_LEFT)
        self.assertGreater(conf_arr, 0.90)

  def test_speed_limit_threshold_and_missing_auto_discover(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      # Missing models directory -> clean no-op without crash
      disc_empty = discover_stage2_models(tmp)
      self.assertIsNone(disc_empty["tl"])
      self.assertIsNone(disc_empty["sl"])
      clf_empty = Stage2CropClassifier(config=Stage2Config(models_dir=tmp))
      self.assertEqual(clf_empty.tl_backend_name, "hsv_fallback")
      self.assertEqual(clf_empty.sl_backend_name, "none")

      # Speed limit probability < 0.65 rejected; >= 0.65 accepted; class 0 (NONE) returns 0
      sl_path = Path(tmp) / DEFAULT_STAGE2_SL_MODEL_NAME
      sl_path.write_bytes(b"FAKE_SL")
      full_frame = np.full((760, 1344, 3), 220, dtype=np.uint8)
      det_sl = RawDetection(
        cls="speed_limit",
        confidence=0.88,
        bbox_px=(600.0, 300.0, 648.0, 360.0),
        bbox_norm=(600.0 / 1344.0, 300.0 / 760.0, 648.0 / 1344.0, 360.0 / 760.0),
      )

      # Low-confidence (< 0.65) logit peak -> must NOT populate speed_limit_mph
      low_sl = np.zeros((1, 14), dtype=np.float32)
      low_sl[0, 5] = 1.5  # softmax ~0.25 < 0.65
      fake_ort_low, _ = _make_fake_ort(output=low_sl)
      with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_low}):
        clf_low = Stage2CropClassifier(config=Stage2Config(models_dir=tmp))
        refined = clf_low.refine_detections(full_frame, [det_sl])
        self.assertEqual(refined[0].speed_limit_mph, 0)

      # Class 0 (NONE) with high confidence -> stays 0
      none_sl = np.zeros((1, 14), dtype=np.float32)
      none_sl[0, 0] = 6.0
      fake_ort_none, _ = _make_fake_ort(output=none_sl)
      with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_none}):
        clf_none = Stage2CropClassifier(config=Stage2Config(models_dir=tmp))
        refined_none = clf_none.refine_detections(full_frame, [det_sl])
        self.assertEqual(refined_none[0].speed_limit_mph, 0)

      # Class index 5 (35 mph) with high confidence (>= 0.65) -> sets 35
      hi_sl = np.zeros((1, 14), dtype=np.float32)
      hi_sl[0, 5] = 6.0
      fake_ort_hi, _ = _make_fake_ort(output=hi_sl)
      with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort_hi}):
        clf_hi = Stage2CropClassifier(config=Stage2Config(models_dir=tmp))
        refined_hi = clf_hi.refine_detections(full_frame, [det_sl])
        self.assertEqual(refined_hi[0].speed_limit_mph, 35)


class TestMultiFrameTracker(unittest.TestCase):
  def test_monocular_stop_sign_distance_accuracy(self) -> None:
    # Comma 3X (tici): 1928x1208 -> 2648.0 px
    tracker_tici = MultiFrameTracker(TrackerConfig())
    self.assertAlmostEqual(tracker_tici.config.effective_focal_length_px(), DEFAULT_FOCAL_LENGTH_PX, places=2)
    for true_dist_m in (50.0, 90.0, 120.0, 150.0):
      box = _make_stop_sign_box(true_dist_m, lateral_m=3.5)
      est = tracker_tici.estimate_distance_m("stop_sign", box)
      rel_err = abs(est - true_dist_m) / true_dist_m
      self.assertLess(rel_err, 0.01, f"tici distance error too high at {true_dist_m}m: got {est:.2f}m")

    # Comma four (mici / os04c10): 1344x760 -> 1141.5 px
    self.assertAlmostEqual(infer_focal_length_px(COMMA4_FRAME_WIDTH), COMMA4_FOCAL_LENGTH_PX, places=2)
    self.assertAlmostEqual(infer_focal_length_px(DEFAULT_FRAME_WIDTH), DEFAULT_FOCAL_LENGTH_PX, places=2)
    self.assertAlmostEqual(infer_focal_length_px(1600), COMMA4_FOCAL_LENGTH_PX * (1600.0 / 1344.0), places=2)

    tracker_mici = MultiFrameTracker(TrackerConfig(frame_width=COMMA4_FRAME_WIDTH, frame_height=COMMA4_FRAME_HEIGHT))
    self.assertAlmostEqual(tracker_mici.config.effective_focal_length_px(), COMMA4_FOCAL_LENGTH_PX, places=2)
    for true_dist_m in (40.0, 75.0, 100.0, 130.0):
      box_mici = _make_stop_sign_box(
        true_dist_m,
        lateral_m=3.2,
        frame_w=COMMA4_FRAME_WIDTH,
        frame_h=COMMA4_FRAME_HEIGHT,
        focal_px=COMMA4_FOCAL_LENGTH_PX,
      )
      est = tracker_mici.estimate_distance_m("stop_sign", box_mici)
      rel_err = abs(est - true_dist_m) / true_dist_m
      self.assertLess(rel_err, 0.01, f"mici distance error too high at {true_dist_m}m: got {est:.2f}m")

    # Pipeline initialized with default config auto-switches focal length when 1344x760 mici frames arrive
    box_90m_mici = _make_stop_sign_box(
      90.0,
      lateral_m=3.2,
      frame_w=COMMA4_FRAME_WIDTH,
      frame_h=COMMA4_FRAME_HEIGHT,
      focal_px=COMMA4_FOCAL_LENGTH_PX,
    )
    pipe = SignVisionPipeline(
      stage1=Stage1Detector(
        Stage1Config(phase=1),
        backend=lambda _c, _m: [RawDetection(
          cls="stop_sign",
          confidence=0.90,
          bbox_px=box_90m_mici,
          bbox_norm=HorizonCropper.full_px_to_norm(box_90m_mici, COMMA4_FRAME_WIDTH, COMMA4_FRAME_HEIGHT),
        )],
      ),
    )
    mici_frame = np.zeros((COMMA4_FRAME_HEIGHT, COMMA4_FRAME_WIDTH, 3), dtype=np.uint8)
    dets, _ = pipe.process_frame(mici_frame, v_ego=18.0, timestamp=1.0, force_run=True)
    self.assertEqual(len(dets), 1)
    self.assertAlmostEqual(pipe.tracker.config.effective_focal_length_px(), COMMA4_FOCAL_LENGTH_PX, places=2)
    self.assertAlmostEqual(dets[0].distance_m, 90.0, delta=1.0)

    # Explicit focal_length_px override must NOT be overwritten when 1344x760 frames arrive
    tracker_override = MultiFrameTracker(TrackerConfig(focal_length_px=2000.0))
    tracker_override.sync_camera_intrinsics(COMMA4_FRAME_WIDTH, COMMA4_FRAME_HEIGHT)
    self.assertAlmostEqual(tracker_override.config.effective_focal_length_px(), 2000.0, places=2)

  def test_five_frame_persistence_closing_rate_and_geometry(self) -> None:
    tracker = MultiFrameTracker(TrackerConfig())
    v_ego = 20.0  # ~45 mph
    dt = 0.1
    dist = 130.0
    last_dets = []

    for i in range(6):
      ts = 10.0 + i * dt
      box = _make_stop_sign_box(dist, lateral_m=3.4)
      raw = [RawDetection(
        cls="stop_sign",
        confidence=0.85,
        bbox_px=box,
        bbox_norm=HorizonCropper.full_px_to_norm(box, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT),
      )]
      last_dets = tracker.update(raw, v_ego=v_ego, yaw_rate=0.0, timestamp_s=ts)
      dist -= v_ego * dt

    self.assertEqual(len(last_dets), 1)
    det = last_dets[0]
    self.assertEqual(det.track_id, 1)
    self.assertEqual(det.hits, 6)
    self.assertEqual(det.stop_kind, StopKind.STOP_SIGN)
    self.assertTrue(det.in_forward_cone)
    self.assertTrue(det.right_of_path)
    self.assertGreater(det.closing_rate_mps, 10.0)
    self.assertGreater(det.bbox_growth_rate, 0.05)

  def test_receding_false_positive_filtered_and_left_side_flagged(self) -> None:
    tracker = MultiFrameTracker(TrackerConfig())
    dt = 0.1
    # Sign on far-left opposing lane receding away while ego drives forward
    dist = 60.0
    dets = []
    for i in range(5):
      box = _make_stop_sign_box(dist, lateral_m=-4.5)
      raw = [RawDetection(
        cls="stop_sign",
        confidence=0.80,
        bbox_px=box,
        bbox_norm=HorizonCropper.full_px_to_norm(box, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT),
      )]
      dets = tracker.update(raw, v_ego=15.0, yaw_rate=0.0, timestamp_s=20.0 + i * dt)
      if i == 0:
        self.assertFalse(dets[0].right_of_path)
      dist += 12.0 * dt  # receding

    # Filtered out once receding trend is established
    self.assertEqual(dets, [])

  def test_close_range_fov_exit_dead_reckoning_only_for_locked_close_tracks(self) -> None:
    tracker = MultiFrameTracker(TrackerConfig())
    dt = 0.1
    v_ego = 8.0
    dist = 16.0

    # Lock stop sign over 6 consecutive close-range frames
    for i in range(6):
      box = _make_stop_sign_box(dist, lateral_m=3.1)
      raw = [RawDetection(
        cls="stop_sign",
        confidence=0.90,
        bbox_px=box,
        bbox_norm=HorizonCropper.full_px_to_norm(box, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT),
      )]
      dets = tracker.update(raw, v_ego=v_ego, yaw_rate=0.0, timestamp_s=1.0 + i * dt)
      dist -= v_ego * dt

    self.assertEqual(len(dets), 1)
    d_before_exit = dets[0].distance_m
    self.assertGreaterEqual(dets[0].hits, 5)

    # Sign physically exits narrow camera right edge -> raw_detections is empty
    coasted = tracker.update([], v_ego=v_ego, yaw_rate=0.0, timestamp_s=1.0 + 6 * dt)
    self.assertEqual(len(coasted), 1)
    self.assertLess(coasted[0].distance_m, d_before_exit)
    self.assertEqual(coasted[0].bbox_norm, (0.0, 0.0, 0.0, 0.0))
    self.assertTrue(coasted[0].in_forward_cone)

    # Conversely, an unconfirmed 2-hit distant sign must NOT coast when missed
    tracker2 = MultiFrameTracker(TrackerConfig())
    far_box = _make_stop_sign_box(110.0, lateral_m=3.1)
    far_raw = [RawDetection(
      cls="stop_sign",
      confidence=0.80,
      bbox_px=far_box,
      bbox_norm=HorizonCropper.full_px_to_norm(far_box, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT),
    )]
    tracker2.update(far_raw, v_ego=18.0, yaw_rate=0.0, timestamp_s=1.0)
    tracker2.update(far_raw, v_ego=18.0, yaw_rate=0.0, timestamp_s=1.1)
    self.assertEqual(tracker2.update([], v_ego=18.0, yaw_rate=0.0, timestamp_s=1.2), [])

  def test_distant_stopped_queue_looming_closing_rate_and_growth_accuracy(self) -> None:
    """Verify exact closing_rate_mps and bbox_growth_rate for 95..220 m in-lane stopped queue (no EMA overshoot)."""
    tracker = MultiFrameTracker(TrackerConfig(frame_width=COMMA4_FRAME_WIDTH, frame_height=COMMA4_FRAME_HEIGHT))
    v_closing = 24.0  # ~54 mph approaching stopped highway queue
    dt = 0.1
    dist = 175.0
    lat_m = 0.45
    last_dets: list[VisionDetection] = []

    for i in range(6):
      ts = 50.0 + i * dt
      bw = (TYPICAL_VEHICLE_REAR_WIDTH_M * COMMA4_FOCAL_LENGTH_PX) / dist
      bh = bw * 0.72
      cx = (COMMA4_FRAME_WIDTH * 0.5) + (lat_m / dist) * COMMA4_FOCAL_LENGTH_PX
      cy = COMMA4_FRAME_HEIGHT * 0.50
      box = (cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh)
      raw = [RawDetection(
        cls="vehicle_rear",
        confidence=0.86,
        bbox_px=box,
        bbox_norm=HorizonCropper.full_px_to_norm(box, COMMA4_FRAME_WIDTH, COMMA4_FRAME_HEIGHT),
        brake_lights_on=True,
      )]
      last_dets = tracker.update(raw, v_ego=v_closing, yaw_rate=0.0, timestamp_s=ts)
      dist -= v_closing * dt

    self.assertEqual(len(last_dets), 1)
    det = last_dets[0]
    self.assertEqual(det.cls, "vehicle_rear")
    self.assertTrue(det.brake_lights_on)
    self.assertGreaterEqual(det.distance_m, 95.0)
    self.assertLessEqual(det.distance_m, 220.0)
    self.assertLessEqual(abs(det.lateral_offset_m), 2.2)
    # Exact closing rate (~24.0 m/s), NOT inflated 2.2x (~53 m/s) by lagged EMA subtraction
    self.assertAlmostEqual(det.closing_rate_mps, v_closing, delta=1.5)
    self.assertGreaterEqual(det.bbox_growth_rate, 0.08)

  def test_stop_ahead_w3_1_and_speed_limit_phase_gating_and_tracking(self) -> None:
    self.assertIn("stop_ahead_w3_1", PHASE_ACTIVE_CLASSES[2])
    self.assertIn("stop_ahead_w3_1", PHASE_ACTIVE_CLASSES[3])
    self.assertIn("speed_limit", PHASE_ACTIVE_CLASSES[3])

    # Stage-2 SL enabled in Phase 2 automatically activates "speed_limit" in SignVisionPipeline
    box_w3 = _make_stop_sign_box(85.0, lateral_m=3.2, frame_w=COMMA4_FRAME_WIDTH, frame_h=COMMA4_FRAME_HEIGHT, focal_px=COMMA4_FOCAL_LENGTH_PX)
    box_sl = (900.0, 340.0, 926.0, 374.0)

    def _mock_s1(_crop: np.ndarray, _meta: HorizonCropMeta) -> list[RawDetection]:
      return [
        RawDetection(
          cls="stop_ahead_w3_1",
          confidence=0.88,
          bbox_px=box_w3,
          bbox_norm=HorizonCropper.full_px_to_norm(box_w3, COMMA4_FRAME_WIDTH, COMMA4_FRAME_HEIGHT),
        ),
        RawDetection(
          cls="speed_limit",
          confidence=0.85,
          bbox_px=box_sl,
          bbox_norm=HorizonCropper.full_px_to_norm(box_sl, COMMA4_FRAME_WIDTH, COMMA4_FRAME_HEIGHT),
        ),
      ]

    pipe = SignVisionPipeline(
      stage1=Stage1Detector(Stage1Config(phase=2), backend=_mock_s1),
      stage2=Stage2CropClassifier(sl_backend=lambda _c: (35, 0.92), auto_discover=False),
    )
    frame = np.full((COMMA4_FRAME_HEIGHT, COMMA4_FRAME_WIDTH, 3), 80, dtype=np.uint8)
    dets, _ = pipe.process_frame(frame, v_ego=18.0, timestamp=1.0, force_run=True)
    by_cls = {d.cls: d for d in dets}
    self.assertIn("stop_ahead_w3_1", by_cls)
    self.assertIn("speed_limit", by_cls)
    self.assertAlmostEqual(by_cls["stop_ahead_w3_1"].distance_m, 86.1, delta=2.5)
    self.assertEqual(by_cls["stop_ahead_w3_1"].stop_kind, getattr(StopKind, "STOP_AHEAD", StopKind.NONE))
    self.assertEqual(by_cls["speed_limit"].stop_kind, getattr(StopKind, "SPEED_LIMIT", StopKind.NONE))
    self.assertEqual(by_cls["speed_limit"].speed_limit_mph, 35)
    self.assertGreater(by_cls["speed_limit"].distance_m, 10.0)


class TestComputeWatchdog(unittest.TestCase):
  def test_thermal_throttling_disable_and_staged_recovery(self) -> None:
    wd = ComputeWatchdog(WatchdogConfig(recovery_hold_s=5.0, disable_recovery_hold_s=10.0))

    st = wd.update(health=HealthSnapshot(cpu_temp_c=65.0), infer_ms=55.0, timestamp_s=1.0)
    self.assertEqual(st.mode, WatchdogMode.FULL_10HZ)
    self.assertAlmostEqual(st.target_hz, 10.0)
    self.assertTrue(st.healthy)

    # Warn >= 78C -> THROTTLED_4HZ
    st = wd.update(health=HealthSnapshot(cpu_temp_c=79.5), infer_ms=60.0, timestamp_s=2.0)
    self.assertEqual(st.mode, WatchdogMode.THROTTLED_4HZ)
    self.assertAlmostEqual(st.target_hz, 4.0)

    # Critical >= 85C -> DISABLED
    st = wd.update(health=HealthSnapshot(cpu_temp_c=86.0), infer_ms=60.0, timestamp_s=3.0)
    self.assertEqual(st.mode, WatchdogMode.DISABLED)
    self.assertAlmostEqual(st.target_hz, 0.0)
    self.assertFalse(wd.should_run_frame(3.5))

    # Cool down to 70C: stays DISABLED during hold, then steps DISABLED -> THROTTLED_4HZ -> FULL_10HZ
    st = wd.update(health=HealthSnapshot(cpu_temp_c=70.0), infer_ms=50.0, timestamp_s=4.0)
    self.assertEqual(st.mode, WatchdogMode.DISABLED)
    st = wd.update(health=HealthSnapshot(cpu_temp_c=70.0), infer_ms=50.0, timestamp_s=14.5)
    self.assertEqual(st.mode, WatchdogMode.THROTTLED_4HZ)
    st = wd.update(health=HealthSnapshot(cpu_temp_c=70.0), infer_ms=50.0, timestamp_s=20.0)
    self.assertEqual(st.mode, WatchdogMode.FULL_10HZ)

  def test_latency_and_modeld_drop_protection(self) -> None:
    wd = ComputeWatchdog(WatchdogConfig(sustained_disable_frames=3))

    # Inference > 260 ms -> THROTTLED_4HZ
    st = wd.update(health=HealthSnapshot(cpu_temp_c=60.0), infer_ms=275.0, timestamp_s=1.0)
    self.assertEqual(st.mode, WatchdogMode.THROTTLED_4HZ)

    # Sustained > 650 ms for 3 frames -> DISABLED
    wd.update(health=HealthSnapshot(cpu_temp_c=60.0), infer_ms=660.0, timestamp_s=2.0)
    wd.update(health=HealthSnapshot(cpu_temp_c=60.0), infer_ms=670.0, timestamp_s=3.0)
    st = wd.update(health=HealthSnapshot(cpu_temp_c=60.0), infer_ms=680.0, timestamp_s=4.0)
    self.assertEqual(st.mode, WatchdogMode.DISABLED)
    self.assertIn("sustained_infer", st.reason)

    # Fresh watchdog: modeld dropped frames / exec overload immediately disables
    wd2 = ComputeWatchdog()
    st_warn = wd2.update(health=HealthSnapshot(cpu_temp_c=60.0, modeld_dropped_frames=2, modeld_exec_ms=30.0), timestamp_s=1.0)
    self.assertEqual(st_warn.mode, WatchdogMode.THROTTLED_4HZ)
    st_dis = wd2.update(health=HealthSnapshot(cpu_temp_c=60.0, modeld_dropped_frames=6, modeld_exec_ms=49.0), timestamp_s=2.0)
    self.assertEqual(st_dis.mode, WatchdogMode.DISABLED)
    self.assertIn("modeld_overload", st_dis.reason)

  def test_sustained_infer_disable_auto_recovers_without_new_frames(self) -> None:
    wd = ComputeWatchdog(WatchdogConfig(
      infer_disable_ms=650.0,
      sustained_disable_frames=3,
      infer_disable_hold_s=15.0,
      disable_recovery_hold_s=10.0,
    ))
    healthy = HealthSnapshot(cpu_temp_c=65.0)
    for idx, ms in enumerate((660.0, 670.0, 680.0), start=1):
      st = wd.update(health=healthy, infer_ms=ms, timestamp_s=float(idx))
    self.assertEqual(st.mode, WatchdogMode.DISABLED)
    self.assertIn("sustained_infer", st.reason)

    # While DISABLED (infer_ms=None), stays DISABLED during 15s cooldown
    st_cool = wd.update(health=healthy, infer_ms=None, timestamp_s=10.0)
    self.assertEqual(st_cool.mode, WatchdogMode.DISABLED)
    self.assertIn("sustained_infer_cooldown", st_cool.reason)

    # After cooldown expires (t=18s), starts 10s disable_recovery_hold_s
    st_hold = wd.update(health=healthy, infer_ms=None, timestamp_s=19.0)
    self.assertEqual(st_hold.mode, WatchdogMode.DISABLED)

    # After cooldown + recovery hold (t=29.5s), auto-recovers to THROTTLED_4HZ
    st_rec = wd.update(health=healthy, infer_ms=None, timestamp_s=29.5)
    self.assertEqual(st_rec.mode, WatchdogMode.THROTTLED_4HZ)
    self.assertEqual(st_rec.reason, "recovering_from_disable")
    self.assertEqual(wd._high_infer_streak, 0)
    self.assertEqual(wd._last_infer_ms, 0.0)
    self.assertAlmostEqual(wd._duty_infer_ms, 680.0)

  def test_cpu_isolation_safe_on_all_platforms(self) -> None:
    wd = ComputeWatchdog()
    applied, detail = wd.apply_cpu_isolation()
    self.assertIsInstance(applied, bool)
    self.assertIsInstance(detail, str)

  def test_cpu_isolation_partial_online_cores_and_gold_repin(self) -> None:
    """Verify AGNOS 16 offroad Silver-only cores (0-3) never raise EINVAL and re-pin when Gold cores come online."""
    with tempfile.TemporaryDirectory() as tmp:
      online_file = Path(tmp) / "online"
      # Phase A: Offroad AGNOS 16 has only Silver cores 0-3 online (Gold 4-7 offline!)
      online_file.write_text("0-3\n", encoding="utf-8")
      current_mask: set[int] = {0, 1, 2, 3}
      online_set: set[int] = {0, 1, 2, 3}
      pin_history: list[set[int]] = []

      def _fake_getaffinity(_pid: int) -> set[int]:
        return set(current_mask)

      def _fake_setaffinity(_pid: int, cpus: set[int]) -> None:
        nonlocal current_mask
        if not cpus.issubset(online_set):
          raise OSError(22, "Invalid argument")
        current_mask = set(cpus)
        pin_history.append(set(cpus))

      wd = ComputeWatchdog(WatchdogConfig(
        cpu_cores=(4, 5, 6),
        repin_interval_s=5.0,
        sysfs_cpu_online_path=str(online_file),
      ))
      with (
        mock.patch("os.sched_getaffinity", side_effect=_fake_getaffinity, create=True),
        mock.patch("os.sched_setaffinity", side_effect=_fake_setaffinity, create=True),
        mock.patch("os.nice", return_value=10, create=True),
      ):
        applied, detail = wd.apply_cpu_isolation()
        self.assertTrue(applied)
        self.assertEqual(wd.pinned_cores, (2, 3))
        self.assertIn("affinity=[2, 3]", detail)
        self.assertEqual(pin_history[-1], {2, 3})

        # Phase B: Onroad Gold cores 4-5 come online (6 still offline) -> re-pin intersects cleanly!
        online_set.update({4, 5})
        online_file.write_text("0-5\n", encoding="utf-8")
        promoted = wd.repin_cpu_cores(timestamp_s=10.0)
        self.assertTrue(promoted)
        self.assertEqual(wd.pinned_cores, (4, 5))
        self.assertEqual(pin_history[-1], {4, 5})

        # Phase C: Full Gold cluster 4-7 online -> watchdog.update() auto-promotes after repin_interval_s
        online_set.update({6, 7})
        online_file.write_text("0-7\n", encoding="utf-8")
        wd.update(health=HealthSnapshot(cpu_temp_c=60.0), timestamp_s=16.0)
        self.assertEqual(wd.pinned_cores, (4, 5, 6))
        self.assertEqual(pin_history[-1], {4, 5, 6})

      # Hotplug race: sched_setaffinity throws EINVAL on chosen cores -> falls back without crashing
      wd_race = ComputeWatchdog(WatchdogConfig(cpu_cores=(4, 5), sysfs_cpu_online_path=str(online_file)))
      race_calls: list[set[int]] = []

      def _racy_setaffinity(_pid: int, cpus: set[int]) -> None:
        race_calls.append(set(cpus))
        if 4 in cpus or 5 in cpus:
          raise OSError(22, "Invalid argument")

      with (
        mock.patch("os.sched_getaffinity", return_value={0, 1, 2, 3, 4, 5}, create=True),
        mock.patch("os.sched_setaffinity", side_effect=_racy_setaffinity, create=True),
        mock.patch("os.nice", return_value=10, create=True),
      ):
        applied_race, detail_race = wd_race.apply_cpu_isolation()
        self.assertTrue(applied_race)
        self.assertEqual(wd_race.pinned_cores, (2, 3))
        self.assertIn("affinity_fallback=[2, 3]", detail_race)
        self.assertEqual(len(race_calls), 2)


class TestSignVisionPipelineAndRunner(unittest.TestCase):
  def test_pipeline_skips_inference_when_watchdog_disabled(self) -> None:
    calls = 0

    def _mock_stage1(_crop: np.ndarray, _meta: HorizonCropMeta) -> list[RawDetection]:
      nonlocal calls
      calls += 1
      box = _make_stop_sign_box(95.0, lateral_m=3.2)
      return [RawDetection(
        cls="stop_sign",
        confidence=0.92,
        bbox_px=box,
        bbox_norm=HorizonCropper.full_px_to_norm(box, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT),
      )]

    pipe = SignVisionPipeline(stage1=Stage1Detector(Stage1Config(phase=1), backend=_mock_stage1))
    frame = np.zeros((DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH, 3), dtype=np.uint8)

    dets, st = pipe.process_frame(frame, v_ego=18.0, timestamp=1.0, health=HealthSnapshot(cpu_temp_c=62.0))
    self.assertEqual(calls, 1)
    self.assertEqual(len(dets), 1)
    self.assertEqual(st.mode, WatchdogMode.FULL_10HZ)

    # Trigger thermal DISABLED: inference backend MUST NOT be called
    dets_off, st_off = pipe.process_frame(frame, v_ego=18.0, timestamp=1.1, health=HealthSnapshot(cpu_temp_c=88.0))
    self.assertEqual(calls, 1)
    self.assertEqual(dets_off, [])
    self.assertEqual(st_off.mode, WatchdogMode.DISABLED)

    annotated = render_annotated_frame(frame, dets, st)
    self.assertEqual(annotated.shape, frame.shape)

  def test_render_annotated_frame_skips_zero_zero_and_degenerate_boxes(self) -> None:
    """Close-range FOV-exit dead-reckoned `(0, 0, 0, 0)` and degenerate boxes must NOT draw at `(0, 0)`."""
    frame = np.full((240, 320, 3), 40, dtype=np.uint8)
    st = SignVisionPipeline().last_status

    bad_dets = [
      VisionDetection(track_id=1, cls="stop_sign", bbox_px=(0.0, 0.0, 0.0, 0.0)),
      VisionDetection(track_id=2, cls="stop_sign", bbox_px=(0.0, 0.0, 1.0, 1.0)),
      VisionDetection(track_id=3, cls="traffic_light", bbox_px=(100.0, 80.0, 100.0, 120.0)),
      VisionDetection(track_id=4, cls="vehicle_rear", bbox_px=(140.0, 120.0, 100.0, 80.0)),
      VisionDetection(track_id=5, cls="stop_sign", bbox_px=(-20.0, -20.0, 0.0, 0.0)),
      VisionDetection(track_id=6, cls="stop_sign", bbox_px=(float("nan"), 0.0, 20.0, 20.0)),
    ]
    out = render_annotated_frame(frame, bad_dets, st)
    # Corner pixels (0..6, 0..6) outside the watchdog bar [8:22, 8:88] must remain completely untouched
    self.assertTrue(np.all(out[0:7, 0:7] == 40))

    # Meanwhile a valid box still renders cleanly
    good_det = VisionDetection(track_id=7, cls="stop_sign", bbox_px=(120.0, 100.0, 180.0, 160.0))
    out_good = render_annotated_frame(frame, [bad_dets[0], good_det], st)
    self.assertTrue(np.all(out_good[0:7, 0:7] == 40))
    self.assertEqual(tuple(int(c) for c in out_good[100, 130]), (235, 55, 55))

  def test_estimate_frame_visibility_flags_and_pipeline_exposure(self) -> None:
    # 1. Dry daylight frame: bright blue sky + dark gray road -> both False
    dry_day = np.zeros((380, 672, 3), dtype=np.uint8)
    dry_day[:160, :] = (135, 175, 225)
    dry_day[160:, :] = (78, 80, 84)
    self.assertEqual(estimate_frame_visibility_flags(dry_day), {"snow_glare": False, "wet_glare": False})

    # 2. Dry night frame: dark sky + dark asphalt -> both False
    dry_night = np.full((380, 672, 3), 22, dtype=np.uint8)
    self.assertEqual(estimate_frame_visibility_flags(dry_night), {"snow_glare": False, "wet_glare": False})

    # 3. Snow-covered WA road / snow glare: flat high-luminance white road -> snow_glare=True
    snow_frame = np.zeros((380, 672, 3), dtype=np.uint8)
    snow_frame[:160, :] = (185, 192, 200)
    snow_frame[160:, :] = (218, 222, 226)
    snow_flags = estimate_frame_visibility_flags(snow_frame)
    self.assertTrue(snow_flags["snow_glare"])
    self.assertFalse(snow_flags["wet_glare"])

    # 4. Night / overcast wet road with specular reflection streaks -> wet_glare=True
    wet_frame = np.zeros((380, 672, 3), dtype=np.uint8)
    wet_frame[:160, :] = (25, 28, 35)       # dark sky
    wet_frame[160:, :] = (42, 44, 48)       # dark wet asphalt
    # Bright vertical specular reflection streaks on lower road (~14% of road area)
    wet_frame[220:355, 180:220] = (235, 232, 225)
    wet_frame[230:355, 420:465] = (240, 235, 220)
    wet_flags = estimate_frame_visibility_flags(wet_frame)
    self.assertFalse(wet_flags["snow_glare"])
    self.assertTrue(wet_flags["wet_glare"])

    # Pipeline exposes last_visibility_flags and resets cleanly
    pipe = SignVisionPipeline(stage2=Stage2CropClassifier(auto_discover=False))
    self.assertEqual(pipe.last_visibility_flags, {"snow_glare": False, "wet_glare": False})
    pipe.process_frame(snow_frame, v_ego=15.0, timestamp=1.0, force_run=True)
    self.assertEqual(pipe.last_visibility_flags, {"snow_glare": True, "wet_glare": False})
    pipe.process_frame(wet_frame, v_ego=15.0, timestamp=1.5, force_run=True)
    self.assertEqual(pipe.last_visibility_flags, {"snow_glare": False, "wet_glare": True})
    pipe.reset()
    self.assertEqual(pipe.last_visibility_flags, {"snow_glare": False, "wet_glare": False})

  def test_visionipc_runner_graceful_fallback(self) -> None:
    stream = resolve_narrow_road_stream_type()
    self.assertEqual(int(stream), 0)
    runner = VisionIpcRunner(pipeline=SignVisionPipeline())
    if not runner.is_visionipc_available():
      self.assertFalse(runner.connect(timeout_s=0.1))
      dets, status, rgb = runner.step(v_ego=10.0)
      self.assertEqual(dets, [])
      self.assertIsNone(rgb)
      self.assertEqual(status.mode, WatchdogMode.FULL_10HZ)

  def test_nv12_subrect_matches_full_conversion_and_direct_resize(self) -> None:
    w, h = 128, 80
    stride, y_h = 256, 96
    rng = np.random.default_rng(42)
    y_plane = rng.integers(0, 256, size=(y_h, stride), dtype=np.uint8)
    uv_plane = rng.integers(0, 256, size=(h // 2, stride), dtype=np.uint8)
    nv12 = np.concatenate([y_plane.ravel(), uv_plane.ravel()])

    # Force pure-NumPy path on full nv12_to_rgb to verify exact bit-for-bit match on AGNOS 19.9 (no cv2)
    with mock.patch.dict(sys.modules, {"cv2": None}):
      full_rgb = nv12_to_rgb(nv12, w, h, stride=stride, y_height=y_h)
    sub_rgb = nv12_subrect_to_rgb(nv12, w, h, 16, 12, 88, 60, out_hw=None, stride=stride, y_height=y_h)
    self.assertEqual(sub_rgb.shape, (48, 72, 3))
    max_diff = int(np.max(np.abs(sub_rgb.astype(np.int16) - full_rgb[12:60, 16:88].astype(np.int16))))
    self.assertEqual(max_diff, 0)

    # Also verify saturated red/blue extremes never overflow integer arithmetic
    y_ext = np.full((y_h, stride), 180, dtype=np.uint8)
    uv_ext = np.full((h // 2, stride), 128, dtype=np.uint8)
    uv_ext[:, 0::2] = 255  # max U -> bright blue
    uv_ext[:, 1::2] = 255  # max V -> bright red
    nv12_ext = np.concatenate([y_ext.ravel(), uv_ext.ravel()])
    ext_rgb = nv12_subrect_to_rgb(nv12_ext, w, h, 0, 0, 16, 16, stride=stride, y_height=y_h)
    self.assertEqual(int(ext_rgb[0, 0, 0]), 255)
    self.assertEqual(int(ext_rgb[0, 0, 2]), 255)

    resized = nv12_subrect_to_rgb(nv12, w, h, 8, 16, 120, 64, out_hw=(24, 48), stride=stride, y_height=y_h)
    self.assertEqual(resized.shape, (24, 48, 3))
    self.assertEqual(resized.dtype, np.uint8)

  def test_process_nv12_frame_runs_stage1_and_native_stage2_without_full_rgb(self) -> None:
    w, h = 320, 180
    stride, y_h = 384, 192
    y_plane = np.full((y_h, stride), 60, dtype=np.uint8)
    uv_plane = np.full((h // 2, stride), 128, dtype=np.uint8)
    # Paint a bright red traffic light top lens inside x=[140..164], y=[52..76] (Y=180, U=90, V=235)
    y_plane[52:64, 144:160] = 180
    uv_plane[26:32, 144:160:2] = 84
    uv_plane[26:32, 145:160:2] = 240
    nv12 = np.concatenate([y_plane.ravel(), uv_plane.ravel()])

    seen_crop_shapes: list[tuple[int, ...]] = []

    def fake_stage1(crop_rgb, crop_meta):
      seen_crop_shapes.append(crop_rgb.shape)
      return [
        RawDetection(
          cls="traffic_light",
          confidence=0.92,
          bbox_px=(142.0, 50.0, 162.0, 86.0),
          bbox_norm=(142.0 / w, 50.0 / h, 162.0 / w, 86.0 / h),
        )
      ]

    pipe = SignVisionPipeline(
      stage1=Stage1Detector(Stage1Config(input_hw=(64, 128)), backend=fake_stage1),
      stage2=Stage2CropClassifier(auto_discover=False),
    )
    with mock.patch("bluepilot.selfdrive.anticipate.vision_daemon.nv12_to_rgb", side_effect=AssertionError("must not convert full frame")):
      dets, status = pipe.process_nv12_frame(
        nv12, w, h, v_ego=12.0, timestamp=1.0, stride=stride, y_height=y_h, force_run=True,
      )
    self.assertEqual(seen_crop_shapes, [(64, 128, 3)])
    self.assertEqual(len(dets), 1)
    self.assertEqual(dets[0].cls, "traffic_light")
    self.assertEqual(dets[0].light_state, TrafficLightState.RED)
    self.assertEqual(status.mode, WatchdogMode.FULL_10HZ)

  def test_visionipc_runner_skips_recv_when_watchdog_disabled_or_duty_capped(self) -> None:
    recv_calls = 0

    class _FakeClient:
      timestamp_eof = 1_000_000_000

      def recv(self):
        nonlocal recv_calls
        recv_calls += 1
        return types.SimpleNamespace(data=bytes(128 * 96 + 128 * 32), stride=128, uv_offset=128 * 96)

    wd = ComputeWatchdog(WatchdogConfig(max_duty_cycle=0.25))
    pipe = SignVisionPipeline(
      stage1=Stage1Detector(Stage1Config(input_hw=(32, 64)), backend=lambda _c, _m: []),
      stage2=Stage2CropClassifier(auto_discover=False),
      watchdog=wd,
    )
    runner = VisionIpcRunner(pipeline=pipe)
    runner._connected = True
    runner._client = _FakeClient()
    runner.frame_width = 128
    runner.frame_height = 64

    # 1. Selfdrived lagging -> watchdog DISABLED -> client.recv() MUST NOT BE CALLED
    dets, st, rgb = runner.step(
      v_ego=15.0,
      health=HealthSnapshot(cpu_temp_c=60.0, selfdrived_lagging=True, timestamp_s=10.0),
      now_s=10.0,
    )
    self.assertEqual(recv_calls, 0)
    self.assertEqual(dets, [])
    self.assertIsNone(rgb)
    self.assertEqual(st.mode, WatchdogMode.DISABLED)

    # 2. Fresh watchdog with 160 ms last_infer_ms & 0.25 duty cap -> min interval = 0.64 s
    wd2 = ComputeWatchdog(WatchdogConfig(max_duty_cycle=0.25))
    pipe2 = SignVisionPipeline(
      stage1=Stage1Detector(Stage1Config(input_hw=(32, 64)), backend=lambda _c, _m: []),
      stage2=Stage2CropClassifier(auto_discover=False),
      watchdog=wd2,
    )
    runner2 = VisionIpcRunner(pipeline=pipe2)
    runner2._connected = True
    runner2._client = _FakeClient()
    runner2.frame_width = 128
    runner2.frame_height = 64

    runner2.step(v_ego=15.0, health=HealthSnapshot(cpu_temp_c=58.0, timestamp_s=20.0), now_s=20.0)
    self.assertEqual(recv_calls, 1)
    # Simulate 160 ms inference -> next allowed frame is >= 20.64 s
    wd2._last_infer_ms = 160.0
    wd2._last_run_ts = 20.0
    runner2.step(v_ego=15.0, health=HealthSnapshot(cpu_temp_c=58.0, timestamp_s=20.30), now_s=20.30)
    self.assertEqual(recv_calls, 1)  # Skipped WITHOUT touching VisionIPC!
    runner2.step(v_ego=15.0, health=HealthSnapshot(cpu_temp_c=58.0, timestamp_s=20.70), now_s=20.70)
    self.assertEqual(recv_calls, 2)  # Allowed once duty cooldown elapsed

  def test_watchdog_selfdrived_lagging_60s_cooldown_cpu_usage_and_all_thread_isolation(self) -> None:
    # Stock BP 6.0 runs Core 4 at 93-100% DVFS-scaled usage with zero lag; default WatchdogConfig must stay FULL_10HZ!
    wd_default = ComputeWatchdog(WatchdogConfig())
    st_dvfs = wd_default.update(
      health=HealthSnapshot(
        cpu_temp_c=60.0,
        cpu_usage_perc=48.0,
        core4_usage_perc=100.0,
        critical_core_max_perc=100.0,
        critical_core_max_id=4,
        selfdrived_lagging=False,
      ),
      infer_ms=222.2,
      timestamp_s=1.0,
    )
    self.assertEqual(st_dvfs.mode, WatchdogMode.FULL_10HZ)

    # Explicit per-core thresholds still throttle/disable when explicitly configured
    wd = ComputeWatchdog(
      WatchdogConfig(
        lag_disable_hold_s=60.0,
        disable_recovery_hold_s=5.0,
        core4_usage_warn_perc=78.0,
        core4_usage_disable_perc=90.0,
      )
    )
    # High Core 4 (selfdrived) usage throttles, critical disables
    st_warn = wd.update(health=HealthSnapshot(cpu_temp_c=58.0, core4_usage_perc=80.0), timestamp_s=1.0)
    self.assertEqual(st_warn.mode, WatchdogMode.THROTTLED_4HZ)
    self.assertIn("core4_usage", st_warn.reason)

    # selfdrivedLagging instantly disables and enforces 60s hold even when clear
    st_lag = wd.update(health=HealthSnapshot(cpu_temp_c=58.0, selfdrived_lagging=True), timestamp_s=10.0)
    self.assertEqual(st_lag.mode, WatchdogMode.DISABLED)
    self.assertIn("selfdrived_lagging", st_lag.reason)
    st_hold = wd.update(health=HealthSnapshot(cpu_temp_c=55.0, selfdrived_lagging=False), timestamp_s=50.0)
    self.assertEqual(st_hold.mode, WatchdogMode.DISABLED)
    self.assertIn("cooldown", st_hold.reason)
    # After 60s hold + 5s disable_recovery_hold_s, recovers cleanly to THROTTLED_4HZ
    wd.update(health=HealthSnapshot(cpu_temp_c=55.0, selfdrived_lagging=False), timestamp_s=71.0)
    st_rec = wd.update(health=HealthSnapshot(cpu_temp_c=55.0, selfdrived_lagging=False), timestamp_s=77.0)
    self.assertEqual(st_rec.mode, WatchdogMode.THROTTLED_4HZ)

    # Verify default vision worker core stays strictly on Core 2 ONLY (off Core 1 sensord, Core 3 pandad, Gold 4-7)
    self.assertEqual(WatchdogConfig().cpu_cores, (2,))
    self.assertEqual(Stage1Config().intra_op_threads, 1)

    # Verify all-thread affinity + SCHED_IDLE isolation covers sibling worker threads
    pinned_tids: list[tuple[int, set[int]]] = []
    sched_tids: list[tuple[int, int]] = []
    wd_iso = ComputeWatchdog(WatchdogConfig(cpu_cores=(1, 2), use_sched_idle=True))
    with (
      mock.patch.object(ComputeWatchdog, "_list_other_thread_tids", return_value=[101, 102]),
      mock.patch("os.sched_getaffinity", return_value={0, 1, 2, 3, 4, 5, 6, 7}, create=True),
      mock.patch("os.sched_setaffinity", side_effect=lambda tid, mask: pinned_tids.append((tid, set(mask))), create=True),
      mock.patch("os.SCHED_IDLE", 5, create=True),
      mock.patch("os.sched_param", side_effect=lambda p: p, create=True),
      mock.patch("os.sched_setscheduler", side_effect=lambda tid, pol, _p: sched_tids.append((tid, pol)), create=True),
      mock.patch("os.nice", return_value=19, create=True),
    ):
      applied, detail = wd_iso.apply_cpu_isolation()
    self.assertTrue(applied)
    self.assertTrue(wd_iso.sched_idle_applied)
    self.assertIn("sched=SCHED_IDLE", detail)
    self.assertEqual(pinned_tids, [(0, {1, 2}), (101, {1, 2}), (102, {1, 2})])
    self.assertEqual(sched_tids, [(0, 5), (101, 5), (102, 5)])

  def test_phase2_watchdog_critical_cores_frame_age_audit_and_coast_caps(self) -> None:
    # 1. Explicit critical cores (3-7) threshold triggers throttle/disable cleanly
    wd = ComputeWatchdog(WatchdogConfig(critical_core_warn_perc=78.0, critical_core_disable_perc=90.0))
    st_warn = wd.update(health=HealthSnapshot(cpu_temp_c=55.0, critical_core_max_perc=80.0, critical_core_max_id=5), timestamp_s=1.0)
    self.assertEqual(st_warn.mode, WatchdogMode.THROTTLED_4HZ)
    st_dis = wd.update(health=HealthSnapshot(cpu_temp_c=55.0, critical_core_max_perc=92.0, critical_core_max_id=6), timestamp_s=2.0)
    self.assertEqual(st_dis.mode, WatchdogMode.DISABLED)

    # 2. modeld_frame_age >= disable threshold disables vision immediately
    wd_age = ComputeWatchdog(WatchdogConfig())
    st_age = wd_age.update(health=HealthSnapshot(cpu_temp_c=55.0, modeld_frame_age=7), timestamp_s=1.0)
    self.assertEqual(st_age.mode, WatchdogMode.DISABLED)

    # 3. audit_thread_isolation re-pins late-spawned threads back to Core 2 + SCHED_IDLE
    re_pinned: list[tuple[int, set[int]]] = []
    re_sched: list[tuple[int, int]] = []
    wd_aud = ComputeWatchdog(WatchdogConfig(cpu_cores=(2,), use_sched_idle=True))
    wd_aud.pinned_cores = (2,)
    with (
      mock.patch.object(ComputeWatchdog, "_list_other_thread_tids", return_value=[301, 302]),
      mock.patch("os.sched_setaffinity", side_effect=lambda tid, mask: re_pinned.append((tid, set(mask))), create=True),
      mock.patch("os.SCHED_IDLE", 5, create=True),
      mock.patch("os.sched_param", side_effect=lambda p: p, create=True),
      mock.patch("os.sched_setscheduler", side_effect=lambda tid, pol, _p: re_sched.append((tid, pol)), create=True),
      mock.patch("os.nice", return_value=19, create=True),
    ):
      fixed = wd_aud.audit_thread_isolation(timestamp_s=10.0)
    self.assertEqual(fixed, 2)
    self.assertIn((302, {2}), re_pinned)
    self.assertIn((302, 5), re_sched)

    # 4. Close-range FOV-exit coast caps: traffic_light <= 3.0s, static stop_sign <= 8.0s
    tcfg = TrackerConfig()
    self.assertLessEqual(tcfg.close_range_coast_max_s, 3.0)
    self.assertGreaterEqual(tcfg.close_range_coast_stop_sign_max_s, 6.0)


class TestModelToolsManifest(unittest.TestCase):
  def test_manifest_sha256_verify_and_tamper_detection(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      model_file = root / "stage1_yolo11n_640x384_int8.onnx"
      model_file.write_bytes(b"FAKE_INT8_ONNX_PAYLOAD_FOR_SHA_CHECK")

      entry = create_manifest_entry(
        model_file,
        name="stage1_test",
        stage="stage1_detector",
        architecture="yolo11n",
        precision="int8_static",
        input_shape=[1, 3, 384, 640],
        classes=STAGE1_MUTCD_CLASSES,
        base_dir=root,
      )
      self.assertEqual(entry.sha256, compute_sha256(model_file))

      manifest_path = root / "model_manifest.json"
      save_manifest(ModelManifest(artifacts=[entry]), manifest_path)
      reloaded = load_manifest(manifest_path)
      self.assertIsNotNone(reloaded.get_by_stage("stage1_detector"))

      ok_res = verify_manifest(manifest_path)
      self.assertTrue(ok_res.ok)
      self.assertEqual(len(ok_res.results), 1)
      self.assertTrue(ok_res.results[0].ok)

      # Tamper with artifact bytes -> verification must fail
      model_file.write_bytes(b"CORRUPTED_BYTES")
      bad_res = verify_manifest(manifest_path)
      self.assertFalse(bad_res.ok)
      self.assertFalse(bad_res.results[0].sha256_ok)

  def test_manifest_template_and_calibration_tensors(self) -> None:
    self.assertEqual(COMMA4_STAGE1_INPUT_HW, (192, 384))
    self.assertEqual(COMMA4_FAST_STAGE1_INPUT_HW, (160, 320))
    self.assertEqual(DEFAULT_STAGE1_INPUT_HW, (192, 384))
    tpl = default_maverick_manifest_template()
    self.assertEqual(len(tpl.artifacts), 3)
    samples = list(iter_calibration_tensors("images", DEFAULT_STAGE1_INPUT_HW, max_samples=3))
    self.assertEqual(len(samples), 3)
    self.assertEqual(samples[0]["images"].shape, (1, 3, 192, 384))
    dummy_rgb = np.full((120, 200, 3), 127, dtype=np.uint8)
    nchw = preprocess_image_nchw(dummy_rgb, (64, 64))
    self.assertEqual(nchw.shape, (1, 3, 64, 64))
    self.assertTrue(math.isfinite(float(np.mean(nchw))))


if __name__ == "__main__":
  unittest.main()
