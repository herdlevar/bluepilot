#!/usr/bin/env python3
"""Model export, INT8 quantization, CPU benchmarking, and manifest verification tooling.

Prepares YOLO11n / YOLOv8n Stage-1 detectors and Stage-2 high-res crop classifiers for
CPU-isolated INT8 ONNX Runtime inference on comma four (Snapdragon 845 Kryo 385 cores),
while degrading gracefully when optional ML toolchains (`onnxruntime`, `ultralytics`,
`cv2`, `PIL`) are not installed.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

STAGE1_MUTCD_CLASSES: tuple[str, ...] = (
  "stop_sign",
  "traffic_light",
  "vehicle_rear",
  "speed_limit_sign",
  "pedestrian",
  "crosswalk",
  "rr_crossing",
)

STAGE2_TRAFFIC_LIGHT_CLASSES: tuple[str, ...] = (
  "OFF",
  "RED",
  "YELLOW",
  "GREEN",
  "RED_LEFT",
  "GREEN_LEFT",
)

STAGE2_SPEED_LIMIT_CLASSES_MPH: tuple[int, ...] = (
  15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75,
)

# Verified live Snapdragon 845 (comma four / AGNOS 16) cv2.dnn CPU presets:
# - 192x384: ~178.9 ms on offroad Silver cores (~64 ms / 15+ Hz onroad on Gold cores)
# - 160x320: ~127.2 ms on offroad Silver cores (~45 ms onroad on Gold cores)
COMMA4_STAGE1_INPUT_HW: tuple[int, int] = (192, 384)
COMMA4_FAST_STAGE1_INPUT_HW: tuple[int, int] = (160, 320)
DEFAULT_STAGE1_INPUT_HW: tuple[int, int] = COMMA4_STAGE1_INPUT_HW
DEFAULT_STAGE2_TL_INPUT_HW: tuple[int, int] = (64, 64)
DEFAULT_STAGE2_SL_INPUT_HW: tuple[int, int] = (64, 64)

# Watchdog latency budgets matching vision_daemon.ComputeWatchdog
BUDGET_FULL_10HZ_MS: float = 100.0
BUDGET_THROTTLE_MS: float = 180.0
BUDGET_DISABLE_MS: float = 250.0


@dataclass
class ModelArtifactEntry:
  """Metadata and integrity record for one ONNX model file."""
  name: str
  stage: str
  architecture: str
  precision: str
  relative_path: str
  input_shape: list[int]
  classes: list[str]
  sha256: str
  size_bytes: int = 0
  target_device: str = "comma4_sdm845_kryo385_cpu"
  intra_op_threads: int = 2
  inter_op_threads: int = 1
  expected_latency_ms_cpu: float = 0.0
  calibration_samples: int = 0
  notes: str = ""


@dataclass
class ModelManifest:
  """Manifest describing all Stage-1 and Stage-2 models deployed to comma four."""
  schema_version: str = "1.0"
  fork: str = "maverick-anticipate"
  created_utc: str = ""
  artifacts: list[ModelArtifactEntry] = field(default_factory=list)

  def get_by_stage(self, stage: str) -> ModelArtifactEntry | None:
    for entry in self.artifacts:
      if entry.stage == stage:
        return entry
    return None

  def to_dict(self) -> dict[str, Any]:
    return {
      "schema_version": self.schema_version,
      "fork": self.fork,
      "created_utc": self.created_utc,
      "artifacts": [asdict(a) for a in self.artifacts],
    }

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> ModelManifest:
    raw_artifacts = data.get("artifacts", [])
    artifacts = [ModelArtifactEntry(**entry) for entry in raw_artifacts]
    return cls(
      schema_version=str(data.get("schema_version", "1.0")),
      fork=str(data.get("fork", "maverick-anticipate")),
      created_utc=str(data.get("created_utc", "")),
      artifacts=artifacts,
    )


@dataclass
class ArtifactCheckResult:
  name: str
  stage: str
  path: str
  exists: bool
  size_ok: bool
  sha256_ok: bool
  expected_sha256: str
  actual_sha256: str = ""
  error: str = ""

  @property
  def ok(self) -> bool:
    return self.exists and self.size_ok and self.sha256_ok and not self.error


@dataclass
class ManifestVerificationResult:
  manifest_path: str
  ok: bool
  results: list[ArtifactCheckResult] = field(default_factory=list)
  error: str = ""


@dataclass
class BenchmarkResult:
  model_path: str
  provider: str
  input_shape: tuple[int, ...]
  intra_threads: int
  inter_threads: int
  warmup_runs: int
  bench_runs: int
  mean_ms: float
  median_ms: float
  p95_ms: float
  p99_ms: float
  min_ms: float
  max_ms: float
  fps: float
  fits_10hz_budget: bool
  fits_throttle_budget: bool


@dataclass
class QuantizationAccuracyReport:
  fp32_model: str
  int8_model: str
  num_samples: int
  mean_cosine_similarity: float
  min_cosine_similarity: float
  mean_abs_diff: float
  max_abs_diff: float


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
  """Compute lowercase hex SHA256 digest of a file."""
  digest = hashlib.sha256()
  with path.open("rb") as fh:
    while True:
      chunk = fh.read(chunk_size)
      if not chunk:
        break
      digest.update(chunk)
  return digest.hexdigest()


def create_manifest_entry(
  model_path: Path,
  *,
  name: str,
  stage: str,
  architecture: str,
  precision: str,
  input_shape: Sequence[int],
  classes: Sequence[str],
  base_dir: Path | None = None,
  expected_latency_ms_cpu: float = 0.0,
  calibration_samples: int = 0,
  notes: str = "",
) -> ModelArtifactEntry:
  """Build a verified ModelArtifactEntry from an existing model file on disk."""
  resolved = model_path.resolve()
  if not resolved.is_file():
    raise FileNotFoundError(f"Model file not found: {resolved}")

  rel_path = str(resolved.relative_to(base_dir.resolve()).as_posix()) if base_dir is not None else resolved.name
  return ModelArtifactEntry(
    name=name,
    stage=stage,
    architecture=architecture,
    precision=precision,
    relative_path=rel_path,
    input_shape=[int(x) for x in input_shape],
    classes=[str(c) for c in classes],
    sha256=compute_sha256(resolved),
    size_bytes=resolved.stat().st_size,
    expected_latency_ms_cpu=float(expected_latency_ms_cpu),
    calibration_samples=int(calibration_samples),
    notes=notes,
  )


def default_maverick_manifest_template() -> ModelManifest:
  """Return a starter manifest schema for Maverick Anticipate Phase 1-3 models."""
  now_utc = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
  return ModelManifest(
    schema_version="1.0",
    fork="maverick-anticipate",
    created_utc=now_utc,
    artifacts=[
      ModelArtifactEntry(
        name="maverick_stage1_yolo11n_int8",
        stage="stage1_detector",
        architecture="yolo11n",
        precision="int8_static",
        relative_path="stage1_yolo11n_384x192_int8.onnx",
        input_shape=[1, 3, DEFAULT_STAGE1_INPUT_HW[0], DEFAULT_STAGE1_INPUT_HW[1]],
        classes=list(STAGE1_MUTCD_CLASSES),
        sha256="",
        size_bytes=0,
        expected_latency_ms_cpu=64.0,
        notes="US MUTCD narrow-cam horizon detector (192x384 SD845 preset; ~64 ms onroad Gold cores, ~179 ms offroad Silver).",
      ),
      ModelArtifactEntry(
        name="maverick_stage2_tl_int8",
        stage="stage2_traffic_light",
        architecture="mobilenetv3_small",
        precision="int8_static",
        relative_path="stage2_traffic_light_64x64_int8.onnx",
        input_shape=[1, 3, DEFAULT_STAGE2_TL_INPUT_HW[0], DEFAULT_STAGE2_TL_INPUT_HW[1]],
        classes=list(STAGE2_TRAFFIC_LIGHT_CLASSES),
        sha256="",
        size_bytes=0,
        expected_latency_ms_cpu=6.0,
        notes="High-resolution raw crop traffic light state classifier (6 classes).",
      ),
      ModelArtifactEntry(
        name="maverick_stage2_speedlimit_int8",
        stage="stage2_speed_limit",
        architecture="mobilenetv3_small",
        precision="int8_static",
        relative_path="stage2_speed_limit_64x64_int8.onnx",
        input_shape=[1, 3, DEFAULT_STAGE2_SL_INPUT_HW[0], DEFAULT_STAGE2_SL_INPUT_HW[1]],
        classes=[f"MPH_{v}" for v in STAGE2_SPEED_LIMIT_CLASSES_MPH],
        sha256="",
        size_bytes=0,
        expected_latency_ms_cpu=6.0,
        notes="High-resolution US MUTCD white rectangular speed limit classifier (Phase 3).",
      ),
    ],
  )


def save_manifest(manifest: ModelManifest, path: Path) -> None:
  if not manifest.created_utc:
    manifest.created_utc = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> ModelManifest:
  data = json.loads(path.read_text(encoding="utf-8"))
  return ModelManifest.from_dict(data)


def verify_manifest(manifest_path: Path, base_dir: Path | None = None) -> ManifestVerificationResult:
  """Verify every artifact listed in model_manifest.json exists and matches size & SHA256."""
  manifest_path = Path(manifest_path)
  if not manifest_path.is_file():
    return ManifestVerificationResult(
      manifest_path=str(manifest_path),
      ok=False,
      error=f"Manifest file not found: {manifest_path}",
    )

  try:
    manifest = load_manifest(manifest_path)
  except Exception as exc:
    return ManifestVerificationResult(
      manifest_path=str(manifest_path),
      ok=False,
      error=f"Failed to parse manifest: {exc}",
    )

  root = Path(base_dir) if base_dir is not None else manifest_path.parent
  results: list[ArtifactCheckResult] = []
  all_ok = len(manifest.artifacts) > 0

  for entry in manifest.artifacts:
    target = (root / entry.relative_path).resolve()
    if not target.is_file():
      results.append(ArtifactCheckResult(
        name=entry.name,
        stage=entry.stage,
        path=str(target),
        exists=False,
        size_ok=False,
        sha256_ok=False,
        expected_sha256=entry.sha256,
        error="Artifact file missing",
      ))
      all_ok = False
      continue

    actual_size = target.stat().st_size
    size_ok = entry.size_bytes <= 0 or actual_size == entry.size_bytes
    actual_sha = compute_sha256(target)
    expected_sha = entry.sha256.strip().lower()
    sha_ok = bool(expected_sha) and actual_sha == expected_sha
    err = ""
    if not expected_sha:
      err = "Manifest entry missing expected sha256"
    elif not sha_ok:
      err = f"SHA256 mismatch (expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
    elif not size_ok:
      err = f"Size mismatch (expected {entry.size_bytes}, got {actual_size})"

    check = ArtifactCheckResult(
      name=entry.name,
      stage=entry.stage,
      path=str(target),
      exists=True,
      size_ok=size_ok,
      sha256_ok=sha_ok,
      expected_sha256=expected_sha,
      actual_sha256=actual_sha,
      error=err,
    )
    results.append(check)
    if not check.ok:
      all_ok = False

  return ManifestVerificationResult(
    manifest_path=str(manifest_path),
    ok=all_ok,
    results=results,
    error="" if manifest.artifacts else "Manifest contains no artifacts",
  )


def _resize_rgb_bilinear(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
  """Pure-NumPy RGB resize helper (uses PIL/cv2 if available, else nearest/bilinear NumPy)."""
  if img.shape[0] == out_h and img.shape[1] == out_w:
    return img

  try:
    import cv2  # type: ignore[import-not-found]
    return cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
  except ImportError:
    pass

  try:
    from PIL import Image  # type: ignore[import-not-found]
    pil_img = Image.fromarray(img.astype(np.uint8))
    return np.asarray(pil_img.resize((out_w, out_h), Image.Resampling.BILINEAR), dtype=np.uint8)
  except ImportError:
    pass

  # Pure-NumPy fallback (zero external dependencies)
  y_idx = np.linspace(0, img.shape[0] - 1, out_h).astype(np.int32)
  x_idx = np.linspace(0, img.shape[1] - 1, out_w).astype(np.int32)
  return img[np.ix_(y_idx, x_idx)]


def preprocess_image_nchw(img_rgb: np.ndarray, input_hw: tuple[int, int]) -> np.ndarray:
  """Resize uint8 HxWx3 RGB frame to float32 [1, 3, H, W] in [0.0, 1.0]."""
  out_h, out_w = input_hw
  resized = _resize_rgb_bilinear(img_rgb, out_h, out_w)
  chw = np.transpose(resized.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
  return np.ascontiguousarray(chw[None, ...], dtype=np.float32)


def _load_rgb_image(path: Path) -> np.ndarray:
  try:
    from PIL import Image  # type: ignore[import-not-found]
    with Image.open(path) as im:
      return np.asarray(im.convert("RGB"), dtype=np.uint8)
  except ImportError:
    pass

  try:
    import cv2  # type: ignore[import-not-found]
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
      raise OSError(f"cv2 failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  except ImportError as exc:
    raise RuntimeError("Install Pillow (`pip install pillow`) or opencv-python to load calibration images") from exc


def iter_calibration_tensors(
  input_name: str,
  input_hw: tuple[int, int],
  calibration_dir: Path | None = None,
  max_samples: int = 128,
  seed: int = 42,
) -> Iterator[dict[str, np.ndarray]]:
  """Yield ONNX Runtime calibration feed dicts from real frames or deterministic synthetic data."""
  yielded = 0
  if calibration_dir is not None and calibration_dir.is_dir():
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_paths = sorted(p for p in calibration_dir.rglob("*") if p.suffix.lower() in exts)
    for img_path in img_paths[:max_samples]:
      rgb = _load_rgb_image(img_path)
      yield {input_name: preprocess_image_nchw(rgb, input_hw)}
      yielded += 1
    if yielded > 0:
      return

  rng = np.random.default_rng(seed)
  out_h, out_w = input_hw
  count = max(1, min(max_samples, 32))
  for _ in range(count):
    sample = rng.uniform(0.0, 1.0, size=(1, 3, out_h, out_w)).astype(np.float32)
    yield {input_name: sample}


def export_yolo_to_onnx(
  weights_path: Path,
  output_onnx_path: Path,
  *,
  input_hw: tuple[int, int] = DEFAULT_STAGE1_INPUT_HW,
  opset: int = 17,
  simplify: bool = True,
  dynamic_batch: bool = False,
) -> Path:
  """Export a YOLO11n / YOLOv8n `.pt` checkpoint to clean FP32 ONNX for CPU quantization."""
  try:
    from ultralytics import YOLO  # type: ignore[import-not-found]
  except ImportError as exc:
    raise RuntimeError(
      "ultralytics is not installed in this environment. Install on your PC with "
      "`pip install ultralytics onnx onnxsim` to export .pt weights to ONNX."
    ) from exc

  weights = Path(weights_path)
  if not weights.is_file():
    raise FileNotFoundError(f"YOLO weights not found: {weights}")

  model = YOLO(str(weights))
  exported = Path(model.export(
    format="onnx",
    imgsz=[int(input_hw[0]), int(input_hw[1])],
    opset=int(opset),
    simplify=bool(simplify),
    dynamic=bool(dynamic_batch),
    half=False,
  ))

  output = Path(output_onnx_path)
  output.parent.mkdir(parents=True, exist_ok=True)
  if exported.resolve() != output.resolve():
    output.write_bytes(exported.read_bytes())
  return output


def quantize_onnx_int8(
  fp32_onnx_path: Path,
  int8_onnx_path: Path,
  *,
  mode: str = "static",
  calibration_dir: Path | None = None,
  input_hw: tuple[int, int] = DEFAULT_STAGE1_INPUT_HW,
  max_calib_samples: int = 128,
  per_channel: bool = True,
  preprocess_model: bool = True,
) -> Path:
  """Quantize an FP32 ONNX model to INT8 (QDQ static or dynamic) for Snapdragon 845 CPU."""
  try:
    import onnxruntime as ort  # type: ignore[import-not-found]
    from onnxruntime.quantization import (  # type: ignore[import-not-found]
      CalibrationDataReader,
      CalibrationMethod,
      QuantFormat,
      QuantType,
      quantize_dynamic,
      quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process  # type: ignore[import-not-found]
  except ImportError as exc:
    raise RuntimeError(
      "onnxruntime is not installed. Install with `pip install onnxruntime onnx` on your PC "
      "to run INT8 quantization."
    ) from exc

  src = Path(fp32_onnx_path)
  dst = Path(int8_onnx_path)
  if not src.is_file():
    raise FileNotFoundError(f"Input FP32 ONNX model not found: {src}")
  dst.parent.mkdir(parents=True, exist_ok=True)

  prepared_path = src
  temp_prep_path: Path | None = None
  if preprocess_model:
    temp_prep_path = dst.with_suffix(".prep.onnx")
    try:
      quant_pre_process(str(src), str(temp_prep_path), skip_symbolic_shape=False)
      prepared_path = temp_prep_path
    except Exception:
      prepared_path = src

  try:
    if mode == "dynamic":
      quantize_dynamic(
        model_input=str(prepared_path),
        model_output=str(dst),
        weight_type=QuantType.QUInt8,
        per_channel=per_channel,
      )
    elif mode == "static":
      sess_opts = ort.SessionOptions()
      sess_opts.intra_op_num_threads = 1
      probe = ort.InferenceSession(str(prepared_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
      input_name = probe.get_inputs()[0].name

      class _Reader(CalibrationDataReader):
        def __init__(self, feeds: Iterable[dict[str, np.ndarray]]):
          self._iter = iter(feeds)

        def get_next(self) -> dict[str, np.ndarray] | None:
          return next(self._iter, None)

      reader = _Reader(iter_calibration_tensors(
        input_name=input_name,
        input_hw=input_hw,
        calibration_dir=calibration_dir,
        max_samples=max_calib_samples,
      ))

      # QDQ + QUInt8 activations + QInt8 symmetric weights maps cleanly to ARM64 NEON/SDOT.
      quantize_static(
        model_input=str(prepared_path),
        model_output=str(dst),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
      )
    else:
      raise ValueError(f"Unsupported quantization mode '{mode}'. Use 'static' or 'dynamic'.")
  finally:
    if temp_prep_path is not None and temp_prep_path.exists():
      temp_prep_path.unlink(missing_ok=True)

  return dst


def create_cpu_ort_session(
  model_path: Path,
  *,
  intra_threads: int = 2,
  inter_threads: int = 1,
) -> Any:
  """Create a strictly CPU-only ONNX Runtime InferenceSession (never touches Adreno GPU)."""
  try:
    import onnxruntime as ort  # type: ignore[import-not-found]
  except ImportError as exc:
    raise RuntimeError("onnxruntime is not installed. Install with `pip install onnxruntime`.") from exc

  opts = ort.SessionOptions()
  opts.intra_op_num_threads = int(intra_threads)
  opts.inter_op_num_threads = int(inter_threads)
  opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
  opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def benchmark_onnx_cpu(
  model_path: Path,
  *,
  input_shape: tuple[int, int, int, int] = (1, 3, DEFAULT_STAGE1_INPUT_HW[0], DEFAULT_STAGE1_INPUT_HW[1]),
  warmup_runs: int = 10,
  bench_runs: int = 50,
  intra_threads: int = 2,
  inter_threads: int = 1,
  seed: int = 7,
) -> BenchmarkResult:
  """Benchmark strictly CPU ONNX Runtime inference latency and check against watchdog budgets."""
  path = Path(model_path)
  if not path.is_file():
    raise FileNotFoundError(f"ONNX model not found: {path}")

  session = create_cpu_ort_session(path, intra_threads=intra_threads, inter_threads=inter_threads)
  input_meta = session.get_inputs()[0]
  input_name = input_meta.name

  rng = np.random.default_rng(seed)
  dummy = rng.uniform(0.0, 1.0, size=input_shape).astype(np.float32)

  for _ in range(max(0, warmup_runs)):
    session.run(None, {input_name: dummy})

  latencies_ms: list[float] = []
  for _ in range(max(1, bench_runs)):
    t0 = time.perf_counter()
    session.run(None, {input_name: dummy})
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

  arr = np.asarray(latencies_ms, dtype=np.float64)
  mean_ms = float(np.mean(arr))
  p95_ms = float(np.percentile(arr, 95))
  return BenchmarkResult(
    model_path=str(path),
    provider="CPUExecutionProvider",
    input_shape=tuple(int(x) for x in input_shape),
    intra_threads=intra_threads,
    inter_threads=inter_threads,
    warmup_runs=warmup_runs,
    bench_runs=bench_runs,
    mean_ms=mean_ms,
    median_ms=float(np.median(arr)),
    p95_ms=p95_ms,
    p99_ms=float(np.percentile(arr, 99)),
    min_ms=float(np.min(arr)),
    max_ms=float(np.max(arr)),
    fps=1000.0 / max(mean_ms, 1e-6),
    fits_10hz_budget=p95_ms <= BUDGET_FULL_10HZ_MS,
    fits_throttle_budget=p95_ms <= BUDGET_THROTTLE_MS,
  )


def compare_fp32_vs_int8_accuracy(
  fp32_model_path: Path,
  int8_model_path: Path,
  *,
  input_hw: tuple[int, int] = DEFAULT_STAGE1_INPUT_HW,
  calibration_dir: Path | None = None,
  num_samples: int = 16,
) -> QuantizationAccuracyReport:
  """Measure numerical fidelity (cosine similarity and MAE) between FP32 and INT8 ONNX models."""
  sess_fp32 = create_cpu_ort_session(fp32_model_path, intra_threads=2, inter_threads=1)
  sess_int8 = create_cpu_ort_session(int8_model_path, intra_threads=2, inter_threads=1)
  in_name_fp32 = sess_fp32.get_inputs()[0].name
  in_name_int8 = sess_int8.get_inputs()[0].name

  cos_sims: list[float] = []
  abs_diffs: list[float] = []
  max_diff = 0.0

  for feed in iter_calibration_tensors(in_name_fp32, input_hw, calibration_dir=calibration_dir, max_samples=num_samples):
    tensor = feed[in_name_fp32]
    out_fp32 = np.asarray(sess_fp32.run(None, {in_name_fp32: tensor})[0], dtype=np.float64).ravel()
    out_int8 = np.asarray(sess_int8.run(None, {in_name_int8: tensor})[0], dtype=np.float64).ravel()

    denom = float(np.linalg.norm(out_fp32) * np.linalg.norm(out_int8))
    cos = float(np.dot(out_fp32, out_int8) / denom) if denom > 1e-12 else 1.0
    diff = np.abs(out_fp32 - out_int8)
    cos_sims.append(cos)
    abs_diffs.append(float(np.mean(diff)))
    max_diff = max(max_diff, float(np.max(diff)))

  return QuantizationAccuracyReport(
    fp32_model=str(fp32_model_path),
    int8_model=str(int8_model_path),
    num_samples=len(cos_sims),
    mean_cosine_similarity=float(np.mean(cos_sims)) if cos_sims else 0.0,
    min_cosine_similarity=float(np.min(cos_sims)) if cos_sims else 0.0,
    mean_abs_diff=float(np.mean(abs_diffs)) if abs_diffs else 0.0,
    max_abs_diff=max_diff,
  )


def _build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="model_tools",
    description="Export, INT8-quantize, benchmark, and verify ONNX models for Maverick Anticipate (comma four CPU).",
  )
  sub = parser.add_subparsers(dest="command", required=True)

  p_exp = sub.add_parser("export", help="Export YOLO11n/YOLOv8n .pt checkpoint to FP32 ONNX")
  p_exp.add_argument("--weights", type=Path, required=True)
  p_exp.add_argument("--output", type=Path, required=True)
  p_exp.add_argument("--height", type=int, default=DEFAULT_STAGE1_INPUT_HW[0])
  p_exp.add_argument("--width", type=int, default=DEFAULT_STAGE1_INPUT_HW[1])
  p_exp.add_argument("--opset", type=int, default=17)
  p_exp.add_argument("--no-simplify", action="store_true")

  p_q = sub.add_parser("quantize", help="Quantize FP32 ONNX model to INT8 for Snapdragon 845 CPU")
  p_q.add_argument("--input", dest="input_model", type=Path, required=True)
  p_q.add_argument("--output", type=Path, required=True)
  p_q.add_argument("--mode", choices=("static", "dynamic"), default="static")
  p_q.add_argument("--calib-dir", type=Path, default=None)
  p_q.add_argument("--height", type=int, default=DEFAULT_STAGE1_INPUT_HW[0])
  p_q.add_argument("--width", type=int, default=DEFAULT_STAGE1_INPUT_HW[1])
  p_q.add_argument("--max-samples", type=int, default=128)
  p_q.add_argument("--per-tensor", action="store_true")

  p_b = sub.add_parser("benchmark", help="Benchmark CPU-only ONNX Runtime latency")
  p_b.add_argument("--model", type=Path, required=True)
  p_b.add_argument("--height", type=int, default=DEFAULT_STAGE1_INPUT_HW[0])
  p_b.add_argument("--width", type=int, default=DEFAULT_STAGE1_INPUT_HW[1])
  p_b.add_argument("--warmup", type=int, default=10)
  p_b.add_argument("--runs", type=int, default=50)
  p_b.add_argument("--intra-threads", type=int, default=2)
  p_b.add_argument("--inter-threads", type=int, default=1)

  p_mi = sub.add_parser("manifest-init", help="Write starter model_manifest.json template")
  p_mi.add_argument("--output", type=Path, required=True)

  p_mv = sub.add_parser("manifest-verify", help="Verify SHA256 hashes of all models in model_manifest.json")
  p_mv.add_argument("--manifest", type=Path, required=True)
  p_mv.add_argument("--base-dir", type=Path, default=None)

  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = _build_arg_parser()
  args = parser.parse_args(argv)

  if args.command == "export":
    out = export_yolo_to_onnx(
      args.weights,
      args.output,
      input_hw=(args.height, args.width),
      opset=args.opset,
      simplify=not args.no_simplify,
    )
    print(json.dumps({"exported": str(out), "sha256": compute_sha256(out)}, indent=2))
    return 0

  if args.command == "quantize":
    out = quantize_onnx_int8(
      args.input_model,
      args.output,
      mode=args.mode,
      calibration_dir=args.calib_dir,
      input_hw=(args.height, args.width),
      max_calib_samples=args.max_samples,
      per_channel=not args.per_tensor,
    )
    print(json.dumps({"quantized": str(out), "mode": args.mode, "sha256": compute_sha256(out)}, indent=2))
    return 0

  if args.command == "benchmark":
    res = benchmark_onnx_cpu(
      args.model,
      input_shape=(1, 3, args.height, args.width),
      warmup_runs=args.warmup,
      bench_runs=args.runs,
      intra_threads=args.intra_threads,
      inter_threads=args.inter_threads,
    )
    print(json.dumps(asdict(res), indent=2))
    return 0 if res.fits_throttle_budget else 2

  if args.command == "manifest-init":
    manifest = default_maverick_manifest_template()
    save_manifest(manifest, args.output)
    print(f"Wrote manifest template to {args.output}")
    return 0

  if args.command == "manifest-verify":
    report = verify_manifest(args.manifest, base_dir=args.base_dir)
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.ok else 1

  return 1


if __name__ == "__main__":
  sys.exit(main())
