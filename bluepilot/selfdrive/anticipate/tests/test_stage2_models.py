"""Unit & end-to-end CPU ONNX tests for Stage-2 Turn-Arrow & US Speed Limit classifiers."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from bluepilot.selfdrive.anticipate.model_tools import (
  DEFAULT_STAGE2_ONNX_OPSET,
  DEFAULT_STAGE2_SL_INPUT_HW,
  DEFAULT_STAGE2_SL_MODEL_NAME,
  DEFAULT_STAGE2_TL_INPUT_HW,
  DEFAULT_STAGE2_TL_MODEL_NAME,
  STAGE2_SPEED_LIMIT_CLASSES_MPH,
  STAGE2_TRAFFIC_LIGHT_CLASSES,
  ModelManifest,
  create_stage2_manifest_entry,
  default_maverick_manifest_template,
  save_manifest,
  validate_stage2_onnx,
  verify_manifest,
)
from bluepilot.selfdrive.anticipate.types import TrafficLightState
from bluepilot.selfdrive.anticipate.vision_daemon import (
  Stage2Config,
  Stage2CropClassifier,
  discover_stage2_models,
)
from flywheel.train_stage2 import (
  Stage2TinyNet,
  Stage2TrainConfig,
  build_stage2_dataset_arrays,
  generate_synthetic_sl_crop,
  generate_synthetic_tl_crop,
  load_real_crops,
  main as train_stage2_main,
  train_stage2_all,
)


def _write_png(path: Path, rgb: np.ndarray) -> None:
  from PIL import Image  # type: ignore[import-not-found]
  path.parent.mkdir(parents=True, exist_ok=True)
  Image.fromarray(rgb).save(path)


class TestStage2ConstantsAndManifest(unittest.TestCase):
  def test_stage2_constants_and_manifest_aliases(self) -> None:
    self.assertEqual(DEFAULT_STAGE2_TL_MODEL_NAME, "stage2_tl_32x64_fp32.onnx")
    self.assertEqual(DEFAULT_STAGE2_SL_MODEL_NAME, "stage2_sl_48x48_fp32.onnx")
    self.assertEqual(DEFAULT_STAGE2_ONNX_OPSET, 12)
    self.assertEqual(DEFAULT_STAGE2_TL_INPUT_HW, (64, 32))
    self.assertEqual(DEFAULT_STAGE2_SL_INPUT_HW, (48, 48))
    self.assertEqual(
      STAGE2_TRAFFIC_LIGHT_CLASSES,
      ("OFF", "RED", "YELLOW", "GREEN", "RED_LEFT", "GREEN_LEFT", "UNKNOWN"),
    )
    self.assertEqual(
      STAGE2_SPEED_LIMIT_CLASSES_MPH,
      (0, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75),
    )

    tpl = default_maverick_manifest_template()
    self.assertIsNotNone(tpl.get_by_stage("stage1"))
    self.assertIsNotNone(tpl.get_by_stage("stage1_detector"))
    tl_entry = tpl.get_by_stage("stage2_tl")
    sl_entry = tpl.get_by_stage("stage2_sl")
    self.assertIsNotNone(tl_entry)
    self.assertIsNotNone(sl_entry)
    assert tl_entry is not None and sl_entry is not None
    self.assertEqual(tl_entry.relative_path, DEFAULT_STAGE2_TL_MODEL_NAME)
    self.assertEqual(tl_entry.input_shape, [1, 3, 64, 32])
    self.assertEqual(len(tl_entry.classes), 7)
    self.assertEqual(sl_entry.relative_path, DEFAULT_STAGE2_SL_MODEL_NAME)
    self.assertEqual(sl_entry.input_shape, [1, 3, 48, 48])
    self.assertEqual(len(sl_entry.classes), 14)
    # Backwards-compatible stage aliases resolve identically
    self.assertEqual(tpl.get_by_stage("stage2_traffic_light"), tl_entry)
    self.assertEqual(tpl.get_by_stage("stage2_speed_limit"), sl_entry)

  def test_manifest_upsert_and_missing_onnx_validation(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      missing = validate_stage2_onnx(root / "does_not_exist.onnx", task="stage2_tl")
      self.assertFalse(missing.ok)
      self.assertIn("not found", missing.error)

      empty_file = root / DEFAULT_STAGE2_TL_MODEL_NAME
      empty_file.write_bytes(b"")
      empty_res = validate_stage2_onnx(empty_file, task="stage2_tl")
      self.assertFalse(empty_res.ok)
      self.assertIn("empty", empty_res.error)

      # Upsert replaces legacy stage alias cleanly
      tl_file = root / DEFAULT_STAGE2_TL_MODEL_NAME
      tl_file.write_bytes(b"PAYLOAD_TL")
      sl_file = root / DEFAULT_STAGE2_SL_MODEL_NAME
      sl_file.write_bytes(b"PAYLOAD_SL")

      manifest = ModelManifest()
      manifest.upsert_artifact(create_stage2_manifest_entry(tl_file, "stage2_tl", base_dir=root))
      manifest.upsert_artifact(create_stage2_manifest_entry(sl_file, "stage2_sl", base_dir=root))
      manifest.upsert_artifact(create_stage2_manifest_entry(tl_file, "tl", base_dir=root))
      self.assertEqual(len(manifest.artifacts), 2)

      manifest_path = root / "model_manifest.json"
      save_manifest(manifest, manifest_path)
      ver = verify_manifest(manifest_path)
      self.assertTrue(ver.ok)


class TestStage2SyntheticDataAndRealCropMixing(unittest.TestCase):
  def test_synthetic_generators_cover_all_classes(self) -> None:
    rng = np.random.default_rng(7)
    for cls_name in STAGE2_TRAFFIC_LIGHT_CLASSES:
      crop = generate_synthetic_tl_crop(cls_name, rng)
      self.assertEqual(crop.shape, (64, 32, 3))
      self.assertEqual(crop.dtype, np.uint8)

    for mph in STAGE2_SPEED_LIMIT_CLASSES_MPH:
      crop = generate_synthetic_sl_crop(mph, rng)
      self.assertEqual(crop.shape, (48, 48, 3))
      self.assertEqual(crop.dtype, np.uint8)

  def test_real_crops_dir_mixing_and_folder_aliases(self) -> None:
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as tmp:
      crops_root = Path(tmp)
      _write_png(crops_root / "tl" / "RED_LEFT" / "r1.png", generate_synthetic_tl_crop("RED_LEFT", rng))
      _write_png(crops_root / "tl" / "GREEN_ARROW" / "g1.png", generate_synthetic_tl_crop("GREEN_LEFT", rng))
      _write_png(crops_root / "sl" / "MPH_35" / "s35.png", generate_synthetic_sl_crop(35, rng))
      _write_png(crops_root / "sl" / "NONE" / "neg.png", generate_synthetic_sl_crop(0, rng))

      tl_real = load_real_crops(crops_root, "tl", DEFAULT_STAGE2_TL_INPUT_HW)
      self.assertEqual(len(tl_real), 2)
      self.assertEqual(
        {lbl for _, lbl in tl_real},
        {STAGE2_TRAFFIC_LIGHT_CLASSES.index("RED_LEFT"), STAGE2_TRAFFIC_LIGHT_CLASSES.index("GREEN_LEFT")},
      )

      sl_real = load_real_crops(crops_root, "sl", DEFAULT_STAGE2_SL_INPUT_HW)
      self.assertEqual(len(sl_real), 2)
      self.assertEqual(
        {lbl for _, lbl in sl_real},
        {STAGE2_SPEED_LIMIT_CLASSES_MPH.index(35), 0},
      )

      x_tl, y_tl, n_synth, n_real = build_stage2_dataset_arrays(
        "tl",
        bootstrap_synthetic=True,
        samples_per_class=2,
        crops_dir=crops_root,
        real_oversample=2,
        seed=5,
      )
      self.assertEqual(n_synth, 14)
      self.assertEqual(n_real, 2)
      self.assertEqual(x_tl.shape, (18, 3, 64, 32))
      self.assertEqual(y_tl.shape, (18,))
      self.assertGreaterEqual(float(np.min(x_tl)), 0.0)
      self.assertLessEqual(float(np.max(x_tl)), 1.0)


class TestStage2TrainExportAndDualBackendInference(unittest.TestCase):
  def test_one_epoch_cpu_smoke_train_export_validate_and_infer(self) -> None:
    """Smoke-train both Stage-2 heads for 1 epoch on CPU and verify opset-12 ORT + cv2.dnn inference."""
    # Verify compact parameter budget (< 1.5 MB FP32 ONNX)
    net_sl = Stage2TinyNet(num_classes=len(STAGE2_SPEED_LIMIT_CLASSES_MPH))
    param_bytes = sum(p.numel() for p in net_sl.parameters()) * 4
    self.assertLess(param_bytes, 1_500_000)

    with tempfile.TemporaryDirectory() as tmp:
      out_dir = Path(tmp)
      cfg = Stage2TrainConfig(
        task="all",
        output_dir=out_dir,
        bootstrap_synthetic=True,
        device="cpu",
        epochs=1,
        samples_per_class=4,
        batch_size=8,
        bench_runs=3,
        seed=17,
        update_manifest=True,
      )
      summary = train_stage2_all(cfg)
      self.assertEqual(summary["status"], "ok")
      self.assertIn("stage2_tl", summary["tasks"])
      self.assertIn("stage2_sl", summary["tasks"])

      tl_path = out_dir / DEFAULT_STAGE2_TL_MODEL_NAME
      sl_path = out_dir / DEFAULT_STAGE2_SL_MODEL_NAME
      self.assertTrue(tl_path.is_file())
      self.assertTrue(sl_path.is_file())
      self.assertLess(tl_path.stat().st_size, 1_500_000)
      self.assertLess(sl_path.stat().st_size, 1_500_000)

      # Both ONNX models must pass strict opset-12 + static shape + ORT + cv2.dnn parity validation
      val_tl = validate_stage2_onnx(tl_path, task="stage2_tl")
      self.assertTrue(val_tl.ok, val_tl.error)
      self.assertEqual(val_tl.opset_version, 12)
      self.assertEqual(val_tl.input_shape, [1, 3, 64, 32])
      self.assertEqual(val_tl.output_shape, [1, 7])
      self.assertTrue(val_tl.ort_ok)
      self.assertTrue(val_tl.cv2_dnn_ok)
      self.assertLess(val_tl.max_backend_diff, 1e-4)

      val_sl = validate_stage2_onnx(sl_path, task="stage2_sl")
      self.assertTrue(val_sl.ok, val_sl.error)
      self.assertEqual(val_sl.opset_version, 12)
      self.assertEqual(val_sl.input_shape, [1, 3, 48, 48])
      self.assertEqual(val_sl.output_shape, [1, 14])
      self.assertTrue(val_sl.ort_ok)
      self.assertTrue(val_sl.cv2_dnn_ok)
      self.assertLess(val_sl.max_backend_diff, 1e-4)

      # Manifest generated alongside models verifies cleanly
      manifest_res = verify_manifest(out_dir / "model_manifest.json")
      self.assertTrue(manifest_res.ok, manifest_res.error)
      self.assertEqual(len(manifest_res.results), 2)

      # Auto-discovery finds both exported Stage-2 models in out_dir
      discovered = discover_stage2_models(out_dir)
      self.assertEqual(discovered["tl"], tl_path)
      self.assertEqual(discovered["sl"], sl_path)

      rng = np.random.default_rng(99)
      tl_crop = generate_synthetic_tl_crop("GREEN_LEFT", rng)
      sl_crop = generate_synthetic_sl_crop(35, rng)

      # Real CPU inference via BOTH onnxruntime and cv2.dnn must work cleanly and agree
      clf_ort = Stage2CropClassifier(config=Stage2Config(models_dir=out_dir, preferred_backend="onnxruntime"))
      clf_cv2 = Stage2CropClassifier(config=Stage2Config(models_dir=out_dir, preferred_backend="opencv_dnn"))
      self.assertEqual(clf_ort.tl_backend_name, "onnxruntime")
      self.assertEqual(clf_ort.sl_backend_name, "onnxruntime")
      self.assertEqual(clf_cv2.tl_backend_name, "opencv_dnn")
      self.assertEqual(clf_cv2.sl_backend_name, "opencv_dnn")
      self.assertTrue(clf_ort.tl_model_loaded)
      self.assertTrue(clf_cv2.sl_model_loaded)

      tl_state_ort, tl_conf_ort = clf_ort.classify_traffic_light(tl_crop)
      tl_state_cv2, tl_conf_cv2 = clf_cv2.classify_traffic_light(tl_crop)
      self.assertIsInstance(tl_state_ort, TrafficLightState)
      self.assertEqual(tl_state_ort, tl_state_cv2)
      self.assertAlmostEqual(tl_conf_ort, tl_conf_cv2, places=3)

      sl_mph_ort, sl_conf_ort = clf_ort.classify_speed_limit(sl_crop)
      sl_mph_cv2, sl_conf_cv2 = clf_cv2.classify_speed_limit(sl_crop)
      self.assertEqual(sl_mph_ort, sl_mph_cv2)
      self.assertAlmostEqual(sl_conf_ort, sl_conf_cv2, places=3)

  def test_cli_json_summary_smoke(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        rc = train_stage2_main([
          "--task", "tl",
          "--bootstrap-synthetic",
          "--output-dir", tmp,
          "--device", "cpu",
          "--epochs", "1",
          "--samples-per-class", "3",
          "--batch-size", "6",
          "--bench-runs", "2",
        ])
      self.assertEqual(rc, 0)
      parsed = json.loads(buf.getvalue())
      self.assertEqual(parsed["status"], "ok")
      self.assertIn("stage2_tl", parsed["tasks"])
      self.assertTrue(parsed["tasks"]["stage2_tl"]["validation"]["ok"])


if __name__ == "__main__":
  unittest.main()
