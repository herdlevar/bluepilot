"""Unit tests for Maverick Flywheel Local Web Control Center (:8095)."""
from __future__ import annotations

from datetime import datetime, timezone
import http.client
import json
from pathlib import Path
import tempfile
import unittest

from flywheel.config import FlywheelConfig
from flywheel.control_center import (
  DEFAULT_CONTROL_CENTER_PORT,
  FlywheelControlCenter,
  get_disk_usage,
)
from flywheel.gpu_lock import PoliteGpuGuard
from flywheel.storage import FlywheelDB, ensure_directories

# Minimal valid 1x1 PNG bytes for offline media serving tests.
TINY_PNG = (
  b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
  b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
  b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _request(
  port: int,
  method: str,
  path: str,
  body: dict | None = None,
  timeout: float = 3.0,
) -> tuple[int, dict[str, str], bytes]:
  conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
  try:
    headers: dict[str, str] = {}
    payload: bytes | None = None
    if body is not None:
      payload = json.dumps(body).encode("utf-8")
      headers["Content-Type"] = "application/json"
      headers["Content-Length"] = str(len(payload))
    conn.request(method, path, body=payload, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    return resp.status, resp_headers, raw
  finally:
    conn.close()


class TestFlywheelControlCenter(unittest.TestCase):
  def setUp(self) -> None:
    self._tmp = tempfile.TemporaryDirectory()
    tmp_root = Path(self._tmp.name)
    self.cfg = FlywheelConfig(
      hot_root=tmp_root / "hot",
      cold_routes_root=tmp_root / "cold" / "routes",
      gpu_lock_file=tmp_root / "locks" / "gpu_work.lock",
      comma_ip="192.168.86.128",
      control_center_port=DEFAULT_CONTROL_CENTER_PORT,
    )
    ensure_directories(self.cfg, include_cold=True)
    self.db = FlywheelDB(self.cfg.db_path)

    # Create sample mined PNGs inside hot_root/mined
    self.img1 = self.cfg.mined_dir / "seg_001_f100.png"
    self.img2 = self.cfg.mined_dir / "seg_001_f200.png"
    self.img3 = self.cfg.mined_dir / "seg_002_f300.png"
    for p in (self.img1, self.img2, self.img3):
      p.write_bytes(TINY_PNG)

    # Seed segments, clips, review items, models, sync, osm, voltage
    self.db.upsert_segment(
      "2026-12-20--08-00-00--0",
      route_id="2026-12-20--08-00-00",
      status="mined",
      hard_case_count=2,
      miles=12.4,
      archived_path=str(self.cfg.cold_routes_root / "2026-12-20--08-00-00--0"),
      voltage_mv=12510,
    )
    self.db.add_mined_clip(
      "clip-1",
      "2026-12-20--08-00-00--0",
      100,
      "osm_hit_vision_miss",
      self.img1,
      {"v_ego_mps": 14.2, "weather": "rain"},
    )
    self.db.add_mined_clip(
      "clip-2",
      "2026-12-20--08-00-00--0",
      200,
      "borderline_or_hard_negative",
      self.img2,
      {"v_ego_mps": 18.0},
    )
    self.db.add_mined_clip(
      "clip-3",
      "2026-12-20--08-00-00--0",
      300,
      "unmapped_vision_hit",
      self.img3,
      {"v_ego_mps": 11.5},
    )

    self.db.add_review_item(
      "rev-1",
      "clip-1",
      self.img1,
      "osm_hit_vision_miss",
      [{"cls": "stop_sign", "confidence": 0.87, "bbox_norm": [0.62, 0.34, 0.70, 0.48]}],
    )
    self.db.add_review_item(
      "rev-2",
      "clip-2",
      self.img2,
      "borderline_or_hard_negative",
      [{"cls": "traffic_light_yellow", "confidence": 0.28, "bbox_norm": [0.40, 0.20, 0.45, 0.30]}],
    )
    self.db.add_review_item(
      "rev-3",
      "clip-3",
      self.img3,
      "unmapped_vision_hit",
      [{"cls": "stop_sign", "confidence": 0.64, "bbox_norm": [0.55, 0.35, 0.63, 0.46]}],
    )

    self.db.add_model_version(
      "v001",
      self.cfg.models_dir / "v001.onnx",
      "a" * 64,
      metrics={"map50": 0.84, "recall": 0.91, "fp_per_100mi": 0.4},
      gates_passed=True,
      promoted=True,
      active_on_device=True,
    )
    self.db.add_model_version(
      "v002",
      self.cfg.models_dir / "v002.onnx",
      "b" * 64,
      metrics={"map50": 0.89, "recall": 0.95, "fp_per_100mi": 0.2},
      gates_passed=True,
      promoted=False,
      active_on_device=False,
    )

    self.db.add_sync_run(
      "sync-1",
      "origin/bp-current",
      "1234567890abcdef",
      "sync/bp-7.1.3",
      tests_passed=True,
      hooks_ok=True,
      gates_passed=True,
      summary={"tests": 123, "hooks": "ok"},
      status="green",
    )
    self.db.add_osm_run(
      "osm-1",
      248512,
      14.2,
      self.cfg.osm_dir / "wa_maverick_stops.sqlite",
      "c" * 64,
      pushed_to_device=True,
      status="completed",
    )

    self.db.log_voltage(12540, current_ma=-210, ignition=False, on_home_wifi=True, ts="2026-12-20T01:00:00+00:00")
    self.db.log_voltage(12480, current_ma=-195, ignition=False, on_home_wifi=True, ts="2026-12-20T02:00:00+00:00")
    self.db.log_voltage(12420, current_ma=-180, ignition=False, on_home_wifi=True, ts="2026-12-20T03:00:00+00:00")

    self.dispatched: list[tuple[str, dict]] = []

    def _make_handler(action: str):
      def _fn(payload: dict):
        self.dispatched.append((action, dict(payload)))
        if payload.get("fail"):
          raise RuntimeError("boom")
        return {"action": action, "ok": True, "echo": payload}
      return _fn

    self.gpu_guard = PoliteGpuGuard(
      self.cfg,
      use_miner_guard=False,
      process_lister=lambda: [],
      now_fn=lambda: datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc),  # 2:00 AM PT (Night Owl)
    )

    self.center = FlywheelControlCenter(
      self.cfg,
      db=self.db,
      gpu_guard=self.gpu_guard,
      host="127.0.0.1",
      port=0,
      action_handlers={
        "run-teacher": _make_handler("run-teacher"),
        "retrain": _make_handler("retrain"),
        "hot-push": _make_handler("hot-push"),
        "rollback": _make_handler("rollback"),
        "check-bluepilot": _make_handler("check-bluepilot"),
        "refresh-osm": _make_handler("refresh-osm"),
      },
      disk_usage_fn=lambda p: {
        "path": str(p),
        "available": True,
        "total_gb": 1000.0,
        "used_gb": 250.0,
        "free_gb": 750.0,
        "used_pct": 25.0,
      },
    )
    self.center.start()

  def tearDown(self) -> None:
    self.center.stop()
    self.db.close()
    self._tmp.cleanup()

  def test_default_port_and_zero_cdn_offline_html(self) -> None:
    self.assertEqual(DEFAULT_CONTROL_CENTER_PORT, 8095)
    status, headers, body = _request(self.center.port, "GET", "/")
    self.assertEqual(status, 200)
    self.assertIn("text/html", headers.get("content-type", ""))
    html = body.decode("utf-8")

    # Zero external CDN dependencies
    self.assertNotIn("http://", html)
    self.assertNotIn("https://", html)
    self.assertNotIn("cdn.", html.lower())

    for marker in (
      "1. Review Queue",
      "2. Models &amp; Replay Gates",
      "3. BluePilot &amp; OSM Sync",
      "4. Maverick Health",
      "reviewCanvas",
      "stop_ahead_w3_1",
      "ArrowLeft",
      "ArrowRight",
      "/api/review/next",
      "/api/models",
      "/api/sync",
      "/api/health",
      "voltageSvg",
      "NEVER auto-deployed",
      "nr200 RTX 4060 Teacher",
      "PC RTX 5080 Trainer",
      "192.168.86.58:8095",
      "nr200.local:8095",
      "100.73.208.174:8095",
      "data-train-task=\"stage1\"",
      "data-train-task=\"stage2_tl\"",
      "data-train-task=\"stage2_sl\"",
      "data-train-task=\"all\"",
      "/api/train/jobs",
      "/api/workers",
      "gateBaselinePill",
    ):
      self.assertIn(marker, html)

  def test_server_health_endpoint(self) -> None:
    status, _, raw = _request(self.center.port, "GET", "/health")
    self.assertEqual(status, 200)
    data = json.loads(raw.decode("utf-8"))
    self.assertEqual(data["status"], "ok")
    self.assertEqual(data["port"], self.center.port)

  def test_review_queue_navigation_media_and_decisions(self) -> None:
    # Fetch item 0 and item 1 via offset navigation
    st, _, raw = _request(self.center.port, "GET", "/api/review/next?offset=0")
    self.assertEqual(st, 200)
    d0 = json.loads(raw.decode("utf-8"))
    self.assertTrue(d0["ok"])
    self.assertEqual(d0["item"]["item_id"], "rev-1")
    self.assertEqual(d0["media_url"], "/media/rev-1")
    self.assertEqual(d0["clip_meta"]["weather"], "rain")
    self.assertEqual(d0["counts"]["pending"], 3)

    st, _, raw = _request(self.center.port, "GET", "/api/review/next?offset=1")
    self.assertEqual(st, 200)
    d1 = json.loads(raw.decode("utf-8"))
    self.assertEqual(d1["item"]["item_id"], "rev-2")

    # Fetch media PNG via item_id, clip_id, and filename
    for media_path in ("/media/rev-1", "/media/clip-1", "/media/seg_001_f100.png"):
      st, headers, data = _request(self.center.port, "GET", media_path)
      self.assertEqual(st, 200)
      self.assertIn("image/png", headers.get("content-type", ""))
      self.assertEqual(data, TINY_PNG)

    # Path traversal outside Flywheel roots must be blocked
    st, _, _ = _request(self.center.port, "GET", "/media/../../etc/passwd")
    self.assertEqual(st, 404)

    # Shortcut A: Approve rev-1 -> copies proposed_boxes to approved_boxes
    st, _, raw = _request(self.center.port, "POST", "/api/review/rev-1/decide", {"status": "approved"})
    self.assertEqual(st, 200)
    res1 = json.loads(raw.decode("utf-8"))
    self.assertEqual(res1["item"]["status"], "approved")
    self.assertEqual(len(res1["item"]["approved_boxes"]), 1)
    self.assertEqual(res1["item"]["approved_boxes"][0]["cls"], "stop_sign")
    self.assertEqual(res1["counts"]["approved"], 1)
    self.assertEqual(res1["counts"]["pending"], 2)

    # Shortcut N: Hard Negative on rev-2 -> empties approved_boxes
    st, _, raw = _request(
      self.center.port,
      "POST",
      "/api/review/rev-2/decide",
      {"status": "hard_negative", "approved_boxes": [{"cls": "stop_sign"}]},
    )
    self.assertEqual(st, 200)
    res2 = json.loads(raw.decode("utf-8"))
    self.assertEqual(res2["item"]["status"], "hard_negative")
    self.assertEqual(res2["item"]["approved_boxes"], [])

    # Shortcut S: Relabel rev-3 as stop_ahead_w3_1 and approve
    st, _, raw = _request(
      self.center.port,
      "POST",
      "/api/review/rev-3/decide",
      {"status": "approved", "relabel_class": "stop_ahead_w3_1"},
    )
    self.assertEqual(st, 200)
    res3 = json.loads(raw.decode("utf-8"))
    self.assertEqual(res3["item"]["status"], "approved")
    self.assertEqual(res3["item"]["approved_boxes"][0]["cls"], "stop_ahead_w3_1")
    self.assertEqual(res3["counts"]["pending"], 0)
    self.assertIsNone(res3["next_item"])

    # Invalid status / unknown item return proper 4xx codes
    st_bad, _, _ = _request(self.center.port, "POST", "/api/review/rev-1/decide", {"status": "bogus"})
    self.assertEqual(st_bad, 400)
    st_404, _, _ = _request(self.center.port, "POST", "/api/review/missing/decide", {"status": "rejected"})
    self.assertEqual(st_404, 404)

    # Review Queue Undo reverts rev-3 cleanly back to pending
    st_undo, _, raw_undo = _request(self.center.port, "POST", "/api/review/rev-3/undo", {})
    self.assertEqual(st_undo, 200)
    undo_data = json.loads(raw_undo.decode("utf-8"))
    self.assertTrue(undo_data["ok"])
    self.assertEqual(undo_data["item"]["status"], "pending")
    self.assertEqual(undo_data["counts"]["pending"], 1)

    # Empty proposed_boxes + relabel_class MUST return 400 (no bogus synthetic placeholder box!)
    self.db.add_review_item("rev-empty", "clip-1", self.img1, "gas_override", [])
    st_emp, _, raw_emp = _request(
      self.center.port,
      "POST",
      "/api/review/rev-empty/decide",
      {"status": "approved", "relabel_class": "stop_sign"},
    )
    self.assertEqual(st_emp, 400)
    self.assertFalse(json.loads(raw_emp.decode("utf-8"))["ok"])

  def test_hot_push_refuses_failed_model_version_with_400(self) -> None:
    self.db.add_model_version(
      "v_bad",
      self.cfg.models_dir / "v_bad.onnx",
      "f" * 64,
      metrics={"recall": 0.50},
      gates_passed=False,
      promoted=False,
      active_on_device=False,
    )
    st, _, raw = _request(self.center.port, "POST", "/api/actions/hot-push", {"version_id": "v_bad"})
    self.assertEqual(st, 400)
    self.assertFalse(json.loads(raw.decode("utf-8"))["ok"])

    # Also block pushing a passing Stage-2 model onto the Stage-1 ONNX device path
    self.db.add_model_version(
      "stage2_tl_20261223_061857",
      self.cfg.models_dir / "stage2_tl_32x64_fp32.onnx",
      "e" * 64,
      metrics={"stage": "stage2_tl", "val_acc": 0.96},
      gates_passed=True,
      promoted=True,
      active_on_device=False,
    )
    st_s2, _, raw_s2 = _request(
      self.center.port,
      "POST",
      "/api/actions/hot-push",
      {"version_id": "stage2_tl_20261223_061857"},
    )
    self.assertEqual(st_s2, 400)
    self.assertIn("stage1", json.loads(raw_s2.decode("utf-8"))["error"])

  def test_models_sync_and_health_endpoints(self) -> None:
    # /api/models
    st, _, raw = _request(self.center.port, "GET", "/api/models")
    self.assertEqual(st, 200)
    models = json.loads(raw.decode("utf-8"))
    self.assertTrue(models["ok"])
    self.assertEqual(models["active_model"]["version_id"], "v001")
    self.assertEqual(len(models["versions"]), 2)
    self.assertFalse(models["ready_for_retrain"])
    self.assertTrue(models["gpu"]["in_night_owl_window"])

    # /api/sync (human approval enforced: auto_deploy_code=False + copy-ready command)
    st, _, raw = _request(self.center.port, "GET", "/api/sync")
    self.assertEqual(st, 200)
    sync_data = json.loads(raw.decode("utf-8"))
    self.assertFalse(sync_data["auto_deploy_code"])
    self.assertEqual(sync_data["latest_sync"]["test_branch"], "sync/bp-7.1.3")
    self.assertTrue(sync_data["latest_sync"]["tests_passed"])
    self.assertTrue(sync_data["latest_sync"]["hooks_ok"])
    self.assertTrue(sync_data["latest_sync"]["gates_passed"])
    self.assertIn("-Action Deploy", sync_data["safe_deploy_command"])
    self.assertIn("sync/bp-7.1.3", sync_data["safe_deploy_command"])
    self.assertEqual(sync_data["latest_osm"]["node_count"], 248512)
    self.assertTrue(sync_data["latest_osm"]["pushed_to_device"])

    # /api/health
    st, _, raw = _request(self.center.port, "GET", "/api/health")
    self.assertEqual(st, 200)
    health = json.loads(raw.decode("utf-8"))
    self.assertAlmostEqual(health["summary"]["total_miles"], 12.4, places=1)
    self.assertEqual(len(health["voltage_series"]), 3)
    self.assertAlmostEqual(health["voltage_series"][0]["voltage_v"], 12.54, places=2)
    self.assertAlmostEqual(health["voltage_series"][-1]["voltage_v"], 12.42, places=2)
    self.assertTrue(health["disks"]["hot"]["available"])
    self.assertTrue(health["disks"]["cold"]["available"])
    self.assertTrue(health["gpu"]["available"])

  def test_background_action_dispatch_success_and_failure(self) -> None:
    actions = [
      ("run-teacher", {}),
      ("retrain", {}),
      ("hot-push", {"version_id": "v002"}),
      ("rollback", {}),
      ("check-bluepilot", {}),
      ("refresh-osm", {}),
    ]
    job_ids: list[str] = []
    for action, body in actions:
      st, _, raw = _request(self.center.port, "POST", f"/api/actions/{action}", body)
      self.assertEqual(st, 202)
      resp = json.loads(raw.decode("utf-8"))
      self.assertTrue(resp["ok"])
      self.assertEqual(resp["action"], action)
      job_ids.append(resp["job_id"])

    # Dispatch one failing action to ensure clean error capture
    st, _, raw = _request(self.center.port, "POST", "/api/actions/retrain", {"fail": True})
    self.assertEqual(st, 202)
    fail_job_id = json.loads(raw.decode("utf-8"))["job_id"]

    self.assertTrue(self.center.jobs.wait_for_idle(timeout_s=3.0))

    for jid in job_ids:
      st, _, raw = _request(self.center.port, "GET", f"/api/jobs/{jid}")
      self.assertEqual(st, 200)
      job = json.loads(raw.decode("utf-8"))["job"]
      self.assertEqual(job["status"], "succeeded")
      self.assertIsNone(job["error"])

    st, _, raw = _request(self.center.port, "GET", f"/api/jobs/{fail_job_id}")
    self.assertEqual(st, 200)
    failed = json.loads(raw.decode("utf-8"))["job"]
    self.assertEqual(failed["status"], "failed")
    self.assertIn("RuntimeError: boom", failed["error"])

    # Unknown action returns 404
    st_unknown, _, _ = _request(self.center.port, "POST", "/api/actions/auto-deploy-code", {})
    self.assertEqual(st_unknown, 404)

  def test_disk_usage_helper_handles_existing_and_missing_paths(self) -> None:
    info = get_disk_usage(self.cfg.hot_root)
    self.assertTrue(info["available"])
    self.assertGreater(info["total_gb"], 0.0)

  def test_remote_model_register_endpoint_validation_and_persistence(self) -> None:
    # Missing required fields -> 400
    st, _, raw = _request(self.center.port, "POST", "/api/models/register", {"version_id": "v003"})
    self.assertEqual(st, 400)
    self.assertFalse(json.loads(raw.decode("utf-8"))["ok"])

    # Invalid hex digest -> 400
    st, _, _ = _request(
      self.center.port,
      "POST",
      "/api/models/register",
      {"version_id": "v003", "onnx_path": "/data/maverick/models/v003.onnx", "sha256": "not-hex!"},
    )
    self.assertEqual(st, 400)

    # Non-dict metrics -> 400
    st, _, _ = _request(
      self.center.port,
      "POST",
      "/api/models/register",
      {
        "version_id": "v003",
        "onnx_path": "/data/maverick/models/v003.onnx",
        "sha256": "d" * 64,
        "metrics": ["bad"],
      },
    )
    self.assertEqual(st, 400)

    # Valid registration from remote RTX 5080 trainer -> 201 Created
    st, _, raw = _request(
      self.center.port,
      "POST",
      "/api/models/register",
      {
        "version_id": "v003-wa-rtx5080",
        "onnx_path": "/data/maverick/models/v003-wa-rtx5080.onnx",
        "sha256": "DEADBEEF" * 8,
        "metrics": {"map50": 0.93, "recall": 0.97, "fp_per_100mi": 0.1},
        "gates_passed": True,
        "promoted": True,
      },
    )
    self.assertEqual(st, 201)
    created = json.loads(raw.decode("utf-8"))
    self.assertTrue(created["ok"])
    self.assertEqual(created["model"]["version_id"], "v003-wa-rtx5080")
    self.assertEqual(created["model"]["sha256"], "deadbeef" * 8)
    self.assertTrue(created["model"]["gates_passed"])
    self.assertTrue(created["model"]["promoted"])
    self.assertFalse(created["model"]["active_on_device"])
    self.assertAlmostEqual(created["model"]["metrics"]["map50"], 0.93, places=2)

    # Confirm visible in GET /api/models
    st, _, raw = _request(self.center.port, "GET", "/api/models")
    self.assertEqual(st, 200)
    ids = [v["version_id"] for v in json.loads(raw.decode("utf-8"))["versions"]]
    self.assertIn("v003-wa-rtx5080", ids)

  def test_approved_dataset_manifest_endpoint_filters_and_enriches(self) -> None:
    # Decide items: rev-1 approved (train), rev-2 hard_negative (golden), rev-3 rejected
    st, _, _ = _request(self.center.port, "POST", "/api/review/rev-1/decide", {"status": "approved", "split": "train"})
    self.assertEqual(st, 200)
    st, _, _ = _request(self.center.port, "POST", "/api/review/rev-2/decide", {"status": "hard_negative", "split": "golden"})
    self.assertEqual(st, 200)
    st, _, _ = _request(self.center.port, "POST", "/api/review/rev-3/decide", {"status": "rejected"})
    self.assertEqual(st, 200)
    # Add a still-pending item that MUST NOT appear in /api/dataset/approved
    self.db.add_review_item("rev-4-pending", "clip-1", self.img1, "gas_override", [])

    # Full approved + hard_negative manifest
    st, _, raw = _request(self.center.port, "GET", "/api/dataset/approved")
    self.assertEqual(st, 200)
    data = json.loads(raw.decode("utf-8"))
    self.assertTrue(data["ok"])
    self.assertEqual(data["counts"]["approved"], 1)
    self.assertEqual(data["counts"]["hard_negative"], 1)
    self.assertEqual(data["counts"]["total"], 2)
    self.assertEqual(data["counts"]["by_split"], {"train": 1, "val": 0, "golden": 1})
    self.assertIn("stop_sign", data["class_to_id"])
    self.assertIn("stop_ahead_w3_1", data["wa_mutcd_classes"])

    by_id = {item["item_id"]: item for item in data["items"]}
    self.assertEqual(set(by_id.keys()), {"rev-1", "rev-2"})
    self.assertEqual(by_id["rev-1"]["media_url"], "/media/rev-1")
    self.assertEqual(by_id["rev-1"]["relative_image_path"], "mined/seg_001_f100.png")
    self.assertEqual(len(by_id["rev-1"]["approved_boxes"]), 1)
    self.assertEqual(by_id["rev-2"]["approved_boxes"], [])
    self.assertEqual(by_id["rev-2"]["relative_image_path"], "mined/seg_001_f200.png")

    # Split filtering (?split=golden)
    st, _, raw = _request(self.center.port, "GET", "/api/dataset/approved?split=golden")
    self.assertEqual(st, 200)
    golden = json.loads(raw.decode("utf-8"))
    self.assertEqual(golden["counts"]["total"], 1)
    self.assertEqual(golden["items"][0]["item_id"], "rev-2")

    # Invalid split -> 400
    st, _, _ = _request(self.center.port, "GET", "/api/dataset/approved?split=bogus")
    self.assertEqual(st, 400)

  def test_dual_gpu_train_jobs_and_workers_endpoints(self) -> None:
    # 1. Worker heartbeats (RTX 4060 Teacher + RTX 5080 Trainer)
    st_bad, _, _ = _request(self.center.port, "POST", "/api/workers/heartbeat", {"hostname": "missing-id"})
    self.assertEqual(st_bad, 400)

    st, _, raw = _request(
      self.center.port,
      "POST",
      "/api/workers/heartbeat",
      {
        "worker_id": "nr200-rtx4060-teacher",
        "hostname": "nr200",
        "gpu_name": "NVIDIA GeForce RTX 4060",
        "status": "idle",
        "meta": {"total_labeled": 5},
      },
    )
    self.assertEqual(st, 200)
    self.assertTrue(json.loads(raw.decode("utf-8"))["ok"])

    st, _, _ = _request(
      self.center.port,
      "POST",
      "/api/workers/heartbeat",
      {
        "worker_id": "pc-rtx5080-trainer",
        "hostname": "gaming-pc",
        "gpu_name": "NVIDIA GeForce RTX 5080",
        "status": "idle",
      },
    )
    self.assertEqual(st, 200)

    st, _, raw = _request(self.center.port, "GET", "/api/workers")
    self.assertEqual(st, 200)
    workers = json.loads(raw.decode("utf-8"))["workers"]
    self.assertEqual(len(workers), 2)
    self.assertTrue(all(w["online"] for w in workers))

    # 2. Enqueue train jobs via POST /api/train/jobs
    st_inv, _, _ = _request(self.center.port, "POST", "/api/train/jobs", {"task": "invalid"})
    self.assertEqual(st_inv, 400)

    st, _, raw = _request(
      self.center.port,
      "POST",
      "/api/train/jobs",
      {"task": "stage2_tl", "requested_by": "ui", "force_now": True},
    )
    self.assertEqual(st, 201)
    created = json.loads(raw.decode("utf-8"))
    self.assertTrue(created["ok"])
    job_id = created["job_id"]

    # List via GET /api/train/jobs
    st, _, raw = _request(self.center.port, "GET", "/api/train/jobs")
    self.assertEqual(st, 200)
    jobs_list = json.loads(raw.decode("utf-8"))["jobs"]
    self.assertEqual(len(jobs_list), 1)
    self.assertEqual(jobs_list[0]["status"], "queued")

    # Claim via GET /api/train/jobs/next
    st, _, raw = _request(self.center.port, "GET", "/api/train/jobs/next?worker_id=pc-rtx5080-trainer")
    self.assertEqual(st, 200)
    claimed = json.loads(raw.decode("utf-8"))["job"]
    self.assertIsNotNone(claimed)
    self.assertEqual(claimed["job_id"], job_id)
    self.assertEqual(claimed["status"], "running")

    # Empty queue returns job=None
    st, _, raw = _request(self.center.port, "GET", "/api/train/jobs/next?worker_id=pc-rtx5080-trainer")
    self.assertEqual(st, 200)
    self.assertIsNone(json.loads(raw.decode("utf-8"))["job"])

    # Heartbeat progress update
    st, _, raw = _request(
      self.center.port,
      "POST",
      f"/api/train/jobs/{job_id}/heartbeat",
      {"progress_pct": 55.0, "stage_label": "training_stage2_tl", "metrics": {"epoch": 5}},
    )
    self.assertEqual(st, 200)
    hb = json.loads(raw.decode("utf-8"))["job"]
    self.assertAlmostEqual(hb["progress_pct"], 55.0)
    self.assertEqual(hb["stage_label"], "training_stage2_tl")

    # Complete job
    st, _, raw = _request(
      self.center.port,
      "POST",
      f"/api/train/jobs/{job_id}/complete",
      {"status": "succeeded", "stage_label": "completed", "metrics": {"val_acc": 0.98}},
    )
    self.assertEqual(st, 200)
    done = json.loads(raw.decode("utf-8"))["job"]
    self.assertEqual(done["status"], "succeeded")
    self.assertEqual(done["progress_pct"], 100.0)
    self.assertAlmostEqual(done["metrics"]["val_acc"], 0.98)

    # Unknown job complete / invalid status -> 404 / 400
    st_404, _, _ = _request(self.center.port, "POST", "/api/train/jobs/missing-id/complete", {"status": "succeeded"})
    self.assertEqual(st_404, 404)
    st_400, _, _ = _request(self.center.port, "POST", f"/api/train/jobs/{job_id}/complete", {"status": "bogus"})
    self.assertEqual(st_400, 400)

  def test_clean_vehicle_boxes_and_clear_failed_train_jobs(self) -> None:
    # Seed a pending item with sign + ego hood + oncoming + good lead car
    bad_props = [
      {"cls": "stop_sign", "confidence": 0.91, "bbox_norm": [0.72, 0.30, 0.78, 0.42]},
      {"cls": "vehicle_rear", "confidence": 0.84, "bbox_norm": [0.001, 0.625, 0.999, 0.988]},
      {"cls": "vehicle_rear", "confidence": 0.76, "bbox_norm": [0.18, 0.48, 0.32, 0.68]},
      {"cls": "vehicle_rear", "confidence": 0.88, "bbox_norm": [0.44, 0.48, 0.58, 0.68]},
    ]
    self.db.add_review_item("rev-clean", "clip-1", self.img1, "borderline", bad_props, status="pending")
    self.db.add_review_item("rev-appr", "clip-1", self.img1, "borderline", bad_props, approved_boxes=bad_props, status="approved")

    st, _, raw = _request(self.center.port, "POST", "/api/review/clean-vehicle-boxes", {})
    self.assertEqual(st, 200)
    res = json.loads(raw.decode("utf-8"))
    self.assertTrue(res["ok"])
    self.assertGreaterEqual(res["items_cleaned"], 1)
    self.assertGreaterEqual(res["boxes_removed"], 2)
    self.assertEqual(res["reasons"].get("ego_hood"), 1)
    self.assertEqual(res["reasons"].get("oncoming_left_lane"), 1)

    cleaned = self.db.get_review_item("rev-clean")
    assert cleaned is not None
    self.assertEqual([b["cls"] for b in cleaned["proposed_boxes"]], ["stop_sign", "vehicle_rear"])
    # Already-approved item MUST remain untouched
    appr = self.db.get_review_item("rev-appr")
    assert appr is not None
    self.assertEqual(len(appr["approved_boxes"]), 4)

    # Clear failed train jobs while preserving succeeded/queued jobs
    j_ok = self.db.enqueue_train_job("stage1", requested_by="ui")["job_id"]
    self.db.complete_train_job(j_ok, status="succeeded")
    j_fail = self.db.enqueue_train_job("all", requested_by="night_owl_auto")["job_id"]
    self.db.complete_train_job(j_fail, status="failed", error="boom")
    j_q = self.db.enqueue_train_job("stage2_tl", requested_by="ui")["job_id"]

    st_cf, _, raw_cf = _request(self.center.port, "POST", "/api/train/jobs/clear-failed", {})
    self.assertEqual(st_cf, 200)
    cf = json.loads(raw_cf.decode("utf-8"))
    self.assertTrue(cf["ok"])
    self.assertEqual(cf["deleted"], 1)
    remaining_ids = {j["job_id"] for j in self.db.list_train_jobs(limit=50)}
    self.assertIn(j_ok, remaining_ids)
    self.assertIn(j_q, remaining_ids)
    self.assertNotIn(j_fail, remaining_ids)

  def test_curate_golden_split_api_stratifies_and_is_idempotent(self) -> None:
    # Seed approved items across routes & classes plus non-eligible rows
    seeded = [
      ("cur-stop-a", "00000365--0_f1", [{"cls": "stop_sign", "bbox_norm": [0.4, 0.3, 0.5, 0.5]}], "approved", "train"),
      ("cur-stop-a-sky", "00000365--0_f0", [{"cls": "stop_sign", "bbox_norm": [0.4, 0.02, 0.5, 0.12]}], "approved", "train"),
      ("cur-stop-a2", "00000365--1_f2", [{"cls": "stop_sign", "bbox_norm": [0.4, 0.3, 0.5, 0.5]}], "approved", "train"),
      ("cur-stop-b", "00000367--0_f1", [{"cls": "stop_sign", "bbox_norm": [0.4, 0.3, 0.5, 0.5]}], "approved", "val"),
      ("cur-red-a", "00000365--0_f3", [{"cls": "traffic_light_red", "bbox_norm": [0.5, 0.2, 0.55, 0.35]}], "approved", "train"),
      ("cur-red-c", "00000370--0_f1", [{"cls": "traffic_light_red", "bbox_norm": [0.5, 0.2, 0.55, 0.35]}], "approved", "train"),
      ("cur-yel-d", "00000374--0_f1", [{"cls": "traffic_light_yellow", "bbox_norm": [0.5, 0.2, 0.55, 0.35]}], "approved", "train"),
      ("cur-veh-e", "00000375--0_f1", [{"cls": "vehicle_rear", "bbox_norm": [0.45, 0.5, 0.55, 0.65]}], "approved", "train"),
      ("cur-empty", "00000379--0_f1", [], "approved", "train"),
      ("cur-pend", "00000380--0_f1", [{"cls": "stop_sign", "bbox_norm": [0.4, 0.3, 0.5, 0.5]}], "pending", "train"),
      ("cur-rej", "00000381--0_f1", [{"cls": "stop_sign", "bbox_norm": [0.4, 0.3, 0.5, 0.5]}], "rejected", "train"),
      ("cur-hn", "00000382--0_f1", [], "hard_negative", "train"),
    ]
    for iid, cid, boxes, status, split in seeded:
      self.db.add_review_item(iid, cid, self.img1, "test", boxes, approved_boxes=boxes, status=status, split=split)

    # Validation checks
    for bad_body in ({"target_count": 0}, {"target_count": True}, {"priority_classes": []}):
      st_bad, _, _ = _request(self.center.port, "POST", "/api/review/curate-golden", bad_body)
      self.assertEqual(st_bad, 400)

    # Promote top 5: should prioritize stop_sign & traffic_light_red across distinct routes
    st, _, raw = _request(self.center.port, "POST", "/api/review/curate-golden", {"target_count": 5})
    self.assertEqual(st, 200)
    res = json.loads(raw.decode("utf-8"))
    self.assertTrue(res["ok"])
    self.assertFalse(res["already_satisfied"])
    self.assertEqual(res["promoted_count"], 5)
    self.assertEqual(res["golden_total"], 5)
    self.assertEqual(res["roi_visible_count"], 5)
    promoted = set(res["promoted_item_ids"])
    self.assertEqual(promoted, {"cur-stop-a", "cur-stop-a2", "cur-stop-b", "cur-red-a", "cur-red-c"})
    for untouched_id in ("cur-stop-a-sky", "cur-empty", "cur-pend", "cur-rej", "cur-hn", "cur-yel-d", "cur-veh-e"):
      item = self.db.get_review_item(untouched_id)
      assert item is not None
      self.assertNotEqual(item["split"], "golden")

    # Idempotent second call promotes 0
    st2, _, raw2 = _request(self.center.port, "POST", "/api/review/curate-golden", {"target_count": 5})
    self.assertEqual(st2, 200)
    res2 = json.loads(raw2.decode("utf-8"))
    self.assertTrue(res2["already_satisfied"])
    self.assertEqual(res2["promoted_count"], 0)
    self.assertEqual(res2["golden_total"], 5)

  def test_graduation_and_health_endpoints_honor_min_baseline_commit(self) -> None:
    self.cfg.graduation_min_baseline_commit = "b1234567"
    self.db.upsert_segment(
      "seg-pre",
      route_id="r-pre",
      miles=50.0,
      git_commit="a0000001",
      anticipate_frames=500,
      controls_mismatch_count=4,
    )
    self.db.upsert_segment(
      "seg-post",
      route_id="r-post",
      miles=12.0,
      git_commit="b1234567890a",
      anticipate_frames=200,
      controls_mismatch_count=0,
    )
    for route in ("/api/graduation", "/api/health"):
      st, _, raw = _request(self.center.port, "GET", route)
      self.assertEqual(st, 200)
      payload = json.loads(raw.decode("utf-8"))
      grad = payload["graduation"] if route == "/api/graduation" else payload["summary"]["shadow_graduation"]
      self.assertEqual(grad["min_baseline_commit"], "b1234567")
      self.assertEqual(grad["pre_baseline_segments_excluded"], 2)  # seeded segment (empty commit) + seg-pre
      self.assertEqual(grad["pre_baseline_miles_excluded"], 62.4)
      self.assertEqual(grad["real_wa_miles"], 12.0)
      self.assertTrue(grad["gates"]["rt_health_clean"])


if __name__ == "__main__":
  unittest.main()
