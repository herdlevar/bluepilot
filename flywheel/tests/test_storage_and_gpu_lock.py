"""Unit tests for flywheel.config, flywheel.storage, and flywheel.gpu_lock."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from flywheel.config import (
  DEFAULT_COLD_ROUTES_ROOT,
  DEFAULT_GPU_LOCK_FILE,
  DEFAULT_HOT_ROOT,
  DEFAULT_MINER_GUARD_DIR,
  DEFAULT_NR200_MDNS_URL,
  DEFAULT_NR200_MESHNET_URL,
  DEFAULT_NR200_URL,
  DEFAULT_WA_MUTCD_CLASSES,
  FlywheelConfig,
)
from flywheel.gpu_lock import (
  GpuBusyError,
  NightOwlWindowError,
  PoliteGpuGuard,
  is_in_night_owl_window,
  pid_is_alive,
)
from flywheel.storage import FlywheelDB, ensure_directories

try:
  PT = ZoneInfo("America/Los_Angeles")
except (ZoneInfoNotFoundError, KeyError, OSError):
  PT = timezone(timedelta(hours=-8))


class FakeMinerGuard:
  def __init__(self, running: bool = True):
    self.running = running
    self.pause_calls = 0
    self.resume_calls = 0

  def pause_miner(self) -> dict:
    self.pause_calls += 1
    if not self.running:
      return {"action": "noop"}
    self.running = False
    return {"action": "paused", "was_doomsday_app": True}

  def resume_miner(self) -> dict:
    self.resume_calls += 1
    self.running = True
    return {"action": "resumed", "launched": ["Doomsday.exe --hidden"]}

  def get_miner_status(self) -> dict:
    return {
      "doomsday_app_running": self.running,
      "sentinel_running": self.running,
      "paused_state_saved": not self.running,
    }


class TestFlywheelConfig(unittest.TestCase):
  def test_defaults_and_derived_paths(self):
    cfg = FlywheelConfig()
    self.assertEqual(cfg.hot_root, DEFAULT_HOT_ROOT)
    self.assertEqual(cfg.hot_root, Path(r"Y:\MaverickPilot"))
    self.assertEqual(cfg.cold_routes_root, DEFAULT_COLD_ROUTES_ROOT)
    self.assertEqual(cfg.cold_routes_root, Path(r"Z:\MaverickPilot\routes"))
    self.assertEqual(cfg.nr200_url, DEFAULT_NR200_URL)
    self.assertEqual(cfg.nr200_url, "http://192.168.86.58:8095")
    self.assertEqual(cfg.nr200_mdns_url, DEFAULT_NR200_MDNS_URL)
    self.assertEqual(cfg.nr200_meshnet_url, DEFAULT_NR200_MESHNET_URL)
    self.assertEqual(cfg.comma_ip, "192.168.86.128")
    self.assertEqual(cfg.comma_user, "comma")
    self.assertEqual(cfg.control_center_port, 8095)
    self.assertAlmostEqual(cfg.min_pull_voltage_v, 11.95)
    self.assertAlmostEqual(cfg.min_push_voltage_v, 12.00)
    self.assertEqual(cfg.rtx5080_worker_poll_s, 60)
    self.assertEqual(cfg.night_owl_start_hour, 0)
    self.assertEqual(cfg.night_owl_start_minute, 30)
    self.assertEqual(cfg.night_owl_end_hour, 6)
    self.assertEqual(cfg.night_owl_end_minute, 30)
    self.assertEqual(cfg.gpu_lock_file, DEFAULT_GPU_LOCK_FILE)
    self.assertEqual(cfg.miner_guard_dir, DEFAULT_MINER_GUARD_DIR)
    self.assertEqual(cfg.wa_mutcd_classes, DEFAULT_WA_MUTCD_CLASSES)
    self.assertEqual(len(cfg.wa_mutcd_classes), 8)
    self.assertEqual(cfg.class_to_id["stop_sign"], 0)
    self.assertEqual(cfg.class_to_id["stop_ahead_w3_1"], 1)
    self.assertEqual(cfg.db_path, DEFAULT_HOT_ROOT / "flywheel.sqlite")
    self.assertEqual(cfg.pending_archive_dir, DEFAULT_HOT_ROOT / "routes_pending_archive")
    self.assertEqual(cfg.device_model_path, "/data/media/0/models/yolo11n_192x384_fp32.onnx")
    self.assertEqual(cfg.device_osm_path, "/data/media/0/osm/maverick_stops.sqlite")
    self.assertEqual(cfg.comma_target, "comma@192.168.86.128")
    # JSON serializable
    encoded = json.dumps(cfg.to_dict())
    self.assertIn("192.168.86.128", encoded)
    self.assertIn("192.168.86.58:8095", encoded)

  def test_from_env_and_ensure_directories_tmpdir_only(self):
    with tempfile.TemporaryDirectory() as tmp:
      hot = Path(tmp) / "hot"
      cold = Path(tmp) / "cold"
      lock = Path(tmp) / "gpu_work.lock"
      env = {
        "MAVERICK_FLYWHEEL_HOT_ROOT": str(hot),
        "MAVERICK_FLYWHEEL_COLD_ROOT": str(cold),
        "MAVERICK_NR200_URL": "http://100.73.208.174:8095/",
        "MAVERICK_COMMA_IP": "10.0.0.50",
        "MAVERICK_FLYWHEEL_PORT": "8099",
        "MAVERICK_GPU_LOCK_FILE": str(lock),
      }
      with mock.patch.dict(os.environ, env, clear=False):
        cfg = FlywheelConfig.from_env()
      self.assertEqual(cfg.hot_root, hot)
      self.assertEqual(cfg.cold_routes_root, cold)
      self.assertEqual(cfg.nr200_url, "http://100.73.208.174:8095")
      self.assertEqual(cfg.comma_ip, "10.0.0.50")
      self.assertEqual(cfg.control_center_port, 8099)
      self.assertEqual(cfg.gpu_lock_file, lock)

      dirs = ensure_directories(cfg, include_cold=False)
      self.assertNotIn("cold_routes", dirs)
      self.assertFalse(cold.exists())
      self.assertTrue(cfg.inbox_dir.is_dir())
      self.assertTrue(cfg.golden_dir.is_dir())

      dirs_all = ensure_directories(cfg, include_cold=True)
      self.assertIn("cold_routes", dirs_all)
      self.assertTrue(cold.is_dir())


class TestFlywheelDB(unittest.TestCase):
  def setUp(self):
    self._tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self._tmp.cleanup)
    self.cfg = FlywheelConfig(
      hot_root=Path(self._tmp.name) / "hot",
      cold_routes_root=Path(self._tmp.name) / "cold",
      gpu_lock_file=Path(self._tmp.name) / "gpu_work.lock",
    )
    ensure_directories(self.cfg)

  def test_wal_mode_schema_and_context_manager_cleanup(self):
    with FlywheelDB(self.cfg.db_path) as db:
      mode = db.query("PRAGMA journal_mode;")[0]
      self.assertEqual(next(iter(mode.values())).lower(), "wal")

      tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
      expected = {
        "segments",
        "voltage_log",
        "mined_clips",
        "review_items",
        "model_versions",
        "sync_runs",
        "osm_runs",
        "train_jobs",
        "workers",
      }
      self.assertTrue(expected.issubset(tables))
      self.assertFalse(db.closed)
    self.assertTrue(db.closed)
    # Idempotent close
    db.close()

  def test_segments_and_voltage_log_crud(self):
    with FlywheelDB(self.cfg.db_path) as db:
      seg = db.upsert_segment(
        "00000010--abcd--0",
        route_id="00000010--abcd",
        status="pulled",
        hard_case_count=0,
        miles=0.85,
        voltage_mv=12620,
      )
      self.assertEqual(seg["segment_id"], "00000010--abcd--0")
      self.assertTrue(db.has_segment("00000010--abcd--0"))
      self.assertFalse(db.has_segment("missing"))
      self.assertEqual(db.get_synced_segment_ids(), {"00000010--abcd--0"})

      self.assertTrue(
        db.update_segment(
          "00000010--abcd--0",
          status="archived",
          hard_case_count=2,
          archived_path=str(self.cfg.cold_routes_root / "00000010--abcd--0"),
          pruned=True,
        )
      )
      updated = db.get_segment("00000010--abcd--0")
      self.assertEqual(updated["status"], "archived")
      self.assertEqual(updated["hard_case_count"], 2)
      self.assertTrue(updated["pruned"])
      self.assertEqual(len(db.list_segments(status="archived")), 1)
      self.assertEqual(len(db.list_segments(status="pulled")), 0)

      db.log_voltage(12580, current_ma=-240, ignition=False, on_home_wifi=True, ts="2026-12-20T10:00:00+00:00")
      db.log_voltage(12640, current_ma=-190, ignition=False, on_home_wifi=True, ts="2026-12-20T10:05:00+00:00")
      latest = db.get_latest_voltage()
      self.assertIsNotNone(latest)
      self.assertEqual(latest["voltage_mv"], 12640)
      self.assertAlmostEqual(latest["voltage_v"], 12.64)
      self.assertEqual(len(db.list_voltage_log(ascending=True)), 2)
      self.assertEqual(db.list_voltage_log(ascending=True)[0]["voltage_mv"], 12580)

  def test_mined_clips_and_review_workflow(self):
    with FlywheelDB(self.cfg.db_path) as db:
      clip1 = db.add_mined_clip(
        "clip_001",
        "00000010--abcd--0",
        120,
        "osm_hit_vision_miss",
        self.cfg.mined_dir / "clip_001.png",
        {"d_map_m": 65.2, "v_ego_mps": 15.0},
      )
      self.assertEqual(clip1["clip_meta"]["d_map_m"], 65.2)
      db.add_mined_clip(
        "clip_002",
        "00000010--abcd--0",
        240,
        "borderline_or_hard_negative",
        self.cfg.mined_dir / "clip_002.png",
        {"conf": 0.28},
      )
      self.assertEqual(len(db.list_mined_clips(unqueued_only=True)), 2)

      boxes = [{"cls": "stop_sign", "conf": 0.91, "xyxy": [100, 50, 150, 100]}]
      item1 = db.add_review_item(
        "rev_001",
        "clip_001",
        self.cfg.mined_dir / "clip_001.png",
        "osm_hit_vision_miss",
        proposed_boxes=boxes,
      )
      self.assertEqual(item1["status"], "pending")
      self.assertEqual(len(db.list_mined_clips(unqueued_only=True)), 1)

      db.add_review_item(
        "rev_002",
        "clip_002",
        self.cfg.mined_dir / "clip_002.png",
        "borderline_or_hard_negative",
        proposed_boxes=[{"cls": "traffic_light_red", "conf": 0.31, "xyxy": [10, 10, 20, 20]}],
      )

      nxt = db.get_next_pending_review()
      self.assertEqual(nxt["item_id"], "rev_001")

      # Approve without explicit approved_boxes -> copies proposed_boxes
      dec1 = db.decide_review_item("rev_001", "approved", split="golden")
      self.assertEqual(dec1["status"], "approved")
      self.assertEqual(dec1["split"], "golden")
      self.assertEqual(dec1["approved_boxes"], boxes)
      self.assertIsNotNone(dec1["reviewed_at"])

      # Hard negative -> automatically forces empty approved_boxes []
      dec2 = db.decide_review_item("rev_002", "hard_negative")
      self.assertEqual(dec2["status"], "hard_negative")
      self.assertEqual(dec2["approved_boxes"], [])

      self.assertIsNone(db.get_next_pending_review())
      counts = db.count_review_items()
      self.assertEqual(counts["approved"], 1)
      self.assertEqual(counts["hard_negative"], 1)
      self.assertEqual(counts["pending"], 0)
      self.assertEqual(counts["total"], 2)

      with self.assertRaises(ValueError):
        db.decide_review_item("rev_001", "bogus_status")
      with self.assertRaises(ValueError):
        db.add_review_item("rev_bad", "clip_001", "x.png", "r", split="invalid_split")

  def test_model_versions_sync_osm_and_health_summary(self):
    with FlywheelDB(self.cfg.db_path) as db:
      db.add_model_version(
        "v001",
        self.cfg.models_dir / "v001.onnx",
        "aaa111",
        metrics={"map50": 0.82, "fp_per_100mi": 0.0},
        gates_passed=True,
        promoted=True,
        active_on_device=True,
        created_at="2026-12-19T02:00:00+00:00",
      )
      db.add_model_version(
        "v002",
        self.cfg.models_dir / "v002.onnx",
        "bbb222",
        metrics={"map50": 0.89, "fp_per_100mi": 0.0},
        gates_passed=True,
        promoted=False,
        active_on_device=False,
        created_at="2026-12-20T02:00:00+00:00",
      )
      self.assertEqual(db.get_active_model_version()["version_id"], "v001")
      self.assertTrue(db.set_active_model_version("v002"))
      self.assertEqual(db.get_active_model_version()["version_id"], "v002")
      self.assertFalse(db.get_model_version("v001")["active_on_device"])
      self.assertTrue(db.get_model_version("v002")["promoted"])
      self.assertFalse(db.set_active_model_version("nonexistent"))

      db.add_sync_run(
        "sync_001",
        "origin/bp-current",
        "deadbeef1234",
        "sync/bp-7.3",
        tests_passed=True,
        hooks_ok=True,
        gates_passed=True,
        summary={"tests": 123},
        status="ready_for_review",
      )
      self.assertEqual(db.get_latest_sync_run()["test_branch"], "sync/bp-7.3")
      self.assertTrue(db.get_latest_sync_run()["tests_passed"])

      db.add_osm_run(
        "osm_001",
        245000,
        11.4,
        self.cfg.osm_dir / "wa.sqlite",
        "ccc333",
        pushed_to_device=True,
        status="pushed",
      )
      self.assertEqual(db.get_latest_osm_run()["node_count"], 245000)
      self.assertTrue(db.get_latest_osm_run()["pushed_to_device"])

      summary = db.get_health_summary()
      self.assertEqual(summary["active_model"]["version_id"], "v002")
      self.assertEqual(summary["latest_sync_run"]["run_id"], "sync_001")
      self.assertEqual(summary["latest_osm_run"]["run_id"], "osm_001")

  def test_train_jobs_and_workers_crud(self):
    with FlywheelDB(self.cfg.db_path) as db:
      # Validation rejects bogus tasks
      with self.assertRaises(ValueError):
        db.enqueue_train_job("bogus_task")

      j1 = db.enqueue_train_job("stage1", requested_by="night_owl", force_now=False, created_at="2026-12-20T01:00:00+00:00")
      j2 = db.enqueue_train_job("stage2_tl", requested_by="ui", force_now=True, created_at="2026-12-20T01:05:00+00:00")
      self.assertEqual(j1["status"], "queued")
      self.assertFalse(j1["force_now"])
      self.assertTrue(j2["force_now"])
      self.assertEqual(len(db.list_train_jobs(status="queued")), 2)

      # force_now job is prioritized ahead of normal queued job
      claimed1 = db.claim_next_train_job("pc-rtx5080-trainer")
      assert claimed1 is not None
      self.assertEqual(claimed1["job_id"], j2["job_id"])
      self.assertEqual(claimed1["status"], "running")
      self.assertEqual(claimed1["worker_id"], "pc-rtx5080-trainer")

      prog = db.update_train_job_progress(
        j2["job_id"],
        progress_pct=62.5,
        stage_label="training_stage2_tl",
        metrics={"epoch": 6},
      )
      assert prog is not None
      self.assertAlmostEqual(prog["progress_pct"], 62.5)
      self.assertEqual(prog["stage_label"], "training_stage2_tl")
      self.assertEqual(prog["metrics"]["epoch"], 6)

      done = db.complete_train_job(j2["job_id"], status="succeeded", metrics={"val_acc": 0.97})
      assert done is not None
      self.assertEqual(done["status"], "succeeded")
      self.assertEqual(done["progress_pct"], 100.0)
      self.assertEqual(done["metrics"]["val_acc"], 0.97)
      self.assertIsNotNone(done["finished_at"])

      # Claim second job and fail it
      claimed2 = db.claim_next_train_job("pc-rtx5080-trainer")
      assert claimed2 is not None
      self.assertEqual(claimed2["job_id"], j1["job_id"])
      failed = db.complete_train_job(j1["job_id"], status="failed", error="cuda_oom")
      assert failed is not None
      self.assertEqual(failed["status"], "failed")
      self.assertEqual(failed["error"], "cuda_oom")

      # No remaining queued jobs
      self.assertIsNone(db.claim_next_train_job("pc-rtx5080-trainer"))

      with self.assertRaises(ValueError):
        db.complete_train_job(j1["job_id"], status="running")

      # Worker heartbeats
      w4060 = db.upsert_worker_heartbeat(
        "nr200-rtx4060-teacher",
        hostname="nr200",
        gpu_name="NVIDIA GeForce RTX 4060",
        status="idle",
        meta={"total_labeled": 12},
      )
      w5080 = db.upsert_worker_heartbeat(
        "pc-rtx5080-trainer",
        hostname="gaming-pc",
        gpu_name="NVIDIA GeForce RTX 5080",
        status="training",
        current_job_id=j2["job_id"],
        meta={"progress_pct": 62.5},
      )
      self.assertEqual(w4060["worker_id"], "nr200-rtx4060-teacher")
      self.assertEqual(w5080["current_job_id"], j2["job_id"])
      workers = db.list_workers()
      self.assertEqual(len(workers), 2)
      self.assertEqual({w["worker_id"] for w in workers}, {"nr200-rtx4060-teacher", "pc-rtx5080-trainer"})


class TestPoliteGpuGuard(unittest.TestCase):
  def setUp(self):
    self._tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self._tmp.cleanup)
    self.lock_file = Path(self._tmp.name) / "gpu_work.lock"
    self.cfg = FlywheelConfig(
      hot_root=Path(self._tmp.name) / "hot",
      cold_routes_root=Path(self._tmp.name) / "cold",
      gpu_lock_file=self.lock_file,
    )

  def _make_guard(
    self,
    *,
    hour_pt: int = 2,
    minute_pt: int = 30,
    processes: list[str] | None = None,
    pid_alive_map: dict[int, bool] | None = None,
    miner_guard=None,
    miner_guard_dir: Path | None = None,
  ) -> PoliteGpuGuard:
    fake_now = datetime(2026, 12, 20, hour_pt, minute_pt, 0, tzinfo=PT)
    procs = list(processes or [])
    alive_map = dict(pid_alive_map or {})
    return PoliteGpuGuard(
      self.cfg,
      lock_file=self.lock_file,
      miner_guard_dir=miner_guard_dir,
      miner_guard=miner_guard,
      use_miner_guard=None if miner_guard is not None or miner_guard_dir is not None else False,
      process_lister=lambda: procs,
      pid_alive_fn=lambda pid: alive_map.get(pid, pid == os.getpid()),
      now_fn=lambda: fake_now,
      sleep_fn=lambda _s: None,
    )

  def test_night_owl_window_boundaries_and_force_manual(self):
    self.assertTrue(is_in_night_owl_window(datetime(2026, 12, 20, 1, 0, tzinfo=PT)))
    self.assertTrue(is_in_night_owl_window(datetime(2026, 12, 20, 5, 59, tzinfo=PT)))
    self.assertFalse(is_in_night_owl_window(datetime(2026, 12, 20, 0, 59, tzinfo=PT)))
    self.assertFalse(is_in_night_owl_window(datetime(2026, 12, 20, 6, 0, tzinfo=PT)))
    self.assertFalse(is_in_night_owl_window(datetime(2026, 12, 20, 14, 0, tzinfo=PT)))

    # Daytime blocked unless force_manual=True
    guard = self._make_guard(hour_pt=14, minute_pt=0)
    can, reason = guard.can_run(force_manual=False)
    self.assertFalse(can)
    self.assertIn("outside_night_owl_window", reason)
    with self.assertRaises(NightOwlWindowError):
      with guard.acquire("maverick_teacher"):
        pass

    # force_manual=True bypasses Night Owl window
    can_manual, reason_manual = guard.can_run(force_manual=True)
    self.assertTrue(can_manual)
    self.assertEqual(reason_manual, "ok")
    with guard.acquire("maverick_teacher_manual", force_manual=True) as info:
      self.assertTrue(info["acquired"])
      self.assertTrue(info["force_manual"])
      self.assertTrue(self.lock_file.exists())
    self.assertFalse(self.lock_file.exists())

  def test_lock_schema_matches_wow_shorts_pipeline_and_releases_on_error(self):
    fake_miner = FakeMinerGuard(running=True)
    guard = self._make_guard(hour_pt=2, miner_guard=fake_miner)

    with self.assertRaises(RuntimeError):
      with guard.acquire("maverick_student_train") as info:
        self.assertTrue(info["acquired"])
        self.assertTrue(info["miner_paused"])
        self.assertEqual(fake_miner.pause_calls, 1)
        self.assertEqual(fake_miner.resume_calls, 0)

        raw = json.loads(self.lock_file.read_text(encoding="utf-8"))
        self.assertEqual(set(raw.keys()), {"pid", "started_at", "job"})
        self.assertEqual(raw["pid"], os.getpid())
        self.assertIsInstance(raw["started_at"], float)
        self.assertEqual(raw["job"], "maverick_student_train")
        raise RuntimeError("boom inside gpu work")

    # Lock removed and Doomsday miner ALWAYS resumed on exception
    self.assertFalse(self.lock_file.exists())
    self.assertEqual(fake_miner.resume_calls, 1)
    self.assertTrue(fake_miner.running)

  def test_backs_off_on_wow_and_ffmpeg_processes(self):
    for proc in ("Wow.exe", "FFMPEG.EXE"):
      with self.subTest(proc=proc):
        guard = self._make_guard(hour_pt=3, processes=["explorer.exe", proc])
        self.assertEqual(guard.detect_blocking_processes(), [proc])
        can, reason = guard.can_run(force_manual=True)
        self.assertFalse(can)
        self.assertIn("blocking_process:", reason)
        with self.assertRaises(GpuBusyError):
          with guard.acquire("maverick_teacher", force_manual=True):
            pass
        self.assertFalse(self.lock_file.exists())

  def test_live_other_lock_blocks_and_stale_lock_recovers(self):
    # Live lock from another PID -> must back off and NEVER delete their lock!
    other_pid = os.getpid() + 50000
    self.lock_file.write_text(
      json.dumps({"pid": other_pid, "started_at": 1700000000.0, "job": "wow_short_render"}),
      encoding="utf-8",
    )
    guard_live = self._make_guard(hour_pt=2, pid_alive_map={other_pid: True})
    status_live = guard_live.get_gpu_status()
    self.assertFalse(status_live["available"])
    self.assertTrue(status_live["lock_active"])
    self.assertFalse(status_live["lock_stale"])
    self.assertEqual(status_live["lock_holder"]["job"], "wow_short_render")

    with self.assertRaises(GpuBusyError):
      with guard_live.acquire("maverick_teacher", force_manual=True):
        pass
    self.assertTrue(self.lock_file.exists())

    # Same lock, now PID is dead (stale) -> clears and acquires cleanly
    guard_stale = self._make_guard(hour_pt=2, pid_alive_map={other_pid: False})
    status_stale = guard_stale.get_gpu_status()
    self.assertTrue(status_stale["available"])
    self.assertTrue(status_stale["lock_stale"])
    with guard_stale.acquire("maverick_teacher") as info:
      self.assertTrue(info["acquired"])
      holder = json.loads(self.lock_file.read_text(encoding="utf-8"))
      self.assertEqual(holder["pid"], os.getpid())
      self.assertEqual(holder["job"], "maverick_teacher")
    self.assertFalse(self.lock_file.exists())

  def test_reentrant_acquire_and_dynamic_miner_guard_loading(self):
    scripts_dir = Path(self._tmp.name) / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "miner_guard.py").write_text(
      "PAUSED = 0\n"
      "RESUMED = 0\n"
      "def pause_miner():\n"
      "  global PAUSED\n"
      "  PAUSED += 1\n"
      "  return {'action': 'paused'}\n"
      "def resume_miner():\n"
      "  global RESUMED\n"
      "  RESUMED += 1\n"
      "  return {'action': 'resumed'}\n"
      "def get_miner_status():\n"
      "  return {'doomsday_app_running': PAUSED == RESUMED}\n",
      encoding="utf-8",
    )
    guard = self._make_guard(hour_pt=2, miner_guard_dir=scripts_dir)
    status = guard.get_gpu_status()
    self.assertTrue(status["miner_guard_available"])
    self.assertTrue(status["can_auto_run_now"])
    self.assertEqual(status["night_owl_window_pt"], "00:00-06:00 PT")
    self.assertIsNotNone(status["miner_status"])

    with guard.acquire("outer_job") as outer:
      self.assertFalse(outer["reentrant"])
      with guard.acquire("inner_job") as inner:
        self.assertTrue(inner["reentrant"])
        self.assertTrue(self.lock_file.exists())
      # Outer still holds lock
      self.assertTrue(self.lock_file.exists())
    self.assertFalse(self.lock_file.exists())
    self.assertEqual(guard._miner_guard.PAUSED, 1)
    self.assertEqual(guard._miner_guard.RESUMED, 1)

  def test_safety_guard_skips_host_miner_guard_for_temp_lock(self):
    # Temp lock file with default host miner_guard_dir must NOT load real Doomsday miner_guard
    guard = PoliteGpuGuard(self.cfg, process_lister=lambda: [])
    self.assertFalse(guard.get_gpu_status()["miner_guard_available"])
    self.assertTrue(pid_is_alive(os.getpid()))
    self.assertFalse(pid_is_alive(-1))


if __name__ == "__main__":
  unittest.main()
