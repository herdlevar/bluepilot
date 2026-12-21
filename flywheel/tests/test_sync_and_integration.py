"""Unit and cross-module integration tests for BluePilot sync, OSM refresh, and Flywheel."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from urllib.request import Request, urlopen

import numpy as np

from bluepilot.selfdrive.anticipate.map_anchor import OsmNodeRecord, OsmSpatialIndex
from bluepilot.selfdrive.anticipate.types import StopKind
from flywheel.bluepilot_sync import run_bluepilot_sync
from flywheel.config import FlywheelConfig
from flywheel.control_center import FlywheelControlCenter
from flywheel.gpu_lock import PoliteGpuGuard
from flywheel.hard_case_miner import save_rgb_png
from flywheel.osm_refresh import DeviceVoltageProbe, run_osm_refresh, validate_osm_index
from flywheel.storage import FlywheelDB, ensure_directories
from flywheel.sync_daemon import FlywheelSyncDaemon, SyncScheduleConfig, main as sync_daemon_main
from flywheel.teacher_trainer import export_approved_dataset, run_teacher_pass

REPO_ROOT = Path(__file__).resolve().parents[2]
GIT_ENV = {
  "GIT_AUTHOR_NAME": "Flywheel Test",
  "GIT_AUTHOR_EMAIL": "test@localhost",
  "GIT_COMMITTER_NAME": "Flywheel Test",
  "GIT_COMMITTER_EMAIL": "test@localhost",
}


def _git(cwd: Path, *args: str) -> str:
  proc = subprocess.run(
    ["git", "-c", "commit.gpgsign=false", *args],
    cwd=str(cwd),
    env={**os.environ, **GIT_ENV},
    capture_output=True,
    text=True,
    check=True,
  )
  return proc.stdout.strip()


def _create_throwaway_git_ecosystem(base_dir: Path) -> tuple[Path, Path, Path]:
  """Build real local origin/herdlevar bare remotes + working repo for isolated worktree tests."""
  origin_bare = base_dir / "origin.git"
  fork_bare = base_dir / "herdlevar.git"
  work_repo = base_dir / "repo"

  origin_bare.mkdir(parents=True)
  fork_bare.mkdir(parents=True)
  work_repo.mkdir(parents=True)

  _git(origin_bare, "init", "-q", "--bare")
  _git(fork_bare, "init", "-q", "--bare")

  _git(work_repo, "init", "-q", "-b", "bp-current")
  (work_repo / "BPVERSION").write_text("7.1.2\n", encoding="utf-8")
  (work_repo / "shared.txt").write_text("line1\n", encoding="utf-8")
  (work_repo / ".github").mkdir(parents=True, exist_ok=True)
  (work_repo / ".github" / "bluepilot-hooks.txt").write_text("shared.txt  # hook\n", encoding="utf-8")
  _git(work_repo, "add", "-A")
  _git(work_repo, "commit", "-q", "-m", "base bp 7.1.2")

  _git(work_repo, "remote", "add", "origin", str(origin_bare))
  _git(work_repo, "remote", "add", "herdlevar", str(fork_bare))
  _git(work_repo, "push", "-q", "origin", "bp-current")

  # Create maverick-anticipate branch with local feature file
  _git(work_repo, "checkout", "-q", "-b", "maverick-anticipate")
  (work_repo / "maverick_feature.py").write_text("ENABLED = False\n", encoding="utf-8")
  _git(work_repo, "add", "-A")
  _git(work_repo, "commit", "-q", "-m", "maverick feature")
  _git(work_repo, "push", "-q", "herdlevar", "maverick-anticipate")

  # Advance upstream bp-current to 7.2.0 via a second clone pushed to origin
  up_clone = base_dir / "upstream_clone"
  _git(base_dir, "clone", "-q", str(origin_bare), str(up_clone))
  _git(up_clone, "checkout", "-q", "bp-current")
  (up_clone / "BPVERSION").write_text("7.2.0\n", encoding="utf-8")
  (up_clone / "upstream_only.py").write_text("UPSTREAM = 720\n", encoding="utf-8")
  _git(up_clone, "add", "-A")
  _git(up_clone, "commit", "-q", "-m", "BluePilot 7.2.0")
  _git(up_clone, "push", "-q", "origin", "bp-current")

  return work_repo, origin_bare, fork_bare


def _build_synthetic_osm_sqlite(out_path: Path, count: int) -> Path:
  out_path.parent.mkdir(parents=True, exist_ok=True)
  conn = sqlite3.connect(str(out_path))
  try:
    OsmSpatialIndex.create_schema(conn)
  finally:
    conn.close()
  idx = OsmSpatialIndex(out_path, read_only=False)
  try:
    records = [
      OsmNodeRecord(
        node_id=10_000 + i,
        lat=47.6062 + (i % 50) * 0.0005,
        lon=-122.3321 + (i // 50) * 0.0005,
        kind=StopKind.STOP_SIGN if i % 2 == 0 else StopKind.TRAFFIC_SIGNAL,
        bearing_deg=float((i * 15) % 360),
        oneway=False,
        way_id=500 + i,
        speed_limit_mps=15.6,
      )
      for i in range(count)
    ]
    idx.insert_nodes(records)
  finally:
    idx.close()
  return out_path


class TestBluePilotSync(unittest.TestCase):
  def setUp(self) -> None:
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.base = Path(self.tmp.name)
    self.work_repo, self.origin_bare, self.fork_bare = _create_throwaway_git_ecosystem(self.base)
    self.hot_root = self.base / "hot"
    self.cold_root = self.base / "cold"
    self.cfg = FlywheelConfig(
      repo_root=self.work_repo,
      hot_root=self.hot_root,
      cold_routes_root=self.cold_root,
      comma_ip="192.168.86.128",
      gpu_lock_file=self.base / "gpu_work.lock",
    )
    ensure_directories(self.cfg, include_cold=True)
    self.db = FlywheelDB(self.cfg.db_path)
    self.addCleanup(self.db.close)

  def test_clean_merge_in_isolated_worktree_pushes_on_green_and_preserves_dirty_checkout(self) -> None:
    # Leave an uncommitted local edit in Jared's checkout to prove worktree isolation never touches it
    dirty_file = self.work_repo / "maverick_feature.py"
    dirty_file.write_text("ENABLED = False  # local uncommitted work\n", encoding="utf-8")

    result = run_bluepilot_sync(
      self.db,
      self.cfg,
      base_branch="maverick-anticipate",
      fetch=True,
      push_on_green=True,
      run_tests_fn=lambda wt: (True, {"passed": 123, "wt": str(wt)}),
      run_hooks_fn=lambda _wt: (True, {"ok": True}),
      run_gates_fn=lambda _wt: (True, {"all_gates_passed": True}),
    )

    self.assertEqual(result.status, "ready_for_review")
    self.assertTrue(result.all_green)
    self.assertTrue(result.pushed)
    self.assertEqual(result.upstream_version, "7.2.0")
    self.assertEqual(result.test_branch, "sync/bp-7.2.0")
    self.assertIn("-Action Deploy", result.deploy_command)
    self.assertIn("sync/bp-7.2.0", result.deploy_command)

    # Jared's active checkout is untouched and worktree was cleaned up
    self.assertEqual(_git(self.work_repo, "rev-parse", "--abbrev-ref", "HEAD"), "maverick-anticipate")
    self.assertIn("local uncommitted work", dirty_file.read_text(encoding="utf-8"))
    self.assertFalse((self.cfg.worktrees_dir / result.run_id).exists())

    # Test branch was pushed to herdlevar remote
    remote_branches = _git(self.fork_bare, "branch", "--list")
    self.assertIn("sync/bp-7.2.0", remote_branches)

    # DB recorded the sync run card
    latest = self.db.get_latest_sync_run()
    self.assertIsNotNone(latest)
    assert latest is not None
    self.assertEqual(latest["run_id"], result.run_id)
    self.assertTrue(latest["tests_passed"])
    self.assertTrue(latest["hooks_ok"])
    self.assertTrue(latest["gates_passed"])
    self.assertEqual(latest["status"], "ready_for_review")

  def test_failed_gate_blocks_push_to_fork_remote(self) -> None:
    result = run_bluepilot_sync(
      self.db,
      self.cfg,
      base_branch="maverick-anticipate",
      fetch=True,
      push_on_green=True,
      run_tests_fn=lambda _wt: (True, {"passed": 123}),
      run_hooks_fn=lambda _wt: (True, {"ok": True}),
      run_gates_fn=lambda _wt: (False, {"all_gates_passed": False}),
    )
    self.assertEqual(result.status, "checks_failed")
    self.assertFalse(result.pushed)
    self.assertFalse(result.all_green)
    remote_branches = _git(self.fork_bare, "branch", "--list")
    self.assertNotIn("sync/bp-7.2.0", remote_branches)

  def test_merge_conflict_reports_files_and_cleans_worktree(self) -> None:
    # Create conflicting edit on shared.txt in both upstream and local branch
    (self.work_repo / "shared.txt").write_text("local_change\n", encoding="utf-8")
    _git(self.work_repo, "add", "shared.txt")
    _git(self.work_repo, "commit", "-q", "-m", "local edit shared")

    up_clone = self.base / "upstream_clone"
    (up_clone / "shared.txt").write_text("upstream_conflict_change\n", encoding="utf-8")
    (up_clone / "BPVERSION").write_text("7.2.1\n", encoding="utf-8")
    _git(up_clone, "add", "-A")
    _git(up_clone, "commit", "-q", "-m", "upstream conflict edit")
    _git(up_clone, "push", "-q", "origin", "bp-current")

    result = run_bluepilot_sync(
      self.db,
      self.cfg,
      base_branch="maverick-anticipate",
      fetch=True,
      push_on_green=True,
      run_tests_fn=lambda _wt: (True, {}),
      run_hooks_fn=lambda _wt: (True, {}),
      run_gates_fn=lambda _wt: (True, {}),
    )
    self.assertEqual(result.status, "conflict")
    self.assertIn("shared.txt", result.conflicts)
    self.assertFalse(result.pushed)
    self.assertFalse((self.cfg.worktrees_dir / result.run_id).exists())

    latest = self.db.get_latest_sync_run()
    self.assertIsNotNone(latest)
    assert latest is not None
    self.assertEqual(latest["status"], "conflict")
    self.assertIn("shared.txt", latest["summary"]["conflicts"])

  def test_up_to_date_branch_reports_up_to_date(self) -> None:
    _git(self.work_repo, "fetch", "origin", "bp-current")
    _git(self.work_repo, "merge", "--no-edit", "origin/bp-current")
    result = run_bluepilot_sync(
      self.db,
      self.cfg,
      base_branch="maverick-anticipate",
      fetch=False,
      push_on_green=True,
    )
    self.assertEqual(result.status, "up_to_date")
    self.assertTrue(result.all_green)
    self.assertFalse(result.pushed)


class TestOsmRefresh(unittest.TestCase):
  def setUp(self) -> None:
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.base = Path(self.tmp.name)
    self.cfg = FlywheelConfig(
      repo_root=REPO_ROOT,
      hot_root=self.base / "hot",
      cold_routes_root=self.base / "cold",
      comma_ip="192.168.86.128",
      min_push_voltage_v=12.45,
      gpu_lock_file=self.base / "gpu_work.lock",
    )
    ensure_directories(self.cfg, include_cold=True)
    self.db = FlywheelDB(self.cfg.db_path)
    self.addCleanup(self.db.close)
    self.fake_pbf = self.base / "washington-latest.osm.pbf"
    self.fake_pbf.write_bytes(b"fake-pbf-payload")

  def test_osm_refresh_validates_and_performs_atomic_verified_swap(self) -> None:
    ssh_calls: list[str] = []
    scp_calls: list[tuple[Path, str]] = []

    def fake_ssh(_cfg: FlywheelConfig, script: str) -> tuple[int, str, str]:
      ssh_calls.append(script)
      return 0, "SWAPPED_OK", ""

    def fake_scp(_cfg: FlywheelConfig, local: Path, remote: str) -> tuple[int, str, str]:
      scp_calls.append((local, remote))
      return 0, "", ""

    res = run_osm_refresh(
      self.db,
      self.cfg,
      pbf_path=self.fake_pbf,
      min_nodes=250,
      max_query_ms=50.0,
      push_to_device=True,
      build_fn=lambda _pbf, out_db: _build_synthetic_osm_sqlite(out_db, 300),
      voltage_probe_fn=lambda _c: DeviceVoltageProbe(reachable=True, voltage_mv=12_620, current_ma=180, ignition=False),
      ssh_exec_fn=fake_ssh,
      scp_push_fn=fake_scp,
    )

    self.assertTrue(res.validation_passed)
    self.assertTrue(res.pushed_to_device)
    self.assertEqual(res.status, "pushed")
    self.assertEqual(res.node_count, 300)
    self.assertLess(res.query_ms, 50.0)
    self.assertEqual(len(res.sha256), 64)
    self.assertAlmostEqual(res.voltage_v or 0.0, 12.62, places=2)

    # Verify atomic .new -> sha256sum -> .prev.sqlite -> mv swap protocol
    self.assertEqual(len(scp_calls), 1)
    self.assertTrue(scp_calls[0][1].endswith("/data/media/0/osm/maverick_stops.sqlite.new"))
    swap_script = ssh_calls[-1]
    self.assertIn("sha256sum", swap_script)
    self.assertIn(res.sha256, swap_script)
    self.assertIn(".prev.sqlite", swap_script)
    self.assertIn('mv -f "$NEW_FILE" "$ACTIVE_FILE"', swap_script)

    # DB recorded both osm_runs and voltage_log
    latest_osm = self.db.get_latest_osm_run()
    self.assertIsNotNone(latest_osm)
    assert latest_osm is not None
    self.assertTrue(latest_osm["pushed_to_device"])
    self.assertEqual(latest_osm["node_count"], 300)
    latest_v = self.db.get_latest_voltage()
    self.assertIsNotNone(latest_v)
    assert latest_v is not None
    self.assertEqual(latest_v["voltage_mv"], 12_620)

  def test_osm_refresh_rejects_underpopulated_db_without_pushing(self) -> None:
    ssh_called = False

    def fail_ssh(_cfg: FlywheelConfig, _script: str) -> tuple[int, str, str]:
      nonlocal ssh_called
      ssh_called = True
      return 0, "", ""

    res = run_osm_refresh(
      self.db,
      self.cfg,
      pbf_path=self.fake_pbf,
      min_nodes=200_000,
      max_query_ms=50.0,
      push_to_device=True,
      build_fn=lambda _pbf, out_db: _build_synthetic_osm_sqlite(out_db, 40),
      voltage_probe_fn=lambda _c: DeviceVoltageProbe(reachable=True, voltage_mv=12_800, ignition=False),
      ssh_exec_fn=fail_ssh,
    )
    self.assertFalse(res.validation_passed)
    self.assertFalse(res.pushed_to_device)
    self.assertEqual(res.status, "validation_failed")
    self.assertFalse(ssh_called)

  def test_osm_refresh_blocks_push_on_low_voltage_or_ignition_on(self) -> None:
    res_low = run_osm_refresh(
      self.db,
      self.cfg,
      pbf_path=self.fake_pbf,
      min_nodes=50,
      push_to_device=True,
      build_fn=lambda _pbf, out_db: _build_synthetic_osm_sqlite(out_db, 60),
      voltage_probe_fn=lambda _c: DeviceVoltageProbe(reachable=True, voltage_mv=12_300, current_ma=210, ignition=False),
    )
    self.assertTrue(res_low.validation_passed)
    self.assertFalse(res_low.pushed_to_device)
    self.assertEqual(res_low.status, "staged_low_voltage")

    res_ign = run_osm_refresh(
      self.db,
      self.cfg,
      pbf_path=self.fake_pbf,
      min_nodes=50,
      push_to_device=True,
      build_fn=lambda _pbf, out_db: _build_synthetic_osm_sqlite(out_db, 60),
      voltage_probe_fn=lambda _c: DeviceVoltageProbe(reachable=True, voltage_mv=14_100, current_ma=100, ignition=True),
    )
    self.assertTrue(res_ign.validation_passed)
    self.assertFalse(res_ign.pushed_to_device)
    self.assertEqual(res_ign.status, "staged_ignition_on")

  def test_validate_osm_index_handles_missing_file(self) -> None:
    val = validate_osm_index(self.base / "nonexistent.sqlite")
    self.assertFalse(val.valid)
    self.assertEqual(val.reason, "sqlite_missing_or_empty")


class TestFlywheelTaskSchedulerScript(unittest.TestCase):
  def test_setup_flywheel_tasks_ps1_declares_all_tasks_actions_and_roots(self) -> None:
    script_path = REPO_ROOT / "scripts" / "setup_flywheel_tasks.ps1"
    self.assertTrue(script_path.is_file())
    text = script_path.read_text(encoding="utf-8")
    for token in (
      "Maverick-RouteWatcher-5m",
      "Maverick-NightOwl-Train-2AM",
      "Maverick-BluePilotSync-Weekly",
      "Maverick-OSMRefresh-Monthly",
      '"Install", "Status", "Uninstall", "LaunchUI"',
      r"D:\MaverickPilot",
      r"Z:\MaverickPilot\routes",
      "flywheel.route_watcher",
      "flywheel.teacher_trainer",
      "flywheel.bluepilot_sync",
      "flywheel.osm_refresh",
      "flywheel.control_center",
    ):
      with self.subTest(token=token):
        self.assertIn(token, text)


class TestFlywheelEndToEndCrossModule(unittest.TestCase):
  """End-to-end integration test spanning storage, gpu_lock, miner PNG, teacher, UI, dataset, and OSM."""

  def test_mined_clip_to_teacher_to_control_center_approval_to_dataset_export(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      base = Path(tmpdir)
      cfg = FlywheelConfig(
        repo_root=REPO_ROOT,
        hot_root=base / "hot",
        cold_routes_root=base / "cold",
        comma_ip="192.168.86.128",
        gpu_lock_file=base / "gpu_work.lock",
        miner_guard_dir=base / "no_miner_guard",
      )
      ensure_directories(cfg, include_cold=True)

      with FlywheelDB(cfg.db_path) as db:
        # 1. Seed a mined hard-case clip + voltage telemetry + OSM run
        img_path = save_rgb_png(np.full((120, 200, 3), 80, dtype=np.uint8), cfg.mined_dir / "seg_001_f12.png")
        db.upsert_segment("00000401--abc--1", route_id="00000401--abc", status="archived", hard_case_count=1, miles=0.85, voltage_mv=12_620)
        db.add_mined_clip("clip-001", "00000401--abc--1", 12, "osm_hit_vision_miss", img_path, {"luma": 42.0})
        db.log_voltage(12_620, current_ma=190, ignition=False, on_home_wifi=True)

        fake_pbf = base / "wa.osm.pbf"
        fake_pbf.write_bytes(b"pbf")
        osm_res = run_osm_refresh(
          db,
          cfg,
          pbf_path=fake_pbf,
          min_nodes=25,
          push_to_device=False,
          build_fn=lambda _pbf, out_db: _build_synthetic_osm_sqlite(out_db, 40),
        )
        self.assertTrue(osm_res.validation_passed)

        # 2. Run teacher pass under PoliteGpuGuard (forced manual, clean mock process lister)
        guard = PoliteGpuGuard(
          cfg,
          lock_file=cfg.gpu_lock_file,
          use_miner_guard=False,
          process_lister=lambda: [],
        )
        teacher_res = run_teacher_pass(
          db,
          cfg,
          force_manual=True,
          gpu_guard=guard,
          teacher_backend=lambda _img_path, _clip, _cfg: [
            {"cls": "stop_sign", "confidence": 0.91, "bbox_norm": [0.40, 0.30, 0.55, 0.50]},
          ],
        )
        self.assertEqual(teacher_res.items_queued, 1)
        self.assertFalse(cfg.gpu_lock_file.exists())

        # 3. Boot Control Center on ephemeral port, inspect queue/health/sync, and approve via REST
        server = FlywheelControlCenter(cfg, db=db, gpu_guard=guard, host="127.0.0.1", port=0)
        server.start()
        self.addCleanup(server.stop)
        base_url = f"http://127.0.0.1:{server.port}"

        with urlopen(f"{base_url}/api/review/next", timeout=3.0) as resp:
          next_payload = json.loads(resp.read().decode("utf-8"))
        item = next_payload["item"]
        self.assertIsNotNone(item)
        self.assertEqual(item["clip_id"], "clip-001")

        decide_req = Request(
          f"{base_url}/api/review/{item['item_id']}/decide",
          data=json.dumps({"status": "approved"}).encode("utf-8"),
          headers={"Content-Type": "application/json"},
          method="POST",
        )
        with urlopen(decide_req, timeout=3.0) as resp:
          decided = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(decided["item"]["status"], "approved")

        with urlopen(f"{base_url}/api/sync", timeout=3.0) as resp:
          sync_payload = json.loads(resp.read().decode("utf-8"))
        self.assertFalse(sync_payload["auto_deploy_code"])
        self.assertEqual(len(sync_payload["osm_runs"]), 1)

        with urlopen(f"{base_url}/api/health", timeout=3.0) as resp:
          health_payload = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(health_payload["voltage_series"][0]["voltage_mv"], 12_620)
        self.assertAlmostEqual(health_payload["summary"]["total_miles"], 0.85, places=2)

        # 4. Export human-approved item to YOLO dataset.yaml
        export_res = export_approved_dataset(db, cfg)
        self.assertEqual(export_res.approved_count, 1)
        self.assertTrue(Path(export_res.dataset_yaml).is_file())


class TestSyncDaemonAndContainerStack(unittest.TestCase):
  def test_sync_daemon_weekly_monthly_dedup_dry_run_and_fault_isolation(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      base = Path(tmpdir)
      cfg = FlywheelConfig(
        repo_root=REPO_ROOT,
        hot_root=base / "hot",
        cold_routes_root=base / "cold",
        gpu_lock_file=base / "gpu_work.lock",
      )
      ensure_directories(cfg, include_cold=False)
      sync_calls: list[str] = []
      osm_calls: list[str] = []

      with FlywheelDB(cfg.db_path) as db:
        daemon = FlywheelSyncDaemon(
          cfg,
          db=db,
          schedule=SyncScheduleConfig(sync_weekday=6, sync_hour=3, sync_minute=30, osm_day=1, osm_hour=4, osm_minute=0),
          sync_fn=lambda _d, _c: sync_calls.append("sync") or {"status": "up_to_date"},
          osm_fn=lambda _d, _c: osm_calls.append("osm") or {"status": "pushed"},
        )

        # Wednesday noon -> neither job due
        rep_idle = daemon.tick(now=datetime(2026, 12, 16, 12, 0))
        self.assertFalse(rep_idle["sync_due"])
        self.assertFalse(rep_idle["osm_due"])
        self.assertEqual(len(sync_calls), 0)
        self.assertEqual(len(osm_calls), 0)

        # Sunday 03:35 dry-run -> sync_due=True but nothing executed
        rep_dry = daemon.tick(now=datetime(2026, 12, 20, 3, 35), dry_run=True)
        self.assertTrue(rep_dry["sync_due"])
        self.assertFalse(rep_dry["sync_ran"])
        self.assertEqual(len(sync_calls), 0)

        # Sunday 03:35 live -> fires once; second tick at 03:50 same week is deduplicated
        rep_sun = daemon.tick(now=datetime(2026, 12, 20, 3, 35))
        self.assertTrue(rep_sun["sync_ran"])
        self.assertEqual(len(sync_calls), 1)
        rep_sun_dup = daemon.tick(now=datetime(2026, 12, 20, 3, 50))
        self.assertFalse(rep_sun_dup["sync_due"])
        self.assertFalse(rep_sun_dup["sync_ran"])
        self.assertEqual(len(sync_calls), 1)

        # Next Sunday fires again
        rep_next_sun = daemon.tick(now=datetime(2026, 12, 27, 3, 31))
        self.assertTrue(rep_next_sun["sync_ran"])
        self.assertEqual(len(sync_calls), 2)

        # 1st of month at 04:05 -> OSM fires once, deduped same month, fires next month
        rep_osm = daemon.tick(now=datetime(2027, 1, 1, 4, 5))
        self.assertTrue(rep_osm["osm_ran"])
        self.assertEqual(len(osm_calls), 1)
        rep_osm_dup = daemon.tick(now=datetime(2027, 1, 1, 4, 25))
        self.assertFalse(rep_osm_dup["osm_ran"])
        self.assertEqual(len(osm_calls), 1)
        rep_osm_next = daemon.tick(now=datetime(2027, 2, 1, 4, 10))
        self.assertTrue(rep_osm_next["osm_ran"])
        self.assertEqual(len(osm_calls), 2)

        # Fault isolation: failing sync_fn does not prevent osm_fn on a Sunday the 1st
        def failing_sync(_d, _c):
          raise RuntimeError("transient git error")

        fault_daemon = FlywheelSyncDaemon(
          cfg,
          db=db,
          sync_fn=failing_sync,
          osm_fn=lambda _d, _c: {"status": "pushed"},
        )
        # 2026-11-01 is a Sunday; at 04:05 both Sunday 03:30..04:29 and 1st 04:00..04:59 are due
        rep_both = fault_daemon.tick(now=datetime(2026, 11, 1, 4, 5))
        self.assertFalse(rep_both["sync_ran"])
        self.assertTrue(rep_both["osm_ran"])
        self.assertEqual(len(rep_both["errors"]), 1)

      # CLI --once --dry-run exits cleanly
      rc = sync_daemon_main(["--once", "--dry-run", "--hot-root", str(cfg.hot_root)])
      self.assertEqual(rc, 0)

  def test_docker_compose_dockerfile_and_deploy_nr200_contracts(self) -> None:
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile.flywheel").read_text(encoding="utf-8")
    for token in (
      "FROM python:3.12-slim",
      "build-essential",
      "cmake",
      "pkg-config",
      "capnproto",
      "libcapnp-dev",
      "git",
      "openssh-client",
      "curl",
      "libgl1",
      "libglib2.0-0",
      "opencv-python-headless",
      "onnxruntime",
      "pillow",
      "pycapnp",
      "zstandard",
      "osmium",
      "numpy",
      "StrictHostKeyChecking accept-new",
      "EXPOSE 8095",
    ):
      with self.subTest(dockerfile_token=token):
        self.assertIn(token, dockerfile)

    gpu_dockerfile = (REPO_ROOT / "docker" / "Dockerfile.flywheel-gpu").read_text(encoding="utf-8")
    for token in (
      "pytorch/pytorch:",
      "ultralytics",
      "pycapnp",
      "zstandard",
      "opencv-python-headless",
      "tr -d '\\r'",
      "flywheel.teacher_daemon",
    ):
      with self.subTest(gpu_dockerfile_token=token):
        self.assertIn(token, gpu_dockerfile)

    compose = (REPO_ROOT / "docker" / "docker-compose.flywheel.yml").read_text(encoding="utf-8")
    for token in (
      "restart: unless-stopped",
      "${MAVERICK_DATA_DIR:-F:/MaverickPilot}:/data/maverick",
      "${MAVERICK_COLD_DIR:-E:/MaverickPilot/routes}:/data/cold_routes",
      "${MAVERICK_SSH_KEY:-C:/Users/freez/.ssh/maverick_id_ed25519}:/run/maverick_ssh/id_ed25519:ro",
      "control-center:",
      '"8095:8095"',
      "flywheel.control_center",
      "http://127.0.0.1:8095/health",
      "route-watcher:",
      "flywheel.route_watcher",
      "sync-scheduler:",
      "flywheel.sync_daemon",
      "teacher-gpu:",
      "maverick-teacher-gpu",
      "docker/Dockerfile.flywheel-gpu",
      "flywheel.teacher_daemon",
      "driver: nvidia",
      "night-owl-trainer:",
      "- gpu",
    ):
      with self.subTest(compose_token=token):
        self.assertIn(token, compose)

    deploy_ps1 = (REPO_ROOT / "scripts" / "deploy_nr200.ps1").read_text(encoding="utf-8")
    for token in (
      '$HostName = "192.168.86.58"',
      '$User = "freez"',
      '$RemoteShareDir = "Y:\\MaverickPilot\\app"',
      '$ServerBashDir = "/f/MaverickPilot/app"',
      '$DataDir = "/f/MaverickPilot"',
      '$ColdDir = "/e/MaverickPilot/routes"',
      '"Auto", "Docker", "Native"',
      "8095",
      "teacher-gpu",
      "MaverickFlywheel-BootWatchdog",
      "PT30S",
      "yolo11n_192x384_fp32.onnx",
      "wa_maverick_stops.sqlite",
      "docker/docker-compose.flywheel.yml",
      "/health",
      "/api/models/register",
    ):
      with self.subTest(deploy_token=token):
        self.assertIn(token, deploy_ps1)

    worker_ps1 = (REPO_ROOT / "scripts" / "setup_rtx5080_worker.ps1").read_text(encoding="utf-8")
    for token in (
      "MaverickRTX5080Worker",
      "torch.cuda.is_available()",
      ".venv-bench\\Scripts\\python.exe",
      "flywheel.rtx5080_worker",
      "gpu_work.lock",
      "192.168.86.58:8095",
    ):
      with self.subTest(worker_ps1_token=token):
        self.assertIn(token, worker_ps1)


if __name__ == "__main__":
  unittest.main()
