"""Unit tests for Maverick Flywheel RouteWatcher and CPU-only HardCaseMiner."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from bluepilot.selfdrive.anticipate.map_anchor import OsmNodeRecord, OsmSpatialIndex
from bluepilot.selfdrive.anticipate.replay_bench import ReplayFrame
from bluepilot.selfdrive.anticipate.types import (
  EgoState,
  MapAnchor,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogStatus,
)
from bluepilot.selfdrive.anticipate.vision_daemon import HealthSnapshot
from flywheel.config import FlywheelConfig
from flywheel.hard_case_miner import (
  HardCaseMiner,
  MinerConfig,
  REASON_BORDERLINE_HARD_NEG,
  REASON_GAS_OVERRIDE,
  REASON_OSM_HIT_VISION_MISS,
  REASON_REGEN_CEILING_FRICTION,
  REASON_UNMAPPED_VISION_HIT,
  REASON_WEATHER_SLIP_EVENT,
  REASON_YELLOW_TRANSITION,
  VALID_MINE_REASONS,
  _write_minimal_png,
  resolve_osm_index_path,
  resolve_stage1_model_path,
)
from flywheel.route_watcher import (
  RouteWatcher,
  build_base64_ssh_command,
  main as watcher_main,
  parse_route_id,
)
from flywheel.storage import FlywheelDB, ensure_directories

_REF_LAT = 47.606200
_REF_LON = -122.332100


def _lat_north(meters: float) -> float:
  return _REF_LAT + meters / 111_132.954


def _make_cfg(tmp: Path) -> FlywheelConfig:
  return FlywheelConfig(
    repo_root=tmp / "repo",
    hot_root=tmp / "hot",
    cold_routes_root=tmp / "cold_routes",
    comma_ip="192.168.86.128",
    comma_user="comma",
    gpu_lock_file=tmp / "gpu_work.lock",
    miner_guard_dir=tmp / "no_miner_guard",
  )


class _ScriptedPipeline:
  """Deterministic test double for SignVisionPipeline.process_frame."""

  def __init__(self, frame_dets: dict[int, list[VisionDetection]]) -> None:
    self._frame_dets = frame_dets
    self._call_idx = 0

  def process_frame(
    self,
    rgb_frame: np.ndarray,
    *,
    v_ego: float = 0.0,
    yaw_rate: float = 0.0,
    timestamp: float = 0.0,
    health: HealthSnapshot | None = None,
  ) -> tuple[list[VisionDetection], WatchdogStatus]:
    del rgb_frame, v_ego, yaw_rate, health
    dets = list(self._frame_dets.get(self._call_idx, []))
    self._call_idx += 1
    return dets, WatchdogStatus(infer_ms=14.0, cpu_temp_c=58.0, timestamp_s=timestamp)


class TestRouteWatcher(unittest.TestCase):
  def test_parse_route_id_and_base64_ssh_command(self) -> None:
    self.assertEqual(parse_route_id("0000037b--f0ccc07279--12"), "0000037b--f0ccc07279")
    self.assertEqual(parse_route_id("2026-12-20--10-15-00--0"), "2026-12-20--10-15-00")
    self.assertEqual(parse_route_id("custom_seg"), "custom_seg")

    cmd = build_base64_ssh_command("comma@192.168.86.128", "echo hi\r\necho bye\r", ssh_key="/tmp/id_ed25519")
    self.assertIn("BatchMode=yes", cmd)
    self.assertIn("StrictHostKeyChecking=accept-new", cmd)
    self.assertIn("-i", cmd)
    remote_expr = cmd[-1]
    b64_part = remote_expr.split(" ", 2)[1]
    decoded = base64.b64decode(b64_part).decode("utf-8")
    self.assertNotIn("\r", decoded)
    self.assertEqual(decoded, "echo hi\necho bye\n")

  def test_offline_device_skips_ssh_and_db_writes(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      cfg = _make_cfg(Path(td))
      ssh_calls: list[str] = []
      with FlywheelDB(cfg.db_path) as db:
        watcher = RouteWatcher(
          db,
          cfg,
          tcp_probe_fn=lambda host, port, timeout: False,
          ssh_exec_fn=lambda script: (ssh_calls.append(script) or (0, "", "")),  # type: ignore[func-returns-value]
        )
        res = watcher.run_once()
        self.assertEqual(res.status, "offline")
        self.assertFalse(res.device_online)
        self.assertEqual(ssh_calls, [])
        self.assertIsNone(db.get_latest_voltage())

  def test_low_voltage_logs_voltage_and_skips_pull(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      cfg = _make_cfg(Path(td))
      scp_calls: list[tuple[str, Path]] = []

      def _fake_ssh(script: str) -> tuple[int, str, str]:
        if "MAVERICK_TELEM:" in script:
          return 0, 'MAVERICK_TELEM:{"voltage_mv": 11880, "current_ma": 210, "ignition": false, "on_home_wifi": true}\n', ""
        raise AssertionError("Should not list segments when voltage < 11.95 V")

      with FlywheelDB(cfg.db_path) as db:
        watcher = RouteWatcher(
          db,
          cfg,
          tcp_probe_fn=lambda h, p, t: True,
          ssh_exec_fn=_fake_ssh,
          scp_pull_fn=lambda remote, local: (scp_calls.append((remote, local)) or True),  # type: ignore[func-returns-value]
        )
        res = watcher.run_once()
        self.assertEqual(res.status, "skipped_low_voltage")
        self.assertTrue(res.device_online)
        assert res.telemetry is not None
        self.assertAlmostEqual(res.telemetry.voltage_v or 0.0, 11.88, places=3)
        self.assertEqual(scp_calls, [])

        latest_v = db.get_latest_voltage()
        self.assertIsNotNone(latest_v)
        assert latest_v is not None
        self.assertEqual(latest_v["voltage_mv"], 11880)
        self.assertEqual(latest_v["current_ma"], 210)
        self.assertFalse(latest_v["ignition"])

  def test_excludes_active_recording_dedups_and_invokes_miner(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      cfg = _make_cfg(Path(td))
      ensure_directories(cfg, include_cold=True)
      pulled_files: list[str] = []
      mined_ids: list[str] = []

      remote_segments = [
        {"segment_id": "0000037b--abc--0", "mtime": 1000.0, "age_s": 600.0, "files": ["fcamera.hevc", "rlog.zst"]},
        {"segment_id": "0000037b--abc--1", "mtime": 1060.0, "age_s": 540.0, "files": ["fcamera.hevc", "rlog.zst", "qlog.zst"]},
        {"segment_id": "0000037b--abc--2", "mtime": 1570.0, "age_s": 30.0, "files": ["fcamera.hevc", "rlog.zst"]},
        {"segment_id": "0000037b--abc--3", "mtime": 1598.0, "age_s": 2.0, "files": ["fcamera.hevc"]},
      ]

      def _fake_ssh(script: str) -> tuple[int, str, str]:
        if "MAVERICK_TELEM:" in script:
          return 0, 'MAVERICK_TELEM:{"voltage_mv": 13850, "current_ma": 420, "ignition": true, "on_home_wifi": true}\n', ""
        if "MAVERICK_SEGS:" in script:
          return 0, "MAVERICK_SEGS:" + json.dumps(remote_segments) + "\n", ""
        return 1, "", "unknown script"

      def _fake_scp(remote_path: str, local_path: Path) -> bool:
        pulled_files.append(remote_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"mock-segment-payload")
        return True

      class _FakeMiner:
        def mine_segment(self, seg_dir: Path, *, segment_id: str, route_id: str, voltage_mv: int | None = None) -> object:
          mined_ids.append(segment_id)
          self_sum = mock.MagicMock()
          self_sum.to_dict.return_value = {"segment_id": segment_id, "route_id": route_id, "voltage_mv": voltage_mv}
          return self_sum

      with FlywheelDB(cfg.db_path) as db:
        # Pre-seed segment --0 as already synced
        db.upsert_segment("0000037b--abc--0", route_id="0000037b--abc", status="pruned", pruned=True)
        watcher = RouteWatcher(
          db,
          cfg,
          tcp_probe_fn=lambda h, p, t: True,
          ssh_exec_fn=_fake_ssh,
          scp_pull_fn=_fake_scp,
          miner=_FakeMiner(),  # type: ignore[arg-type]
          active_segment_grace_s=90.0,
        )
        res = watcher.run_once()
        self.assertEqual(res.status, "synced")
        self.assertEqual(res.pulled_segments, ["0000037b--abc--1"])
        self.assertEqual(res.skipped_existing, 1)
        # Segment --3 excluded because ignition=True (newest); --2 excluded because age_s=30 < 90s grace
        self.assertEqual(set(res.skipped_active_recording), {"0000037b--abc--2", "0000037b--abc--3"})
        self.assertEqual(mined_ids, ["0000037b--abc--1"])
        self.assertEqual(len(pulled_files), 3)
        self.assertTrue((cfg.inbox_dir / "0000037b--abc--1" / "fcamera.hevc").is_file())

  def test_parked_ignition_off_pulls_newest_and_respects_max_segments(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      cfg = _make_cfg(Path(td))
      ensure_directories(cfg, include_cold=True)
      remote_segments = [
        {"segment_id": "0000037c--park--0", "mtime": 1000.0, "age_s": 500.0, "files": ["fcamera.hevc", "qlog.zst"]},
        {"segment_id": "0000037c--park--1", "mtime": 1060.0, "age_s": 440.0, "files": ["fcamera.hevc", "qlog.zst"]},
        {"segment_id": "0000037c--park--2", "mtime": 1120.0, "age_s": 380.0, "files": ["fcamera.hevc", "qlog.zst"]},
      ]

      def _fake_ssh(script: str) -> tuple[int, str, str]:
        if "MAVERICK_TELEM:" in script:
          return 0, 'MAVERICK_TELEM:{"voltage_mv": 12450, "current_ma": 195, "ignition": false, "on_home_wifi": true}\n', ""
        return 0, "MAVERICK_SEGS:" + json.dumps(remote_segments) + "\n", ""

      def _fake_scp(remote_path: str, local_path: Path) -> bool:
        del remote_path
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"ok")
        return True

      with FlywheelDB(cfg.db_path) as db:
        watcher = RouteWatcher(
          db,
          cfg,
          tcp_probe_fn=lambda h, p, t: True,
          ssh_exec_fn=_fake_ssh,
          scp_pull_fn=_fake_scp,
          max_segments_per_cycle=2,
          skip_mining=True,
        )
        res1 = watcher.run_once()
        self.assertEqual(res1.status, "synced")
        self.assertEqual(res1.pulled_segments, ["0000037c--park--2", "0000037c--park--1"])
        self.assertEqual(res1.skipped_active_recording, [])

        # Second cycle picks up the remaining oldest completed segment (--0) since ignition=False
        res2 = watcher.run_once()
        self.assertEqual(res2.status, "synced")
        self.assertEqual(res2.pulled_segments, ["0000037c--park--0"])
        self.assertEqual(res2.skipped_existing, 2)

  def test_cli_once_flag_offline_exits_zero(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      buf = io.StringIO()
      with mock.patch("flywheel.route_watcher.tcp_port_probe", return_value=False):
        with mock.patch("sys.stdout", buf):
          rc = watcher_main(
            ["--once", "--hot-root", str(tmp / "hot"), "--cold-root", str(tmp / "cold"), "--comma-ip", "127.0.0.1"]
          )
      self.assertEqual(rc, 0)
      data = json.loads(buf.getvalue())
      self.assertEqual(data["status"], "offline")


class TestHardCaseMiner(unittest.TestCase):
  def _make_frame(
    self,
    idx: int,
    t_s: float,
    *,
    v_ego: float = 15.0,
    x_north_m: float = 0.0,
    gas_pressed: bool = False,
    anchors: list[MapAnchor] | None = None,
    luma: int = 120,
  ) -> ReplayFrame:
    rgb = np.full((32, 48, 3), luma, dtype=np.uint8)
    ego = EgoState(
      v_ego_mps=v_ego,
      lat=_lat_north(x_north_m),
      lon=_REF_LON,
      bearing_deg=0.0,
      gas_pressed=gas_pressed,
      cruise_enabled=True,
      v_cruise_mps=v_ego,
      gps_valid=True,
      timestamp_s=t_s,
    )
    return ReplayFrame(
      frame_idx=idx,
      timestamp_s=t_s,
      rgb_frame=rgb,
      ego=ego,
      map_anchors=anchors or [],
      health=HealthSnapshot(cpu_temp_c=58.0, timestamp_s=t_s),
    )

  def test_mines_all_five_reasons_and_archives_to_cold_storage(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=True)

      seg_id = "0000037b--wa-drive--4"
      seg_dir = cfg.inbox_dir / seg_id
      seg_dir.mkdir(parents=True, exist_ok=True)
      (seg_dir / "fcamera.hevc").write_bytes(b"hevc-bytes-12345")
      (seg_dir / "rlog.zst").write_bytes(b"rlog-bytes-67890")

      # In-memory OSM DB with one stop sign (id=501) so osm_available=True (enables far-signal FP check)
      osm_idx = OsmSpatialIndex.create_in_memory(
        [OsmNodeRecord(node_id=501, lat=_lat_north(200.0), lon=_REF_LON, kind=StopKind.STOP_SIGN, bearing_deg=0.0)]
      )

      anchor_stop = MapAnchor(
        node_id=501,
        lat=_lat_north(200.0),
        lon=_REF_LON,
        kind=StopKind.STOP_SIGN,
        bearing_deg=0.0,
        d_map_m=95.0,
        confidence=0.95,
      )
      anchor_stop_close = MapAnchor(
        node_id=501,
        lat=_lat_north(200.0),
        lon=_REF_LON,
        kind=StopKind.STOP_SIGN,
        bearing_deg=0.0,
        d_map_m=55.0,
        confidence=0.95,
      )
      anchor_sig = MapAnchor(
        node_id=601,
        lat=_lat_north(500.0),
        lon=_REF_LON,
        kind=StopKind.TRAFFIC_SIGNAL,
        bearing_deg=0.0,
        d_map_m=70.0,
        confidence=0.95,
      )

      frames = [
        # Frame 0: OSM stop ahead at 95m -> enters MAP_PRE_COAST
        self._make_frame(0, 0.0, v_ego=16.0, x_north_m=105.0, anchors=[anchor_stop], luma=110),
        # Frame 1: Driver presses gas during MAP_PRE_COAST -> gas_override!
        self._make_frame(1, 0.5, v_ego=16.0, x_north_m=113.0, gas_pressed=True, anchors=[anchor_stop], luma=110),
        # Frame 2: Night glare (luma=25): OSM stop at 55m with 0 vision detections -> osm_hit_vision_miss!
        self._make_frame(2, 6.0, v_ego=14.0, x_north_m=145.0, anchors=[anchor_stop_close], luma=25),
        # Frame 3: No OSM stop, vision locks unmapped stop sign (hits=4, conf=0.82) -> unmapped_vision_hit!
        self._make_frame(3, 12.0, v_ego=14.0, x_north_m=240.0, anchors=[], luma=130),
        # Frame 4: Mapped signal GREEN -> baseline light state
        self._make_frame(4, 18.0, v_ego=15.0, x_north_m=430.0, anchors=[anchor_sig], luma=130),
        # Frame 5: Mapped signal transitions GREEN -> YELLOW -> yellow_transition!
        self._make_frame(5, 18.5, v_ego=15.0, x_north_m=438.0, anchors=[anchor_sig], luma=130),
        # Frame 6: Borderline 0.31 conf + traffic light far from any OSM signal -> borderline_or_hard_negative!
        self._make_frame(6, 25.0, v_ego=18.0, x_north_m=700.0, anchors=[], luma=40),
      ]

      scripted_dets = {
        3: [
          VisionDetection(
            track_id=31,
            cls="stop_sign",
            stop_kind=StopKind.STOP_SIGN,
            confidence=0.82,
            distance_m=65.0,
            in_forward_cone=True,
            right_of_path=True,
            hits=4,
            closing_rate_mps=14.0,
          )
        ],
        4: [
          VisionDetection(
            track_id=41,
            cls="traffic_light",
            stop_kind=StopKind.TRAFFIC_SIGNAL,
            light_state=TrafficLightState.GREEN,
            confidence=0.88,
            light_confidence=0.88,
            distance_m=70.0,
            in_forward_cone=True,
            hits=5,
          )
        ],
        5: [
          VisionDetection(
            track_id=41,
            cls="traffic_light",
            stop_kind=StopKind.TRAFFIC_SIGNAL,
            light_state=TrafficLightState.YELLOW,
            confidence=0.86,
            light_confidence=0.86,
            distance_m=62.0,
            in_forward_cone=True,
            hits=6,
          )
        ],
        6: [
          VisionDetection(
            track_id=61,
            cls="traffic_light",
            stop_kind=StopKind.TRAFFIC_SIGNAL,
            light_state=TrafficLightState.RED,
            confidence=0.31,
            light_confidence=0.50,
            distance_m=90.0,
            in_forward_cone=True,
            hits=2,
          )
        ],
      }

      try:
        with FlywheelDB(cfg.db_path) as db:
          miner = HardCaseMiner(
            db,
            cfg,
            miner_cfg=MinerConfig(clip_cooldown_s=2.0, prune_inbox=True),
            pipeline=_ScriptedPipeline(scripted_dets),  # type: ignore[arg-type]
            osm_index=osm_idx,
            frame_loader_fn=lambda _: iter(frames),
          )
          summary = miner.mine_segment(seg_dir, voltage_mv=12550)

          self.assertEqual(summary.status, "archived")
          self.assertFalse(summary.pruned)
          self.assertEqual(summary.hard_case_count, 5)
          self.assertEqual(
            set(summary.reason_counts.keys()),
            {
              REASON_GAS_OVERRIDE,
              REASON_OSM_HIT_VISION_MISS,
              REASON_UNMAPPED_VISION_HIT,
              REASON_YELLOW_TRANSITION,
              REASON_BORDERLINE_HARD_NEG,
            },
          )
          self.assertGreater(summary.miles, 0.0)

          # Verify PNG keyframes and JSON metadata on hot SSD
          for clip in summary.clips:
            img = Path(clip.image_path)
            self.assertTrue(img.is_file())
            self.assertTrue(img.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue(Path(clip.meta_path).is_file())

          miss_clip = next(c for c in summary.clips if c.reason == REASON_OSM_HIT_VISION_MISS)
          self.assertTrue(miss_clip.clip_meta["is_low_light"])

          # Verify raw files archived to cold_routes_root and cleaned from hot inbox
          cold_dir = cfg.cold_routes_root / seg_id
          self.assertTrue((cold_dir / "fcamera.hevc").is_file())
          self.assertTrue((cold_dir / "rlog.zst").is_file())
          self.assertFalse(seg_dir.exists())

          # Verify FlywheelDB state
          seg_row = db.get_segment(seg_id)
          self.assertIsNotNone(seg_row)
          assert seg_row is not None
          self.assertEqual(seg_row["status"], "archived")
          self.assertEqual(seg_row["hard_case_count"], 5)
          self.assertFalse(seg_row["pruned"])
          self.assertEqual(seg_row["archived_path"], str(cold_dir))
          self.assertEqual(len(db.list_mined_clips(segment_id=seg_id)), 5)
      finally:
        osm_idx.close()

  def test_boring_highway_segment_pruned_and_not_archived(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=True)

      seg_id = "0000037b--i5-cruise--9"
      seg_dir = cfg.inbox_dir / seg_id
      seg_dir.mkdir(parents=True, exist_ok=True)
      (seg_dir / "fcamera.hevc").write_bytes(b"boring-highway-video")

      frames = [self._make_frame(i, i * 0.5, v_ego=29.0, x_north_m=i * 14.5) for i in range(6)]
      with FlywheelDB(cfg.db_path) as db:
        miner = HardCaseMiner(
          db,
          cfg,
          pipeline=_ScriptedPipeline({}),  # type: ignore[arg-type]
          frame_loader_fn=lambda _: iter(frames),
        )
        summary = miner.mine_segment(seg_dir, voltage_mv=12510)

        self.assertEqual(summary.status, "pruned")
        self.assertTrue(summary.pruned)
        self.assertEqual(summary.hard_case_count, 0)
        self.assertIsNone(summary.archived_path)
        self.assertGreater(summary.miles, 0.0)
        self.assertFalse(seg_dir.exists())
        self.assertFalse((cfg.cold_routes_root / seg_id).exists())

        seg_row = db.get_segment(seg_id)
        self.assertIsNotNone(seg_row)
        assert seg_row is not None
        self.assertEqual(seg_row["status"], "pruned")
        self.assertTrue(seg_row["pruned"])
        self.assertIsNone(seg_row["archived_path"])
        self.assertEqual(len(db.list_mined_clips(segment_id=seg_id)), 0)

  def test_model_osm_resolution_and_stdlib_png_fallback(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=False)

      model_file = cfg.models_dir / "v002.onnx"
      model_file.write_bytes(b"fake-onnx")
      osm_file = cfg.osm_dir / "wa_maverick_stops.sqlite"
      osm_file.write_bytes(b"fake-sqlite")

      with FlywheelDB(cfg.db_path) as db:
        db.add_model_version("v002", model_file, "abc123", gates_passed=True, promoted=True, active_on_device=True)
        self.assertEqual(resolve_stage1_model_path(db, cfg), model_file)
        self.assertEqual(resolve_osm_index_path(db, cfg), osm_file)

      # Verify pure-stdlib PNG writer produces a valid PNG header & IEND chunk
      png_out = tmp / "fallback.png"
      _write_minimal_png(np.zeros((12, 16, 3), dtype=np.uint8), png_out)
      raw = png_out.read_bytes()
      self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
      self.assertIn(b"IHDR", raw)
      self.assertIn(b"IEND", raw)

  def test_end_to_end_real_route_loader_with_telemetry_jsonl_and_osm_sqlite(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=True)

      # Build a real on-disk SQLite R-Tree OSM index with a stop sign 110m north
      osm_db = cfg.osm_dir / "wa_maverick_stops.sqlite"
      with OsmSpatialIndex(osm_db, read_only=False) as idx:
        assert idx._conn is not None
        OsmSpatialIndex.create_schema(idx._conn)
        idx._detect_rtree()
        idx.insert_nodes(
          [OsmNodeRecord(node_id=901, lat=_lat_north(110.0), lon=_REF_LON, kind=StopKind.STOP_SIGN, bearing_deg=0.0)]
        )

      # Create a segment with a telemetry.jsonl sidecar approaching the stop sign with no vision lock
      seg_id = "0000037b--real-loader--0"
      seg_dir = cfg.inbox_dir / seg_id
      seg_dir.mkdir(parents=True, exist_ok=True)
      rows = [
        {"timestamp_s": 0.0, "v_ego_mps": 15.0, "lat": _lat_north(0.0), "lon": _REF_LON, "bearing_deg": 0.0, "gas_pressed": False},
        {"timestamp_s": 2.0, "v_ego_mps": 15.0, "lat": _lat_north(30.0), "lon": _REF_LON, "bearing_deg": 0.0, "gas_pressed": False},
        {"timestamp_s": 4.0, "v_ego_mps": 15.0, "lat": _lat_north(60.0), "lon": _REF_LON, "bearing_deg": 0.0, "gas_pressed": False},
      ]
      (seg_dir / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

      with FlywheelDB(cfg.db_path) as db:
        miner = HardCaseMiner(db, cfg, osm_index_path=osm_db)
        summary = miner.mine_segment(seg_dir, voltage_mv=12500)
        self.assertEqual(summary.frames_processed, 3)
        self.assertEqual(summary.status, "archived")
        self.assertGreaterEqual(summary.reason_counts.get(REASON_OSM_HIT_VISION_MISS, 0), 1)
        self.assertTrue((cfg.cold_routes_root / seg_id / "telemetry.jsonl").is_file())
        self.assertFalse(seg_dir.exists())

  def test_mines_regen_ceiling_friction_and_weather_slip_events(self) -> None:
    self.assertIn(REASON_REGEN_CEILING_FRICTION, VALID_MINE_REASONS)
    self.assertIn(REASON_WEATHER_SLIP_EVENT, VALID_MINE_REASONS)
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=True)
      seg_id = "0000037b--v2-triggers--0"
      seg_dir = cfg.inbox_dir / seg_id
      seg_dir.mkdir(parents=True, exist_ok=True)
      (seg_dir / "rlog.zst").write_bytes(b"stub")

      f_regen = ReplayFrame(
        frame_idx=0,
        timestamp_s=0.0,
        rgb_frame=np.full((32, 48, 3), 120, dtype=np.uint8),
        ego=EgoState(
          v_ego_mps=16.0,
          a_ego_mps2=-2.0,
          lat=_lat_north(0.0),
          lon=_REF_LON,
          brake_pressed=True,
          hv_soc_perc=74.5,
          hv_amps_actual=-28.0,
          hv_power_flow_mode="HYBRID_REGEN",
          timestamp_s=0.0,
        ),
        health=HealthSnapshot(cpu_temp_c=55.0, timestamp_s=0.0),
      )
      f_slip = ReplayFrame(
        frame_idx=1,
        timestamp_s=5.0,
        rgb_frame=np.full((32, 48, 3), 120, dtype=np.uint8),
        ego=EgoState(
          v_ego_mps=12.0,
          a_ego_mps2=-1.1,
          lat=_lat_north(50.0),
          lon=_REF_LON,
          esp_active=False,
          wheel_slip_mps=1.8,
          timestamp_s=5.0,
        ),
        map_anchors=[MapAnchor(node_id=88, lat=_lat_north(120.0), lon=_REF_LON, kind=StopKind.STOP_SIGN, d_map_m=70.0)],
        health=HealthSnapshot(cpu_temp_c=55.0, timestamp_s=5.0),
      )

      with FlywheelDB(cfg.db_path) as db:
        miner = HardCaseMiner(
          db,
          cfg,
          miner_cfg=MinerConfig(clip_cooldown_s=1.0, prune_inbox=True),
          pipeline=_ScriptedPipeline({}),  # type: ignore[arg-type]
          frame_loader_fn=lambda _: iter([f_regen, f_slip]),
        )
        summary = miner.mine_segment(seg_dir, voltage_mv=12540)
        self.assertEqual(summary.status, "archived")
        self.assertGreaterEqual(summary.reason_counts.get(REASON_REGEN_CEILING_FRICTION, 0), 1)
        self.assertGreaterEqual(summary.reason_counts.get(REASON_WEATHER_SLIP_EVENT, 0), 1)


if __name__ == "__main__":
  unittest.main()
