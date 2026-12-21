"""Unit tests for CapnpRlogDecoder (`rlog.zst` Cap'n Proto decoding), v2 hard-case triggers, and resilient cold archive."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from bluepilot.selfdrive.anticipate.replay_bench import ReplayFrame
from bluepilot.selfdrive.anticipate.types import EgoState, MapAnchor, StopKind, VisionDetection, WatchdogStatus
from bluepilot.selfdrive.anticipate.vision_daemon import HealthSnapshot
from flywheel.config import FlywheelConfig
from flywheel.hard_case_miner import (
  CapnpRlogDecoder,
  HardCaseMiner,
  MinerConfig,
  REASON_REGEN_CEILING_FRICTION,
  REASON_WEATHER_SLIP_EVENT,
  VALID_MINE_REASONS,
  flush_pending_archives,
)
from flywheel.storage import FlywheelDB, ensure_directories

REPO_ROOT = Path(__file__).resolve().parents[2]
_REF_LAT = 47.37357
_REF_LON = -122.59914


def _make_cfg(tmp: Path) -> FlywheelConfig:
  return FlywheelConfig(
    repo_root=REPO_ROOT,
    hot_root=tmp / "hot",
    cold_routes_root=tmp / "cold_routes",
    gpu_lock_file=tmp / "gpu_work.lock",
    miner_guard_dir=tmp / "no_miner_guard",
  )


class _EmptyPipeline:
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
    return [], WatchdogStatus(infer_ms=10.0, cpu_temp_c=55.0, timestamp_s=timestamp)


def _write_synthetic_rlog_zst(dst: Path) -> Path:
  """Serialize real Cap'n Proto Event messages into a compressed `rlog.zst` file."""
  import zstandard  # type: ignore[import-not-found]

  decoder = CapnpRlogDecoder()
  log_capnp, _ = decoder.load_schemas()

  chunks: list[bytes] = []
  t0_ns = 1_000_000_000_000

  def _add(ev: object) -> None:
    chunks.append(ev.to_bytes())  # type: ignore[attr-defined]

  # Step 0: GPS + Radar + CarStateBP (HV SOC 76.5%!) + CarState (friction braking + left blinker) + AnticipateState + ModelV2
  ev_gps = log_capnp.Event.new_message(logMonoTime=t0_ns)
  gps = ev_gps.init("gpsLocationExternal")
  gps.latitude = _REF_LAT
  gps.longitude = _REF_LON
  gps.bearingDeg = 182.5
  gps.hasFix = True
  _add(ev_gps)

  ev_radar = log_capnp.Event.new_message(logMonoTime=t0_ns + 10_000_000)
  lead1 = ev_radar.init("radarState").init("leadOne")
  lead1.present = True
  lead1.dRel = 24.5
  lead1.vLead = 8.2
  _add(ev_radar)

  ev_bp = log_capnp.Event.new_message(logMonoTime=t0_ns + 20_000_000)
  bp = ev_bp.init("carStateBP")
  hb = bp.init("hybridBattery")
  hb.dataAvailable = True
  hb.socActual = 76.5
  hb.socMaxPerc = 78.0
  hb.voltActual = 252.0
  hb.voltHighLimit = 258.0
  hb.ampsActual = -42.5
  hd = bp.init("hybridDrive")
  hd.dataAvailable = True
  hd.powerFlowMode = "REGEN_BRAKING"
  _add(ev_bp)

  ev_ast = log_capnp.Event.new_message(logMonoTime=t0_ns + 25_000_000)
  ast = ev_ast.init("anticipateState")
  ast.valid = True
  ast.enabled = True
  ast.shadowMode = False
  ast.actuate = True
  ast.state = "mapPreCoast"
  ast.stopKind = "stopSign"
  ast.mapDistM = 85.0
  ast.reason = "regen_ceiling_approach"
  _add(ev_ast)

  ev_cs1 = log_capnp.Event.new_message(logMonoTime=t0_ns + 30_000_000)
  cs1 = ev_cs1.init("carState")
  cs1.vEgo = 15.2
  cs1.aEgo = -2.1
  cs1.gasPressed = False
  cs1.brakePressed = True
  cs1.espActive = False
  cs1.leftBlinker = True
  ws1 = cs1.init("wheelSpeeds")
  ws1.fl = 15.2
  ws1.fr = 15.2
  ws1.rl = 15.2
  ws1.rr = 15.2
  _add(ev_cs1)

  ev_m1 = log_capnp.Event.new_message(logMonoTime=t0_ns + 40_000_000)
  mv1 = ev_m1.init("modelV2")
  mv1.frameDropPerc = 0.0
  mv1.modelExecutionTime = 0.017
  _add(ev_m1)

  # Step 1 (5s later): ESP active + FWD wheel slip delta = 2.0 m/s during deceleration -> weather_slip_event
  t1_ns = t0_ns + 5_000_000_000
  ev_cs2 = log_capnp.Event.new_message(logMonoTime=t1_ns)
  cs2 = ev_cs2.init("carState")
  cs2.vEgo = 11.4
  cs2.aEgo = -1.2
  cs2.gasPressed = False
  cs2.brakePressed = False
  cs2.espActive = True
  cs2.leftBlinker = False
  ws2 = cs2.init("wheelSpeeds")
  ws2.fl = 13.4
  ws2.fr = 13.4
  ws2.rl = 11.4
  ws2.rr = 11.4
  _add(ev_cs2)

  ev_m2 = log_capnp.Event.new_message(logMonoTime=t1_ns + 10_000_000)
  mv2 = ev_m2.init("modelV2")
  mv2.frameDropPerc = 0.0
  mv2.modelExecutionTime = 0.018
  _add(ev_m2)

  cctx = zstandard.ZstdCompressor()
  dst.parent.mkdir(parents=True, exist_ok=True)
  dst.write_bytes(cctx.compress(b"".join(chunks)))
  return dst


class TestCapnpRlogDecoderAndV2Miner(unittest.TestCase):
  def test_valid_mine_reasons_includes_v2_triggers(self) -> None:
    self.assertIn(REASON_REGEN_CEILING_FRICTION, VALID_MINE_REASONS)
    self.assertIn(REASON_WEATHER_SLIP_EVENT, VALID_MINE_REASONS)
    self.assertIn("safety_invariant_trip", VALID_MINE_REASONS)
    self.assertEqual(len(VALID_MINE_REASONS), 8)

  def test_decode_events_mock_stream_extracts_all_required_signals(self) -> None:
    events = [
      SimpleNamespace(
        which=lambda: "liveLocationKalman",
        logMonoTime=100_000_000_000,
        liveLocationKalman=SimpleNamespace(
          positionGeodetic=SimpleNamespace(value=[47.6062, -122.3321, 15.0], valid=True),
          calibratedOrientationNED=SimpleNamespace(value=[0.0, 0.0, 1.5707963]),
        ),
      ),
      SimpleNamespace(
        which=lambda: "carStateBP",
        logMonoTime=100_010_000_000,
        carStateBP=SimpleNamespace(
          hybridBattery=SimpleNamespace(
            dataAvailable=True,
            socActual=74.8,
            socMaxPerc=78.0,
            voltActual=250.5,
            voltHighLimit=258.0,
            ampsActual=-35.2,
          ),
          hybridDrive=SimpleNamespace(powerFlowMode="REGEN"),
        ),
      ),
      SimpleNamespace(
        which=lambda: "radarState",
        logMonoTime=100_020_000_000,
        radarState=SimpleNamespace(
          leadOne=SimpleNamespace(present=True, dRel=19.4, vLead=6.5),
        ),
      ),
      SimpleNamespace(
        which=lambda: "anticipateState",
        logMonoTime=100_030_000_000,
        anticipateState=SimpleNamespace(
          valid=True,
          enabled=True,
          shadowMode=False,
          actuate=True,
          state="visionConfirmedBraking",
          stopKind="trafficSignal",
          lightState="red",
          mapDistM=52.0,
          visionDistM=49.5,
          fusedDistM=50.5,
          aTargetMps2=-1.4,
          reason="red_signal",
        ),
      ),
      SimpleNamespace(
        which=lambda: "carState",
        logMonoTime=100_040_000_000,
        carState=SimpleNamespace(
          vEgo=14.0,
          aEgo=-1.9,
          yawRate=0.02,
          gasPressed=False,
          brakePressed=True,
          espActive=True,
          standstill=False,
          leftBlinker=True,
          rightBlinker=False,
          wheelSpeeds=SimpleNamespace(fl=15.8, fr=15.6, rl=14.0, rr=14.0),
          cruiseState=SimpleNamespace(enabled=True, speed=18.0),
          vCruise=65.0,
        ),
      ),
      SimpleNamespace(
        which=lambda: "modelV2",
        logMonoTime=100_050_000_000,
        modelV2=SimpleNamespace(frameDropPerc=0.0, frameAge=0, modelExecutionTime=0.016),
      ),
    ]

    records = CapnpRlogDecoder.decode_events(events)
    self.assertEqual(len(records), 1)
    r = records[0]
    self.assertAlmostEqual(r["v_ego_mps"], 14.0, places=2)
    self.assertAlmostEqual(r["a_ego_mps2"], -1.9, places=2)
    self.assertTrue(r["brake_pressed"])
    self.assertTrue(r["esp_active"])
    self.assertTrue(r["left_blinker"])
    self.assertAlmostEqual(r["wheel_slip_mps"], 1.7, places=2)
    self.assertAlmostEqual(r["hv_soc_perc"], 74.8, places=2)
    self.assertAlmostEqual(r["hv_amps_actual"], -35.2, places=2)
    self.assertEqual(r["hv_power_flow_mode"], "REGEN")
    self.assertAlmostEqual(r["lat"], 47.6062, places=4)
    self.assertAlmostEqual(r["lon"], -122.3321, places=4)
    self.assertAlmostEqual(r["bearing_deg"], 90.0, places=1)
    self.assertTrue(r["lead_present"])
    self.assertAlmostEqual(r["lead_d_rel_m"], 19.4, places=2)
    self.assertAlmostEqual(r["lead_v_lead_mps"], 6.5, places=2)
    self.assertEqual(r["anticipate_state"]["state"], "visionConfirmedBraking")

  @unittest.skipUnless(CapnpRlogDecoder.is_available(), "pycapnp + zstandard not installed")
  def test_real_capnp_rlog_zst_roundtrip_and_v2_mining_triggers(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=True)

      seg_id = "00000900--capnp-v2--0"
      seg_dir = cfg.inbox_dir / seg_id
      rlog_path = _write_synthetic_rlog_zst(seg_dir / "rlog.zst")

      # Direct decoder verification
      decoder = CapnpRlogDecoder()
      recs = decoder.decode_telemetry_records(rlog_path)
      self.assertEqual(len(recs), 2)
      self.assertAlmostEqual(recs[0]["v_ego_mps"], 15.2, places=2)
      self.assertAlmostEqual(recs[0]["hv_soc_perc"], 76.5, places=2)
      self.assertAlmostEqual(recs[0]["hv_amps_actual"], -42.5, places=2)
      self.assertEqual(recs[0]["hv_power_flow_mode"], "REGEN_BRAKING")
      self.assertTrue(recs[0]["left_blinker"])
      self.assertAlmostEqual(recs[0]["lat"], _REF_LAT, places=4)
      self.assertAlmostEqual(recs[0]["lead_d_rel_m"], 24.5, places=2)
      self.assertEqual(recs[0]["anticipate_state"]["state"], "mapPreCoast")
      self.assertTrue(recs[1]["esp_active"])
      self.assertAlmostEqual(recs[1]["wheel_slip_mps"], 2.0, places=2)

      # End-to-end HardCaseMiner directly over the real .rlog.zst
      with FlywheelDB(cfg.db_path) as db:
        miner = HardCaseMiner(
          db,
          cfg,
          miner_cfg=MinerConfig(clip_cooldown_s=1.0, prune_inbox=True),
          pipeline=_EmptyPipeline(),  # type: ignore[arg-type]
        )
        summary = miner.mine_segment(seg_dir, voltage_mv=12580)
        self.assertEqual(summary.frames_processed, 2)
        self.assertEqual(summary.status, "archived")
        self.assertGreaterEqual(summary.reason_counts.get(REASON_REGEN_CEILING_FRICTION, 0), 1)
        self.assertGreaterEqual(summary.reason_counts.get(REASON_WEATHER_SLIP_EVENT, 0), 1)
        self.assertTrue((cfg.cold_routes_root / seg_id / "rlog.zst").is_file())
        self.assertFalse(seg_dir.exists())

  @unittest.skipUnless(CapnpRlogDecoder.is_available(), "pycapnp + zstandard not installed")
  def test_decodes_real_pulled_maverick_qlog_if_present(self) -> None:
    real_qlog = REPO_ROOT / "routes" / "0000037b--f0ccc07279--4" / "qlog.zst"
    if not real_qlog.is_file():
      self.skipTest("Sample pulled Maverick qlog.zst not present in workspace")
    decoder = CapnpRlogDecoder()
    records = decoder.decode_telemetry_records(real_qlog, max_records=25)
    self.assertEqual(len(records), 25)
    # Real WA GPS fix from Jared's Maverick Hybrid
    has_wa_gps = any(45.0 <= r["lat"] <= 49.5 and -125.0 <= r["lon"] <= -116.5 for r in records)
    self.assertTrue(has_wa_gps)

  def test_graceful_fallback_when_pycapnp_unavailable(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=True)
      seg_dir = cfg.inbox_dir / "00000901--fallback--0"
      seg_dir.mkdir(parents=True, exist_ok=True)
      rows = [
        {"timestamp_s": 0.0, "v_ego_mps": 12.0, "lat": _REF_LAT, "lon": _REF_LON, "bearing_deg": 0.0},
        {"timestamp_s": 1.0, "v_ego_mps": 12.0, "lat": _REF_LAT, "lon": _REF_LON, "bearing_deg": 0.0},
      ]
      (seg_dir / "telemetry.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

      with mock.patch.object(CapnpRlogDecoder, "is_available", return_value=False):
        with FlywheelDB(cfg.db_path) as db:
          miner = HardCaseMiner(db, cfg, pipeline=_EmptyPipeline())  # type: ignore[arg-type]
          summary = miner.mine_segment(seg_dir)
          self.assertEqual(summary.frames_processed, 2)
          self.assertEqual(summary.status, "pruned")

  def test_cold_archive_offline_stages_in_routes_pending_archive_and_flushes(self) -> None:
    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=False)

      seg_id = "00000902--usb-offline--1"
      seg_dir = cfg.inbox_dir / seg_id
      seg_dir.mkdir(parents=True, exist_ok=True)
      (seg_dir / "rlog.zst").write_bytes(b"payload-bytes-abc")

      slip_frame = ReplayFrame(
        frame_idx=0,
        timestamp_s=1.0,
        rgb_frame=np.full((32, 48, 3), 90, dtype=np.uint8),
        ego=EgoState(
          v_ego_mps=14.0,
          a_ego_mps2=-1.8,
          lat=_REF_LAT,
          lon=_REF_LON,
          brake_pressed=True,
          esp_active=True,
          wheel_slip_mps=1.9,
          hv_soc_perc=75.0,
          timestamp_s=1.0,
        ),
        map_anchors=[MapAnchor(node_id=77, lat=_REF_LAT, lon=_REF_LON, kind=StopKind.STOP_SIGN, d_map_m=60.0)],
        health=HealthSnapshot(cpu_temp_c=55.0, timestamp_s=1.0),
      )

      def _usb_offline_copy(_src: Path, _dst: Path) -> Path:
        raise OSError("USB E: drive offline")

      with FlywheelDB(cfg.db_path) as db:
        miner = HardCaseMiner(
          db,
          cfg,
          pipeline=_EmptyPipeline(),  # type: ignore[arg-type]
          frame_loader_fn=lambda _: iter([slip_frame]),
          archive_copy_fn=_usb_offline_copy,
        )
        summary = miner.mine_segment(seg_dir, voltage_mv=12520)
        # Did NOT crash; staged safely into hot routes_pending_archive/
        self.assertEqual(summary.status, "pending_archive")
        self.assertGreaterEqual(summary.hard_case_count, 2)
        pending_dir = cfg.pending_archive_dir / seg_id
        self.assertEqual(summary.archived_path, str(pending_dir))
        self.assertTrue((pending_dir / "rlog.zst").is_file())
        self.assertFalse(seg_dir.exists())

        # Once USB E: comes back online, flush_pending_archives moves it to cold_routes_root
        flushed = flush_pending_archives(db, cfg)
        self.assertEqual(flushed["moved"], [seg_id])
        self.assertEqual(flushed["failed"], [])
        self.assertTrue((cfg.cold_routes_root / seg_id / "rlog.zst").is_file())
        self.assertFalse(pending_dir.exists())
        seg_row = db.get_segment(seg_id)
        assert seg_row is not None
        self.assertEqual(seg_row["status"], "archived")
        self.assertEqual(seg_row["archived_path"], str(cfg.cold_routes_root / seg_id))

  def test_truncated_rlog_recovery_and_segment_rt_telemetry_into_graduation(self) -> None:
    if not CapnpRlogDecoder.is_available():
      self.skipTest("pycapnp and zstandard required")
    import zstandard as zstd
    from flywheel.graduation import evaluate_shadow_graduation

    dec = CapnpRlogDecoder()
    log_capnp, _ = dec.load_schemas()
    chunks: list[bytes] = []

    e_init = log_capnp.Event.new_message()
    e_init.logMonoTime = 1_000_000_000
    init_msg = e_init.init("initData")
    init_msg.gitCommit = "abc123456789deadbeef"
    chunks.append(e_init.to_bytes())

    e_cs = log_capnp.Event.new_message()
    e_cs.logMonoTime = 1_100_000_000
    cs = e_cs.init("carState")
    cs.vEgo = 15.0
    cs.cruiseState.enabled = True
    chunks.append(e_cs.to_bytes())

    e_oe = log_capnp.Event.new_message()
    e_oe.logMonoTime = 1_200_000_000
    evs = e_oe.init("onroadEvents", 2)
    evs[0].name = "selfdrivedLagging"
    evs[1].name = "controlsMismatch"
    chunks.append(e_oe.to_bytes())

    e_ant = log_capnp.Event.new_message()
    e_ant.logMonoTime = 1_300_000_000
    ant = e_ant.init("anticipateState")
    ant.valid = True
    ant.enabled = True
    ant.shadowMode = True
    ant.watchdogMode = "disabled"
    ant.state = "clear"
    ant.inferMs = 95.0
    chunks.append(e_ant.to_bytes())

    e_mv2 = log_capnp.Event.new_message()
    e_mv2.logMonoTime = 1_400_000_000
    mv2 = e_mv2.init("modelV2")
    mv2.frameDropPerc = 0.0
    mv2.frameAge = 0
    mv2.modelExecutionTime = 0.02
    chunks.append(e_mv2.to_bytes())

    # Add a trailing event and chop 15 bytes so the tail message is truncated
    e_tail = log_capnp.Event.new_message()
    e_tail.logMonoTime = 1_500_000_000
    e_tail.init("modelV2").frameDropPerc = 0.0
    raw = b"".join(chunks) + e_tail.to_bytes()[:-15]

    with tempfile.TemporaryDirectory() as td:
      tmp = Path(td)
      cfg = _make_cfg(tmp)
      ensure_directories(cfg, include_cold=True)
      seg_id = "00000999--trunc--0"
      seg_dir = cfg.inbox_dir / seg_id
      seg_dir.mkdir(parents=True, exist_ok=True)
      rlog_path = seg_dir / "rlog.zst"
      rlog_path.write_bytes(zstd.ZstdCompressor().compress(raw))

      # Direct decoder must recover all 5 leading events cleanly & report truncated=True
      recs, summary = dec.decode_telemetry_with_summary(rlog_path)
      self.assertTrue(summary["truncated"])
      self.assertGreaterEqual(len(recs), 1)
      self.assertEqual(str(summary["git_commit"])[:12], "abc123456789")
      self.assertGreaterEqual(int(summary["anticipate_frames"]), 1)
      self.assertGreaterEqual(int(summary["selfdrived_lag_count"]), 1)
      self.assertGreaterEqual(int(summary["controls_mismatch_count"]), 1)
      self.assertGreaterEqual(int(summary["watchdog_disabled_count"]), 1)

      # Mining persists RT telemetry + git_commit + anticipate_frames into FlywheelDB -> graduation blocks!
      with FlywheelDB(cfg.db_path) as db:
        miner = HardCaseMiner(db, cfg, pipeline=_EmptyPipeline())  # type: ignore[arg-type]
        miner.mine_segment(seg_dir, voltage_mv=12550)
        seg = db.get_segment(seg_id)
        assert seg is not None
        self.assertEqual(seg["git_commit"][:12], "abc123456789")
        self.assertGreaterEqual(seg["anticipate_frames"], 1)
        self.assertGreaterEqual(seg["selfdrived_lag_count"], 1)
        self.assertGreaterEqual(seg["controls_mismatch_count"], 1)
        self.assertGreaterEqual(seg["watchdog_disabled_count"], 1)

        grad = evaluate_shadow_graduation(db)
        self.assertFalse(grad["active_ready"])
        self.assertFalse(grad["gates"]["rt_health_clean"])
        self.assertFalse(grad["gates"]["safety_and_watchdog_clean"])


if __name__ == "__main__":
  unittest.main()
