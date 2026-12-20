"""CPU-only Hard-Case Miner for the Maverick Continuous Self-Improving Flywheel.

Runs the active Stage-1 ONNX detector (`bluepilot.selfdrive.anticipate.vision_daemon`),
offline Washington OSM spatial anchor (`map_anchor`), and `AnticipatePlanner` over
each synced driving segment (strictly CPU-only — never contends with RTX 5080 or
Doomsday miner), extracting PNG keyframes and metadata for 5 hard-case triggers:

  1. `gas_override` — driver pressed gas during active pre-coast/braking/hold.
  2. `osm_hit_vision_miss` — OSM mapped stop/signal ahead (<=120 m) unconfirmed by
     vision down to <=70 m (captures WA night glare, rain, fog, tree occlusion).
  3. `unmapped_vision_hit` — vision locked a stop sign with no OSM anchor within 180 m.
  4. `yellow_transition` — traffic light entered YELLOW or planner entered YELLOW_COMMIT.
  5. `borderline_or_hard_negative` — confidence in [0.20, 0.45] or traffic-light hit
     far from any mapped OSM signal (surfaces OM-3 markers, mailboxes, glare traps).

Segments containing >= 1 hard case are archived to cold storage (`Z:\\MaverickPilot\\routes\\`)
and cleaned from hot SSD `inbox/`; boring straight-highway segments are logged and pruned.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import shutil
import struct
from typing import Any
import zlib

import numpy as np

from bluepilot.selfdrive.anticipate.map_anchor import MapAnchorTracker, OsmSpatialIndex
from bluepilot.selfdrive.anticipate.planner import AnticipatePlanner
from bluepilot.selfdrive.anticipate.replay_bench import METERS_PER_MILE, RealRouteLoader, ReplayFrame
from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  HybridRegenConfig,
  MapAnchor,
  RegenProfile,
  StopKind,
  TrafficLightState,
  VisionDetection,
)
from bluepilot.selfdrive.anticipate.vision_daemon import (
  COMMA4_STAGE1_INPUT_HW,
  SignVisionPipeline,
  Stage1Config,
  Stage1Detector,
  Stage2CropClassifier,
)
from flywheel.config import FlywheelConfig
from flywheel.storage import FlywheelDB, ensure_directories

REASON_GAS_OVERRIDE = "gas_override"
REASON_OSM_HIT_VISION_MISS = "osm_hit_vision_miss"
REASON_UNMAPPED_VISION_HIT = "unmapped_vision_hit"
REASON_YELLOW_TRANSITION = "yellow_transition"
REASON_BORDERLINE_HARD_NEG = "borderline_or_hard_negative"

VALID_MINE_REASONS: frozenset[str] = frozenset(
  {
    REASON_GAS_OVERRIDE,
    REASON_OSM_HIT_VISION_MISS,
    REASON_UNMAPPED_VISION_HIT,
    REASON_YELLOW_TRANSITION,
    REASON_BORDERLINE_HARD_NEG,
  }
)

_ACTIONABLE_OSM_KINDS: frozenset[StopKind] = frozenset(
  {
    StopKind.STOP_SIGN,
    StopKind.TRAFFIC_SIGNAL,
    StopKind.RAILWAY_CROSSING,
  }
)


@dataclass(slots=True)
class MinerConfig:
  """Thresholds and storage lifecycle controls for CPU-only hard-case mining."""

  osm_miss_watch_dist_m: float = 120.0
  osm_miss_trigger_dist_m: float = 70.0
  osm_miss_min_dist_m: float = 5.0
  unmapped_min_hits: int = 3
  unmapped_min_conf: float = 0.50
  borderline_conf_min: float = 0.20
  borderline_conf_max: float = 0.45
  far_signal_min_conf: float = 0.25
  far_signal_osm_radius_m: float = 220.0
  low_light_luma_threshold: float = 55.0
  clip_cooldown_s: float = 4.0
  max_clips_per_segment: int = 40
  prune_inbox: bool = True
  stage1_conf_threshold: float = 0.20
  stage1_phase: int = 3
  max_frames: int | None = None
  fps_fallback: float = 20.0


@dataclass(slots=True)
class MinedClipResult:
  """One extracted hard-case keyframe clip written to disk and `mined_clips`."""

  clip_id: str
  segment_id: str
  frame_idx: int
  timestamp_s: float
  reason: str
  image_path: str
  meta_path: str
  clip_meta: dict[str, Any] = field(default_factory=dict)

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


@dataclass(slots=True)
class SegmentMineSummary:
  """End-to-end outcome for mining and archiving/pruning one route segment."""

  segment_id: str
  route_id: str
  frames_processed: int
  miles: float
  hard_case_count: int
  reason_counts: dict[str, int]
  clips: list[MinedClipResult]
  status: str
  archived_path: str | None
  pruned: bool

  def to_dict(self) -> dict[str, Any]:
    return {
      "segment_id": self.segment_id,
      "route_id": self.route_id,
      "frames_processed": self.frames_processed,
      "miles": round(self.miles, 4),
      "hard_case_count": self.hard_case_count,
      "reason_counts": dict(self.reason_counts),
      "clips": [c.to_dict() for c in self.clips],
      "status": self.status,
      "archived_path": self.archived_path,
      "pruned": self.pruned,
    }


def _write_minimal_png(rgb_u8: np.ndarray, dst: Path) -> None:
  """Pure-stdlib 24-bit RGB PNG writer (zero PIL/cv2 dependency fallback)."""
  h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
  raw_rows = bytearray()
  contig = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
  for row in range(h):
    raw_rows.append(0)  # PNG filter type 0 (None)
    raw_rows.extend(contig[row].tobytes())

  def _chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

  ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
  idat = zlib.compress(bytes(raw_rows), level=6)
  png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
  dst.write_bytes(png_bytes)


def save_rgb_png(rgb_frame: np.ndarray, dst_path: str | Path) -> Path:
  """Save an HxWx3 RGB uint8 frame to PNG atomically using PIL, cv2, or stdlib PNG."""
  dst = Path(dst_path)
  dst.parent.mkdir(parents=True, exist_ok=True)
  arr = np.asarray(rgb_frame, dtype=np.uint8)
  if arr.ndim == 2:
    arr = np.stack([arr, arr, arr], axis=-1)
  elif arr.ndim == 3 and arr.shape[2] > 3:
    arr = arr[:, :, :3]

  tmp = dst.with_suffix(".tmp.png")
  try:
    try:
      from PIL import Image  # type: ignore[import-not-found]
      Image.fromarray(arr).save(str(tmp), format="PNG")
    except ImportError:
      try:
        import cv2  # type: ignore[import-not-found]
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(tmp), bgr):
          _write_minimal_png(arr, tmp)
      except ImportError:
        _write_minimal_png(arr, tmp)
    tmp.replace(dst)
  finally:
    if tmp.exists():
      tmp.unlink()
  return dst


def resolve_stage1_model_path(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  override: str | Path | None = None,
) -> Path | None:
  """Locate the active Stage-1 ONNX weights (override -> DB active -> hot models -> repo)."""
  candidates: list[Path] = []
  if override is not None:
    candidates.append(Path(override))
  active = db.get_active_model_version()
  if active and active.get("onnx_path"):
    candidates.append(Path(str(active["onnx_path"])))
  candidates.append(cfg.models_dir / cfg.device_model_filename)
  candidates.append(cfg.repo_root / "models" / cfg.device_model_filename)
  for cand in candidates:
    if cand.is_file() and cand.stat().st_size > 0:
      return cand
  return None


def resolve_osm_index_path(
  db: FlywheelDB,
  cfg: FlywheelConfig,
  override: str | Path | None = None,
) -> Path | None:
  """Locate the offline Washington OSM SQLite R-Tree database."""
  candidates: list[Path] = []
  if override is not None:
    candidates.append(Path(override))
  latest_osm = db.get_latest_osm_run()
  if latest_osm and latest_osm.get("db_path"):
    candidates.append(Path(str(latest_osm["db_path"])))
  candidates.extend(
    [
      cfg.osm_dir / "wa_maverick_stops.sqlite",
      cfg.osm_dir / cfg.device_osm_filename,
      cfg.repo_root / "data" / "wa_maverick_stops.sqlite",
      cfg.repo_root / "data" / cfg.device_osm_filename,
    ]
  )
  for cand in candidates:
    if cand.is_file() and cand.stat().st_size > 0:
      return cand
  return None


def _compute_mean_luma(rgb_frame: np.ndarray) -> float:
  if rgb_frame.size == 0:
    return 0.0
  # Subsample stride 8 for fast CPU-only brightness estimation
  sub = rgb_frame[::8, ::8]
  if sub.ndim == 3 and sub.shape[2] >= 3:
    luma = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    return float(np.mean(luma))
  return float(np.mean(sub))


def _is_within_dir(child: Path, parent: Path) -> bool:
  try:
    child.resolve().relative_to(parent.resolve())
    return True
  except ValueError:
    return False


def _copy_segment_to_cold_archive(segment_dir: Path, cold_dest: Path) -> Path:
  """Copy raw segment files into cold archive directory with size verification."""
  cold_dest.mkdir(parents=True, exist_ok=True)
  if segment_dir.resolve() == cold_dest.resolve():
    return cold_dest

  for item in sorted(segment_dir.iterdir()):
    if not item.is_file():
      continue
    dst_file = cold_dest / item.name
    if dst_file.exists() and dst_file.stat().st_size == item.stat().st_size:
      continue
    tmp_file = cold_dest / f"{item.name}.part"
    shutil.copy2(item, tmp_file)
    if tmp_file.stat().st_size != item.stat().st_size:
      tmp_file.unlink(missing_ok=True)
      raise OSError(f"Size mismatch archiving {item} -> {dst_file}")
    tmp_file.replace(dst_file)
  return cold_dest


def _derive_route_id(segment_id: str) -> str:
  parts = segment_id.rsplit("--", 1)
  if len(parts) == 2 and parts[1].isdigit():
    return parts[0]
  return segment_id


class HardCaseMiner:
  """CPU-only segment hard-case miner, keyframe extractor, and archive/prune manager."""

  def __init__(
    self,
    db: FlywheelDB,
    cfg: FlywheelConfig,
    *,
    miner_cfg: MinerConfig | None = None,
    stage1_model_path: str | Path | None = None,
    osm_index_path: str | Path | None = None,
    pipeline: SignVisionPipeline | None = None,
    osm_index: OsmSpatialIndex | None = None,
    frame_loader_fn: Callable[[Path], Iterable[ReplayFrame]] | None = None,
    save_png_fn: Callable[[np.ndarray, Path], Path] = save_rgb_png,
  ) -> None:
    self.db = db
    self.cfg = cfg
    self.miner_cfg = miner_cfg or MinerConfig()
    self._stage1_model_override = stage1_model_path
    self._osm_path_override = osm_index_path
    self._injected_pipeline = pipeline
    self._injected_osm = osm_index
    self._frame_loader_fn = frame_loader_fn
    self._save_png_fn = save_png_fn

  def _build_pipeline(self) -> SignVisionPipeline:
    if self._injected_pipeline is not None:
      return self._injected_pipeline
    model_path = resolve_stage1_model_path(self.db, self.cfg, self._stage1_model_override)
    s1_cfg = Stage1Config(
      model_path=model_path,
      input_hw=COMMA4_STAGE1_INPUT_HW,
      phase=self.miner_cfg.stage1_phase,
      conf_threshold=self.miner_cfg.stage1_conf_threshold,
      preferred_backend="auto",
    )
    return SignVisionPipeline(
      stage1=Stage1Detector(config=s1_cfg),
      stage2=Stage2CropClassifier(enable_hsv_sanity_check=True),
      apply_isolation=False,
    )

  def _open_osm_index(self) -> tuple[OsmSpatialIndex | None, bool]:
    if self._injected_osm is not None:
      return self._injected_osm, False
    osm_path = resolve_osm_index_path(self.db, self.cfg, self._osm_path_override)
    if osm_path is None:
      return None, False
    idx = OsmSpatialIndex(osm_path, read_only=True)
    if not idx.is_available:
      idx.close()
      return None, False
    return idx, True

  def _iter_segment_frames(self, segment_dir: Path, osm_path: Path | None) -> Iterable[ReplayFrame]:
    if self._frame_loader_fn is not None:
      return self._frame_loader_fn(segment_dir)
    loader = RealRouteLoader(segment_dir, osm_index_path=osm_path)
    return loader.iter_frames(max_frames=self.miner_cfg.max_frames, fps=self.miner_cfg.fps_fallback)

  def mine_segment(
    self,
    segment_dir: str | Path,
    *,
    segment_id: str | None = None,
    route_id: str | None = None,
    voltage_mv: int | None = None,
  ) -> SegmentMineSummary:
    """Mine one synced segment for hard cases, save PNGs, archive or prune raw files."""
    seg_path = Path(segment_dir)
    seg_id = segment_id or seg_path.name
    r_id = route_id or _derive_route_id(seg_id)
    ensure_directories(self.cfg, include_cold=False)

    mcfg = self.miner_cfg
    pipeline = self._build_pipeline()
    planner = AnticipatePlanner(HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID))

    osm_index, owns_osm = self._open_osm_index()
    tracker = MapAnchorTracker(osm_index, query_radius_m=mcfg.far_signal_osm_radius_m) if osm_index is not None else None
    osm_available = osm_index is not None and osm_index.is_available
    osm_path_for_loader = None if self._injected_osm is not None else resolve_osm_index_path(
      self.db, self.cfg, self._osm_path_override
    )

    clips: list[MinedClipResult] = []
    reason_counts: dict[str, int] = {}
    frames_processed = 0
    traveled_m = 0.0
    prev_ts: float | None = None

    # Stateful trackers for deduplication & transition detection
    prev_planner_state: AnticipateStateCode = AnticipateStateCode.CLEAR
    prev_light_states: dict[int, TrafficLightState] = {}
    watched_osm_nodes: dict[int, dict[str, Any]] = {}
    last_emitted_ts: dict[tuple[str, int], float] = {}

    def _can_emit(reason: str, key_id: int, ts_s: float) -> bool:
      if len(clips) >= mcfg.max_clips_per_segment:
        return False
      prev_emit = last_emitted_ts.get((reason, key_id))
      if prev_emit is not None and (ts_s - prev_emit) < mcfg.clip_cooldown_s:
        return False
      return True

    def _record_clip(
      rf: ReplayFrame,
      reason: str,
      key_id: int,
      detections: Sequence[VisionDetection],
      anchor: MapAnchor | None,
      decision: AnticipateDecision,
      extra_meta: dict[str, Any] | None = None,
    ) -> None:
      if not _can_emit(reason, key_id, rf.timestamp_s):
        return
      last_emitted_ts[(reason, key_id)] = rf.timestamp_s
      clip_id = f"{seg_id}__f{rf.frame_idx:05d}__{reason}"
      out_dir = self.cfg.mined_dir / seg_id
      img_path = out_dir / f"{clip_id}.png"
      meta_path = out_dir / f"{clip_id}.json"

      self._save_png_fn(rf.rgb_frame, img_path)
      mean_luma = round(_compute_mean_luma(rf.rgb_frame), 2)
      clip_meta: dict[str, Any] = {
        "clip_id": clip_id,
        "segment_id": seg_id,
        "route_id": r_id,
        "frame_idx": rf.frame_idx,
        "timestamp_s": round(rf.timestamp_s, 3),
        "reason": reason,
        "v_ego_mps": round(rf.ego.v_ego_mps, 3),
        "lat": rf.ego.lat,
        "lon": rf.ego.lon,
        "bearing_deg": round(rf.ego.bearing_deg, 2),
        "gas_pressed": bool(rf.ego.gas_pressed),
        "planner_state": decision.state.name,
        "map_anchor": anchor.to_dict() if anchor is not None else None,
        "detections": [d.to_dict() for d in detections],
        "mean_luma": mean_luma,
        "is_low_light": mean_luma < mcfg.low_light_luma_threshold,
      }
      if extra_meta:
        clip_meta.update(extra_meta)

      meta_path.parent.mkdir(parents=True, exist_ok=True)
      meta_path.write_text(json.dumps(clip_meta, indent=2) + "\n", encoding="utf-8")

      self.db.add_mined_clip(
        clip_id=clip_id,
        segment_id=seg_id,
        frame_idx=rf.frame_idx,
        reason=reason,
        image_path=img_path,
        clip_meta=clip_meta,
      )
      reason_counts[reason] = reason_counts.get(reason, 0) + 1
      clips.append(
        MinedClipResult(
          clip_id=clip_id,
          segment_id=seg_id,
          frame_idx=rf.frame_idx,
          timestamp_s=rf.timestamp_s,
          reason=reason,
          image_path=str(img_path),
          meta_path=str(meta_path),
          clip_meta=clip_meta,
        )
      )

    try:
      for rf in self._iter_segment_frames(seg_path, osm_path_for_loader):
        frames_processed += 1
        dt = max(0.01, min(1.0, rf.timestamp_s - prev_ts)) if prev_ts is not None else (1.0 / mcfg.fps_fallback)
        if prev_ts is not None:
          traveled_m += max(0.0, rf.ego.v_ego_mps) * dt
        prev_ts = rf.timestamp_s

        # Resolve OSM map anchors (prefer injected/pre-attached anchors, else live tracker query)
        anchors: list[MapAnchor] = list(rf.map_anchors)
        if not anchors and tracker is not None and rf.ego.gps_valid:
          anchors = tracker.query_candidates(rf.ego.lat, rf.ego.lon, rf.ego.bearing_deg, rf.ego.v_ego_mps)
        primary_anchor = anchors[0] if anchors else None
        has_osm_signal = any(a.kind == StopKind.TRAFFIC_SIGNAL for a in anchors)
        has_osm_stop = any(a.kind == StopKind.STOP_SIGN and 0.0 <= a.d_map_m <= 180.0 for a in anchors)

        detections, wd_status = pipeline.process_frame(
          rf.rgb_frame,
          v_ego=rf.ego.v_ego_mps,
          yaw_rate=rf.ego.yaw_rate_rad_s,
          timestamp=rf.timestamp_s,
          health=rf.health,
        )
        decision = planner.update(
          rf.ego,
          primary_anchor,
          detections,
          wd_status,
          enabled=True,
          shadow_mode=True,
          dt=dt,
        )

        # Trigger 1: gas_override during active pre-coast / braking / hold
        was_active_stop = prev_planner_state in (
          AnticipateStateCode.MAP_PRE_COAST,
          AnticipateStateCode.VISION_CONFIRMED_BRAKING,
          AnticipateStateCode.STOPPED_HOLD,
        )
        if (was_active_stop and rf.ego.gas_pressed) or (
          decision.state == AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
          and prev_planner_state != AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
        ):
          override_node = primary_anchor.node_id if primary_anchor is not None else 0
          _record_clip(
            rf,
            REASON_GAS_OVERRIDE,
            override_node,
            detections,
            primary_anchor,
            decision,
            {"prev_state": prev_planner_state.name},
          )

        # Trigger 2: osm_hit_vision_miss (OSM stop/signal <=120m unconfirmed by vision at <=70m)
        for anc in anchors:
          if anc.kind not in _ACTIONABLE_OSM_KINDS:
            continue
          if 0.0 <= anc.d_map_m <= mcfg.osm_miss_watch_dist_m:
            entry = watched_osm_nodes.setdefault(anc.node_id, {"seen_vision": False, "emitted": False, "kind": anc.kind})
            matched = any(
              d.resolved_stop_kind == anc.kind and d.confidence >= 0.35 and d.in_forward_cone
              for d in detections
            )
            if matched:
              entry["seen_vision"] = True
            elif (
              not entry["seen_vision"]
              and not entry["emitted"]
              and mcfg.osm_miss_min_dist_m <= anc.d_map_m <= mcfg.osm_miss_trigger_dist_m
            ):
              entry["emitted"] = True
              _record_clip(
                rf,
                REASON_OSM_HIT_VISION_MISS,
                anc.node_id,
                detections,
                anc,
                decision,
                {"missed_node_id": anc.node_id, "missed_kind": anc.kind.name, "d_map_m": round(anc.d_map_m, 2)},
              )

        # Trigger 3: unmapped_vision_hit (locked stop sign with no OSM match)
        if not has_osm_stop:
          for det in detections:
            if (
              det.resolved_stop_kind == StopKind.STOP_SIGN
              and det.in_forward_cone
              and det.hits >= mcfg.unmapped_min_hits
              and det.confidence >= mcfg.unmapped_min_conf
            ):
              _record_clip(
                rf,
                REASON_UNMAPPED_VISION_HIT,
                det.track_id,
                detections,
                primary_anchor,
                decision,
                {"track_id": det.track_id, "vision_conf": round(det.confidence, 3), "hits": det.hits},
              )
              break

        # Trigger 4: yellow_transition (light enters YELLOW or planner enters YELLOW_COMMIT)
        yellow_triggered = False
        if (
          decision.state == AnticipateStateCode.YELLOW_COMMIT
          and prev_planner_state != AnticipateStateCode.YELLOW_COMMIT
        ):
          yellow_triggered = True
          _record_clip(
            rf,
            REASON_YELLOW_TRANSITION,
            primary_anchor.node_id if primary_anchor is not None else 0,
            detections,
            primary_anchor,
            decision,
            {"trigger": "yellow_commit"},
          )

        for det in detections:
          if det.resolved_stop_kind != StopKind.TRAFFIC_SIGNAL:
            continue
          prev_light = prev_light_states.get(det.track_id, TrafficLightState.UNKNOWN)
          prev_light_states[det.track_id] = det.light_state
          if not yellow_triggered and det.light_state == TrafficLightState.YELLOW and prev_light != TrafficLightState.YELLOW:
            yellow_triggered = True
            _record_clip(
              rf,
              REASON_YELLOW_TRANSITION,
              det.track_id,
              detections,
              primary_anchor,
              decision,
              {"trigger": "light_to_yellow", "prev_light": prev_light.name, "track_id": det.track_id},
            )

        # Trigger 5: borderline_or_hard_negative (0.20-0.45 conf or traffic-light far from OSM signal)
        for det in detections:
          is_borderline = (
            det.resolved_stop_kind in (StopKind.STOP_SIGN, StopKind.TRAFFIC_SIGNAL) or det.cls == "speed_limit_sign"
          ) and (mcfg.borderline_conf_min <= det.confidence <= mcfg.borderline_conf_max)
          is_far_signal_fp = (
            osm_available
            and det.resolved_stop_kind == StopKind.TRAFFIC_SIGNAL
            and det.confidence >= mcfg.far_signal_min_conf
            and not has_osm_signal
          )
          if is_borderline or is_far_signal_fp:
            sub_reason = "far_from_osm_signal" if is_far_signal_fp else "borderline_confidence"
            _record_clip(
              rf,
              REASON_BORDERLINE_HARD_NEG,
              det.track_id,
              detections,
              primary_anchor,
              decision,
              {"sub_reason": sub_reason, "det_cls": det.cls, "det_conf": round(det.confidence, 3)},
            )
            break

        prev_planner_state = decision.state
    finally:
      if owns_osm and osm_index is not None:
        osm_index.close()

    miles = traveled_m / METERS_PER_MILE
    hard_case_count = len(clips)
    archived_path: str | None = None
    pruned = False
    status = "mined"

    if hard_case_count >= 1:
      cold_dest = self.cfg.cold_routes_root / seg_id
      if seg_path.is_dir():
        _copy_segment_to_cold_archive(seg_path, cold_dest)
      else:
        cold_dest.mkdir(parents=True, exist_ok=True)
      archived_path = str(cold_dest)
      status = "archived"
      # Remove temporary raw copy from hot SSD inbox after cold archive verification
      if mcfg.prune_inbox and seg_path.is_dir() and _is_within_dir(seg_path, self.cfg.inbox_dir):
        shutil.rmtree(seg_path, ignore_errors=True)
    else:
      status = "pruned"
      pruned = True
      if mcfg.prune_inbox and seg_path.is_dir() and _is_within_dir(seg_path, self.cfg.inbox_dir):
        shutil.rmtree(seg_path, ignore_errors=True)

    self.db.upsert_segment(
      seg_id,
      route_id=r_id,
      status=status,
      hard_case_count=hard_case_count,
      miles=round(miles, 4),
      archived_path=archived_path,
      pruned=pruned,
      voltage_mv=voltage_mv,
    )

    return SegmentMineSummary(
      segment_id=seg_id,
      route_id=r_id,
      frames_processed=frames_processed,
      miles=miles,
      hard_case_count=hard_case_count,
      reason_counts=reason_counts,
      clips=clips,
      status=status,
      archived_path=archived_path,
      pruned=pruned,
    )


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="CPU-only Hard-Case Miner for Maverick Flywheel.")
  parser.add_argument("segment_dir", type=Path, help="Path to pulled route segment directory")
  parser.add_argument("--segment-id", type=str, default=None, help="Explicit segment ID (defaults to folder name)")
  parser.add_argument("--hot-root", type=Path, default=None, help="Override Flywheel hot SSD root")
  parser.add_argument("--cold-root", type=Path, default=None, help="Override cold archive routes root")
  parser.add_argument("--model", type=Path, default=None, help="Override Stage-1 ONNX model path")
  parser.add_argument("--osm", type=Path, default=None, help="Override WA OSM SQLite index path")
  parser.add_argument("--no-prune", action="store_true", help="Keep raw inbox segment files after mining")
  args = parser.parse_args(argv)

  overrides: dict[str, Any] = {}
  if args.hot_root is not None:
    overrides["hot_root"] = args.hot_root
  if args.cold_root is not None:
    overrides["cold_routes_root"] = args.cold_root
  cfg = FlywheelConfig.from_env(**overrides)
  miner_cfg = MinerConfig(prune_inbox=not args.no_prune)

  with FlywheelDB(cfg.db_path) as db:
    miner = HardCaseMiner(
      db,
      cfg,
      miner_cfg=miner_cfg,
      stage1_model_path=args.model,
      osm_index_path=args.osm,
    )
    summary = miner.mine_segment(args.segment_dir, segment_id=args.segment_id)
  print(json.dumps(summary.to_dict(), indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
