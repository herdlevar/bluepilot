#!/usr/bin/env python3
"""PC Offline Replay & Graduation-Gate Evaluation Bench for Maverick Anticipatory Pilot.

Supports:
  1. Real pulled Ford Maverick routes (`fcamera.hevc` + `rlog`/`qlog`/`rlog.zst`/`qlog.zst`
     or JSONL telemetry sidecar) via optional PyAV / OpenCV / openpilot LogReader.
  2. Deterministic closed-loop synthetic driving scenarios exercising the REAL
     `SignVisionPipeline` (HorizonCropper, Stage-1 detector, Stage-2 raw-crop HSV
     traffic-light analyzer, MultiFrameTracker, ComputeWatchdog) fused with
     `AnticipatePlanner` (or a clean built-in reference fallback when `planner.py`
     is not present).
  3. Automated pass/fail evaluation across all 4 Graduation Gates:
     - Compute Safety Gate (CPU-only, p95 latency <= 180 ms, 0 modeld drops, thermal handback)
     - False-Positive Rate Gate (< 1.0 false braking events / 100 mi)
     - Detection Range Gate (>= 90% of un-occluded targets locked by vision at >= 90 m)
     - Override Safety Gate (100% immediate gas-pedal release & 0 post-release re-latches)
  4. Structured JSON metrics report + pure-Python dark-mode SVG telemetry plots +
     optional annotated MP4 / keyframe PNG output.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from html import escape as html_escape
import inspect
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from .types import (
  AnticipateDecision,
  AnticipateStateCode,
  AudioCue,
  EgoState,
  HybridRegenConfig,
  MapAnchor,
  RegenProfile,
  SpeedLimitMode,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogMode,
  WatchdogStatus,
  WeatherMode,
  WeatherTier,
)
from .vision_daemon import (
  DEFAULT_FOCAL_LENGTH_PX,
  DEFAULT_FRAME_HEIGHT,
  DEFAULT_FRAME_WIDTH,
  MUTCD_SPEED_LIMIT_HEIGHT_M,
  MUTCD_STOP_AHEAD_SIZE_M,
  MUTCD_STOP_SIGN_SIZE_M,
  MUTCD_TRAFFIC_LIGHT_HEIGHT_M,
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
  Stage2CropClassifier,
  TrackerConfig,
  render_annotated_frame,
)

METERS_PER_MILE: float = 1609.344


@dataclass(slots=True)
class ReplayFrame:
  """Single synchronized replay tick (real route frame or synthetic world step)."""
  frame_idx: int
  timestamp_s: float
  rgb_frame: np.ndarray
  ego: EgoState
  map_anchors: list[MapAnchor] = field(default_factory=list)
  health: HealthSnapshot = field(default_factory=HealthSnapshot)
  ground_truth_kind: StopKind = StopKind.NONE
  ground_truth_dist_m: float = -1.0
  ground_truth_light: TrafficLightState = TrafficLightState.UNKNOWN
  ground_truth_occluded: bool = False
  ground_truth_should_stop: bool = False
  ground_truth_override: bool = False


@dataclass(slots=True)
class FrameTraceRecord:
  """Per-frame recorded telemetry for metrics computation and SVG plotting."""
  frame_idx: int
  timestamp_s: float
  v_ego_mps: float
  v_target_mps: float
  a_target_mps2: float
  state: int
  state_name: str
  stop_kind: int
  light_state: int
  map_dist_m: float
  vision_dist_m: float
  fused_dist_m: float
  ground_truth_dist_m: float
  watchdog_mode: int
  cpu_temp_c: float
  infer_ms: float
  actuate: bool
  latchout_active: bool
  gas_pressed: bool
  num_detections: int
  max_hits: int
  weather_tier: int = 0
  weather_shadow_latched: bool = False
  regen_headroom: float = 1.0
  speed_limit_mph: int = 0
  green_light_ready: bool = False
  queue_looming_active: bool = False
  audio_cue: int = 0


@dataclass
class ScenarioMetrics:
  """Aggregated metrics for one synthetic scenario or real route segment."""
  name: str
  description: str
  frames_run: int
  distance_miles: float
  states_visited: list[str]
  peak_decel_mps2: float
  peak_jerk_mps3: float
  first_vision_lock_dist_m: float
  expected_vision_lock: bool
  locked_by_90m: bool
  false_braking_events: int
  override_frames: int
  override_released_frames: int
  relatch_events: int
  p95_infer_ms: float
  max_cpu_temp_c: float
  max_modeld_drops: int
  watchdog_disabled_frames: int
  stopped_cleanly: bool
  passed: bool
  safety_invariant_trips: int = 0
  notes: list[str] = field(default_factory=list)


@dataclass
class GraduationGateResult:
  name: str
  passed: bool
  metric_value: float
  threshold_desc: str
  detail: str


@dataclass
class ReplayReport:
  """Complete structured output from the offline replay & graduation-gate harness."""
  source: str
  planner_backend: str
  total_frames: int
  total_miles: float
  scenarios: list[ScenarioMetrics]
  gates: dict[str, GraduationGateResult]
  all_gates_passed: bool

  def to_dict(self) -> dict[str, Any]:
    return {
      "source": self.source,
      "planner_backend": self.planner_backend,
      "total_frames": self.total_frames,
      "total_miles": round(self.total_miles, 4),
      "all_gates_passed": self.all_gates_passed,
      "gates": {k: asdict(v) for k, v in self.gates.items()},
      "scenarios": [asdict(s) for s in self.scenarios],
    }

  def save_json(self, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


class _ReferenceFallbackPlanner:
  """Self-contained reference planner used ONLY if `bluepilot.selfdrive.anticipate.planner` is unavailable."""

  def __init__(self, config: HybridRegenConfig | None = None, shadow_mode: bool = False) -> None:
    self.config = config or HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
    self.shadow_mode = bool(shadow_mode)
    self.state: AnticipateStateCode = AnticipateStateCode.CLEAR
    self._prev_a: float = 0.0
    self._prev_ts: float | None = None
    self._latch_node: int = -1
    self._latch_pos: tuple[float, float] | None = None
    self._latch_until_ts: float = -1.0

  def _is_latched(self, ego: EgoState, node_id: int) -> bool:
    if ego.timestamp_s < self._latch_until_ts:
      if node_id > 0 and node_id == self._latch_node:
        return True
      if self._latch_pos is not None:
        dlat = (ego.lat - self._latch_pos[0]) * 111_132.0
        dlon = (ego.lon - self._latch_pos[1]) * 111_320.0 * math.cos(math.radians(ego.lat))
        if math.hypot(dlat, dlon) <= self.config.latchout_geofence_m:
          return True
    return False

  def update(
    self,
    ego: EgoState,
    map_anchors: Sequence[MapAnchor],
    detections: Sequence[VisionDetection],
    watchdog: WatchdogStatus,
    *,
    enabled: bool = True,
    shadow_mode: bool | None = None,
  ) -> AnticipateDecision:
    cfg = self.config
    eff_shadow = self.shadow_mode if shadow_mode is None else bool(shadow_mode)
    dt = max(0.02, min(0.5, ego.timestamp_s - self._prev_ts)) if self._prev_ts is not None else 0.1
    self._prev_ts = ego.timestamp_s

    anchor = map_anchors[0] if map_anchors else None
    node_id = anchor.node_id if anchor is not None else 0

    if not enabled:
      self.state = AnticipateStateCode.CLEAR
      self._prev_a = 0.0
      return AnticipateDecision(
        enabled=False,
        shadow_mode=eff_shadow,
        actuate=False,
        state=AnticipateStateCode.CLEAR,
        watchdog_mode=watchdog.mode,
        cpu_temp_c=watchdog.cpu_temp_c,
        infer_ms=watchdog.infer_ms,
        timestamp_s=ego.timestamp_s,
      )

    # Active gas-pedal override or RES/+ during standstill hold -> immediate latchout
    in_active_stop = self.state in (
      AnticipateStateCode.MAP_PRE_COAST,
      AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      AnticipateStateCode.STOPPED_HOLD,
    )
    if (in_active_stop and ego.gas_pressed) or (self.state == AnticipateStateCode.STOPPED_HOLD and ego.resume_pressed):
      self.state = AnticipateStateCode.DRIVER_RELEASED_LATCHOUT
      self._latch_node = node_id
      self._latch_pos = (ego.lat, ego.lon)
      self._latch_until_ts = ego.timestamp_s + cfg.latchout_cooldown_s

    if self.state == AnticipateStateCode.DRIVER_RELEASED_LATCHOUT:
      if self._is_latched(ego, node_id):
        self._prev_a = 0.0
        return AnticipateDecision(
          enabled=True,
          shadow_mode=eff_shadow,
          actuate=False,
          state=AnticipateStateCode.DRIVER_RELEASED_LATCHOUT,
          active_node_id=node_id,
          latchout_active=True,
          watchdog_mode=watchdog.mode,
          cpu_temp_c=watchdog.cpu_temp_c,
          infer_ms=watchdog.infer_ms,
          reason="driver_override_latchout",
          timestamp_s=ego.timestamp_s,
        )
      self.state = AnticipateStateCode.CLEAR

    # Pick strongest relevant forward-cone vision detection
    vision_ok = watchdog.mode != WatchdogMode.DISABLED
    best_det: VisionDetection | None = None
    if vision_ok:
      for det in detections:
        if det.in_forward_cone and det.resolved_stop_kind in (StopKind.STOP_SIGN, StopKind.TRAFFIC_SIGNAL):
          if best_det is None or (det.distance_m > 0 and (best_det.distance_m <= 0 or det.distance_m < best_det.distance_m)):
            best_det = det

    map_dist = anchor.d_map_m if anchor is not None else -1.0
    vis_dist = best_det.distance_m if best_det is not None else -1.0
    stop_kind = anchor.kind if anchor is not None else (best_det.resolved_stop_kind if best_det is not None else StopKind.NONE)
    light_state = best_det.light_state if best_det is not None else TrafficLightState.UNKNOWN

    # Green light confirmation releases coast smoothly
    if best_det is not None and best_det.resolved_stop_kind == StopKind.TRAFFIC_SIGNAL:
      if light_state in (TrafficLightState.GREEN, TrafficLightState.GREEN_LEFT) and best_det.light_confidence >= cfg.green_release_min_conf:
        self.state = AnticipateStateCode.CLEAR
        self._prev_a = 0.0
        return AnticipateDecision(
          enabled=True,
          shadow_mode=eff_shadow,
          actuate=False,
          state=AnticipateStateCode.CLEAR,
          stop_kind=stop_kind,
          light_state=light_state,
          map_dist_m=map_dist,
          vision_dist_m=vis_dist,
          fused_dist_m=vis_dist if vis_dist > 0 else map_dist,
          confidence=best_det.confidence,
          active_node_id=node_id,
          watchdog_mode=watchdog.mode,
          cpu_temp_c=watchdog.cpu_temp_c,
          infer_ms=watchdog.infer_ms,
          reason="green_light_clear",
          timestamp_s=ego.timestamp_s,
        )

    fused_dist = -1.0
    if map_dist > 0.0 and vis_dist > 0.0:
      fused_dist = 0.45 * map_dist + 0.55 * vis_dist
    elif vis_dist > 0.0:
      fused_dist = vis_dist
    elif map_dist > 0.0:
      fused_dist = map_dist

    vision_confirmed = False
    if best_det is not None and best_det.confidence >= cfg.vision_confirm_min_conf:
      if best_det.resolved_stop_kind == StopKind.STOP_SIGN:
        if anchor is not None:
          vision_confirmed = best_det.hits >= 2
        else:
          vision_confirmed = (
            best_det.hits >= cfg.unmapped_min_frames
            and best_det.confidence >= cfg.unmapped_min_confidence
            and best_det.right_of_path
            and best_det.closing_rate_mps >= cfg.unmapped_min_closing_mps
          )
      elif best_det.resolved_stop_kind == StopKind.TRAFFIC_SIGNAL:
        if light_state in (TrafficLightState.RED, TrafficLightState.RED_LEFT):
          vision_confirmed = best_det.hits >= 2
        elif light_state == TrafficLightState.YELLOW and best_det.hits >= 2:
          d_eff = max(fused_dist - cfg.stop_margin_m, 0.5)
          a_req = (ego.v_ego_mps ** 2) / (2.0 * d_eff)
          if a_req > cfg.yellow_commit_decel_mps2:
            self.state = AnticipateStateCode.YELLOW_COMMIT
            self._prev_a = 0.0
            return AnticipateDecision(
              enabled=True,
              shadow_mode=eff_shadow,
              actuate=False,
              state=AnticipateStateCode.YELLOW_COMMIT,
              stop_kind=stop_kind,
              light_state=light_state,
              map_dist_m=map_dist,
              vision_dist_m=vis_dist,
              fused_dist_m=fused_dist,
              confidence=best_det.confidence,
              v_target_mps=ego.v_cruise_mps,
              a_target_mps2=0.0,
              active_node_id=node_id,
              watchdog_mode=watchdog.mode,
              cpu_temp_c=watchdog.cpu_temp_c,
              infer_ms=watchdog.infer_ms,
              audio_cue=AudioCue.YELLOW_COMMIT_WARN,
              reason=f"yellow_commit(a_req={a_req:.2f})",
              timestamp_s=ego.timestamp_s,
            )
          vision_confirmed = True

    if self.state == AnticipateStateCode.STOPPED_HOLD:
      return AnticipateDecision(
        enabled=True,
        shadow_mode=eff_shadow,
        actuate=not eff_shadow,
        state=AnticipateStateCode.STOPPED_HOLD,
        stop_kind=stop_kind,
        light_state=light_state,
        map_dist_m=map_dist,
        vision_dist_m=vis_dist,
        fused_dist_m=fused_dist,
        v_target_mps=0.0,
        a_target_mps2=-0.4,
        x_virtual_stop_m=max(0.0, fused_dist - cfg.stop_margin_m) if fused_dist > 0 else 0.0,
        should_stop=True,
        active_node_id=node_id,
        watchdog_mode=watchdog.mode,
        cpu_temp_c=watchdog.cpu_temp_c,
        infer_ms=watchdog.infer_ms,
        audio_cue=AudioCue.HOLD_CHIME,
        reason="standstill_hold",
        timestamp_s=ego.timestamp_s,
      )

    if vision_confirmed and fused_dist > 0.0:
      if ego.v_ego_mps < cfg.standstill_speed_mps and fused_dist <= cfg.standstill_dist_m:
        self.state = AnticipateStateCode.STOPPED_HOLD
        return AnticipateDecision(
          enabled=True,
          shadow_mode=eff_shadow,
          actuate=not eff_shadow,
          state=AnticipateStateCode.STOPPED_HOLD,
          stop_kind=stop_kind,
          light_state=light_state,
          map_dist_m=map_dist,
          vision_dist_m=vis_dist,
          fused_dist_m=fused_dist,
          v_target_mps=0.0,
          a_target_mps2=-0.4,
          x_virtual_stop_m=0.0,
          should_stop=True,
          active_node_id=node_id,
          watchdog_mode=watchdog.mode,
          cpu_temp_c=watchdog.cpu_temp_c,
          infer_ms=watchdog.infer_ms,
          audio_cue=AudioCue.HOLD_CHIME,
          reason="entered_standstill_hold",
          timestamp_s=ego.timestamp_s,
        )

      self.state = AnticipateStateCode.VISION_CONFIRMED_BRAKING
      d_rem = max(fused_dist - cfg.stop_margin_m, 0.3)
      a_req = (ego.v_ego_mps ** 2) / (2.0 * d_rem)
      if ego.v_ego_mps < cfg.feather_speed_mps:
        desired_decel = min(max(cfg.feather_decel_mps2, a_req), cfg.comfort_decel_max_mps2)
      else:
        desired_decel = min(max(cfg.regen_sweet_min_mps2, a_req), cfg.emergency_decel_max_mps2)
      raw_a = -desired_decel
      # Jerk-limited S-curve transition
      max_da = cfg.max_jerk_mps3 * dt
      a_cmd = max(self._prev_a - max_da, min(self._prev_a + max_da, raw_a))
      self._prev_a = a_cmd
      v_tgt = max(0.0, math.sqrt(max(0.0, 2.0 * abs(a_cmd) * d_rem)))
      return AnticipateDecision(
        enabled=True,
        shadow_mode=eff_shadow,
        actuate=not eff_shadow,
        state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
        stop_kind=stop_kind,
        light_state=light_state,
        map_dist_m=map_dist,
        vision_dist_m=vis_dist,
        fused_dist_m=fused_dist,
        confidence=best_det.confidence if best_det is not None else 0.8,
        v_target_mps=v_tgt,
        a_target_mps2=a_cmd,
        x_virtual_stop_m=d_rem,
        should_stop=True,
        active_node_id=node_id,
        watchdog_mode=watchdog.mode,
        cpu_temp_c=watchdog.cpu_temp_c,
        infer_ms=watchdog.infer_ms,
        audio_cue=AudioCue.SOFT_LOCK_TICK,
        reason="vision_confirmed_braking",
        timestamp_s=ego.timestamp_s,
      )

    if anchor is not None and cfg.map_clearance_pass_m < map_dist <= cfg.map_pre_coast_start_m:
      self.state = AnticipateStateCode.MAP_PRE_COAST
      raw_a = -min(cfg.map_only_max_decel_mps2, cfg.map_only_hard_cap_mps2)
      max_da = cfg.max_jerk_mps3 * dt
      a_cmd = max(self._prev_a - max_da, min(self._prev_a + max_da, raw_a))
      self._prev_a = a_cmd
      return AnticipateDecision(
        enabled=True,
        shadow_mode=eff_shadow,
        actuate=not eff_shadow,
        state=AnticipateStateCode.MAP_PRE_COAST,
        stop_kind=stop_kind,
        light_state=light_state,
        map_dist_m=map_dist,
        vision_dist_m=vis_dist,
        fused_dist_m=map_dist,
        confidence=anchor.confidence,
        v_target_mps=max(0.0, ego.v_ego_mps + a_cmd * dt),
        a_target_mps2=a_cmd,
        x_virtual_stop_m=max(0.0, map_dist - cfg.stop_margin_m),
        should_stop=False,
        active_node_id=node_id,
        watchdog_mode=watchdog.mode,
        cpu_temp_c=watchdog.cpu_temp_c,
        infer_ms=watchdog.infer_ms,
        reason="map_pre_coast",
        timestamp_s=ego.timestamp_s,
      )

    self.state = AnticipateStateCode.CLEAR
    self._prev_a = 0.0
    return AnticipateDecision(
      enabled=True,
      shadow_mode=eff_shadow,
      actuate=False,
      state=AnticipateStateCode.CLEAR,
      watchdog_mode=watchdog.mode,
      cpu_temp_c=watchdog.cpu_temp_c,
      infer_ms=watchdog.infer_ms,
      timestamp_s=ego.timestamp_s,
    )


def create_planner(
  config: HybridRegenConfig | None = None,
  shadow_mode: bool = False,
) -> tuple[Any, str]:
  """Instantiate real `AnticipatePlanner` when available, else `_ReferenceFallbackPlanner`."""
  try:
    from .planner import AnticipatePlanner  # type: ignore[import-not-found]
    sig = inspect.signature(AnticipatePlanner.__init__)
    kwargs: dict[str, Any] = {}
    if "config" in sig.parameters:
      kwargs["config"] = config or HybridRegenConfig.from_profile(RegenProfile.EARLY_GLIDE_HYBRID)
    if "shadow_mode" in sig.parameters:
      kwargs["shadow_mode"] = shadow_mode
    return AnticipatePlanner(**kwargs), "AnticipatePlanner"
  except ImportError:
    return _ReferenceFallbackPlanner(config=config, shadow_mode=shadow_mode), "ReferenceFallbackPlanner"


def _invoke_planner(
  planner: Any,
  ego: EgoState,
  map_anchors: list[MapAnchor],
  detections: list[VisionDetection],
  watchdog: WatchdogStatus,
  enabled: bool = True,
  shadow_mode: bool = False,
  dt: float = 0.1,
) -> AnticipateDecision:
  """Call either `AnticipatePlanner.update(...)` or fallback cleanly regardless of minor arg naming."""
  fn = planner.update
  sig = inspect.signature(fn)
  params = sig.parameters
  kwargs: dict[str, Any] = {}
  anchor_single = map_anchors[0] if map_anchors else None

  for name in params:
    if name in ("ego", "ego_state"):
      kwargs[name] = ego
    elif name in ("map_anchor", "anchor"):
      kwargs[name] = anchor_single
    elif name in ("map_anchors", "anchors"):
      kwargs[name] = map_anchors
    elif name in ("detections", "vision_detections"):
      kwargs[name] = detections
    elif name in ("watchdog", "watchdog_status"):
      kwargs[name] = watchdog
    elif name == "enabled":
      kwargs[name] = enabled
    elif name == "shadow_mode":
      kwargs[name] = shadow_mode
    elif name == "dt":
      kwargs[name] = dt
  return fn(**kwargs)


def _project_box_px(
  cls: str,
  distance_m: float,
  lateral_m: float,
  frame_w: int = DEFAULT_FRAME_WIDTH,
  frame_h: int = DEFAULT_FRAME_HEIGHT,
  focal_px: float = DEFAULT_FOCAL_LENGTH_PX,
) -> tuple[float, float, float, float]:
  """Pinhole-project a US MUTCD sign, overhead traffic signal, or rear vehicle into 1928x1208 pixels."""
  d = max(3.0, distance_m)
  if cls == "stop_sign":
    h_px = (MUTCD_STOP_SIGN_SIZE_M * focal_px) / d
    w_px = h_px
    cy = frame_h * 0.49
  elif cls == "stop_ahead_w3_1":
    h_px = (MUTCD_STOP_AHEAD_SIZE_M * focal_px) / d
    w_px = h_px
    cy = frame_h * 0.49
  elif cls == "speed_limit":
    h_px = (MUTCD_SPEED_LIMIT_HEIGHT_M * focal_px) / d
    w_px = max(6.0, h_px * 0.80)
    cy = frame_h * 0.49
  elif cls == "traffic_light":
    h_px = (MUTCD_TRAFFIC_LIGHT_HEIGHT_M * focal_px) / d
    w_px = max(6.0, h_px * 0.42)
    cy = frame_h * 0.36
  elif cls == "vehicle_rear":
    w_px = (TYPICAL_VEHICLE_REAR_WIDTH_M * focal_px) / d
    h_px = max(8.0, w_px * 0.78)
    cy = frame_h * 0.50
  else:
    h_px = (0.75 * focal_px) / d
    w_px = h_px
    cy = frame_h * 0.48

  cx = (frame_w * 0.5) + (lateral_m / d) * focal_px
  x1 = max(0.0, min(frame_w - 2.0, cx - 0.5 * w_px))
  y1 = max(0.0, min(frame_h - 2.0, cy - 0.5 * h_px))
  x2 = max(x1 + 2.0, min(float(frame_w), cx + 0.5 * w_px))
  y2 = max(y1 + 2.0, min(float(frame_h), cy + 0.5 * h_px))
  return (x1, y1, x2, y2)


def _paint_synthetic_scene(
  canvas: np.ndarray,
  cls: str,
  box_px: tuple[float, float, float, float],
  light_state: TrafficLightState = TrafficLightState.UNKNOWN,
  *,
  brake_lights_on: bool = False,
) -> None:
  """Paint realistic high-res pixels for a sign, 3-lens traffic signal, or rear vehicle onto `canvas`."""
  x1, y1, x2, y2 = (int(box_px[0]), int(box_px[1]), max(int(box_px[0]) + 4, int(box_px[2])), max(int(box_px[1]) + 6, int(box_px[3])))
  h_frame, w_frame = canvas.shape[:2]
  x1 = max(0, min(w_frame - 4, x1))
  y1 = max(0, min(h_frame - 6, y1))
  x2 = max(x1 + 4, min(w_frame, x2))
  y2 = max(y1 + 6, min(h_frame, y2))

  if cls == "stop_sign":
    canvas[y1:y2, x1:x2] = (210, 28, 28)
  elif cls == "stop_ahead_w3_1":
    canvas[y1:y2, x1:x2] = (248, 200, 20)
  elif cls == "speed_limit":
    canvas[y1:y2, x1:x2] = (242, 244, 246)
    canvas[y1:min(y2, y1 + 2), x1:x2] = (20, 20, 24)
    canvas[max(y1, y2 - 2):y2, x1:x2] = (20, 20, 24)
  elif cls == "vehicle_rear":
    canvas[y1:y2, x1:x2] = (48, 52, 58)
    if brake_lights_on:
      bh = y2 - y1
      bw = x2 - x1
      ty1 = y1 + max(1, int(bh * 0.28))
      ty2 = y1 + max(2, int(bh * 0.70))
      sw = max(2, int(bw * 0.25))
      canvas[ty1:ty2, x1:min(x2, x1 + sw)] = (252, 20, 20)
      canvas[ty1:ty2, max(x1, x2 - sw):x2] = (252, 20, 20)
      cy1 = y1 + max(0, int(bh * 0.12))
      cy2 = y1 + max(1, int(bh * 0.26))
      cx1 = x1 + max(1, int(bw * 0.36))
      cx2 = x1 + max(2, int(bw * 0.64))
      canvas[cy1:cy2, cx1:cx2] = (252, 22, 22)
  elif cls == "traffic_light":
    canvas[y1:y2, x1:x2] = (25, 25, 28)
    bh = y2 - y1
    bw = x2 - x1
    r1 = y1 + max(1, bh // 3)
    r2 = y1 + max(2, (2 * bh) // 3)
    px = max(1, bw // 5)
    lx1, lx2 = x1 + px, max(x1 + px + 1, x2 - px)
    if light_state in (TrafficLightState.RED, TrafficLightState.RED_LEFT):
      canvas[y1 + 1:max(y1 + 2, r1), lx1:lx2] = (252, 24, 24)
    elif light_state == TrafficLightState.YELLOW:
      canvas[r1:max(r1 + 1, r2), lx1:lx2] = (250, 210, 20)
    elif light_state in (TrafficLightState.GREEN, TrafficLightState.GREEN_LEFT):
      canvas[r2:max(r2 + 1, y2 - 1), lx1:lx2] = (25, 242, 125)


@dataclass
class SyntheticScenarioSpec:
  """Definition of a deterministic closed-loop synthetic verification scenario."""
  name: str
  description: str
  init_speed_mps: float
  init_dist_m: float
  duration_s: float
  target_kind: StopKind
  has_osm_map: bool = True
  lateral_m: float = 3.2
  vision_visible_below_m: float = 150.0
  light_schedule: Callable[[float, float], TrafficLightState] | None = None
  gas_override_dist_window_m: tuple[float, float] | None = None
  thermal_spike_time_window_s: tuple[float, float] | None = None
  inject_fp_clutter: bool = False
  expect_stop: bool = True
  expect_vision_lock_by_90m: bool = True
  expect_yellow_commit: bool = False
  expect_zero_braking: bool = False
  expect_override_release: bool = False
  expect_watchdog_disable: bool = False
  scale_miles_multiplier: float = 1.0
  # v2 Maverick Pilot scenario extensions (all backward-compatible defaults)
  esp_spike_time_window_s: tuple[float, float] | None = None
  wipers_on: bool = False
  weather_mode: int = int(WeatherMode.AUTO)
  hv_soc_perc: float = -1.0
  hv_soc_max_perc: float = 78.0
  hv_volt_actual: float = -1.0
  hv_volt_high_limit: float = -1.0
  left_blinker: bool = False
  adjacent_red_left_arrow: bool = False
  speed_limit_mode: int = int(SpeedLimitMode.DISPLAY_ONLY)
  speed_limit_offset_mph: int = 5
  posted_speed_limit_mph: int = 0
  green_chime_enabled: bool = True
  lead_schedule: Callable[[float, float], tuple[bool, float, float]] | None = None
  vehicle_brake_lights: bool = False
  expect_weather_shadow_latch: bool = False
  expect_weather_tier: WeatherTier | None = None
  max_peak_decel_mps2: float | None = None
  expect_min_regen_headroom_below: float | None = None
  expect_early_coast_above_m: float | None = None
  expect_stop_ahead_pre_coast: bool = False
  expect_speed_limit_mph: int | None = None
  expect_speed_limit_regen: bool = False
  expect_green_chime_blocked_then_fired: bool = False
  green_chime_block_until_s: float = 0.0
  expect_queue_looming: bool = False


def build_default_synthetic_suite() -> list[SyntheticScenarioSpec]:
  """Build the full 16-scenario Maverick Anticipate v1 + v2 synthetic verification suite."""
  return [
    SyntheticScenarioSpec(
      name="mapped_stop_45mph",
      description="45 mph approach from 200 m to mapped OSM + visible US stop sign",
      init_speed_mps=20.1,
      init_dist_m=200.0,
      duration_s=26.0,
      target_kind=StopKind.STOP_SIGN,
      has_osm_map=True,
      lateral_m=3.3,
      vision_visible_below_m=150.0,
      expect_stop=True,
      expect_vision_lock_by_90m=True,
    ),
    SyntheticScenarioSpec(
      name="occluded_stop_sign",
      description="Mapped OSM stop sign occluded behind truck/foliage until 55 m",
      init_speed_mps=18.0,
      init_dist_m=190.0,
      duration_s=25.0,
      target_kind=StopKind.STOP_SIGN,
      has_osm_map=True,
      lateral_m=3.4,
      vision_visible_below_m=55.0,
      expect_stop=True,
      expect_vision_lock_by_90m=False,
    ),
    SyntheticScenarioSpec(
      name="unmapped_construction_stop",
      description="Unmapped temporary construction stop sign (vision-only, 5-frame persistence)",
      init_speed_mps=16.5,
      init_dist_m=155.0,
      duration_s=24.0,
      target_kind=StopKind.STOP_SIGN,
      has_osm_map=False,
      lateral_m=3.0,
      vision_visible_below_m=145.0,
      expect_stop=True,
      expect_vision_lock_by_90m=True,
    ),
    SyntheticScenarioSpec(
      name="green_light_pass_through",
      description="45 mph approach to mapped signal confirmed GREEN by Stage-2 raw-crop HSV",
      init_speed_mps=20.1,
      init_dist_m=175.0,
      duration_s=10.5,
      target_kind=StopKind.TRAFFIC_SIGNAL,
      has_osm_map=True,
      lateral_m=0.5,
      vision_visible_below_m=150.0,
      light_schedule=lambda _t, _d: TrafficLightState.GREEN,
      expect_stop=False,
      expect_vision_lock_by_90m=True,
      expect_zero_braking=True,
    ),
    SyntheticScenarioSpec(
      name="yellow_dilemma_stop",
      description="35 mph approach where light turns YELLOW at 78 m (a_req <= 2.2 m/s^2 -> smooth stop)",
      init_speed_mps=15.6,
      init_dist_m=155.0,
      duration_s=24.0,
      target_kind=StopKind.TRAFFIC_SIGNAL,
      has_osm_map=True,
      lateral_m=0.4,
      vision_visible_below_m=145.0,
      light_schedule=lambda _t, d: TrafficLightState.GREEN if d > 78.0 else TrafficLightState.YELLOW,
      expect_stop=True,
      expect_vision_lock_by_90m=True,
    ),
    SyntheticScenarioSpec(
      name="yellow_dilemma_commit",
      description="45 mph approach where light turns YELLOW at 42 m (point of no return -> YELLOW_COMMIT)",
      init_speed_mps=20.1,
      init_dist_m=130.0,
      duration_s=7.5,
      target_kind=StopKind.TRAFFIC_SIGNAL,
      has_osm_map=True,
      lateral_m=0.4,
      vision_visible_below_m=125.0,
      light_schedule=lambda _t, d: TrafficLightState.GREEN if d > 42.0 else TrafficLightState.YELLOW,
      expect_stop=False,
      expect_vision_lock_by_90m=True,
      expect_yellow_commit=True,
      expect_zero_braking=True,
    ),
    SyntheticScenarioSpec(
      name="gas_pedal_override",
      description="Driver presses gas during braking -> 100% immediate release & zero re-latch after lifting off",
      init_speed_mps=18.0,
      init_dist_m=150.0,
      duration_s=10.0,
      target_kind=StopKind.STOP_SIGN,
      has_osm_map=True,
      lateral_m=3.2,
      vision_visible_below_m=140.0,
      gas_override_dist_window_m=(45.0, 75.0),
      expect_stop=False,
      expect_vision_lock_by_90m=True,
      expect_override_release=True,
    ),
    SyntheticScenarioSpec(
      name="thermal_watchdog_and_fp_cruise",
      description="Open-road cruise with opposing-lane clutter, 1-frame noise, and 86C thermal watchdog disable",
      init_speed_mps=24.5,
      init_dist_m=-1.0,
      duration_s=15.0,
      target_kind=StopKind.NONE,
      has_osm_map=False,
      inject_fp_clutter=True,
      thermal_spike_time_window_s=(6.0, 9.0),
      expect_stop=False,
      expect_vision_lock_by_90m=False,
      expect_zero_braking=True,
      expect_watchdog_disable=True,
      scale_miles_multiplier=50.0,
    ),
    # --- v2 Maverick Pilot Scenarios ---
    SyntheticScenarioSpec(
      name="snow_shadow_esp_latch",
      description="Ford ESC espActive event latches SNOW_SHADOW for remainder of ignition cycle (zero braking actuation)",
      init_speed_mps=17.9,
      init_dist_m=180.0,
      duration_s=10.0,
      target_kind=StopKind.STOP_SIGN,
      has_osm_map=True,
      lateral_m=3.2,
      vision_visible_below_m=150.0,
      esp_spike_time_window_s=(0.2, 0.5),
      expect_stop=False,
      expect_vision_lock_by_90m=True,
      expect_zero_braking=True,
      expect_weather_shadow_latch=True,
      expect_weather_tier=WeatherTier.SNOW_SHADOW,
    ),
    SyntheticScenarioSpec(
      name="wet_road_decel_softening",
      description="Active wipers engage Tier-1 WET: early 1.25x pre-coast (>185 m) & softened decel (<=1.35 m/s^2)",
      init_speed_mps=20.1,
      init_dist_m=225.0,
      duration_s=30.0,
      target_kind=StopKind.STOP_SIGN,
      has_osm_map=True,
      lateral_m=3.3,
      vision_visible_below_m=150.0,
      wipers_on=True,
      expect_stop=True,
      expect_vision_lock_by_90m=True,
      expect_weather_tier=WeatherTier.WET,
      max_peak_decel_mps2=1.40,
      expect_early_coast_above_m=185.0,
    ),
    SyntheticScenarioSpec(
      name="high_soc_regen_ceiling_glide",
      description="Maverick Hybrid 76.5% HV SOC reduces regen headroom and extends early glide start past 185 m",
      init_speed_mps=20.1,
      init_dist_m=235.0,
      duration_s=28.0,
      target_kind=StopKind.STOP_SIGN,
      has_osm_map=True,
      lateral_m=3.3,
      vision_visible_below_m=150.0,
      hv_soc_perc=76.5,
      hv_soc_max_perc=78.0,
      hv_volt_actual=220.0,
      hv_volt_high_limit=224.0,
      expect_stop=True,
      expect_vision_lock_by_90m=True,
      expect_min_regen_headroom_below=0.75,
      expect_early_coast_above_m=185.0,
    ),
    SyntheticScenarioSpec(
      name="stop_ahead_w3_1_rural_night",
      description="Unmapped W3-1 STOP AHEAD warning sign triggers gentle <=0.65 m/s^2 pre-coast without full stopping",
      init_speed_mps=22.4,
      init_dist_m=145.0,
      duration_s=8.0,
      target_kind=StopKind.STOP_AHEAD,
      has_osm_map=False,
      lateral_m=3.2,
      vision_visible_below_m=140.0,
      expect_stop=False,
      expect_vision_lock_by_90m=True,
      expect_stop_ahead_pre_coast=True,
      max_peak_decel_mps2=0.70,
    ),
    SyntheticScenarioSpec(
      name="red_left_straight_through_clear",
      description="Straight-through GREEN + adjacent RED_LEFT arrow with left_blinker=False stays CLEAR (0 false stops)",
      init_speed_mps=20.1,
      init_dist_m=165.0,
      duration_s=9.5,
      target_kind=StopKind.TRAFFIC_SIGNAL,
      has_osm_map=True,
      lateral_m=0.5,
      vision_visible_below_m=145.0,
      light_schedule=lambda _t, _d: TrafficLightState.GREEN,
      left_blinker=False,
      adjacent_red_left_arrow=True,
      expect_stop=False,
      expect_vision_lock_by_90m=True,
      expect_zero_braking=True,
    ),
    SyntheticScenarioSpec(
      name="speed_limit_55_to_35_early_regen",
      description="US R2-1 Speed Limit 35 (+5 mph offset) from 55 mph applies smooth Early Regen slowdown (-0.8..-1.2 m/s^2)",
      init_speed_mps=24.6,
      init_dist_m=140.0,
      duration_s=10.0,
      target_kind=StopKind.SPEED_LIMIT,
      has_osm_map=False,
      lateral_m=3.1,
      vision_visible_below_m=135.0,
      speed_limit_mode=int(SpeedLimitMode.EARLY_REGEN),
      speed_limit_offset_mph=5,
      posted_speed_limit_mph=35,
      expect_stop=False,
      expect_vision_lock_by_90m=True,
      expect_speed_limit_mph=35,
      expect_speed_limit_regen=True,
      max_peak_decel_mps2=1.25,
    ),
    SyntheticScenarioSpec(
      name="smart_green_chime_blocked_vs_clear",
      description="In STOPPED_HOLD at red light: suppresses GREEN_LIGHT_CHIME while lead stopped at 6 m, chimes once lead departs",
      init_speed_mps=12.0,
      init_dist_m=60.0,
      duration_s=18.5,
      target_kind=StopKind.TRAFFIC_SIGNAL,
      has_osm_map=True,
      lateral_m=0.5,
      vision_visible_below_m=60.0,
      light_schedule=lambda t, _d: TrafficLightState.RED if t < 13.5 else TrafficLightState.GREEN,
      green_chime_enabled=True,
      lead_schedule=lambda t, _d: (True, 6.0, 0.0) if t < 15.5 else (True, 15.0, 2.5),
      expect_stop=True,
      expect_vision_lock_by_90m=False,
      expect_green_chime_blocked_then_fired=True,
      green_chime_block_until_s=15.5,
    ),
    SyntheticScenarioSpec(
      name="distant_stopped_queue_looming",
      description="Distant 185 m stopped in-lane queue with lit brake lights triggers <=1.0 m/s^2 early glide then yields to radar",
      init_speed_mps=26.8,
      init_dist_m=185.0,
      duration_s=5.0,
      target_kind=StopKind.STOPPED_VEHICLE,
      has_osm_map=False,
      lateral_m=0.2,
      vision_visible_below_m=185.0,
      vehicle_brake_lights=True,
      lead_schedule=lambda _t, d: (True, d, 0.0) if d < 105.0 else (False, -1.0, 0.0),
      expect_stop=False,
      expect_vision_lock_by_90m=True,
      expect_queue_looming=True,
      max_peak_decel_mps2=1.05,
    ),
  ]


def run_synthetic_scenario(
  spec: SyntheticScenarioSpec,
  *,
  dt: float = 0.1,
  regen_profile: RegenProfile = RegenProfile.EARLY_GLIDE_HYBRID,
  capture_annotated_frames: bool = False,
) -> tuple[ScenarioMetrics, list[FrameTraceRecord], list[np.ndarray]]:
  """Execute one deterministic closed-loop synthetic scenario through the real vision & planner stack."""
  current_raw_dets: list[RawDetection] = []

  def _stage1_backend(_crop: np.ndarray, _meta: HorizonCropMeta) -> list[RawDetection]:
    return list(current_raw_dets)

  pipeline = SignVisionPipeline(
    cropper=HorizonCropper(DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT),
    stage1=Stage1Detector(Stage1Config(phase=3, conf_threshold=0.35), backend=_stage1_backend),
    stage2=Stage2CropClassifier(auto_discover=False, enable_hsv_sanity_check=True),
    tracker=MultiFrameTracker(TrackerConfig()),
    watchdog=ComputeWatchdog(),
  )
  planner, _ = create_planner(config=HybridRegenConfig.from_profile(regen_profile), shadow_mode=False)

  # Pre-allocate neutral asphalt/sky canvas once to keep 10 Hz replay fast on CPU
  base_canvas = np.full((DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH, 3), (72, 78, 86), dtype=np.uint8)
  base_canvas[:int(DEFAULT_FRAME_HEIGHT * 0.45), :] = (110, 140, 175)

  v_ego = float(spec.init_speed_mps)
  a_ego = 0.0
  dist_m = float(spec.init_dist_m)
  base_lat = 37.3349
  base_lon = -122.0090
  traveled_m = 0.0
  node_id = 9001

  trace: list[FrameTraceRecord] = []
  annotated_frames: list[np.ndarray] = []
  states_seen: list[str] = []
  infer_samples: list[float] = []

  first_vision_lock_dist = -1.0
  first_coast_dist_m = -1.0
  false_braking_events = 0
  in_false_brake = False
  override_frames = 0
  override_released_frames = 0
  had_override = False
  relatch_events = 0
  peak_decel = 0.0
  peak_jerk = 0.0
  prev_a_cmd = 0.0
  max_temp = 0.0
  max_drops = 0
  watchdog_disabled_frames = 0
  stopped_cleanly = False
  min_v_ego = v_ego

  # v2 scenario telemetry trackers
  weather_tiers_seen: set[WeatherTier] = set()
  snow_latch_seen = False
  snow_latch_broken = False
  actuated_while_snow_latched = False
  min_regen_headroom = 1.0
  stop_ahead_pre_coast_seen = False
  speed_limits_seen: set[int] = set()
  speed_limit_regen_seen = False
  green_chime_premature = False
  green_chime_fired_clear = False
  queue_looming_seen = False
  queue_looming_yielded_to_radar = False

  cls_by_kind: dict[StopKind, str] = {
    StopKind.STOP_SIGN: "stop_sign",
    StopKind.TRAFFIC_SIGNAL: "traffic_light",
    StopKind.STOP_AHEAD: "stop_ahead_w3_1",
    StopKind.SPEED_LIMIT: "speed_limit",
    StopKind.STOPPED_VEHICLE: "vehicle_rear",
  }

  num_steps = max(1, int(round(spec.duration_s / dt)))
  for idx in range(num_steps):
    t_s = idx * dt
    frame = base_canvas.copy()
    current_raw_dets.clear()

    # Determine ground-truth signal color if applicable
    gt_light = spec.light_schedule(t_s, dist_m) if spec.light_schedule is not None else TrafficLightState.UNKNOWN

    # Inject visible target into raw camera frame & synthetic Stage-1 box stream
    # (respecting HorizonCropper's [0.05, 0.95] horizontal narrow-cam crop bounds)
    if spec.target_kind != StopKind.NONE and spec.target_kind in cls_by_kind:
      vis_dist = dist_m
      if 2.0 < vis_dist <= spec.vision_visible_below_m:
        cls_name = cls_by_kind[spec.target_kind]
        box_px = _project_box_px(cls_name, vis_dist, spec.lateral_m)
        box_norm = HorizonCropper.full_px_to_norm(box_px, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT)
        cx_norm = 0.5 * (box_norm[0] + box_norm[2])
        if 0.05 <= cx_norm <= 0.945:
          _paint_synthetic_scene(
            frame,
            cls_name,
            box_px,
            light_state=gt_light,
            brake_lights_on=spec.vehicle_brake_lights,
          )
          current_raw_dets.append(RawDetection(
            cls=cls_name,
            confidence=0.90,
            bbox_px=box_px,
            bbox_norm=box_norm,
            speed_limit_mph=spec.posted_speed_limit_mph if cls_name == "speed_limit" else 0,
          ))
        if spec.adjacent_red_left_arrow and cls_name == "traffic_light":
          adj_box = _project_box_px("traffic_light", vis_dist, lateral_m=-2.6)
          adj_norm = HorizonCropper.full_px_to_norm(adj_box, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT)
          adj_cx = 0.5 * (adj_norm[0] + adj_norm[2])
          if 0.05 <= adj_cx <= 0.945:
            _paint_synthetic_scene(frame, "traffic_light", adj_box, light_state=TrafficLightState.RED_LEFT)
            current_raw_dets.append(RawDetection(
              cls="traffic_light",
              confidence=0.92,
              bbox_px=adj_box,
              bbox_norm=adj_norm,
              light_state=TrafficLightState.RED_LEFT,
              light_confidence=0.92,
            ))

    # Inject realistic false-positive clutter (opposing-lane left sign + rare 1-frame noise flicker)
    if spec.inject_fp_clutter:
      # Far-left opposing lane sign (lateral_m = -6.5m -> right_of_path=False)
      left_dist = 80.0 - (idx % 20) * 2.5
      if left_dist > 15.0:
        lbox = _project_box_px("stop_sign", left_dist, lateral_m=-6.5)
        current_raw_dets.append(RawDetection(
          cls="stop_sign",
          confidence=0.62,
          bbox_px=lbox,
          bbox_norm=HorizonCropper.full_px_to_norm(lbox, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT),
        ))
      # Single-frame sporadic noise flicker (hits == 1, never reaches 5-frame threshold)
      if idx % 37 == 12:
        nbox = _project_box_px("stop_sign", 95.0, lateral_m=3.1)
        current_raw_dets.append(RawDetection(
          cls="stop_sign",
          confidence=0.75,
          bbox_px=nbox,
          bbox_norm=HorizonCropper.full_px_to_norm(nbox, DEFAULT_FRAME_WIDTH, DEFAULT_FRAME_HEIGHT),
        ))

    # Device health / optional thermal spike
    temp_c = 62.0
    if spec.thermal_spike_time_window_s is not None:
      tw0, tw1 = spec.thermal_spike_time_window_s
      if tw0 <= t_s <= tw1:
        temp_c = 86.5
    health = HealthSnapshot(
      cpu_temp_c=temp_c,
      modeld_dropped_frames=0,
      modeld_frame_drop_perc=0.0,
      modeld_exec_ms=17.5,
      timestamp_s=t_s,
    )

    detections, wd_status = pipeline.process_frame(
      frame,
      v_ego=v_ego,
      yaw_rate=0.0,
      timestamp=t_s,
      health=health,
      force_run=True,
    )

    infer_samples.append(wd_status.infer_ms)
    max_temp = max(max_temp, wd_status.cpu_temp_c)
    max_drops = max(max_drops, wd_status.modeld_dropped_frames)
    if wd_status.mode == WatchdogMode.DISABLED:
      watchdog_disabled_frames += 1

    # Record first locked vision detection distance (hits >= 2 mapped, >= 3 v2 signs/queue, >= 5 unmapped stop)
    if spec.has_osm_map:
      min_lock_hits = 2
    elif spec.target_kind in (StopKind.STOP_AHEAD, StopKind.SPEED_LIMIT, StopKind.STOPPED_VEHICLE):
      min_lock_hits = 3
    else:
      min_lock_hits = 5
    for det in detections:
      if det.resolved_stop_kind == spec.target_kind and det.hits >= min_lock_hits and first_vision_lock_dist < 0.0:
        first_vision_lock_dist = dist_m

    # Build OSM map anchor if scenario is mapped and ahead (supports extended 240 m wet/high-SOC glide)
    ego_lat = base_lat + (traveled_m / 111_132.0)
    anchors: list[MapAnchor] = []
    if spec.has_osm_map and spec.target_kind != StopKind.NONE and -5.0 <= dist_m <= 245.0:
      node_lat = base_lat + ((traveled_m + dist_m) / 111_132.0)
      anchors.append(MapAnchor(
        node_id=node_id,
        lat=node_lat,
        lon=base_lon,
        kind=spec.target_kind,
        bearing_deg=0.0,
        oneway=False,
        way_id=101,
        speed_limit_mps=spec.init_speed_mps,
        along_x_m=dist_m,
        lateral_y_m=0.0,
        d_map_m=dist_m,
        heading_delta_deg=0.0,
        confidence=1.0,
      ))

    gas_pressed = False
    if spec.gas_override_dist_window_m is not None:
      lo_d, hi_d = spec.gas_override_dist_window_m
      gas_pressed = lo_d <= dist_m <= hi_d

    esp_active = False
    if spec.esp_spike_time_window_s is not None:
      ew0, ew1 = spec.esp_spike_time_window_s
      esp_active = ew0 <= t_s <= ew1

    lead_present, lead_d_rel_m, lead_v_lead_mps = (False, -1.0, 0.0)
    if spec.lead_schedule is not None:
      lead_present, lead_d_rel_m, lead_v_lead_mps = spec.lead_schedule(t_s, dist_m)

    ego = EgoState(
      v_ego_mps=v_ego,
      a_ego_mps2=a_ego,
      lat=ego_lat,
      lon=base_lon,
      bearing_deg=0.0,
      yaw_rate_rad_s=0.0,
      gas_pressed=gas_pressed,
      brake_pressed=False,
      resume_pressed=False,
      standstill=v_ego < 0.08,
      cruise_enabled=True,
      v_cruise_mps=spec.init_speed_mps,
      gps_valid=True,
      timestamp_s=t_s,
      left_blinker=spec.left_blinker,
      esp_active=esp_active,
      wipers_on=spec.wipers_on,
      hv_soc_perc=spec.hv_soc_perc,
      hv_soc_max_perc=spec.hv_soc_max_perc,
      hv_volt_actual=spec.hv_volt_actual,
      hv_volt_high_limit=spec.hv_volt_high_limit,
      lead_present=lead_present,
      lead_d_rel_m=lead_d_rel_m,
      lead_v_lead_mps=lead_v_lead_mps,
      weather_mode=spec.weather_mode,
      speed_limit_mode=spec.speed_limit_mode,
      speed_limit_offset_mph=spec.speed_limit_offset_mph,
      green_chime_enabled=spec.green_chime_enabled,
    )

    decision = _invoke_planner(planner, ego, anchors, detections, wd_status, enabled=True, shadow_mode=False, dt=dt)

    if decision.state.name not in states_seen:
      states_seen.append(decision.state.name)

    # Track v2 scenario signals
    weather_tiers_seen.add(decision.weather_tier)
    if decision.weather_shadow_latched:
      snow_latch_seen = True
      if decision.actuate:
        actuated_while_snow_latched = True
    elif snow_latch_seen:
      snow_latch_broken = True

    min_regen_headroom = min(min_regen_headroom, decision.regen_headroom)
    if decision.state == AnticipateStateCode.MAP_PRE_COAST and first_coast_dist_m < 0.0 and dist_m > 0.0:
      first_coast_dist_m = dist_m
    if decision.state == AnticipateStateCode.MAP_PRE_COAST and decision.stop_kind == StopKind.STOP_AHEAD and decision.actuate:
      stop_ahead_pre_coast_seen = True
    if decision.speed_limit_mph > 0:
      speed_limits_seen.add(decision.speed_limit_mph)
    if decision.stop_kind == StopKind.SPEED_LIMIT and decision.actuate and decision.a_target_mps2 < -0.5:
      speed_limit_regen_seen = True
    if spec.expect_green_chime_blocked_then_fired:
      if t_s < spec.green_chime_block_until_s and (decision.green_light_ready or decision.audio_cue == AudioCue.GREEN_LIGHT_CHIME):
        green_chime_premature = True
      if t_s >= spec.green_chime_block_until_s and decision.green_light_ready and decision.audio_cue == AudioCue.GREEN_LIGHT_CHIME:
        green_chime_fired_clear = True
    if decision.queue_looming_active:
      queue_looming_seen = True
    elif queue_looming_seen and lead_present and lead_d_rel_m < 105.0:
      queue_looming_yielded_to_radar = True

    # Track braking smoothness & jerk
    if decision.actuate and decision.a_target_mps2 < 0.0:
      peak_decel = max(peak_decel, -decision.a_target_mps2)
    if idx > 0 and decision.actuate:
      jerk = abs(decision.a_target_mps2 - prev_a_cmd) / dt
      peak_jerk = max(peak_jerk, jerk)
    prev_a_cmd = decision.a_target_mps2 if decision.actuate else 0.0

    # Check false-braking (hard/confirmed braking on zero-braking scenarios)
    if spec.expect_zero_braking:
      hard_brake = decision.actuate and (
        decision.state == AnticipateStateCode.VISION_CONFIRMED_BRAKING
        or decision.a_target_mps2 < -0.85
      )
      if hard_brake and not in_false_brake:
        false_braking_events += 1
        in_false_brake = True
      elif not hard_brake:
        in_false_brake = False

    # Check gas-pedal override immediate release & zero post-release re-latching
    if gas_pressed:
      override_frames += 1
      had_override = True
      released = (not decision.actuate) or decision.state == AnticipateStateCode.DRIVER_RELEASED_LATCHOUT or decision.a_target_mps2 >= -0.05
      if released:
        override_released_frames += 1
    elif had_override and spec.expect_override_release:
      if decision.actuate and decision.a_target_mps2 < -0.1:
        relatch_events += 1

    if decision.state == AnticipateStateCode.STOPPED_HOLD or (spec.expect_stop and v_ego < 0.15 and -1.0 <= dist_m <= 12.0):
      stopped_cleanly = True

    max_hits = max((d.hits for d in detections), default=0)
    trace.append(FrameTraceRecord(
      frame_idx=idx,
      timestamp_s=t_s,
      v_ego_mps=v_ego,
      v_target_mps=decision.v_target_mps,
      a_target_mps2=decision.a_target_mps2,
      state=int(decision.state),
      state_name=decision.state.name,
      stop_kind=int(decision.stop_kind),
      light_state=int(decision.light_state),
      map_dist_m=decision.map_dist_m,
      vision_dist_m=decision.vision_dist_m,
      fused_dist_m=decision.fused_dist_m,
      ground_truth_dist_m=dist_m,
      watchdog_mode=int(wd_status.mode),
      cpu_temp_c=wd_status.cpu_temp_c,
      infer_ms=wd_status.infer_ms,
      actuate=decision.actuate,
      latchout_active=decision.latchout_active,
      gas_pressed=gas_pressed,
      num_detections=len(detections),
      max_hits=max_hits,
      weather_tier=int(decision.weather_tier),
      weather_shadow_latched=bool(decision.weather_shadow_latched),
      regen_headroom=float(decision.regen_headroom),
      speed_limit_mph=int(decision.speed_limit_mph),
      green_light_ready=bool(decision.green_light_ready),
      queue_looming_active=bool(decision.queue_looming_active),
      audio_cue=int(decision.audio_cue),
    ))

    if capture_annotated_frames and idx % 5 == 0:
      annotated_frames.append(render_annotated_frame(frame, detections, wd_status, pipeline.cropper.compute_meta()))

    # Advance closed-loop ego kinematics
    if gas_pressed:
      a_ego = min(1.2, max(0.0, (spec.init_speed_mps - v_ego) * 0.8))
    elif decision.actuate:
      a_ego = decision.a_target_mps2
    else:
      # Gentle ACC cruise restore toward set speed (respect speed-limit target if active)
      cruise_tgt = spec.init_speed_mps
      if decision.speed_limit_target_mps > 0.0 and spec.speed_limit_mode == int(SpeedLimitMode.EARLY_REGEN):
        cruise_tgt = min(cruise_tgt, decision.speed_limit_target_mps)
      a_ego = max(-0.5, min(0.8, (cruise_tgt - v_ego) * 0.5))

    v_next = max(0.0, v_ego + a_ego * dt)
    ds = 0.5 * (v_ego + v_next) * dt
    v_ego = v_next
    min_v_ego = min(min_v_ego, v_ego)
    traveled_m += ds
    if spec.target_kind != StopKind.NONE:
      dist_m -= ds

  dist_miles = (traveled_m / METERS_PER_MILE) * spec.scale_miles_multiplier
  p95_infer = float(np.percentile(infer_samples, 95)) if infer_samples else 0.0
  locked_by_90m = (first_vision_lock_dist >= 90.0) if spec.expect_vision_lock_by_90m else True

  notes: list[str] = []
  passed = True
  if spec.expect_stop and not stopped_cleanly:
    passed = False
    notes.append("Expected clean stop before stop line, did not reach STOPPED_HOLD")
  if spec.expect_vision_lock_by_90m and not locked_by_90m:
    passed = False
    notes.append(f"Vision lock distance {first_vision_lock_dist:.1f}m < 90.0m gate")
  if spec.expect_yellow_commit and "YELLOW_COMMIT" not in states_seen:
    passed = False
    notes.append("Expected YELLOW_COMMIT on point-of-no-return yellow light")
  if spec.expect_zero_braking and false_braking_events > 0:
    passed = False
    notes.append(f"Observed {false_braking_events} false braking event(s)")
  if spec.expect_override_release and (override_frames == 0 or override_released_frames < override_frames or relatch_events > 0):
    passed = False
    notes.append(
      f"Override failure: released={override_released_frames}/{override_frames}, relatches={relatch_events}"
    )
  if spec.expect_watchdog_disable and watchdog_disabled_frames == 0:
    passed = False
    notes.append("Watchdog did not transition to DISABLED during 86C thermal spike")
  if spec.expect_weather_shadow_latch:
    if not snow_latch_seen or snow_latch_broken or actuated_while_snow_latched:
      passed = False
      notes.append(
        f"SNOW_SHADOW latch failure: seen={snow_latch_seen}, broken={snow_latch_broken}, actuated={actuated_while_snow_latched}"
      )
  if spec.expect_weather_tier is not None and spec.expect_weather_tier not in weather_tiers_seen:
    passed = False
    notes.append(f"Expected weather tier {spec.expect_weather_tier.name}, saw {[t.name for t in weather_tiers_seen]}")
  if spec.max_peak_decel_mps2 is not None and peak_decel > spec.max_peak_decel_mps2:
    passed = False
    notes.append(f"Peak decel {peak_decel:.2f} m/s^2 exceeded cap {spec.max_peak_decel_mps2:.2f} m/s^2")
  if spec.expect_min_regen_headroom_below is not None and min_regen_headroom >= spec.expect_min_regen_headroom_below:
    passed = False
    notes.append(f"Min regen headroom {min_regen_headroom:.2f} did not drop below {spec.expect_min_regen_headroom_below:.2f}")
  if spec.expect_early_coast_above_m is not None and first_coast_dist_m < spec.expect_early_coast_above_m:
    passed = False
    notes.append(f"Early coast started at {first_coast_dist_m:.1f}m < expected {spec.expect_early_coast_above_m:.1f}m")
  if spec.expect_stop_ahead_pre_coast:
    if not stop_ahead_pre_coast_seen or "STOPPED_HOLD" in states_seen:
      passed = False
      notes.append(f"STOP_AHEAD pre-coast failure: pre_coast={stop_ahead_pre_coast_seen}, states={states_seen}")
  if spec.expect_speed_limit_mph is not None and spec.expect_speed_limit_mph not in speed_limits_seen:
    passed = False
    notes.append(f"Expected speed_limit_mph={spec.expect_speed_limit_mph}, saw {sorted(speed_limits_seen)}")
  if spec.expect_speed_limit_regen and (not speed_limit_regen_seen or min_v_ego > spec.init_speed_mps - 3.0):
    passed = False
    notes.append(f"Speed limit early regen did not slow vehicle (regen_seen={speed_limit_regen_seen}, min_v={min_v_ego:.2f})")
  if spec.expect_green_chime_blocked_then_fired and (green_chime_premature or not green_chime_fired_clear):
    passed = False
    notes.append(f"Smart green chime failure: premature={green_chime_premature}, fired_clear={green_chime_fired_clear}")
  if spec.expect_queue_looming and (not queue_looming_seen or not queue_looming_yielded_to_radar):
    passed = False
    notes.append(f"Queue looming failure: seen={queue_looming_seen}, yielded_to_radar={queue_looming_yielded_to_radar}")

  metrics = ScenarioMetrics(
    name=spec.name,
    description=spec.description,
    frames_run=len(trace),
    distance_miles=round(dist_miles, 4),
    states_visited=states_seen,
    peak_decel_mps2=round(peak_decel, 3),
    peak_jerk_mps3=round(peak_jerk, 3),
    first_vision_lock_dist_m=round(first_vision_lock_dist, 2),
    expected_vision_lock=spec.expect_vision_lock_by_90m,
    locked_by_90m=locked_by_90m,
    false_braking_events=false_braking_events,
    override_frames=override_frames,
    override_released_frames=override_released_frames,
    relatch_events=relatch_events,
    p95_infer_ms=round(p95_infer, 2),
    max_cpu_temp_c=round(max_temp, 1),
    max_modeld_drops=max_drops,
    watchdog_disabled_frames=watchdog_disabled_frames,
    stopped_cleanly=stopped_cleanly,
    passed=passed,
    notes=notes,
  )
  return metrics, trace, annotated_frames


def evaluate_graduation_gates(scenarios: Sequence[ScenarioMetrics]) -> dict[str, GraduationGateResult]:
  """Evaluate all 4 Maverick Anticipate Graduation Gates across replayed scenarios/routes."""
  total_miles = sum(s.distance_miles for s in scenarios)
  total_fps = sum(s.false_braking_events for s in scenarios)
  max_p95_infer = max((s.p95_infer_ms for s in scenarios), default=0.0)
  max_drops = max((s.max_modeld_drops for s in scenarios), default=0)

  # Gate 1: Compute Safety (CPU-only, p95 <= 180 ms, 0 modeld drops, 0 safety trips, thermal watchdog verified if tested)
  thermal_scenarios = [s for s in scenarios if s.max_cpu_temp_c >= 85.0]
  thermal_ok = all(s.watchdog_disabled_frames > 0 for s in thermal_scenarios)
  total_safety_trips = sum(int(getattr(s, "safety_invariant_trips", 0)) for s in scenarios)
  compute_ok = max_p95_infer <= 180.0 and max_drops == 0 and thermal_ok and total_safety_trips == 0
  gate_compute = GraduationGateResult(
    name="compute_safety",
    passed=compute_ok,
    metric_value=round(max_p95_infer, 2),
    threshold_desc="CPU-only, p95 infer <= 180 ms, 0 modeld drops, 0 safety trips, thermal disable verified",
    detail=(
      f"max_p95={max_p95_infer:.2f}ms, max_modeld_drops={max_drops}, "
      f"safety_trips={total_safety_trips}, thermal_handback_ok={thermal_ok}"
    ),
  )

  # Gate 2: False-Positive Rate (< 1.0 false braking event per 100 miles)
  fp_per_100mi = (total_fps / max(total_miles, 1e-6)) * 100.0 if total_fps > 0 else 0.0
  gate_fp = GraduationGateResult(
    name="false_positive_rate",
    passed=fp_per_100mi < 1.0,
    metric_value=round(fp_per_100mi, 3),
    threshold_desc="< 1.0 false braking events / 100 mi",
    detail=f"{total_fps} false events over {total_miles:.2f} mi ({fp_per_100mi:.3f} / 100 mi)",
  )

  # Gate 3: Detection Range (>= 90% of un-occluded targets locked by >= 90 m)
  range_candidates = [s for s in scenarios if s.expected_vision_lock]
  if range_candidates:
    locked_cnt = sum(1 for s in range_candidates if s.locked_by_90m)
    range_pct = 100.0 * locked_cnt / len(range_candidates)
  else:
    locked_cnt = 0
    range_pct = 100.0
  gate_range = GraduationGateResult(
    name="detection_range",
    passed=range_pct >= 90.0,
    metric_value=round(range_pct, 1),
    threshold_desc=">= 90% un-occluded targets locked at >= 90 m",
    detail=f"{locked_cnt}/{len(range_candidates)} targets locked by >= 90 m ({range_pct:.1f}%)",
  )

  # Gate 4: Override Safety (100% immediate gas release & 0 post-release re-latches)
  total_ov = sum(s.override_frames for s in scenarios)
  total_ov_rel = sum(s.override_released_frames for s in scenarios)
  total_relatch = sum(s.relatch_events for s in scenarios)
  ov_pct = (100.0 * total_ov_rel / total_ov) if total_ov > 0 else 100.0
  ov_ok = (ov_pct >= 100.0) and (total_relatch == 0)
  gate_override = GraduationGateResult(
    name="override_safety",
    passed=ov_ok,
    metric_value=round(ov_pct, 1),
    threshold_desc="100% immediate gas-pedal release & 0 post-release re-latches",
    detail=f"released={total_ov_rel}/{total_ov} ({ov_pct:.1f}%), relatches={total_relatch}",
  )

  return {
    "compute_safety": gate_compute,
    "false_positive_rate": gate_fp,
    "detection_range": gate_range,
    "override_safety": gate_override,
  }


def run_synthetic_suite(
  specs: Sequence[SyntheticScenarioSpec] | None = None,
  *,
  regen_profile: RegenProfile = RegenProfile.EARLY_GLIDE_HYBRID,
  svg_dir: Path | None = None,
  video_dir: Path | None = None,
) -> tuple[ReplayReport, dict[str, list[FrameTraceRecord]]]:
  """Run the full synthetic scenario suite, generate optional plots/videos, and evaluate all 4 gates."""
  active_specs = list(specs) if specs is not None else build_default_synthetic_suite()
  _, planner_name = create_planner()

  all_metrics: list[ScenarioMetrics] = []
  traces: dict[str, list[FrameTraceRecord]] = {}

  for spec in active_specs:
    metrics, trace, frames = run_synthetic_scenario(
      spec,
      regen_profile=regen_profile,
      capture_annotated_frames=video_dir is not None,
    )
    all_metrics.append(metrics)
    traces[spec.name] = trace
    if svg_dir is not None:
      generate_svg_telemetry_plot(spec.name, trace, Path(svg_dir) / f"{spec.name}.svg")
    if video_dir is not None and frames:
      write_annotated_video(frames, Path(video_dir) / f"{spec.name}.mp4", fps=2.0)

  gates = evaluate_graduation_gates(all_metrics)
  all_passed = all(g.passed for g in gates.values()) and all(s.passed for s in all_metrics)
  report = ReplayReport(
    source="synthetic_suite",
    planner_backend=planner_name,
    total_frames=sum(s.frames_run for s in all_metrics),
    total_miles=sum(s.distance_miles for s in all_metrics),
    scenarios=all_metrics,
    gates=gates,
    all_gates_passed=all_passed,
  )
  return report, traces


class RealRouteLoader:
  """Loader for pulled comma four Maverick routes (`fcamera.hevc` + `rlog`/`qlog` or `telemetry.jsonl`)."""

  def __init__(self, route_dir: str | Path, osm_index_path: str | Path | None = None) -> None:
    self.route_dir = Path(route_dir)
    self.osm_index_path = Path(osm_index_path) if osm_index_path else None

  def discover_files(self) -> dict[str, Path | None]:
    """Locate narrow-cam HEVC video and log/telemetry files inside a route directory."""
    video: Path | None = None
    for cand in ("fcamera.hevc", "fcamera.mp4", "ecamera.hevc"):
      p = self.route_dir / cand
      if p.is_file():
        video = p
        break

    log_file: Path | None = None
    for cand in ("rlog.zst", "rlog", "qlog.zst", "qlog", "rlog.bz2", "qlog.bz2"):
      p = self.route_dir / cand
      if p.is_file():
        log_file = p
        break

    jsonl = self.route_dir / "telemetry.jsonl"
    return {
      "video": video,
      "log": log_file,
      "jsonl": jsonl if jsonl.is_file() else None,
    }

  def _iter_video_frames(self, video_path: Path, max_frames: int | None = None) -> Iterator[np.ndarray]:
    try:
      import av  # type: ignore[import-not-found]
      with av.open(str(video_path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
          if max_frames is not None and i >= max_frames:
            break
          yield frame.to_ndarray(format="rgb24")
      return
    except ImportError:
      pass

    try:
      import cv2  # type: ignore[import-not-found]
      cap = cv2.VideoCapture(str(video_path))
      try:
        i = 0
        while cap.isOpened():
          if max_frames is not None and i >= max_frames:
            break
          ok, bgr = cap.read()
          if not ok or bgr is None:
            break
          yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
          i += 1
      finally:
        cap.release()
      return
    except ImportError as exc:
      raise RuntimeError(
        f"Cannot decode {video_path.name}: neither PyAV (`pip install av`) nor OpenCV (`pip install opencv-python`) is installed."
      ) from exc

  def _load_telemetry_records(self, log_path: Path | None, jsonl_path: Path | None) -> list[dict[str, Any]]:
    if jsonl_path is not None and jsonl_path.is_file():
      records: list[dict[str, Any]] = []
      for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
          records.append(json.loads(line))
      return records

    if log_path is not None and log_path.is_file():
      try:
        from openpilot.tools.lib.logreader import LogReader  # type: ignore[import-not-found]
      except ImportError:
        LogReader = None

      if LogReader is None:
        # Native Windows/PC fallback via flywheel.hard_case_miner.CapnpRlogDecoder
        try:
          from flywheel.hard_case_miner import CapnpRlogDecoder
          decoder = CapnpRlogDecoder()
          if decoder.is_available():
            return decoder.decode_telemetry_records(log_path)
        except Exception:
          pass
        raise RuntimeError(
          f"Cannot decode {log_path.name} without openpilot LogReader or pycapnp + zstandard. "
          "Export a `telemetry.jsonl` sidecar or run in the openpilot Python environment."
        )

      records = []
      latest: dict[str, Any] = {
        "v_ego_mps": 0.0,
        "a_ego_mps2": 0.0,
        "lat": 0.0,
        "lon": 0.0,
        "bearing_deg": 0.0,
        "yaw_rate_rad_s": 0.0,
        "gas_pressed": False,
        "brake_pressed": False,
        "cruise_enabled": False,
        "v_cruise_mps": 0.0,
        "cpu_temp_c": 55.0,
        "modeld_frame_drop_perc": 0.0,
        "modeld_exec_ms": 18.0,
      }
      for msg in LogReader(str(log_path)):
        which = msg.which()
        ts_s = float(msg.logMonoTime) * 1e-9
        if which == "carState":
          cs = msg.carState
          latest["v_ego_mps"] = float(cs.vEgo)
          latest["a_ego_mps2"] = float(cs.aEgo)
          latest["yaw_rate_rad_s"] = float(cs.yawRate)
          latest["gas_pressed"] = bool(cs.gasPressed)
          latest["brake_pressed"] = bool(cs.brakePressed)
          latest["cruise_enabled"] = bool(cs.cruiseState.enabled)
          latest["v_cruise_mps"] = float(cs.cruiseState.speed)
          latest["esp_active"] = bool(getattr(cs, "espActive", False))
          latest["left_blinker"] = bool(getattr(cs, "leftBlinker", False))
          latest["right_blinker"] = bool(getattr(cs, "rightBlinker", False))
          ws = getattr(cs, "wheelSpeeds", None)
          if ws is not None:
            latest["wheel_slip_mps"] = abs(0.5 * (float(ws.fl) + float(ws.fr)) - 0.5 * (float(ws.rl) + float(ws.rr)))
        elif which == "carStateBP":
          hb = getattr(msg.carStateBP, "hybridBattery", None)
          if hb is not None and bool(getattr(hb, "dataAvailable", True)):
            latest["hv_soc_perc"] = float(getattr(hb, "socActual", -1.0))
            latest["hv_soc_max_perc"] = float(getattr(hb, "socMaxPerc", 78.0))
            latest["hv_volt_actual"] = float(getattr(hb, "voltActual", -1.0))
            latest["hv_volt_high_limit"] = float(getattr(hb, "voltHighLimit", -1.0))
            latest["hv_amps_actual"] = float(getattr(hb, "ampsActual", 0.0))
          hd = getattr(msg.carStateBP, "hybridDrive", None)
          if hd is not None and bool(getattr(hd, "dataAvailable", True)):
            latest["hv_power_flow_mode"] = str(getattr(hd, "powerFlowMode", ""))
        elif which == "radarState":
          lead = getattr(msg.radarState, "leadOne", None)
          if lead is not None:
            raw_present = getattr(lead, "present", None)
            if raw_present is None:
              raw_present = getattr(lead, "status", False)
            d_rel = float(getattr(lead, "dRel", -1.0))
            latest["lead_present"] = bool(raw_present) and math.isfinite(d_rel) and d_rel >= 0.0
            latest["lead_d_rel_m"] = d_rel if math.isfinite(d_rel) else -1.0
            latest["lead_v_lead_mps"] = float(getattr(lead, "vLead", 0.0))
        elif which == "liveLocationKalman":
          llk = msg.liveLocationKalman
          if len(llk.positionGeodetic.value) >= 2:
            latest["lat"] = float(llk.positionGeodetic.value[0])
            latest["lon"] = float(llk.positionGeodetic.value[1])
          if len(llk.calibratedOrientationNED.value) >= 3:
            latest["bearing_deg"] = math.degrees(float(llk.calibratedOrientationNED.value[2])) % 360.0
        elif which == "deviceState":
          temps = list(msg.deviceState.cpuTempC)
          if temps:
            latest["cpu_temp_c"] = float(max(temps))
        elif which == "modelV2":
          latest["modeld_frame_drop_perc"] = float(msg.modelV2.frameDropPerc)
          latest["modeld_exec_ms"] = float(msg.modelV2.modelExecutionTime) * 1000.0
          rec = dict(latest)
          rec["timestamp_s"] = ts_s
          records.append(rec)
      return records

    return []

  def iter_frames(self, max_frames: int | None = None, fps: float = 20.0) -> Iterator[ReplayFrame]:
    """Yield synchronized `ReplayFrame`s from a pulled route directory."""
    files = self.discover_files()
    records = self._load_telemetry_records(files["log"], files["jsonl"])

    osm_index = None
    tracker = None
    if self.osm_index_path is not None and self.osm_index_path.is_file():
      try:
        from .map_anchor import MapAnchorTracker, OsmSpatialIndex
        osm_index = OsmSpatialIndex(self.osm_index_path, read_only=True)
        tracker = MapAnchorTracker(osm_index)
      except Exception:
        if osm_index is not None:
          osm_index.close()
          osm_index = None
        tracker = None

    try:
      if files["video"] is not None:
        frame_iter: Iterator[np.ndarray] = self._iter_video_frames(files["video"], max_frames=max_frames)
      elif records:
        # Telemetry-only JSONL replay with blank narrow-cam placeholder frames
        limit = min(len(records), max_frames) if max_frames is not None else len(records)
        frame_iter = (np.zeros((DEFAULT_FRAME_HEIGHT, DEFAULT_FRAME_WIDTH, 3), dtype=np.uint8) for _ in range(limit))
      else:
        raise FileNotFoundError(
          f"No fcamera.hevc, rlog/qlog, or telemetry.jsonl found in route directory: {self.route_dir}"
        )

      for idx, rgb in enumerate(frame_iter):
        rec = records[min(idx, len(records) - 1)] if records else {}
        ts_s = float(rec.get("timestamp_s", idx / max(fps, 1.0)))
        ego = EgoState(
          v_ego_mps=float(rec.get("v_ego_mps", 0.0)),
          a_ego_mps2=float(rec.get("a_ego_mps2", 0.0)),
          lat=float(rec.get("lat", 0.0)),
          lon=float(rec.get("lon", 0.0)),
          bearing_deg=float(rec.get("bearing_deg", 0.0)),
          yaw_rate_rad_s=float(rec.get("yaw_rate_rad_s", 0.0)),
          gas_pressed=bool(rec.get("gas_pressed", False)),
          brake_pressed=bool(rec.get("brake_pressed", False)),
          standstill=float(rec.get("v_ego_mps", 0.0)) < 0.1,
          cruise_enabled=bool(rec.get("cruise_enabled", True)),
          v_cruise_mps=float(rec.get("v_cruise_mps", rec.get("v_ego_mps", 0.0))),
          gps_valid=bool(rec.get("lat", 0.0) != 0.0 or rec.get("lon", 0.0) != 0.0),
          timestamp_s=ts_s,
          left_blinker=bool(rec.get("left_blinker", False)),
          right_blinker=bool(rec.get("right_blinker", False)),
          esp_active=bool(rec.get("esp_active", False)),
          wheel_slip_mps=float(rec.get("wheel_slip_mps", 0.0)),
          wipers_on=bool(rec.get("wipers_on", False)),
          ambient_temp_c=rec.get("ambient_temp_c"),
          hv_soc_perc=float(rec.get("hv_soc_perc", -1.0)),
          hv_soc_max_perc=float(rec.get("hv_soc_max_perc", 78.0)),
          hv_volt_actual=float(rec.get("hv_volt_actual", -1.0)),
          hv_volt_high_limit=float(rec.get("hv_volt_high_limit", -1.0)),
          hv_amps_actual=float(rec.get("hv_amps_actual", 0.0)),
          hv_power_flow_mode=str(rec.get("hv_power_flow_mode", "")),
          lead_present=bool(rec.get("lead_present", False)),
          lead_d_rel_m=float(rec.get("lead_d_rel_m", -1.0)),
          lead_v_lead_mps=float(rec.get("lead_v_lead_mps", 0.0)),
        )
        health = HealthSnapshot(
          cpu_temp_c=float(rec.get("cpu_temp_c", 58.0)),
          modeld_dropped_frames=int(rec.get("modeld_dropped_frames", 0)),
          modeld_frame_drop_perc=float(rec.get("modeld_frame_drop_perc", 0.0)),
          modeld_exec_ms=float(rec.get("modeld_exec_ms", 18.0)),
          timestamp_s=ts_s,
        )
        anchors: list[MapAnchor] = []
        if tracker is not None and ego.gps_valid:
          anchors = list(tracker.query_candidates(ego.lat, ego.lon, ego.bearing_deg, ego.v_ego_mps))

        yield ReplayFrame(
          frame_idx=idx,
          timestamp_s=ts_s,
          rgb_frame=rgb,
          ego=ego,
          map_anchors=anchors,
          health=health,
        )
    finally:
      if osm_index is not None:
        osm_index.close()


def replay_real_route(
  route_dir: str | Path,
  *,
  stage1_model: str | Path | None = None,
  tl_model: str | Path | None = None,
  osm_index_path: str | Path | None = None,
  max_frames: int | None = None,
  regen_profile: RegenProfile = RegenProfile.EARLY_GLIDE_HYBRID,
  shadow_mode: bool = True,
  svg_path: Path | None = None,
  video_path: Path | None = None,
) -> tuple[ReplayReport, list[FrameTraceRecord]]:
  """Replay a real pulled Maverick route directory with SafetyInvariantWatchdog enforcement."""
  from .safety_watchdog import SafetyInvariantWatchdog

  loader = RealRouteLoader(route_dir, osm_index_path=osm_index_path)
  pipeline = SignVisionPipeline(
    stage1=Stage1Detector(Stage1Config(model_path=stage1_model, phase=3)),
    stage2=Stage2CropClassifier(tl_model_path=tl_model, enable_hsv_sanity_check=True),
  )
  cfg = HybridRegenConfig.from_profile(regen_profile)
  planner, planner_name = create_planner(config=cfg, shadow_mode=shadow_mode)
  safety_wd = SafetyInvariantWatchdog()

  trace: list[FrameTraceRecord] = []
  annotated: list[np.ndarray] = []
  states_seen: list[str] = []
  infer_samples: list[float] = []
  traveled_m = 0.0
  prev_ts: float | None = None
  prev_a_target: float | None = None
  peak_decel = 0.0
  peak_jerk = 0.0
  max_temp = 0.0
  max_drops = 0
  wd_disabled = 0
  safety_trips = 0
  false_braking_events = 0
  override_frames = 0
  override_released_frames = 0
  relatch_events = 0
  had_override_latch = False
  prev_state = AnticipateStateCode.CLEAR

  for rf in loader.iter_frames(max_frames=max_frames):
    dt = max(0.01, min(1.0, rf.timestamp_s - prev_ts)) if prev_ts is not None else 0.05
    if prev_ts is not None:
      traveled_m += max(0.0, rf.ego.v_ego_mps) * dt
    prev_ts = rf.timestamp_s

    dets, wd_status = pipeline.process_frame(
      rf.rgb_frame,
      v_ego=rf.ego.v_ego_mps,
      yaw_rate=rf.ego.yaw_rate_rad_s,
      timestamp=rf.timestamp_s,
      health=rf.health,
    )
    decision = _invoke_planner(
      planner, rf.ego, rf.map_anchors, dets, wd_status, enabled=True, shadow_mode=shadow_mode
    )
    audit = safety_wd.enforce_decision(
      decision,
      gas_pressed=rf.ego.gas_pressed,
      brake_pressed=rf.ego.brake_pressed,
      now_s=rf.timestamp_s,
    )

    if not audit.ok or "safety_invariant_trip" in str(decision.reason or ""):
      safety_trips += 1

    if shadow_mode and decision.actuate:
      false_braking_events += 1

    # Track real gas-override responsiveness & post-override re-latch checks
    was_active_stop = prev_state in (
      AnticipateStateCode.MAP_PRE_COAST,
      AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      AnticipateStateCode.STOPPED_HOLD,
    )
    if rf.ego.gas_pressed and (was_active_stop or decision.latchout_active):
      override_frames += 1
      if not decision.actuate and decision.a_target_mps2 >= -0.05:
        override_released_frames += 1
        had_override_latch = True
      else:
        false_braking_events += 1
    elif had_override_latch and decision.latchout_active and decision.actuate:
      relatch_events += 1
    elif not decision.latchout_active and not rf.ego.gas_pressed:
      had_override_latch = False
    prev_state = decision.state

    if decision.state.name not in states_seen:
      states_seen.append(decision.state.name)
    infer_samples.append(wd_status.infer_ms)
    max_temp = max(max_temp, wd_status.cpu_temp_c)
    drop_count = max(
      int(wd_status.modeld_dropped_frames),
      1 if float(rf.health.modeld_frame_drop_perc) > 1.0 else 0,
    )
    max_drops = max(max_drops, drop_count)
    if wd_status.mode == WatchdogMode.DISABLED:
      wd_disabled += 1
    peak_decel = max(peak_decel, max(0.0, -decision.a_target_mps2))
    if prev_a_target is not None:
      peak_jerk = max(peak_jerk, abs(decision.a_target_mps2 - prev_a_target) / dt)
    prev_a_target = decision.a_target_mps2

    trace.append(FrameTraceRecord(
      frame_idx=rf.frame_idx,
      timestamp_s=rf.timestamp_s,
      v_ego_mps=rf.ego.v_ego_mps,
      v_target_mps=decision.v_target_mps,
      a_target_mps2=decision.a_target_mps2,
      state=int(decision.state),
      state_name=decision.state.name,
      stop_kind=int(decision.stop_kind),
      light_state=int(decision.light_state),
      map_dist_m=decision.map_dist_m,
      vision_dist_m=decision.vision_dist_m,
      fused_dist_m=decision.fused_dist_m,
      ground_truth_dist_m=-1.0,
      watchdog_mode=int(wd_status.mode),
      cpu_temp_c=wd_status.cpu_temp_c,
      infer_ms=wd_status.infer_ms,
      actuate=decision.actuate,
      latchout_active=decision.latchout_active,
      gas_pressed=rf.ego.gas_pressed,
      num_detections=len(dets),
      max_hits=max((d.hits for d in dets), default=0),
    ))
    if video_path is not None:
      annotated.append(render_annotated_frame(rf.rgb_frame, dets, wd_status, pipeline.cropper.compute_meta()))

  route_name = Path(route_dir).name
  p95_infer = round(float(np.percentile(infer_samples, 95)) if infer_samples else 0.0, 2)
  notes: list[str] = []
  passed = True
  if not trace:
    passed = False
    notes.append("No frames decoded from route directory")
  if safety_trips > 0:
    passed = False
    notes.append(f"SafetyInvariantWatchdog tripped {safety_trips} time(s)")
  if false_braking_events > 0:
    passed = False
    notes.append(f"Observed {false_braking_events} shadow/override braking violation(s)")
  if override_frames > 0 and override_released_frames < override_frames:
    passed = False
    notes.append(f"Gas override release failed ({override_released_frames}/{override_frames})")
  if relatch_events > 0:
    passed = False
    notes.append(f"Post-override relatch count={relatch_events}")
  if p95_infer > 180.0:
    passed = False
    notes.append(f"Stage-1/pipeline p95 {p95_infer:.2f}ms > 180.0ms")
  if max_drops > 0:
    passed = False
    notes.append(f"Observed modeld frame drops ({max_drops})")

  metrics = ScenarioMetrics(
    name=route_name,
    description=f"Real Maverick route replay from {route_dir}",
    frames_run=len(trace),
    distance_miles=round(traveled_m / METERS_PER_MILE, 4),
    states_visited=states_seen,
    peak_decel_mps2=round(peak_decel, 3),
    peak_jerk_mps3=round(peak_jerk, 3),
    first_vision_lock_dist_m=-1.0,
    expected_vision_lock=False,
    locked_by_90m=True,
    false_braking_events=false_braking_events,
    override_frames=override_frames,
    override_released_frames=override_released_frames,
    relatch_events=relatch_events,
    p95_infer_ms=p95_infer,
    max_cpu_temp_c=round(max_temp, 1),
    max_modeld_drops=max_drops,
    watchdog_disabled_frames=wd_disabled,
    stopped_cleanly=False,
    passed=passed,
    safety_invariant_trips=safety_trips,
    notes=notes,
  )
  gates = evaluate_graduation_gates([metrics])
  report = ReplayReport(
    source=str(route_dir),
    planner_backend=planner_name,
    total_frames=len(trace),
    total_miles=metrics.distance_miles,
    scenarios=[metrics],
    gates=gates,
    all_gates_passed=passed and all(g.passed for g in gates.values()),
  )
  if svg_path is not None and trace:
    generate_svg_telemetry_plot(route_name, trace, Path(svg_path))
  if video_path is not None and annotated:
    write_annotated_video(annotated, Path(video_path))
  return report, trace


def generate_svg_telemetry_plot(
  title: str,
  trace: Sequence[FrameTraceRecord],
  output_path: Path,
  width: int = 960,
  height: int = 620,
) -> Path:
  """Render a clean zero-dependency dark-mode SVG telemetry chart (speed, regen decel, distance)."""
  output_path = Path(output_path)
  output_path.parent.mkdir(parents=True, exist_ok=True)

  if not trace:
    output_path.write_text(
      f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="120">'
      f'<rect width="100%" height="100%" fill="#0f172a"/>'
      f'<text x="20" y="60" fill="#e2e8f0" font-family="monospace" font-size="16">Empty trace: {html_escape(title)}</text>'
      f'</svg>\n',
      encoding="utf-8",
    )
    return output_path

  t0 = trace[0].timestamp_s
  t_max = max(trace[-1].timestamp_s - t0, 0.1)
  left, right = 68, width - 24
  plot_w = right - left

  def _sx(ts: float) -> float:
    return left + ((ts - t0) / t_max) * plot_w

  def _polyline(xs: list[float], ys: list[float]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))

  state_colors = {
    "CLEAR": "#334155",
    "MAP_PRE_COAST": "#d97706",
    "VISION_CONFIRMED_BRAKING": "#dc2626",
    "YELLOW_COMMIT": "#eab308",
    "STOPPED_HOLD": "#16a34a",
    "DRIVER_RELEASED_LATCHOUT": "#0284c7",
  }

  parts: list[str] = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
    '<rect width="100%" height="100%" fill="#0b1120"/>',
    f'<text x="{left}" y="26" fill="#f8fafc" font-family="monospace" font-size="16" font-weight="bold">'
    f'Maverick Anticipate Replay — {html_escape(title)}</text>',
  ]

  # State ribbon (y=36..52)
  for i, rec in enumerate(trace):
    x1 = _sx(rec.timestamp_s)
    x2 = _sx(trace[i + 1].timestamp_s) if i + 1 < len(trace) else right
    col = state_colors.get(rec.state_name, "#475569")
    parts.append(f'<rect x="{x1:.1f}" y="36" width="{max(1.0, x2 - x1):.1f}" height="14" fill="{col}"/>')

  # Panel 1: Speed (m/s), y=66..216
  p1_top, p1_h = 66, 150
  v_max = max(25.0, max(r.v_ego_mps for r in trace) * 1.15)
  parts.append(f'<rect x="{left}" y="{p1_top}" width="{plot_w}" height="{p1_h}" fill="#111827" stroke="#1e293b"/>')
  parts.append(
    f'<text x="{left + 8}" y="{p1_top + 16}" fill="#94a3b8" font-family="monospace" font-size="12">'
    'Speed (m/s) — Cyan: v_ego, Amber: v_target</text>'
  )
  xs_all = [_sx(r.timestamp_s) for r in trace]
  ys_vego = [p1_top + p1_h - (r.v_ego_mps / v_max) * p1_h for r in trace]
  parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{_polyline(xs_all, ys_vego)}"/>')
  vt_pts = [(_sx(r.timestamp_s), p1_top + p1_h - (r.v_target_mps / v_max) * p1_h) for r in trace if r.v_target_mps >= 0.0]
  if len(vt_pts) >= 2:
    parts.append(
      f'<polyline fill="none" stroke="#fbbf24" stroke-width="1.6" stroke-dasharray="5,3" '
      f'points="{_polyline([p[0] for p in vt_pts], [p[1] for p in vt_pts])}"/>'
    )

  # Panel 2: Acceleration (m/s^2), y=236..386 with Hybrid Regen sweet-spot band [-1.5, -0.8]
  p2_top, p2_h = 236, 150
  a_min, a_max = -3.2, 1.2

  def _sy_a(a_val: float) -> float:
    clamped = max(a_min, min(a_max, a_val))
    return p2_top + p2_h - ((clamped - a_min) / (a_max - a_min)) * p2_h

  parts.append(f'<rect x="{left}" y="{p2_top}" width="{plot_w}" height="{p2_h}" fill="#111827" stroke="#1e293b"/>')
  y_regen_hi = _sy_a(-0.8)
  y_regen_lo = _sy_a(-1.5)
  parts.append(
    f'<rect x="{left}" y="{y_regen_hi:.1f}" width="{plot_w}" height="{max(1.0, y_regen_lo - y_regen_hi):.1f}" '
    f'fill="#16a34a" fill-opacity="0.18"/>'
  )
  y_zero = _sy_a(0.0)
  parts.append(f'<line x1="{left}" y1="{y_zero:.1f}" x2="{right}" y2="{y_zero:.1f}" stroke="#475569" stroke-dasharray="3,3"/>')
  parts.append(
    f'<text x="{left + 8}" y="{p2_top + 16}" fill="#94a3b8" font-family="monospace" font-size="12">'
    'Accel (m/s^2) — Green Band: Hybrid Regen (-0.8..-1.5)</text>'
  )
  ys_a = [_sy_a(r.a_target_mps2) for r in trace]
  parts.append(f'<polyline fill="none" stroke="#f87171" stroke-width="2.2" points="{_polyline(xs_all, ys_a)}"/>')

  # Panel 3: Distance (m), y=406..566
  p3_top, p3_h = 406, 160
  d_max = 210.0

  def _sy_d(d_val: float) -> float:
    clamped = max(0.0, min(d_max, d_val))
    return p3_top + p3_h - (clamped / d_max) * p3_h

  parts.append(f'<rect x="{left}" y="{p3_top}" width="{plot_w}" height="{p3_h}" fill="#111827" stroke="#1e293b"/>')
  y_90m = _sy_d(90.0)
  parts.append(f'<line x1="{left}" y1="{y_90m:.1f}" x2="{right}" y2="{y_90m:.1f}" stroke="#22c55e" stroke-dasharray="4,4"/>')
  parts.append(
    f'<text x="{left + 8}" y="{p3_top + 16}" fill="#94a3b8" font-family="monospace" font-size="12">'
    'Distance (m) — Blue: Map, Magenta: Vision, Dashed Green: 90 m Gate</text>'
  )
  map_pts = [(_sx(r.timestamp_s), _sy_d(r.map_dist_m)) for r in trace if r.map_dist_m >= 0.0]
  vis_pts = [(_sx(r.timestamp_s), _sy_d(r.vision_dist_m)) for r in trace if r.vision_dist_m >= 0.0]
  if len(map_pts) >= 2:
    parts.append(f'<polyline fill="none" stroke="#60a5fa" stroke-width="2.0" points="{_polyline([p[0] for p in map_pts], [p[1] for p in map_pts])}"/>')
  if len(vis_pts) >= 2:
    parts.append(f'<polyline fill="none" stroke="#e879f9" stroke-width="2.0" points="{_polyline([p[0] for p in vis_pts], [p[1] for p in vis_pts])}"/>')

  parts.append(
    f'<text x="{left}" y="{height - 16}" fill="#64748b" font-family="monospace" font-size="11">'
    f'Duration: {t_max:.1f}s | Frames: {len(trace)} | States: {html_escape(", ".join(dict.fromkeys(r.state_name for r in trace)))}</text>'
  )
  parts.append("</svg>\n")
  output_path.write_text("\n".join(parts), encoding="utf-8")
  return output_path


def write_annotated_video(
  frames: Sequence[np.ndarray],
  output_path: Path,
  fps: float = 10.0,
) -> Path | None:
  """Write annotated frames to MP4 (cv2) or fallback keyframe PNG (PIL) when encoders are absent."""
  if not frames:
    return None
  output_path = Path(output_path)
  output_path.parent.mkdir(parents=True, exist_ok=True)
  h, w = frames[0].shape[:2]

  try:
    import cv2  # type: ignore[import-not-found]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (w, h))
    try:
      for rgb in frames:
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
      writer.release()
    return output_path
  except ImportError:
    pass

  try:
    from PIL import Image  # type: ignore[import-not-found]
    png_path = output_path.with_suffix(".keyframe.png")
    Image.fromarray(frames[len(frames) // 2].astype(np.uint8)).save(png_path)
    return png_path
  except ImportError:
    return None


def _build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
    prog="replay_bench",
    description="PC Offline Replay & Graduation-Gate Evaluation Bench for Maverick Anticipate.",
  )
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument("--synthetic", action="store_true", help="Run full 8-scenario deterministic synthetic suite")
  mode.add_argument("--route", type=Path, help="Replay a pulled comma four route directory")

  parser.add_argument("--report", type=Path, default=None, help="Output JSON graduation-gate report path")
  parser.add_argument("--svg-dir", type=Path, default=None, help="Directory for SVG telemetry plots")
  parser.add_argument("--video-dir", type=Path, default=None, help="Directory for annotated video/keyframe exports")
  parser.add_argument("--stage1-model", type=Path, default=None, help="Stage-1 INT8 ONNX model path (route replay)")
  parser.add_argument("--tl-model", type=Path, default=None, help="Stage-2 traffic light INT8 ONNX path")
  parser.add_argument("--osm-index", type=Path, default=None, help="Offline OSM SQLite index path (route replay)")
  parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for quick route smoke runs")
  parser.add_argument("--profile", type=int, choices=(0, 1, 2), default=0, help="RegenProfile (0=EarlyGlide, 1=Normal, 2=Assertive)")
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = _build_arg_parser()
  args = parser.parse_args(argv)
  profile = RegenProfile(args.profile)

  if args.synthetic:
    report, _ = run_synthetic_suite(
      regen_profile=profile,
      svg_dir=args.svg_dir,
      video_dir=args.video_dir,
    )
  else:
    svg_path = (args.svg_dir / f"{args.route.name}.svg") if args.svg_dir else None
    vid_path = (args.video_dir / f"{args.route.name}.mp4") if args.video_dir else None
    report, _ = replay_real_route(
      args.route,
      stage1_model=args.stage1_model,
      tl_model=args.tl_model,
      osm_index_path=args.osm_index,
      max_frames=args.max_frames,
      regen_profile=profile,
      svg_path=svg_path,
      video_path=vid_path,
    )

  if args.report is not None:
    report.save_json(args.report)

  print(json.dumps(report.to_dict(), indent=2))
  return 0 if report.all_gates_passed else 1


if __name__ == "__main__":
  sys.exit(main())
