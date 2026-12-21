#!/usr/bin/env python3
"""Post-drive forensic telemetry auditor for Ford Maverick openpilot/BluePilot rlog.zst segments.

Audits:
  1. Real-time health & lag: selfdrivedLagging, modeldLagging, controlsMismatch, processNotRunning,
     modelV2 frameDropPerc & frameAge, deviceState per-core CPU usage [0..7], cpuTempC, memoryUsagePercent.
  2. Cruise/Resume button audit: every carState.buttonEvents (resumeCruise, accelCruise, setCruise,
     decelCruise, cancel) correlated with selfdriveState.enabled, engageable, alertText1, active
     onroadEvents blocking entry, and carControl.cruiseControl.{cancel,resume,override}.
  3. Lateral / turning audit: FordPrefLateralControl (curvature vs angle), CarParams flags,
     controllerStateBP.activeLateralMode / curvatureDeviationLimited / angleRateLimited /
     curvatureRateLimited / humanTurnLateralPaused / stallBlipActive, desiredCurvature vs actual
     curvature, steerSaturated / steerTempUnavailable / steeringPressed, vehicleParameters
     (steerRatio / angleOffsetDeg / stiffnessFactor), lateralDelay, and active driving model.
  4. Maverick Anticipate audit: anticipateState inferMs, watchdogMode distribution, weatherTier,
     hvSocPerc / regenHeadroom, detections, and safety_invariant_trip count.
  5. Truncation resilience: recovers all complete leading Cap'n Proto events from truncated
     rlog.zst / qlog.zst files (power-loss or interrupted upload) and sets ``truncated=True``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import math
from pathlib import Path
import sys
from typing import Any

_LOG_SCHEMA_CACHE: dict[tuple[str, str], Any] = {}


def _resolve_car_capnp_dir(repo_root: Path) -> Path:
  candidates = [
    Path("/data/openpilot/opendbc_repo/opendbc/car"),
    Path("/app/opendbc_repo/opendbc/car"),
    repo_root / "opendbc_repo" / "opendbc" / "car",
    repo_root / "opendbc" / "car",
  ]
  for cand in candidates:
    if (cand / "car.capnp").is_file():
      return cand
  try:
    import opendbc  # type: ignore[import-not-found]
    pkg_car = Path(opendbc.__file__).resolve().parent / "car"
    if (pkg_car / "car.capnp").is_file():
      return pkg_car
  except Exception:
    pass
  if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
  from flywheel.hard_case_miner import _ensure_fallback_car_capnp_dir
  return _ensure_fallback_car_capnp_dir()


def _decompress_bytes_resilient(rlog_path: Path) -> tuple[bytes, bool, str | None]:
  """Decompress ``rlog_path``, recovering all valid prefix bytes if truncated."""
  suffix = rlog_path.suffix.lower()
  if suffix == ".zst":
    import zstandard as zstd  # type: ignore[import-not-found]
    dctx = zstd.ZstdDecompressor()
    dobj = dctx.decompressobj()
    chunks: list[bytes] = []
    truncated = False
    error_msg: str | None = None
    try:
      with rlog_path.open("rb") as fh:
        while True:
          buf = fh.read(65536)
          if not buf:
            break
          out = dobj.decompress(buf)
          if out:
            chunks.append(out)
      if not dobj.eof:
        truncated = True
        error_msg = "zstd_truncated: stream ended before end-of-frame marker"
    except (zstd.ZstdError, EOFError, OSError) as exc:
      truncated = True
      error_msg = f"zstd_truncated: {exc}"
    return b"".join(chunks), truncated, error_msg

  if suffix == ".bz2":
    import bz2
    chunks = []
    truncated = False
    error_msg = None
    try:
      with bz2.open(rlog_path, "rb") as fh:
        while True:
          chunk = fh.read(65536)
          if not chunk:
            break
          chunks.append(chunk)
    except (EOFError, OSError) as exc:
      truncated = True
      error_msg = f"bz2_truncated: {exc}"
    return b"".join(chunks), truncated, error_msg

  return rlog_path.read_bytes(), False, None


def _load_log_schema():
  import capnp  # type: ignore[import-not-found]

  repo_root = Path(__file__).resolve().parents[1]
  capnp_candidates = [
    Path("/data/openpilot/openpilot/cereal/log.capnp"),
    Path("/app/openpilot/cereal/log.capnp"),
    repo_root / "openpilot" / "cereal" / "log.capnp",
  ]
  log_capnp_path = next((p for p in capnp_candidates if p.is_file()), None)
  if log_capnp_path is None:
    raise FileNotFoundError(f"Could not locate log.capnp in {capnp_candidates}")

  schema_dir = str(log_capnp_path.parent.resolve())
  car_dir = str(_resolve_car_capnp_dir(repo_root).resolve())
  cache_key = (schema_dir, car_dir)
  cached = _LOG_SCHEMA_CACHE.get(cache_key)
  if cached is not None:
    return cached

  capnp.remove_import_hook()
  schema = capnp.load(str(log_capnp_path), imports=[schema_dir, car_dir])
  _LOG_SCHEMA_CACHE[cache_key] = schema
  return schema


def _iter_events_resilient(raw_bytes: bytes) -> tuple[list[Any], bool, str | None]:
  """Decode Cap'n Proto Event stream, keeping all valid events before any trailing truncation."""
  log_schema = _load_log_schema()
  events: list[Any] = []
  truncated = False
  error_msg: str | None = None
  if not raw_bytes:
    return events, False, None

  buf = io.BytesIO(raw_bytes)
  # Use read_multiple_bytes_packed=False via read_multiple_bytes; catch KjException on trailing cut
  try:
    for ev in log_schema.Event.read_multiple_bytes(raw_bytes):
      events.append(ev)
  except Exception as exc:
    # pycapnp raises capnp.lib.capnp.KjException on a truncated trailing message
    truncated = True
    error_msg = f"capnp_truncated: {exc}"
  del buf
  return events, truncated, error_msg


def _safe_float(val: Any, default: float = 0.0) -> float:
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except Exception:
    return default


def _safe_attr(obj: Any, name: str, default: Any = None) -> Any:
  try:
    return getattr(obj, name)
  except Exception:
    return default


def analyze_segment(rlog_path: Path) -> dict[str, Any]:
  raw_bytes, zstd_truncated, zstd_err = _decompress_bytes_resilient(rlog_path)
  events, capnp_truncated, capnp_err = _iter_events_resilient(raw_bytes)
  truncated = zstd_truncated or capnp_truncated
  truncation_error = "; ".join(e for e in (zstd_err, capnp_err) if e) or None

  first_mono_ns: int | None = None
  init_mono_ns: int | None = None
  last_mono_ns: int | None = None

  onroad_event_counts: Counter[str] = Counter()
  alert_counts: Counter[str] = Counter()
  lag_timeline: list[dict[str, Any]] = []
  button_timeline: list[dict[str, Any]] = []

  cpu_core_sums: list[float] = []
  cpu_core_maxs: list[float] = []
  cpu_samples = 0
  max_cpu_temp_c = 0.0
  max_mem_perc = 0.0

  modeld_exec_ms_vals: list[float] = []
  modeld_drop_perc_sum = 0.0
  modeld_drop_perc_samples = 0
  modeld_drop_perc_max = 0.0
  modeld_drop_frames_gt0 = 0
  modeld_frame_age_max = 0

  # Lateral & car state
  car_info: dict[str, Any] = {}
  lat_mode_counts: Counter[str] = Counter()
  lat_stats: dict[str, Any] = {
    "primary_control_var": None,
    "active_lateral_modes": {},
    "curvature_deviation_limited_frames": 0,
    "angle_rate_limited_frames": 0,
    "curvature_rate_limited_frames": 0,
    "human_turn_lateral_paused_frames": 0,
    "stall_blip_frames": 0,
    "cc_cancel_frames": 0,
    "cc_resume_frames": 0,
    "cc_override_frames": 0,
    "max_abs_steer_deg": 0.0,
    "max_abs_desired_curv": 0.0,
    "max_abs_actual_curv": 0.0,
    "lat_active_frames": 0,
    "total_cc_frames": 0,
    "steer_saturated_events": 0,
    "steer_temp_unavail_events": 0,
    "steering_pressed_frames": 0,
    "steer_ratio_learned": None,
    "angle_offset_deg": None,
    "stiffness_factor": None,
    "lat_delay_s": None,
  }

  # Anticipate state
  ant_stats: dict[str, Any] = {
    "frames": 0,
    "wd_modes": Counter(),
    "states": Counter(),
    "infer_ms_vals": [],
    "weather_tiers": Counter(),
    "hv_soc_seen": False,
    "hv_soc_min": None,
    "hv_soc_max": None,
    "regen_headroom_min": None,
    "safety_trips": 0,
    "reasons": Counter(),
  }

  # Running state for button-press correlation
  cur_sd_enabled = False
  cur_sd_engageable = False
  cur_sd_state = ""
  cur_sd_alert1 = ""
  cur_sd_alert2 = ""
  cur_active_events: list[str] = []
  cur_v_ego_mph = 0.0
  cur_v_cruise_mph = 0.0
  cur_cpu_usage: list[int] = []
  cur_cpu_temp = 0.0
  cur_lat_active = False

  for ev in events:
    mono_ns = int(ev.logMonoTime)
    which = ev.which()
    if which == "initData":
      if init_mono_ns is None:
        init_mono_ns = mono_ns
    elif first_mono_ns is None:
      first_mono_ns = mono_ns
    last_mono_ns = mono_ns
    ref_mono_ns = first_mono_ns if first_mono_ns is not None else (init_mono_ns or mono_ns)
    t_s = round((mono_ns - ref_mono_ns) * 1e-9, 2)

    if which == "initData":
      init = ev.initData
      car_info["git_branch"] = str(_safe_attr(init, "gitBranch", ""))
      car_info["git_commit"] = str(_safe_attr(init, "gitCommit", ""))[:12]
      car_info["dirty"] = bool(_safe_attr(init, "dirty", False))
      try:
        for entry in init.params.entries:
          k = str(entry.key)
          if k in (
            "FordPrefLateralControl",
            "FordLowSpeedFactor_ang",
            "FordHighSpeedFactor_ang",
            "FordHighSpeedDampening_ang",
            "Mads",
            "MadsUnifiedEngagementMode",
            "AlphaLongitudinalEnabled",
            "ExperimentalMode",
            "AnticipateEnabled",
            "AnticipateShadowMode",
            "AnticipateVisionPhase",
            "ModelManager_ActiveBundle",
            "disable_BP_lat_UI",
            "enable_lane_full_mode",
            "LC_PID_gain_UI",
          ):
            val = entry.value
            if isinstance(val, (bytes, bytearray)):
              val = val.decode("utf-8", errors="ignore")
            car_info[f"param_{k}"] = str(val)[:120]
      except Exception:
        pass

    elif which == "carParams":
      cp = ev.carParams
      car_info["car_fingerprint"] = str(_safe_attr(cp, "carFingerprint", ""))
      op_long = _safe_attr(cp, "openpilotLongitudinalControl", None)
      if op_long is not None:
        car_info["op_longitudinal"] = bool(op_long)
      pcm_c = _safe_attr(cp, "pcmCruise", None)
      if pcm_c is not None:
        car_info["pcm_cruise"] = bool(pcm_c)
      sct = _safe_attr(cp, "steerControlType", None)
      if sct is not None:
        car_info["steer_control_type"] = str(sct)
      flags = _safe_attr(cp, "flags", None)
      if flags is not None:
        car_info["flags"] = int(flags)

    elif which == "deviceState":
      ds = ev.deviceState
      temps = [_safe_float(x) for x in ds.cpuTempC]
      if temps:
        cur_cpu_temp = max(temps)
        max_cpu_temp_c = max(max_cpu_temp_c, cur_cpu_temp)
      max_mem_perc = max(max_mem_perc, _safe_float(ds.memoryUsagePercent))
      usages = [int(u) for u in ds.cpuUsagePercent]
      if usages:
        cur_cpu_usage = usages
        if not cpu_core_sums:
          cpu_core_sums = [0.0] * len(usages)
          cpu_core_maxs = [0.0] * len(usages)
        for i, u in enumerate(usages[:len(cpu_core_sums)]):
          cpu_core_sums[i] += u
          if u > cpu_core_maxs[i]:
            cpu_core_maxs[i] = float(u)
        cpu_samples += 1

    elif which == "modelV2":
      mv2 = ev.modelV2
      exec_ms = _safe_float(_safe_attr(mv2, "modelExecutionTime", 0.0)) * 1000.0
      if exec_ms > 0:
        modeld_exec_ms_vals.append(exec_ms)
      drop_perc = _safe_float(_safe_attr(mv2, "frameDropPerc", 0.0))
      modeld_drop_perc_sum += drop_perc
      modeld_drop_perc_samples += 1
      if drop_perc > modeld_drop_perc_max:
        modeld_drop_perc_max = drop_perc
      if drop_perc > 0.0:
        modeld_drop_frames_gt0 += 1
      frame_age = int(_safe_attr(mv2, "frameAge", 0) or 0)
      if frame_age > modeld_frame_age_max:
        modeld_frame_age_max = frame_age

    elif which == "onroadEvents":
      cur_active_events = [str(e.name) for e in ev.onroadEvents]
      for name in cur_active_events:
        onroad_event_counts[name] += 1
        if name == "steerSaturated":
          lat_stats["steer_saturated_events"] += 1
        elif name == "steerTempUnavailable":
          lat_stats["steer_temp_unavail_events"] += 1
        elif name in (
          "selfdrivedLagging",
          "modeldLagging",
          "controlsMismatch",
          "processNotRunning",
          "commIssue",
          "canError",
        ):
          if len(lag_timeline) < 40 and (
            not lag_timeline or t_s - lag_timeline[-1]["t_s"] >= 1.0 or lag_timeline[-1]["event"] != name
          ):
            lag_timeline.append({
              "t_s": t_s,
              "event": name,
              "v_mph": round(cur_v_ego_mph, 1),
              "cpu_temp_c": round(cur_cpu_temp, 1),
              "cpu_usage": list(cur_cpu_usage),
              "enabled": cur_sd_enabled,
            })

    elif which == "selfdriveState":
      sd = ev.selfdriveState
      cur_sd_enabled = bool(sd.enabled)
      cur_sd_engageable = bool(sd.engageable)
      cur_sd_state = str(sd.state)
      cur_sd_alert1 = str(sd.alertText1)
      cur_sd_alert2 = str(sd.alertText2)
      if cur_sd_alert1:
        alert_counts[f"{cur_sd_alert1} | {cur_sd_alert2}".strip(" |")] += 1

    elif which == "carState":
      cs = ev.carState
      cur_v_ego_mph = _safe_float(cs.vEgo) * 2.23694
      cur_v_cruise_mph = _safe_float(cs.cruiseState.speed) * 2.23694 if hasattr(cs, "cruiseState") else 0.0
      lat_stats["max_abs_steer_deg"] = max(lat_stats["max_abs_steer_deg"], abs(_safe_float(cs.steeringAngleDeg)))
      if cs.steeringPressed:
        lat_stats["steering_pressed_frames"] += 1
      for be in cs.buttonEvents:
        if bool(be.pressed):
          btype = str(be.type)
          if len(button_timeline) < 80:
            button_timeline.append({
              "t_s": t_s,
              "button": btype,
              "v_mph": round(cur_v_ego_mph, 1),
              "v_cruise_mph": round(cur_v_cruise_mph, 1),
              "sd_enabled": cur_sd_enabled,
              "sd_engageable": cur_sd_engageable,
              "sd_state": cur_sd_state,
              "alert": cur_sd_alert1,
              "active_events": list(cur_active_events),
              "cruise_enabled": bool(cs.cruiseState.enabled),
              "cruise_available": bool(cs.cruiseState.available),
              "brake_pressed": bool(cs.brakePressed),
              "gas_pressed": bool(cs.gasPressed),
            })

    elif which == "carControl":
      cc = ev.carControl
      lat_stats["total_cc_frames"] += 1
      cur_lat_active = bool(cc.latActive)
      if cur_lat_active:
        lat_stats["lat_active_frames"] += 1
      lat_stats["max_abs_desired_curv"] = max(
        lat_stats["max_abs_desired_curv"],
        abs(_safe_float(cc.actuators.curvature)),
      )
      cc_cruise = _safe_attr(cc, "cruiseControl", None)
      if cc_cruise is not None:
        if bool(_safe_attr(cc_cruise, "cancel", False)):
          lat_stats["cc_cancel_frames"] += 1
        if bool(_safe_attr(cc_cruise, "resume", False)):
          lat_stats["cc_resume_frames"] += 1
        if bool(_safe_attr(cc_cruise, "override", False)):
          lat_stats["cc_override_frames"] += 1

    elif which == "controlsState":
      ct = ev.controlsState
      lat_stats["max_abs_actual_curv"] = max(
        lat_stats["max_abs_actual_curv"],
        abs(_safe_float(ct.curvature)),
      )

    elif which == "controllerStateBP":
      cbp = ev.controllerStateBP
      mode = _safe_attr(cbp, "activeLateralMode", None)
      if mode is not None:
        lat_mode_counts[str(mode)] += 1
      if bool(_safe_attr(cbp, "curvatureDeviationLimited", False)):
        lat_stats["curvature_deviation_limited_frames"] += 1
      if bool(_safe_attr(cbp, "angleRateLimited", False)):
        lat_stats["angle_rate_limited_frames"] += 1
      if bool(_safe_attr(cbp, "curvatureRateLimited", False)):
        lat_stats["curvature_rate_limited_frames"] += 1
      if bool(_safe_attr(cbp, "humanTurnLateralPaused", False)):
        lat_stats["human_turn_lateral_paused_frames"] += 1
      if bool(_safe_attr(cbp, "stallBlipActive", False)):
        lat_stats["stall_blip_frames"] += 1
      pcv = _safe_attr(cbp, "bmsPrimaryControlVariable", None)
      if pcv is not None:
        lat_stats["primary_control_var"] = int(pcv)

    elif which == "vehicleParameters":
      vp = ev.vehicleParameters
      if bool(_safe_attr(vp, "valid", False)):
        lat_stats["steer_ratio_learned"] = round(_safe_float(vp.steerRatio), 3)
        lat_stats["angle_offset_deg"] = round(_safe_float(vp.angleOffsetDeg), 3)
        lat_stats["stiffness_factor"] = round(_safe_float(vp.stiffnessFactor), 3)

    elif which == "liveParameters":
      lp = ev.liveParameters
      if bool(_safe_attr(lp, "valid", False)):
        lat_stats["steer_ratio_learned"] = round(_safe_float(lp.steerRatio), 3)
        lat_stats["angle_offset_deg"] = round(_safe_float(lp.angleOffsetDeg), 3)

    elif which == "lateralDelay":
      ld = ev.lateralDelay
      d_val = _safe_float(_safe_attr(ld, "lateralDelay", 0.0))
      if d_val > 0.0:
        lat_stats["lat_delay_s"] = round(d_val, 4)

    elif which == "liveDelay":
      ld = ev.liveDelay
      if bool(_safe_attr(ld, "valid", False)):
        lat_stats["lat_delay_s"] = round(_safe_float(ld.lateralDelay), 4)

    elif which == "carStateBP":
      bp = ev.carStateBP
      hb = _safe_attr(bp, "hybridBattery", None)
      if hb is not None and bool(_safe_attr(hb, "dataAvailable", False)):
        soc = _safe_float(hb.socActual)
        ant_stats["hv_soc_seen"] = True
        ant_stats["hv_soc_min"] = soc if ant_stats["hv_soc_min"] is None else min(ant_stats["hv_soc_min"], soc)
        ant_stats["hv_soc_max"] = soc if ant_stats["hv_soc_max"] is None else max(ant_stats["hv_soc_max"], soc)

    elif which == "anticipateState":
      a = ev.anticipateState
      ant_stats["frames"] += 1
      ant_stats["wd_modes"][str(a.watchdogMode)] += 1
      ant_stats["states"][str(a.state)] += 1
      ant_stats["weather_tiers"][int(a.weatherTier)] += 1
      im = _safe_float(a.inferMs)
      if im > 0:
        ant_stats["infer_ms_vals"].append(im)
      rh = _safe_float(a.regenHeadroom, 1.0)
      ant_stats["regen_headroom_min"] = rh if ant_stats["regen_headroom_min"] is None else min(ant_stats["regen_headroom_min"], rh)
      reason = str(a.reason)
      if reason:
        ant_stats["reasons"][reason] += 1
        if "safety_invariant_trip" in reason:
          ant_stats["safety_trips"] += 1

  start_mono_ns = first_mono_ns if first_mono_ns is not None else init_mono_ns
  dur_s = round(((last_mono_ns - start_mono_ns) * 1e-9), 1) if (start_mono_ns is not None and last_mono_ns is not None) else 0.0
  cpu_core_means = [round(s / cpu_samples, 1) for s in cpu_core_sums] if cpu_samples else []

  def _pct(vals: list[float], q: float) -> float:
    if not vals:
      return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 1)

  ant_infer = ant_stats.pop("infer_ms_vals")
  ant_stats["wd_modes"] = dict(ant_stats["wd_modes"])
  ant_stats["states"] = dict(ant_stats["states"])
  ant_stats["weather_tiers"] = dict(ant_stats["weather_tiers"])
  ant_stats["reasons"] = dict(ant_stats["reasons"].most_common(8))
  ant_stats["infer_ms_p50"] = _pct(ant_infer, 0.50)
  ant_stats["infer_ms_p95"] = _pct(ant_infer, 0.95)
  ant_stats["infer_ms_max"] = _pct(ant_infer, 1.00)

  lat_stats["active_lateral_modes"] = dict(lat_mode_counts)
  modeld_drop_perc_mean = round(modeld_drop_perc_sum / modeld_drop_perc_samples, 3) if modeld_drop_perc_samples else 0.0

  return {
    "segment": rlog_path.parent.name,
    "log_file": rlog_path.name,
    "events_decoded": len(events),
    "truncated": truncated,
    "truncation_error": truncation_error,
    "duration_s": dur_s,
    "car_info": car_info,
    "cpu": {
      "samples": cpu_samples,
      "core_mean_pct": cpu_core_means,
      "core_max_pct": [round(x, 1) for x in cpu_core_maxs],
      "max_cpu_temp_c": round(max_cpu_temp_c, 1),
      "max_mem_perc": round(max_mem_perc, 1),
    },
    "modeld": {
      "frames": modeld_drop_perc_samples,
      "exec_ms_p50": _pct(modeld_exec_ms_vals, 0.50),
      "exec_ms_p95": _pct(modeld_exec_ms_vals, 0.95),
      "drop_perc_mean": modeld_drop_perc_mean,
      "drop_perc_max": round(modeld_drop_perc_max, 2),
      "drop_frames_gt0": modeld_drop_frames_gt0,
      "frame_age_max": modeld_frame_age_max,
    },
    "onroad_events": dict(onroad_event_counts.most_common(20)),
    "alerts": dict(alert_counts.most_common(15)),
    "lag_timeline_sample": lag_timeline[:20],
    "button_timeline": button_timeline,
    "lateral": {
      k: (round(v, 5) if isinstance(v, float) else v)
      for k, v in lat_stats.items()
    },
    "anticipate": ant_stats,
  }


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description="Forensic rlog.zst drive auditor for Ford Maverick BluePilot.")
  ap.add_argument("paths", nargs="+", help="One or more rlog.zst files or segment directories")
  ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON output file path")
  args = ap.parse_args(argv)

  results: list[dict[str, Any]] = []
  for raw in args.paths:
    p = Path(raw)
    if p.is_dir():
      cand = p / "rlog.zst"
      if not cand.is_file():
        cand = p / "qlog.zst"
      if not cand.is_file():
        print(f"Skipping {p}: no rlog.zst/qlog.zst", file=sys.stderr)
        continue
      p = cand
    if p.is_file():
      results.append(analyze_segment(p))

  out_json = json.dumps(results, indent=2)
  if args.json_out:
    args.json_out.write_text(out_json, encoding="utf-8")
  print(out_json)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
