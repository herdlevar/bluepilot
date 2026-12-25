"""Strict 6-Gate Shadow-to-Active Graduation Evaluator for Maverick Anticipatory Pilot.

Enforces all 6 mandatory safety, real-time performance, perception, and HIL release
gates before recommending or certifying Active Mode (longitudinal actuation):

  1. ``real_wa_miles``: >= 100.0 real Washington miles specifically with on-device
     ``anticipated`` active (``segments.anticipate_frames > 0``). Legacy BP 6.0 /
     non-Anticipate segments are explicitly excluded and reported separately.
  2. ``rt_health_clean``: >= 1 qualifying Anticipate segment AND strictly zero
     ``selfdrivedLagging``, ``modeldLagging``, ``controlsMismatch``, and
     ``processNotRunning`` events across all qualifying segments.
  3. ``safety_and_watchdog_clean``: Strictly zero ``safety_invariant_trip`` events
     and zero ``ComputeWatchdog`` ``DISABLED`` drops across segments & mined clips.
  4. ``zero_phantom_stops``: Strictly zero confirmed phantom-stop hard negatives
     AND zero unreviewed ``pending`` items remaining in the human review queue.
  5. ``stop_and_red_recall``: >= 20 human-reviewed golden WA clips AND an active
     on-device model with ``gates_passed=True`` and ``stop_and_red_recall >= 0.98``.
  6. ``hil_soak_passed``: Latest on-device loaded onroad HIL soak run PASSES with
     ``duration_s >= 120s``, ``thread_isolation_ok=True``, ``max_stage1_ms <= 260ms``,
     zero RT lag events, matching ``git_commit`` (exact or >=7-char prefix), and
     matching active model ``sha256`` when recorded.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
  from flywheel.storage import FlywheelDB

DEFAULT_REQUIRED_MILES = 100.0
DEFAULT_MIN_GOLDEN_CLIPS = 20
DEFAULT_MIN_RECALL = 0.98
DEFAULT_MIN_SOAK_DURATION_S = 120.0
DEFAULT_MAX_STAGE1_MS = 260.0

PHANTOM_STOP_REASONS = ("gas_override", "phantom_stop", "unmapped_vision_hit")


@dataclass(frozen=True)
class GraduationThresholds:
  """Configurable thresholds for the 6-gate Shadow-to-Active release gate."""

  required_miles: float = DEFAULT_REQUIRED_MILES
  min_golden_clips: int = DEFAULT_MIN_GOLDEN_CLIPS
  min_recall: float = DEFAULT_MIN_RECALL
  min_soak_duration_s: float = DEFAULT_MIN_SOAK_DURATION_S
  max_stage1_ms: float = DEFAULT_MAX_STAGE1_MS
  expected_git_commit: str | None = None
  min_baseline_commit: str | None = None


def commits_match(commit_a: str | None, commit_b: str | None, *, min_prefix: int = 7) -> bool:
  """Return True when two git commit SHAs match exactly or share a >=min_prefix prefix."""
  a = str(commit_a or "").strip().lower()
  b = str(commit_b or "").strip().lower()
  if not a or not b:
    return False
  if a == b:
    return True
  shorter = min(len(a), len(b))
  if shorter < min_prefix:
    return False
  return a[:shorter] == b[:shorter]


@lru_cache(maxsize=4096)
def _git_is_ancestor(repo_dir_str: str, ancestor: str, descendant: str) -> bool:
  try:
    proc = subprocess.run(
      ["git", "merge-base", "--is-ancestor", ancestor, descendant],
      cwd=repo_dir_str,
      capture_output=True,
      text=True,
      timeout=5,
      check=False,
    )
    return proc.returncode == 0
  except Exception:
    return False


def _commit_meets_baseline(
  seg_commit: str,
  min_baseline_commit: str,
  repo_dir: Path | None = None,
) -> bool:
  """Return True when ``seg_commit`` matches or descends from ``min_baseline_commit``."""
  baseline = str(min_baseline_commit or "").strip()
  if not baseline:
    return True
  seg = str(seg_commit or "").strip()
  if not seg:
    return False
  if commits_match(seg, baseline):
    return True
  if repo_dir is None:
    return False
  resolved = Path(repo_dir).resolve()
  if not (resolved / ".git").exists():
    return False
  return _git_is_ancestor(str(resolved), baseline, seg)


def resolve_repo_git_head(repo_dir: Path | None = None) -> str:
  """Resolve short 12-char git HEAD commit SHA for ``repo_dir``, or '' if unavailable."""
  cwd = repo_dir or Path(__file__).resolve().parents[1]
  try:
    proc = subprocess.run(
      ["git", "rev-parse", "--short=12", "HEAD"],
      cwd=str(cwd),
      capture_output=True,
      text=True,
      timeout=5,
      check=False,
    )
    if proc.returncode == 0:
      return proc.stdout.strip()
  except Exception:
    pass
  return ""


def _parse_json_dict(raw: str | None) -> dict[str, Any]:
  if not raw:
    return {}
  try:
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else {}
  except Exception:
    return {}


def _clip_is_watchdog_disabled(reason: str, meta: dict[str, Any]) -> bool:
  if str(reason or "").strip().lower() == "watchdog_disabled":
    return True
  wd = str(meta.get("watchdog_mode", "") or "").strip().upper()
  return wd == "DISABLED"


def _evaluate_hil_soak(
  soak: dict[str, Any] | None,
  *,
  expected_git_commit: str | None,
  active_model_sha: str,
  min_soak_duration_s: float,
  max_stage1_ms: float,
) -> tuple[bool, dict[str, Any]]:
  """Validate latest onroad HIL soak run against commit, model, duration, and RT checks."""
  exp_commit = str(expected_git_commit or "").strip()
  if soak is None:
    return False, {
      "passed": False,
      "run_id": None,
      "git_commit": "",
      "expected_git_commit": exp_commit,
      "model_sha256": "",
      "mode": "",
      "duration_s": 0.0,
      "max_stage1_ms": 0.0,
      "thread_isolation_ok": False,
      "created_at": None,
      "reason": "No onroad HIL soak run recorded in FlywheelDB",
    }

  reasons: list[str] = []
  run_mode = str(soak.get("mode") or "")
  run_commit = str(soak.get("git_commit") or "").strip()
  run_sha = str(soak.get("model_sha256") or "").strip()
  duration_s = float(soak.get("duration_s") or 0.0)
  max_s1_ms = float(soak.get("max_stage1_ms") or 0.0)
  iso_ok = bool(soak.get("thread_isolation_ok", False))
  run_passed = bool(soak.get("passed", False))
  sd_lag = int(soak.get("selfdrived_lag_count") or 0)
  md_lag = int(soak.get("modeld_lag_count") or 0)
  cm_cnt = int(soak.get("controls_mismatch_count") or 0)
  pnr_cnt = int(soak.get("process_not_running_count") or 0)

  if run_mode != "onroad_soak":
    reasons.append(f"HIL mode is {run_mode!r} (requires 'onroad_soak')")
  if not run_passed:
    reasons.append("Latest HIL soak run failed")
  if not iso_ok:
    reasons.append("Thread/Core-2 SCHED_IDLE isolation audit did not pass")
  if duration_s < float(min_soak_duration_s):
    reasons.append(f"Soak duration {duration_s:.1f}s < {float(min_soak_duration_s):.1f}s")
  if max_s1_ms > float(max_stage1_ms):
    reasons.append(f"Stage-1 max latency {max_s1_ms:.1f}ms > {float(max_stage1_ms):.1f}ms")
  if sd_lag > 0 or md_lag > 0 or cm_cnt > 0 or pnr_cnt > 0:
    reasons.append(
      f"RT faults in soak (selfdrivedLagging={sd_lag}, modeldLagging={md_lag}, "
      f"controlsMismatch={cm_cnt}, processNotRunning={pnr_cnt})"
    )
  if not run_commit:
    reasons.append("HIL soak run missing git_commit")
  elif exp_commit and not commits_match(run_commit, exp_commit):
    reasons.append(f"HIL soak commit {run_commit[:12]} != expected {exp_commit[:12]}")
  if active_model_sha and run_sha and not commits_match(run_sha, active_model_sha, min_prefix=8):
    reasons.append(f"HIL soak model sha {run_sha[:12]} != active model {active_model_sha[:12]}")

  ok = len(reasons) == 0
  return ok, {
    "passed": ok,
    "run_id": soak.get("run_id"),
    "git_commit": run_commit,
    "expected_git_commit": exp_commit,
    "model_sha256": run_sha,
    "mode": run_mode,
    "duration_s": round(duration_s, 1),
    "max_stage1_ms": round(max_s1_ms, 2),
    "thread_isolation_ok": iso_ok,
    "created_at": soak.get("created_at"),
    "reason": "PASS" if ok else "; ".join(reasons),
  }


def evaluate_shadow_graduation(
  db: FlywheelDB,
  *,
  thresholds: GraduationThresholds | None = None,
  required_miles: float | None = None,
  min_recall: float | None = None,
  min_golden_clips: int | None = None,
  expected_git_commit: str | None = None,
  min_soak_duration_s: float | None = None,
  max_stage1_ms: float | None = None,
  min_baseline_commit: str | None = None,
  repo_dir: Path | None = None,
) -> dict[str, Any]:
  """Evaluate all 6 strict Shadow-to-Active graduation gates from ``FlywheelDB``."""
  base = thresholds or GraduationThresholds()
  req_miles = float(base.required_miles if required_miles is None else required_miles)
  req_recall = float(base.min_recall if min_recall is None else min_recall)
  req_golden = int(base.min_golden_clips if min_golden_clips is None else min_golden_clips)
  req_soak_s = float(base.min_soak_duration_s if min_soak_duration_s is None else min_soak_duration_s)
  req_s1_ms = float(base.max_stage1_ms if max_stage1_ms is None else max_stage1_ms)
  exp_commit = base.expected_git_commit if expected_git_commit is None else expected_git_commit
  raw_baseline = base.min_baseline_commit if min_baseline_commit is None else min_baseline_commit
  baseline_commit = str(raw_baseline or "").strip()
  effective_repo_dir = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[1]

  # Pull segment aggregates, clip telemetry, review queues, and latest HIL soak atomically.
  with db._lock:
    seg_rows = db._conn.execute(
      """
      SELECT
        segment_id, miles, git_commit, anticipate_frames,
        selfdrived_lag_count, modeld_lag_count, controls_mismatch_count,
        process_not_running_count, watchdog_disabled_count, safety_trip_count,
        pulled_at
      FROM segments
      ORDER BY pulled_at DESC
      """
    ).fetchall()

    clip_rows = db._conn.execute(
      "SELECT segment_id, reason, clip_meta_json FROM mined_clips"
    ).fetchall()

    phantom_row = db._conn.execute(
      """
      SELECT COUNT(*) AS cnt FROM review_items
      WHERE status = 'hard_negative'
        AND reason IN ('gas_override', 'phantom_stop', 'unmapped_vision_hit')
      """
    ).fetchone()
    phantom_stops = int(phantom_row["cnt"]) if phantom_row else 0

    pending_row = db._conn.execute(
      "SELECT COUNT(*) AS cnt FROM review_items WHERE status = 'pending'"
    ).fetchone()
    pending_reviews = int(pending_row["cnt"]) if pending_row else 0

    golden_row = db._conn.execute(
      """
      SELECT COUNT(*) AS cnt FROM review_items
      WHERE split = 'golden' AND status IN ('approved', 'hard_negative')
      """
    ).fetchone()
    golden_count = int(golden_row["cnt"]) if golden_row else 0

  # Aggregate segment mileage & RT telemetry, strictly separating Anticipate vs legacy
  # and (when min_baseline_commit is configured) excluding pre-baseline segments from Gates 1-3.
  total_synced_miles = 0.0
  anticipate_miles = 0.0
  total_seg_count = len(seg_rows)
  anticipate_seg_count = 0
  latest_anticipate_commit = ""
  pre_baseline_segments_excluded = 0
  pre_baseline_miles_excluded = 0.0

  sd_lag_total = 0
  md_lag_total = 0
  cm_total = 0
  pnr_total = 0

  qualifying_seg_ids: set[str] = set()
  seg_safety_by_id: dict[str, int] = {}
  seg_wd_by_id: dict[str, int] = {}

  for r in seg_rows:
    seg_id = str(r["segment_id"])
    miles = max(0.0, float(r["miles"] or 0.0))
    seg_commit = str(r["git_commit"] or "").strip()
    ant_frames = int(r["anticipate_frames"] or 0)
    total_synced_miles += miles

    if baseline_commit and not _commit_meets_baseline(seg_commit, baseline_commit, repo_dir=effective_repo_dir):
      pre_baseline_segments_excluded += 1
      pre_baseline_miles_excluded += miles
      continue

    qualifying_seg_ids.add(seg_id)
    seg_safety_by_id[seg_id] = int(r["safety_trip_count"] or 0)
    seg_wd_by_id[seg_id] = int(r["watchdog_disabled_count"] or 0)

    if ant_frames > 0:
      anticipate_seg_count += 1
      anticipate_miles += miles
      sd_lag_total += int(r["selfdrived_lag_count"] or 0)
      md_lag_total += int(r["modeld_lag_count"] or 0)
      cm_total += int(r["controls_mismatch_count"] or 0)
      pnr_total += int(r["process_not_running_count"] or 0)
      if not latest_anticipate_commit and seg_commit:
        latest_anticipate_commit = seg_commit

  # Aggregate clip-level safety trips and watchdog DISABLED drops without double-counting
  # segments that already reported the same incident in segments.safety_trip_count / watchdog_disabled_count.
  clip_safety_by_seg: dict[str, int] = {}
  clip_wd_by_seg: dict[str, int] = {}
  for cr in clip_rows:
    sid = str(cr["segment_id"] or "")
    if baseline_commit and sid not in qualifying_seg_ids:
      continue
    reason = str(cr["reason"] or "")
    meta = _parse_json_dict(cr["clip_meta_json"])
    if reason == "safety_invariant_trip":
      clip_safety_by_seg[sid] = clip_safety_by_seg.get(sid, 0) + 1
    if _clip_is_watchdog_disabled(reason, meta):
      clip_wd_by_seg[sid] = clip_wd_by_seg.get(sid, 0) + 1

  all_seg_ids = set(seg_safety_by_id) | set(clip_safety_by_seg) | set(seg_wd_by_id) | set(clip_wd_by_seg)
  safety_trips = sum(max(seg_safety_by_id.get(sid, 0), clip_safety_by_seg.get(sid, 0)) for sid in all_seg_ids)
  watchdog_drops = sum(max(seg_wd_by_id.get(sid, 0), clip_wd_by_seg.get(sid, 0)) for sid in all_seg_ids)

  anticipate_miles_r = round(anticipate_miles, 2)
  total_synced_miles_r = round(total_synced_miles, 2)
  legacy_miles_r = round(max(0.0, total_synced_miles - anticipate_miles), 2)
  pre_baseline_miles_excluded_r = round(pre_baseline_miles_excluded, 2)

  # Active Stage-1 model & golden recall verification (never pick Stage-2 classifiers)
  active_model = db.get_active_model_version(stage="stage1")
  active_model_gates_ok = bool(active_model and active_model.get("gates_passed"))
  active_model_sha = str((active_model or {}).get("sha256") or "").strip()
  recall_val: float | None = None
  if active_model is not None and golden_count > 0:
    m = active_model.get("metrics") or {}
    if "stop_and_red_recall" in m:
      raw_sr = m.get("stop_and_red_recall")
      if isinstance(raw_sr, (int, float)) and not isinstance(raw_sr, bool):
        recall_val = round(float(raw_sr), 4)
    else:
      for key in ("stop_red_recall", "golden_recall", "recall"):
        raw = m.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
          recall_val = round(float(raw), 4)
          break

  # Latest onroad HIL soak check
  target_commit = str(exp_commit or "").strip() or latest_anticipate_commit
  latest_soak = db.get_latest_hil_soak_run(mode="onroad_soak")
  if latest_soak is None:
    latest_soak = db.get_latest_hil_soak_run()
  hil_soak_ok, hil_soak_info = _evaluate_hil_soak(
    latest_soak,
    expected_git_commit=target_commit,
    active_model_sha=active_model_sha,
    min_soak_duration_s=req_soak_s,
    max_stage1_ms=req_s1_ms,
  )

  # Evaluate all 6 strict gates
  miles_ok = anticipate_miles >= req_miles
  rt_health_ok = (
    anticipate_seg_count > 0
    and sd_lag_total == 0
    and md_lag_total == 0
    and cm_total == 0
    and pnr_total == 0
  )
  safety_ok = (safety_trips == 0) and (watchdog_drops == 0)
  phantom_ok = (phantom_stops == 0) and (pending_reviews == 0)
  recall_ok = (
    (golden_count >= req_golden)
    and active_model_gates_ok
    and (recall_val is not None)
    and (recall_val >= req_recall)
  )

  gates = {
    "real_wa_miles": miles_ok,
    "rt_health_clean": rt_health_ok,
    "safety_and_watchdog_clean": safety_ok,
    "zero_phantom_stops": phantom_ok,
    "stop_and_red_recall": recall_ok,
    "hil_soak_passed": hil_soak_ok,
  }
  active_ready = all(gates.values())
  miles_pct = round(min(100.0, (anticipate_miles / max(1.0, req_miles)) * 100.0), 1)

  # Structured per-gate details and human-readable blockers
  if miles_ok:
    miles_reason = (
      f"{anticipate_miles_r:.1f} / {req_miles:.1f} mi with Anticipate active"
      + (f" since baseline {baseline_commit[:12]}" if baseline_commit else "")
    )
  else:
    miles_reason = (
      f"Only {anticipate_miles_r:.1f} / {req_miles:.1f} mi with Anticipate active "
      f"({legacy_miles_r:.1f} legacy mi excluded"
      + (
        f"; {pre_baseline_segments_excluded} pre-baseline segs / "
        f"{pre_baseline_miles_excluded_r:.1f} mi excluded before {baseline_commit[:12]}"
        if baseline_commit and pre_baseline_segments_excluded > 0
        else ""
      )
      + ")"
    )

  if anticipate_seg_count == 0:
    rt_reason = "No real driving segments with on-device anticipateState telemetry yet"
  elif rt_health_ok:
    rt_reason = f"0 RT/lag faults across {anticipate_seg_count} Anticipate segments"
  else:
    rt_reason = (
      f"RT faults detected: selfdrivedLagging={sd_lag_total}, modeldLagging={md_lag_total}, "
      f"controlsMismatch={cm_total}, processNotRunning={pnr_total}"
    )

  if safety_ok:
    safety_reason = "0 safety_invariant_trip, 0 watchdog DISABLED drops"
  else:
    safety_reason = f"safety_invariant_trips={safety_trips}, watchdog_disabled_drops={watchdog_drops}"

  if phantom_ok:
    phantom_reason = "0 confirmed phantom stops, 0 pending unreviewed clips"
  else:
    parts = []
    if phantom_stops > 0:
      parts.append(f"{phantom_stops} confirmed phantom-stop hard negatives")
    if pending_reviews > 0:
      parts.append(f"{pending_reviews} unreviewed pending clips in Review Queue")
    phantom_reason = "; ".join(parts)

  if recall_ok:
    recall_reason = f"{recall_val * 100.0:.1f}% recall across {golden_count} golden WA clips"
  else:
    r_parts = []
    if golden_count < req_golden:
      r_parts.append(f"{golden_count}/{req_golden} golden WA clips reviewed")
    if active_model is None:
      r_parts.append("no active model on device")
    elif not active_model_gates_ok:
      r_parts.append(f"active model {active_model.get('version_id')} failed model gates")
    if recall_val is None:
      r_parts.append("stop_and_red_recall metric missing")
    elif recall_val < req_recall:
      r_parts.append(f"recall {recall_val * 100.0:.1f}% < {req_recall * 100.0:.1f}%")
    recall_reason = "; ".join(r_parts)

  gate_details = [
    {
      "id": "real_wa_miles",
      "label": "Real WA Shadow Miles (Anticipate Active)",
      "passed": miles_ok,
      "actual": anticipate_miles_r,
      "required": req_miles,
      "reason": miles_reason,
    },
    {
      "id": "rt_health_clean",
      "label": "Real-Time Health (0 Lag / Mismatch / Crash)",
      "passed": rt_health_ok,
      "actual": sd_lag_total + md_lag_total + cm_total + pnr_total,
      "required": 0,
      "reason": rt_reason,
    },
    {
      "id": "safety_and_watchdog_clean",
      "label": "Safety Watchdog & Compute Clean",
      "passed": safety_ok,
      "actual": safety_trips + watchdog_drops,
      "required": 0,
      "reason": safety_reason,
    },
    {
      "id": "zero_phantom_stops",
      "label": "Zero Phantom Stops & Review Queue Clear",
      "passed": phantom_ok,
      "actual": phantom_stops + pending_reviews,
      "required": 0,
      "reason": phantom_reason,
    },
    {
      "id": "stop_and_red_recall",
      "label": f"Golden WA Recall (>={req_golden} clips, >={req_recall * 100.0:.0f}%)",
      "passed": recall_ok,
      "actual": recall_val,
      "required": req_recall,
      "reason": recall_reason,
    },
    {
      "id": "hil_soak_passed",
      "label": "Loaded Onroad HIL Soak (Exact Commit)",
      "passed": hil_soak_ok,
      "actual": hil_soak_info["duration_s"],
      "required": req_soak_s,
      "reason": hil_soak_info["reason"],
    },
  ]
  blockers = [f"{g['label']}: {g['reason']}" for g in gate_details if not g["passed"]]

  return {
    "active_ready": active_ready,
    "status_label": "ACTIVE-READY" if active_ready else "SHADOW REQUIRED",
    "real_wa_miles": anticipate_miles_r,
    "total_synced_miles": total_synced_miles_r,
    "legacy_non_anticipate_miles": legacy_miles_r,
    "required_miles": req_miles,
    "miles_progress_pct": miles_pct,
    "segment_count": total_seg_count,
    "anticipate_segment_count": anticipate_seg_count,
    "min_baseline_commit": baseline_commit,
    "pre_baseline_segments_excluded": pre_baseline_segments_excluded,
    "pre_baseline_miles_excluded": pre_baseline_miles_excluded_r,
    "phantom_stop_count": phantom_stops,
    "pending_review_count": pending_reviews,
    "golden_clip_count": golden_count,
    "min_golden_clips_required": req_golden,
    "stop_and_red_recall": recall_val,
    "min_recall_required": req_recall,
    "safety_invariant_trips": safety_trips,
    "watchdog_drops": watchdog_drops,
    "rt_telemetry": {
      "selfdrived_lag_count": sd_lag_total,
      "modeld_lag_count": md_lag_total,
      "controls_mismatch_count": cm_total,
      "process_not_running_count": pnr_total,
    },
    "hil_soak": hil_soak_info,
    "gates": gates,
    "gate_details": gate_details,
    "blockers": blockers,
  }


def import_hil_soak_report(
  db: FlywheelDB,
  report: Path | str | dict[str, Any],
) -> dict[str, Any]:
  """Ingest a JSON report produced by ``scripts/maverick_hil_soak.ps1`` into ``FlywheelDB``."""
  if isinstance(report, dict):
    data = dict(report)
    default_id = f"hil-{data.get('timestamp', 'manual')}"
  else:
    p = Path(report)
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    default_id = p.stem

  run_id = str(data.get("run_id") or default_id)
  git_commit = str(data.get("git_commit") or data.get("git_head") or "").strip()
  model_sha256 = str(data.get("model_sha256") or "").strip()
  mode = str(data.get("mode") or "onroad_soak").strip()
  duration_s = float(data.get("duration_s") or 0.0)
  passed = bool(data.get("passed", False))

  rt = data.get("rt_events") if isinstance(data.get("rt_events"), dict) else {}
  sd_lag = int(data.get("selfdrived_lag_count", rt.get("selfdrivedLagging", 0)) or 0)
  md_lag = int(data.get("modeld_lag_count", rt.get("modeldLagging", 0)) or 0)
  cm_cnt = int(data.get("controls_mismatch_count", rt.get("controlsMismatch", 0)) or 0)
  pnr_cnt = int(data.get("process_not_running_count", rt.get("processNotRunning", 0)) or 0)
  max_stage1_ms = float(data.get("max_stage1_ms") or data.get("stage1_ms_max") or 0.0)
  thread_iso_ok = bool(data.get("thread_isolation_ok", False))
  created_at = data.get("created_at") or data.get("timestamp")

  return db.add_hil_soak_run(
    run_id=run_id,
    git_commit=git_commit,
    model_sha256=model_sha256,
    mode=mode,
    duration_s=duration_s,
    passed=passed,
    selfdrived_lag_count=sd_lag,
    modeld_lag_count=md_lag,
    controls_mismatch_count=cm_cnt,
    process_not_running_count=pnr_cnt,
    max_stage1_ms=max_stage1_ms,
    thread_isolation_ok=thread_iso_ok,
    summary=data,
    created_at=str(created_at) if created_at else None,
  )


def main(argv: list[str] | None = None) -> int:
  from flywheel.config import FlywheelConfig
  from flywheel.storage import FlywheelDB

  parser = argparse.ArgumentParser(description="Evaluate 6-gate Maverick Shadow-to-Active graduation status.")
  parser.add_argument("--db", type=Path, default=None, help="Path to flywheel.sqlite")
  parser.add_argument("--import-soak", type=Path, default=None, help="Optional HIL soak JSON report to ingest first")
  parser.add_argument("--git-commit", type=str, default=None, help="Expected git HEAD commit SHA")
  parser.add_argument("--min-baseline-commit", type=str, default=None, help="Only evaluate segments at or descending from this commit")
  args = parser.parse_args(argv)

  cfg = FlywheelConfig.from_env()
  baseline = args.min_baseline_commit if args.min_baseline_commit is not None else (cfg.graduation_min_baseline_commit or None)
  db_path = args.db or cfg.db_path
  with FlywheelDB(db_path) as db:
    if args.import_soak is not None:
      import_hil_soak_report(db, args.import_soak)
    result = evaluate_shadow_graduation(
      db,
      expected_git_commit=args.git_commit,
      min_baseline_commit=baseline,
    )
  print(json.dumps(result, indent=2))
  return 0 if result["active_ready"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
