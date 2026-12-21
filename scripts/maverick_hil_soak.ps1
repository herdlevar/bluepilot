<#
.SYNOPSIS
  Loaded Onroad Hardware-in-the-Loop (HIL) Soak Test (180s) for Jared's Comma Four & Ford Maverick Hybrid.

.DESCRIPTION
  Release-gating onroad soak verification required by Gate 6 (`hil_soak_passed`) of
  `flywheel/graduation.py`. Must be executed while the truck is ONROAD (camerad + modeld +
  selfdrived + controlsd + anticipated + VisionWorkerProcess all running under full real load).

  Verifies continuously over -DurationSec (default 180s):
    1. Strictly ZERO `selfdrivedLagging`, `modeldLagging`, `controlsMismatch`, `processNotRunning`.
    2. `modelV2.frameDropPerc` max < 1.0% and `frameAge` max <= 2.
    3. Live `anticipateState` running continuously with 0 `safety_invariant_trip`, 0 `DISABLED`
       watchdog drops, and Stage-1 max latency <= 260.0 ms (Core 2 intra_op=1, excluding warmup).
    4. Periodic (every 15s) `/proc/<pid>/task/*` thread affinity & scheduler audit:
         - Parent `anticipated`: ALL threads strictly in Silver cores {0, 2}, ZERO `onnxruntime` in maps.
         - Child `VisionWorkerProcess`: ALL threads strictly on Core {2} ONLY AND `SCHED_IDLE` (5).
    5. Process RSS stability: neither parent nor child grows > 50 MB over the soak window.
    6. Exact `git_commit` (12-char HEAD) and active Stage-1 ONNX `model_sha256` recorded in the
       JSON report for direct ingestion by `flywheel.graduation.import_hil_soak_report`.

  Automatically holds and refreshes `/tmp/maverick_sync_lease` during the soak (respecting the
  12.35V hard floor) and removes it cleanly in `finally`.

.EXAMPLE
  .\scripts\maverick_hil_soak.ps1

.EXAMPLE
  .\scripts\maverick_hil_soak.ps1 -DurationSec 180 -ImportToDb
#>
[CmdletBinding()]
param(
  [string]$CommaIp = "192.168.86.128",
  [string]$User = "comma",
  [ValidateRange(30, 900)]
  [int]$DurationSec = 180,
  [string]$ReportDir = "Y:\MaverickPilot\hil_reports",
  [switch]$ImportToDb,
  [string]$FlywheelDbPath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Target = "${User}@${CommaIp}"
Write-Host "=== Maverick Loaded Onroad HIL Soak Test (${DurationSec}s on $Target) ===" -ForegroundColor Cyan

$remotePy = @'
import hashlib, json, os, socket, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/data/openpilot")
if os.path.isdir("/data/media/0/pydeps") and "/data/media/0/pydeps" not in sys.path:
    sys.path.append("/data/media/0/pydeps")

DURATION_S = float(__DURATION_SEC__)
AUDIT_INTERVAL_S = 15.0
LEASE_PATH = Path("/tmp/maverick_sync_lease")
SCHED_IDLE = getattr(os, "SCHED_IDLE", 5)

def _sha256_file(path_str):
    p = Path(path_str)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def _find_stage1_model():
    for cand in (
        "/data/media/0/models/yolo11n_160x320_fp32.onnx",
        "/data/media/0/models/yolo11n_192x384_fp32.onnx",
        "/data/media/0/models/yolo11n_384x640_int8.onnx",
    ):
        if Path(cand).is_file():
            return cand
    return ""

def _read_rss_mb(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except OSError:
        pass
    return 0.0

def _audit_processes():
    ant_pids_raw = subprocess.run(
        ["pgrep", "-f", "bluepilot.selfdrive.anticipate.daemon"], capture_output=True, text=True
    ).stdout.strip().splitlines()
    ant_pids = [int(x) for x in ant_pids_raw if x.strip().isdigit()]
    if not ant_pids:
        return {"ok": False, "reason": "anticipated_not_running", "parent_rss_mb": 0.0, "worker_rss_mb": 0.0}

    parent_pid = ant_pids[0]
    child_pids = []
    for ch_file in Path(f"/proc/{parent_pid}/task").glob("*/children"):
        try:
            for tok in ch_file.read_text().split():
                if tok.isdigit():
                    child_pids.append(int(tok))
        except OSError:
            pass

    violations = []
    parent_threads = 0
    for tid_p in Path(f"/proc/{parent_pid}/task").iterdir():
        if not tid_p.name.isdigit():
            continue
        parent_threads += 1
        tid = int(tid_p.name)
        try:
            aff = sorted(os.sched_getaffinity(tid))
        except OSError:
            continue
        if not set(aff).issubset({0, 2}):
            violations.append(f"parent tid={tid} aff={aff} not subset of {{0,2}}")

    try:
        maps = Path(f"/proc/{parent_pid}/maps").read_text(errors="ignore")
        if "onnxruntime" in maps.lower():
            violations.append(f"parent pid={parent_pid} loaded onnxruntime")
    except OSError:
        pass

    worker_rss_total = 0.0
    worker_threads = 0
    for cpid in child_pids:
        worker_rss_total += _read_rss_mb(cpid)
        task_dir = Path(f"/proc/{cpid}/task")
        if not task_dir.is_dir():
            continue
        for tid_p in task_dir.iterdir():
            if not tid_p.name.isdigit():
                continue
            worker_threads += 1
            tid = int(tid_p.name)
            try:
                aff = sorted(os.sched_getaffinity(tid))
                pol = os.sched_getscheduler(tid)
            except OSError:
                continue
            if set(aff) != {2}:
                violations.append(f"worker pid={cpid} tid={tid} aff={aff} != {{2}}")
            if pol != SCHED_IDLE:
                violations.append(f"worker pid={cpid} tid={tid} sched={pol} != SCHED_IDLE({SCHED_IDLE})")

    return {
        "ok": len(violations) == 0 and parent_threads > 0,
        "parent_pid": parent_pid,
        "child_pids": child_pids,
        "parent_threads": parent_threads,
        "worker_threads": worker_threads,
        "parent_rss_mb": _read_rss_mb(parent_pid),
        "worker_rss_mb": round(worker_rss_total, 2),
        "violations": violations[:10],
    }

git_head = subprocess.check_output(
    ["git", "-C", "/data/openpilot", "rev-parse", "--short=12", "HEAD"], text=True
).strip()
s1_model = _find_stage1_model()
ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
run_id = f"hil-soak-{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"

lease_created = False
def _touch_lease():
    global lease_created
    try:
        LEASE_PATH.write_text(f"hil_soak pid={os.getpid()} ts={time.time():.1f}\n", encoding="utf-8")
        lease_created = True
    except Exception:
        pass

_touch_lease()

try:
    from openpilot.cereal import messaging
    services = ["deviceState", "peripheralState", "modelV2", "onroadEvents", "anticipateState", "selfdriveState"]
    ign = ["modelV2", "onroadEvents", "anticipateState", "selfdriveState"]
    sm = messaging.SubMaster(services, ignore_alive=ign, ignore_avg_freq=ign, ignore_valid=ign)

    t_start = time.monotonic()
    t_end = t_start + DURATION_S
    next_audit = t_start + 5.0

    started_samples = 0
    offroad_samples = 0
    sd_lag = 0
    md_lag = 0
    cm_cnt = 0
    pnr_cnt = 0
    modeld_frames = 0
    modeld_drop_perc_max = 0.0
    modeld_frame_age_max = 0
    ant_frames = 0
    ant_infer_vals = []
    ant_wd_disabled = 0
    ant_safety_trips = 0
    max_cpu_temp_c = 0.0
    max_mem_perc = 0.0
    cpu_core_maxs = []
    min_voltage_v = None

    audits = []
    all_iso_ok = True
    parent_rss_samples = []
    worker_rss_samples = []

    while time.monotonic() < t_end:
        sm.update(100)
        now = time.monotonic()

        if sm.updated["deviceState"]:
            ds = sm["deviceState"]
            if bool(ds.started):
                started_samples += 1
            else:
                offroad_samples += 1
            temps = [float(x) for x in ds.cpuTempC]
            if temps:
                max_cpu_temp_c = max(max_cpu_temp_c, max(temps))
            max_mem_perc = max(max_mem_perc, float(ds.memoryUsagePercent))
            usages = [int(u) for u in ds.cpuUsagePercent]
            if usages:
                if not cpu_core_maxs:
                    cpu_core_maxs = [0] * len(usages)
                for i, u in enumerate(usages[:len(cpu_core_maxs)]):
                    if u > cpu_core_maxs[i]:
                        cpu_core_maxs[i] = u

        if sm.updated["peripheralState"]:
            v_v = round(float(sm["peripheralState"].voltage) / 1000.0, 2)
            if v_v > 0:
                min_voltage_v = v_v if min_voltage_v is None else min(min_voltage_v, v_v)

        if sm.updated["modelV2"]:
            mv2 = sm["modelV2"]
            modeld_frames += 1
            modeld_drop_perc_max = max(modeld_drop_perc_max, float(mv2.frameDropPerc))
            modeld_frame_age_max = max(modeld_frame_age_max, int(getattr(mv2, "frameAge", 0) or 0))

        if sm.updated["onroadEvents"]:
            for ev in sm["onroadEvents"]:
                en = str(ev.name)
                if en == "selfdrivedLagging":
                    sd_lag += 1
                elif en == "modeldLagging":
                    md_lag += 1
                elif en == "controlsMismatch":
                    cm_cnt += 1
                elif en == "processNotRunning":
                    pnr_cnt += 1

        if sm.updated["anticipateState"]:
            a = sm["anticipateState"]
            ant_frames += 1
            im = float(a.inferMs)
            if im > 0.0:
                ant_infer_vals.append(im)
            if str(a.watchdogMode).upper() == "DISABLED":
                ant_wd_disabled += 1
            if "safety_invariant_trip" in str(a.reason or ""):
                ant_safety_trips += 1

        if now >= next_audit:
            _touch_lease()
            res = _audit_processes()
            res["elapsed_s"] = round(now - t_start, 1)
            audits.append(res)
            if not res["ok"]:
                all_iso_ok = False
            if res["parent_rss_mb"] > 0:
                parent_rss_samples.append(res["parent_rss_mb"])
            if res["worker_rss_mb"] > 0:
                worker_rss_samples.append(res["worker_rss_mb"])
            next_audit = now + AUDIT_INTERVAL_S

    elapsed_s = round(time.monotonic() - t_start, 1)
    # Exclude first warmup inference sample when computing steady-state max/p95
    steady_infer = ant_infer_vals[1:] if len(ant_infer_vals) > 2 else ant_infer_vals
    steady_sorted = sorted(steady_infer)
    p95_infer = round(steady_sorted[int((len(steady_sorted) - 1) * 0.95)], 2) if steady_sorted else 0.0
    max_infer = round(steady_sorted[-1], 2) if steady_sorted else 0.0

    parent_rss_growth = round((max(parent_rss_samples) - min(parent_rss_samples)), 2) if len(parent_rss_samples) >= 2 else 0.0
    worker_rss_growth = round((max(worker_rss_samples) - min(worker_rss_samples)), 2) if len(worker_rss_samples) >= 2 else 0.0

    failures = []
    if started_samples == 0:
        failures.append("Truck was OFFROAD for entire soak (ignition/onroad required)")
    if sd_lag > 0:
        failures.append(f"selfdrivedLagging={sd_lag}")
    if md_lag > 0:
        failures.append(f"modeldLagging={md_lag}")
    if cm_cnt > 0:
        failures.append(f"controlsMismatch={cm_cnt}")
    if pnr_cnt > 0:
        failures.append(f"processNotRunning={pnr_cnt}")
    if modeld_frames == 0:
        failures.append("modelV2 produced 0 frames")
    if modeld_drop_perc_max >= 1.0:
        failures.append(f"modelV2.frameDropPerc max {modeld_drop_perc_max:.2f}% >= 1.0%")
    if modeld_frame_age_max > 2:
        failures.append(f"modelV2.frameAge max {modeld_frame_age_max} > 2")
    if ant_frames < max(10, int(elapsed_s * 0.5)):
        failures.append(f"anticipateState frames={ant_frames} too low for {elapsed_s}s soak")
    if ant_safety_trips > 0:
        failures.append(f"safety_invariant_trip count={ant_safety_trips}")
    if ant_wd_disabled > 0:
        failures.append(f"watchdog DISABLED frames={ant_wd_disabled}")
    if max_infer > 260.0:
        failures.append(f"max_stage1_ms={max_infer:.1f}ms > 260.0ms")
    if not audits or not all_iso_ok:
        failures.append("Thread/Core-2 SCHED_IDLE isolation audit failed")
    if parent_rss_growth > 50.0 or worker_rss_growth > 50.0:
        failures.append(f"RSS growth exceeded 50MB (parent={parent_rss_growth}MB, worker={worker_rss_growth}MB)")
    if max_cpu_temp_c >= 85.0:
        failures.append(f"CPU thermal spike {max_cpu_temp_c:.1f}C >= 85.0C")

    report = {
        "run_id": run_id,
        "created_at": ts_utc,
        "timestamp": ts_utc,
        "mode": "onroad_soak",
        "hostname": socket.gethostname(),
        "agnos_version": Path("/VERSION").read_text().strip() if Path("/VERSION").is_file() else "unknown",
        "git_commit": git_head,
        "git_head": git_head,
        "model_sha256": _sha256_file(s1_model),
        "duration_s": elapsed_s,
        "passed": len(failures) == 0,
        "failures": failures,
        "selfdrived_lag_count": sd_lag,
        "modeld_lag_count": md_lag,
        "controls_mismatch_count": cm_cnt,
        "process_not_running_count": pnr_cnt,
        "max_stage1_ms": max_infer,
        "p95_stage1_ms": p95_infer,
        "thread_isolation_ok": bool(audits and all_iso_ok),
        "onroad_samples": started_samples,
        "offroad_samples": offroad_samples,
        "modeld": {
            "frames": modeld_frames,
            "drop_perc_max": round(modeld_drop_perc_max, 2),
            "frame_age_max": modeld_frame_age_max,
        },
        "anticipate": {
            "frames": ant_frames,
            "safety_trips": ant_safety_trips,
            "watchdog_disabled_frames": ant_wd_disabled,
            "p95_stage1_ms": p95_infer,
            "max_stage1_ms": max_infer,
        },
        "resources": {
            "max_cpu_temp_c": round(max_cpu_temp_c, 1),
            "max_mem_perc": round(max_mem_perc, 1),
            "cpu_core_max_pct": cpu_core_maxs,
            "min_voltage_v": min_voltage_v,
            "parent_rss_growth_mb": parent_rss_growth,
            "worker_rss_growth_mb": worker_rss_growth,
        },
        "process_audits": audits,
    }
finally:
    if lease_created:
        try:
            LEASE_PATH.unlink(missing_ok=True)
        except Exception:
            pass

print("HIL_SOAK_JSON_START")
print(json.dumps(report, indent=2))
print("HIL_SOAK_JSON_END")
'@

$remotePy = $remotePy.Replace("__DURATION_SEC__", [string]$DurationSec)
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($remotePy -replace "`r`n", "`n")))

$raw = $b64 | ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o StrictHostKeyChecking=accept-new $Target "tr -d '\r\n' | base64 -d | /usr/local/venv/bin/python -"
if ($LASTEXITCODE -ne 0) {
  throw "SSH HIL soak test failed against $Target (exit $LASTEXITCODE)"
}

$joined = ($raw -join "`n")
if ($joined -notmatch "HIL_SOAK_JSON_START\s*(\{[\s\S]*\})\s*HIL_SOAK_JSON_END") {
  Write-Output $joined
  throw "Failed to parse HIL soak JSON report from comma four."
}

$jsonText = $Matches[1]
$parsed = $jsonText | ConvertFrom-Json

Write-Host ""
Write-Host ("Device: {0} | AGNOS {1} | HEAD {2} | Duration {3}s" -f $parsed.hostname, $parsed.agnos_version, $parsed.git_commit, $parsed.duration_s) -ForegroundColor White
Write-Host ("  RT Events : selfdrivedLag={0} modeldLag={1} controlsMismatch={2} processNotRunning={3}" -f $parsed.selfdrived_lag_count, $parsed.modeld_lag_count, $parsed.controls_mismatch_count, $parsed.process_not_running_count) -ForegroundColor Gray
Write-Host ("  Anticipate: frames={0} p95={1}ms max={2}ms safetyTrips={3} wdDisabled={4}" -f $parsed.anticipate.frames, $parsed.p95_stage1_ms, $parsed.max_stage1_ms, $parsed.anticipate.safety_trips, $parsed.anticipate.watchdog_disabled_frames) -ForegroundColor Gray
Write-Host ("  Isolation : thread_isolation_ok={0} | parent_rss_delta={1}MB | worker_rss_delta={2}MB" -f $parsed.thread_isolation_ok, $parsed.resources.parent_rss_growth_mb, $parsed.resources.worker_rss_growth_mb) -ForegroundColor Gray

$savedPath = $null
if (-not [string]::IsNullOrWhiteSpace($ReportDir)) {
  try {
    New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $savedPath = Join-Path $ReportDir "hil_soak_${stamp}.json"
    Set-Content -Path $savedPath -Value $jsonText -Encoding UTF8
    Write-Host "`nSaved HIL soak report -> $savedPath" -ForegroundColor Cyan
  } catch {
    Write-Warning "Could not save HIL soak report to ${ReportDir}: $_"
  }
}

if ($ImportToDb -and $savedPath) {
  $pyExe = Join-Path (Split-Path $PSScriptRoot -Parent) ".venv-bench\Scripts\python.exe"
  if (-not (Test-Path $pyExe)) { $pyExe = "python" }
  $cmdArgs = @("-m", "flywheel.graduation", "--import-soak", $savedPath)
  if (-not [string]::IsNullOrWhiteSpace($FlywheelDbPath)) {
    $cmdArgs += @("--db", $FlywheelDbPath)
  }
  & $pyExe @cmdArgs | Out-Host
}

if (-not $parsed.passed) {
  Write-Host "`nONROAD HIL SOAK FAILED:" -ForegroundColor Red
  foreach ($f in $parsed.failures) {
    Write-Host "  - $f" -ForegroundColor Red
  }
  exit 1
}

Write-Host "`nONROAD HIL SOAK PASSED (Gate 6 ready)!" -ForegroundColor Green
exit 0
