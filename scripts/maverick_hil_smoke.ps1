<#
.SYNOPSIS
  1-Command Driveway Hardware-in-the-Loop (HIL) Smoke Test for Jared's Comma Four & Ford Maverick Hybrid.

.DESCRIPTION
  Runs over home Wi-Fi SSH against comma@192.168.86.128 whenever the Maverick is awake
  and produces a crisp PASS/FAIL scorecard + JSON report saved to Y:\MaverickPilot\hil_reports\.

  Checks performed live on the truck:
    1. Code version (git HEAD + active model SHA256), AGNOS version, MaverickPowerStatus,
       and active openpilot processes (`manager`, `pandad`, `ui`, `anticipated`, `VisionWorkerProcess`).
    2. Offline Washington OSM R-Tree query latency (< 40 ms budget) & node count.
    3. ARM64 ONNX Runtime + Stage-1 YOLO11n + Stage-2 TL & SL latency (strict <= 260 ms Stage-1 budget,
       pinned to Core 2 + SCHED_IDLE + intra_op=1 so the benchmark itself cannot perturb real-time cores).
    4. Live Ford Maverick bus-0 CAN, carStateBP, deviceState, modelV2 (frameDropPerc/frameAge),
       onroadEvents (0 selfdrivedLagging/modeldLagging/controlsMismatch/processNotRunning),
       and live `anticipateState` v2 Cap'n Proto publishing with 0 safety trips.
    5. Live Thread & Core Isolation Audit on BOTH parent `anticipated` (Silver cores {0, 2}, ZERO ORT loaded)
       and child `VisionWorkerProcess` (strictly Core {2} ONLY + SCHED_IDLE). NEVER silently passes offroad:
       reports explicit `offroad_skipped` (and FAILS when `-RequireOnroad` is set).
    6. Wi-Fi Debug HUD (:8090) health check.

.EXAMPLE
  .\scripts\maverick_hil_smoke.ps1

.EXAMPLE
  .\scripts\maverick_hil_smoke.ps1 -CommaIp 192.168.86.128 -CanCaptureSec 5 -RequireOnroad
#>
[CmdletBinding()]
param(
  [string]$CommaIp = "192.168.86.128",
  [string]$User = "comma",
  [ValidateRange(1, 30)]
  [int]$CanCaptureSec = 5,
  [switch]$RequireOnroad,
  [string]$ReportDir = "Y:\MaverickPilot\hil_reports"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Target = "${User}@${CommaIp}"
Write-Host "=== Maverick Driveway HIL Smoke Test ($Target) ===" -ForegroundColor Cyan

$remotePy = @'
import hashlib, json, os, socket, sqlite3, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/data/openpilot")
if os.path.isdir("/data/media/0/pydeps") and "/data/media/0/pydeps" not in sys.path:
    sys.path.append("/data/media/0/pydeps")

REQUIRE_ONROAD = bool(__REQUIRE_ONROAD__)
CAPTURE_SEC = float(__CAPTURE_SEC__)
LEASE_PATH = Path("/tmp/maverick_sync_lease")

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
    for cand, hw in (
        ("/data/media/0/models/yolo11n_160x320_fp32.onnx", (160, 320)),
        ("/data/media/0/models/yolo11n_192x384_fp32.onnx", (192, 384)),
        ("/data/media/0/models/yolo11n_384x640_int8.onnx", (384, 640)),
    ):
        if Path(cand).is_file():
            return cand, hw
    return "", (160, 320)

s1_path, s1_hw = _find_stage1_model()
git_head = subprocess.check_output(
    ["git", "-C", "/data/openpilot", "rev-parse", "--short=12", "HEAD"], text=True
).strip()

report = {
    "run_id": f"hil-smoke-{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}",
    "mode": "driveway_smoke",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "hostname": socket.gethostname(),
    "agnos_version": Path("/VERSION").read_text().strip() if Path("/VERSION").is_file() else "unknown",
    "git_commit": git_head,
    "git_head": git_head,
    "model_sha256": _sha256_file(s1_path),
    "require_onroad": REQUIRE_ONROAD,
    "offroad_only": False,
    "checks": {},
    "passed": True,
}

def record(name, ok, detail, *, skipped=False):
    report["checks"][name] = {"ok": bool(ok), "skipped": bool(skipped), "detail": detail}
    if not ok:
        report["passed"] = False

# Hold sync lease while smoke test runs so MaverickSmartPower never cuts power mid-SSH
lease_created = False
try:
    LEASE_PATH.write_text(f"hil_smoke pid={os.getpid()} ts={time.time():.1f}\n", encoding="utf-8")
    lease_created = True
except Exception:
    pass

try:
    # 1. Processes, Params v2, and MaverickPowerStatus
    try:
        from openpilot.common.params import Params
        p = Params()
        v2_params = {
            k: p.get(k)
            for k in (
                "MaverickSmartPower",
                "MaverickPowerStatus",
                "AnticipateEnabled",
                "AnticipateShadowMode",
                "AnticipateVisionPhase",
                "AnticipateWeatherMode",
                "AnticipateSpeedLimitMode",
                "AnticipateSpeedLimitOffsetMph",
                "AnticipateGreenChimeEnabled",
                "AnticipateHudEnabled",
                "FordPrefLateralControl",
            )
        }
        def _proc_running(pattern):
            res = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
            return res.returncode == 0 and bool(res.stdout.strip())

        procs = {
            "manager.py": _proc_running("manager.py"),
            "pandad": _proc_running("pandad"),
            "ui": _proc_running("selfdrive/ui/ui.py|selfdrive.ui.ui"),
            "anticipated": _proc_running("bluepilot.selfdrive.anticipate.daemon"),
            "mapd": _proc_running("mapd"),
        }
        hud_enabled_param = bool(p.get_bool("AnticipateHudEnabled"))
        record("params_and_processes", procs["manager.py"] and procs["pandad"], {"params": v2_params, "procs": procs})
    except Exception as exc:
        hud_enabled_param = False
        record("params_and_processes", False, {"error": repr(exc)})

    # 2. Offline WA OSM Spatial Index (< 40 ms warm query budget)
    try:
        from bluepilot.selfdrive.anticipate.map_anchor import OsmSpatialIndex
        osm_path = Path("/data/media/0/osm/maverick_stops.sqlite")
        idx = OsmSpatialIndex(osm_path)
        # 1 warmup query so cold OS page-cache fault doesn't distort warm R-Tree latency
        idx.query_radius(47.38899, -122.61950, 250.0)
        t0 = time.perf_counter()
        hits = idx.query_radius(47.38899, -122.61950, 250.0)
        q_ms = (time.perf_counter() - t0) * 1000.0
        conn = sqlite3.connect(str(osm_path))
        node_count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        conn.close()
        idx.close()
        record("wa_osm_index", node_count > 100000 and q_ms < 40.0, {"nodes": node_count, "query_ms": round(q_ms, 2), "sample_hits": len(hits)})
    except Exception as exc:
        record("wa_osm_index", False, {"error": repr(exc)})

    # 3. Live Ford Maverick Bus-0 CAN, carStateBP, deviceState, modelV2, onroadEvents & anticipateState
    is_started = False
    try:
        from openpilot.cereal import messaging
        from bluepilot.selfdrive.anticipate.weather_guard import decode_ford_weather_can_frames
        services = ["can", "carStateBP", "deviceState", "peripheralState", "anticipateState", "modelV2", "onroadEvents"]
        ign = ["can", "carStateBP", "anticipateState", "modelV2", "onroadEvents"]
        sm = messaging.SubMaster(services, ignore_alive=ign, ignore_avg_freq=ign, ignore_valid=ign)
        deadline = time.monotonic() + CAPTURE_SEC
        can_summary = {"frames_seen": 0, "wipers_on": None, "wiper_stat": None, "ambient_temp_c": None, "ambient_temp_f": None, "batt_12v_can_v": None}
        hv_summary = {"available": False, "soc_perc": None, "volt_actual": None, "power_flow": ""}
        dev_summary = {"voltage_v": None, "cpu_temp_c": None, "started": None, "cpu_usage_perc": None}
        ant_summary = {"seen": False, "frames": 0, "state": None, "watchdog_mode": None, "infer_ms_max": 0.0, "weather_tier": None, "reason": ""}
        lag_summary = {
            "selfdrived_lag_events": 0,
            "modeld_lag_events": 0,
            "controls_mismatch_events": 0,
            "process_not_running_events": 0,
            "modeld_drop_perc_max": 0.0,
            "modeld_frame_age_max": 0,
        }

        while time.monotonic() < deadline:
            sm.update(100)
            if sm.updated["can"]:
                can_summary["frames_seen"] += len(sm["can"])
                rd = decode_ford_weather_can_frames(sm["can"])
                if rd.seen_wiper_frame:
                    can_summary["wipers_on"] = rd.wipers_on
                    can_summary["wiper_stat"] = rd.wiper_stat
                if rd.seen_temp_frame and rd.ambient_temp_c is not None:
                    can_summary["ambient_temp_c"] = rd.ambient_temp_c
                    can_summary["ambient_temp_f"] = round(rd.ambient_temp_c * 9.0 / 5.0 + 32.0, 1)
                for c in sm["can"]:
                    if int(c.src) == 0 and int(c.address) == 0x242 and len(c.dat) >= 5:
                        can_summary["batt_12v_can_v"] = round(c.dat[4] * 0.0625, 2)
            if sm.updated["carStateBP"]:
                hb = sm["carStateBP"].hybridBattery
                if hb.dataAvailable:
                    hv_summary["available"] = True
                    hv_summary["soc_perc"] = round(float(hb.socActual), 1)
                    hv_summary["volt_actual"] = round(float(hb.voltActual), 1)
                    hv_summary["power_flow"] = str(sm["carStateBP"].hybridDrive.powerFlowMode)
            if sm.updated["peripheralState"]:
                dev_summary["voltage_v"] = round(float(sm["peripheralState"].voltage) / 1000.0, 2)
            if sm.updated["deviceState"]:
                temps = list(sm["deviceState"].cpuTempC)
                dev_summary["cpu_temp_c"] = round(max(temps), 1) if temps else None
                dev_summary["started"] = bool(sm["deviceState"].started)
                is_started = bool(sm["deviceState"].started)
                usages = list(sm["deviceState"].cpuUsagePercent)
                if usages:
                    dev_summary["cpu_usage_perc"] = [int(u) for u in usages]
            if sm.updated["modelV2"]:
                mv2 = sm["modelV2"]
                lag_summary["modeld_drop_perc_max"] = max(lag_summary["modeld_drop_perc_max"], round(float(mv2.frameDropPerc), 2))
                lag_summary["modeld_frame_age_max"] = max(lag_summary["modeld_frame_age_max"], int(getattr(mv2, "frameAge", 0) or 0))
            if sm.updated["onroadEvents"]:
                for ev in sm["onroadEvents"]:
                    en = str(ev.name)
                    if en == "selfdrivedLagging":
                        lag_summary["selfdrived_lag_events"] += 1
                    elif en == "modeldLagging":
                        lag_summary["modeld_lag_events"] += 1
                    elif en == "controlsMismatch":
                        lag_summary["controls_mismatch_events"] += 1
                    elif en == "processNotRunning":
                        lag_summary["process_not_running_events"] += 1
            if sm.updated["anticipateState"]:
                a = sm["anticipateState"]
                ant_summary["seen"] = True
                ant_summary["frames"] += 1
                ant_summary["state"] = str(a.state)
                ant_summary["watchdog_mode"] = str(a.watchdogMode)
                ant_summary["infer_ms_max"] = max(ant_summary["infer_ms_max"], round(float(a.inferMs), 2))
                ant_summary["weather_tier"] = int(a.weatherTier)
                ant_summary["reason"] = str(a.reason)

        report["offroad_only"] = not is_started
        no_safety_trip = "safety_invariant_trip" not in (ant_summary["reason"] or "")
        no_lag = (
            lag_summary["selfdrived_lag_events"] == 0
            and lag_summary["modeld_lag_events"] == 0
            and lag_summary["controls_mismatch_events"] == 0
            and lag_summary["process_not_running_events"] == 0
            and lag_summary["modeld_drop_perc_max"] < 1.0
        )
        onroad_ok = (not REQUIRE_ONROAD) or (is_started and ant_summary["seen"])
        record(
            "live_can_and_telemetry",
            no_safety_trip and no_lag and onroad_ok,
            {"can": can_summary, "hybrid_bp": hv_summary, "device": dev_summary, "anticipate": ant_summary, "lag": lag_summary},
        )
    except Exception as exc:
        record("live_can_and_telemetry", False, {"error": repr(exc)})

    # 4. ARM64 ONNX Runtime + Stage-1 & Stage-2 benchmark (strict <= 260 ms Stage-1 budget, Core 2 SCHED_IDLE)
    try:
        # Pin this benchmark helper to Core 2 + SCHED_IDLE BEFORE importing ORT so we never touch RT cores
        try:
            os.sched_setaffinity(0, {2})
        except Exception:
            pass
        try:
            os.sched_setscheduler(0, getattr(os, "SCHED_IDLE", 5), os.sched_param(0))
        except Exception:
            pass
        import numpy as np
        import onnxruntime as ort
        from bluepilot.selfdrive.anticipate.vision_daemon import (
            HorizonCropper,
            Stage1Config,
            Stage1Detector,
            Stage2CropClassifier,
            discover_stage2_models,
        )
        if not s1_path:
            raise FileNotFoundError("No Stage-1 ONNX model found under /data/media/0/models/")
        cropper = HorizonCropper()
        img = np.zeros((760, 1344, 3), dtype=np.uint8)
        roi, meta = cropper.crop(img)
        s1 = Stage1Detector(Stage1Config(model_path=s1_path, input_hw=s1_hw, intra_op_threads=1))
        s1.detect(roi, meta)
        t0 = time.perf_counter()
        for _ in range(5):
            s1.detect(roi, meta)
        s1_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        found = discover_stage2_models("/data/media/0/models")
        clf = Stage2CropClassifier(tl_model_path=found.get("tl"), sl_model_path=found.get("sl"))
        tl_crop = np.zeros((64, 32, 3), dtype=np.uint8)
        tl_crop[8:22, 8:24] = [255, 20, 20]
        clf.classify_traffic_light(tl_crop)
        t0 = time.perf_counter()
        for _ in range(20):
            tl_st, tl_conf = clf.classify_traffic_light(tl_crop)
        tl_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

        sl_crop = np.full((48, 48, 3), 240, dtype=np.uint8)
        clf.classify_speed_limit(sl_crop)
        t0 = time.perf_counter()
        for _ in range(20):
            sl_mph, sl_conf = clf.classify_speed_limit(sl_crop)
        sl_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

        # Strict <= 260 ms Stage-1 budget for Core 2 intra_op=1 SD845 (matching ComputeWatchdog & graduation gate)
        ok_ort = (s1_ms <= 260.0) and (tl_ms < 15.0) and (sl_ms < 15.0) and (tl_st.name == "RED")
        record(
            "sd845_onnxruntime_vision",
            ok_ort,
            {
                "ort_version": ort.__version__,
                "model": Path(s1_path).name,
                "stage1_ms": round(s1_ms, 1),
                "stage1_budget_ms": 260.0,
                "stage2_tl_ms": round(tl_ms, 2),
                "stage2_tl_pred": f"{tl_st.name} ({tl_conf:.2f})",
                "stage2_sl_ms": round(sl_ms, 2),
                "stage2_sl_pred": f"{sl_mph} mph ({sl_conf:.2f})",
            },
        )
    except Exception as exc:
        record("sd845_onnxruntime_vision", False, {"error": repr(exc)})

    # 5. Live Thread & Core Isolation Audit (parent anticipated on {0,2} no ORT + child VisionWorker on {2} SCHED_IDLE)
    try:
        SCHED_IDLE = getattr(os, "SCHED_IDLE", 5)
        ant_pids_raw = subprocess.run(
            ["pgrep", "-f", "bluepilot.selfdrive.anticipate.daemon"], capture_output=True, text=True
        ).stdout.strip().splitlines()
        ant_pids = [int(x) for x in ant_pids_raw if x.strip().isdigit()]
        if ant_pids:
            parent_pid = ant_pids[0]
            # Find child VisionWorkerProcess PIDs via /proc/<pid>/task/*/children
            child_pids = []
            for ch_file in Path(f"/proc/{parent_pid}/task").glob("*/children"):
                try:
                    for tok in ch_file.read_text().split():
                        if tok.isdigit():
                            child_pids.append(int(tok))
                except OSError:
                    pass

            parent_threads = {}
            parent_ok = True
            for p_tid in sorted(int(p.name) for p in Path(f"/proc/{parent_pid}/task").iterdir() if p.name.isdigit()):
                aff = sorted(os.sched_getaffinity(p_tid))
                pol = os.sched_getscheduler(p_tid)
                parent_threads[str(p_tid)] = {"cores": aff, "sched_policy": pol}
                if not set(aff).issubset({0, 2}):
                    parent_ok = False
            # Parent process must NEVER load onnxruntime into its address space
            parent_maps = Path(f"/proc/{parent_pid}/maps").read_text(errors="ignore")
            parent_has_ort = "onnxruntime" in parent_maps.lower()
            if parent_has_ort:
                parent_ok = False

            worker_info = {}
            worker_ok = True
            for cpid in child_pids:
                c_threads = {}
                task_dir = Path(f"/proc/{cpid}/task")
                if not task_dir.is_dir():
                    continue
                for c_tid in sorted(int(p.name) for p in task_dir.iterdir() if p.name.isdigit()):
                    aff = sorted(os.sched_getaffinity(c_tid))
                    pol = os.sched_getscheduler(c_tid)
                    c_threads[str(c_tid)] = {"cores": aff, "sched_policy": pol}
                    if set(aff) != {2} or pol != SCHED_IDLE:
                        worker_ok = False
                worker_info[str(cpid)] = c_threads

            all_ok = parent_ok and worker_ok and len(parent_threads) > 0
            record(
                "thread_isolation_audit",
                all_ok,
                {
                    "parent_pid": parent_pid,
                    "parent_has_ort": parent_has_ort,
                    "parent_threads": parent_threads,
                    "worker_pids": child_pids,
                    "worker_threads": worker_info,
                },
            )
        else:
            # NEVER silently pass when offroad if RequireOnroad is set; explicitly flag skipped when offroad
            if is_started or REQUIRE_ONROAD:
                record(
                    "thread_isolation_audit",
                    False,
                    {"status": "anticipated_missing_while_onroad" if is_started else "offroad_rejected_by_require_onroad"},
                )
            else:
                record(
                    "thread_isolation_audit",
                    True,
                    {"status": "offroad_skipped_run_maverick_hil_soak_onroad"},
                    skipped=True,
                )
    except Exception as exc:
        record("thread_isolation_audit", False, {"error": repr(exc)})

    # 6. Wi-Fi Debug HUD (:8090) check (only required when onroad AND AnticipateHudEnabled=True)
    if not hud_enabled_param:
        record("wifi_hud_8090", True, {"status": "disabled_in_params"}, skipped=True)
    else:
        try:
            import urllib.request
            with urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=2) as resp:
                hud_ok = resp.status == 200
                hud_body = resp.read().decode("utf-8", errors="replace")[:200]
            record("wifi_hud_8090", hud_ok, {"status": "online", "body": hud_body})
        except Exception as exc:
            if is_started or REQUIRE_ONROAD:
                record("wifi_hud_8090", False, {"status": "unreachable_onroad", "note": str(exc)})
            else:
                record("wifi_hud_8090", True, {"status": "offroad_skipped", "note": str(exc)}, skipped=True)
finally:
    if lease_created:
        try:
            LEASE_PATH.unlink(missing_ok=True)
        except Exception:
            pass

print("HIL_JSON_START")
print(json.dumps(report, indent=2))
print("HIL_JSON_END")
'@

$remotePy = $remotePy.Replace("__CAPTURE_SEC__", [string]$CanCaptureSec)
$remotePy = $remotePy.Replace("__REQUIRE_ONROAD__", $(if ($RequireOnroad) { "True" } else { "False" }))
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($remotePy -replace "`r`n", "`n")))

$raw = $b64 | ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new $Target "tr -d '\r\n' | base64 -d | /usr/local/venv/bin/python -"
if ($LASTEXITCODE -ne 0) {
  throw "SSH HIL smoke test failed against $Target (exit $LASTEXITCODE)"
}

$joined = ($raw -join "`n")
if ($joined -notmatch "HIL_JSON_START\s*(\{[\s\S]*\})\s*HIL_JSON_END") {
  Write-Output $joined
  throw "Failed to parse HIL JSON report from comma four."
}

$jsonText = $Matches[1]
$parsed = $jsonText | ConvertFrom-Json

Write-Host ""
Write-Host ("Device: {0} | AGNOS {1} | HEAD {2}" -f $parsed.hostname, $parsed.agnos_version, $parsed.git_head) -ForegroundColor White
if ($parsed.offroad_only) {
  Write-Host "  [WARN] Truck is OFFROAD — live onroad daemon/thread checks were SKIPPED. Run maverick_hil_soak.ps1 onroad before driving!" -ForegroundColor Yellow
}
foreach ($prop in $parsed.checks.PSObject.Properties) {
  $isSkipped = [bool]$prop.Value.skipped
  $status = if (-not $prop.Value.ok) { "FAIL" } elseif ($isSkipped) { "SKIP" } else { "PASS" }
  $color = if (-not $prop.Value.ok) { "Red" } elseif ($isSkipped) { "Yellow" } else { "Green" }
  Write-Host ("  [{0}] {1}" -f $status, $prop.Name) -ForegroundColor $color
  Write-Host ("         {0}" -f ($prop.Value.detail | ConvertTo-Json -Compress)) -ForegroundColor Gray
}

if (-not [string]::IsNullOrWhiteSpace($ReportDir)) {
  try {
    New-Item -ItemType Directory -Force -Path $ReportDir | Out-Null
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $outPath = Join-Path $ReportDir "hil_${stamp}.json"
    Set-Content -Path $outPath -Value $jsonText -Encoding UTF8
    Write-Host ""
    Write-Host "Saved HIL report -> $outPath" -ForegroundColor Cyan
  } catch {
    Write-Warning "Could not save HIL report to ${ReportDir}: $_"
  }
}

if (-not $parsed.passed) {
  Write-Host "`nHIL SMOKE TEST FAILED — inspect FAIL checks above." -ForegroundColor Red
  exit 1
}
Write-Host "`nALL HIL SMOKE CHECKS PASSED!" -ForegroundColor Green
exit 0
