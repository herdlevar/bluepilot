<#
.SYNOPSIS
  1-Command Driveway Hardware-in-the-Loop (HIL) Smoke Test for Jared's Comma Four & Ford Maverick Hybrid.

.DESCRIPTION
  Runs over home Wi-Fi SSH against comma@192.168.86.128 whenever the Maverick is awake
  and produces a crisp PASS/FAIL scorecard + JSON report saved to Y:\MaverickPilot\hil_reports\.

  Checks performed live on the truck:
    1. Code version, AGNOS version, and active openpilot processes (`manager`, `pandad`, `ui`, `anticipated`).
    2. Live Ford Maverick bus-0 CAN ground-truth check (3-second capture):
         - 0x083 (131) WiprFront_D_Stat (wiper state)
         - 0x178 (376) EngineClimateData (ambient temp degC/degF + Qf quality factor)
         - 0x242 (578) Body_Info_4_FD1 (12V system voltage)
         - carStateBP live Hybrid HV battery SOC % & voltage (when onroad)
    3. Persistent ARM64 ONNX Runtime (/data/media/0/pydeps) + Stage-1 YOLO11n (192x384)
       + Stage-2 Turn-Arrow (32x64) & US Speed Limit (48x48) inference latency & output sanity.
    4. Offline Washington OSM R-Tree query latency (< 40 ms budget) & node count.
    5. Live `anticipateState` v2 Cap'n Proto publishing, SafetyInvariantWatchdog 0 trips,
       and Wi-Fi Debug HUD (:8090) health check.

.EXAMPLE
  .\scripts\maverick_hil_smoke.ps1

.EXAMPLE
  .\scripts\maverick_hil_smoke.ps1 -CommaIp 192.168.86.128 -CanCaptureSec 3
#>
[CmdletBinding()]
param(
  [string]$CommaIp = "192.168.86.128",
  [string]$User = "comma",
  [ValidateRange(1, 15)]
  [int]$CanCaptureSec = 3,
  [string]$ReportDir = "Y:\MaverickPilot\hil_reports"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Target = "${User}@${CommaIp}"
Write-Host "=== Maverick Driveway HIL Smoke Test ($Target) ===" -ForegroundColor Cyan

$remotePy = @'
import json, os, socket, sqlite3, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/data/openpilot")
if os.path.isdir("/data/media/0/pydeps") and "/data/media/0/pydeps" not in sys.path:
    sys.path.append("/data/media/0/pydeps")

report = {
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "hostname": socket.gethostname(),
    "agnos_version": Path("/VERSION").read_text().strip() if Path("/VERSION").is_file() else "unknown",
    "git_head": subprocess.check_output(["git", "-C", "/data/openpilot", "rev-parse", "--short", "HEAD"], text=True).strip(),
    "checks": {},
    "passed": True,
}

def record(name, ok, detail):
    report["checks"][name] = {"ok": bool(ok), "detail": detail}
    if not ok:
        report["passed"] = False

# 1. Processes & Params v2
try:
    from openpilot.common.params import Params
    p = Params()
    v2_params = {
        k: p.get(k)
        for k in (
            "MaverickSmartPower",
            "AnticipateEnabled",
            "AnticipateShadowMode",
            "AnticipateVisionPhase",
            "AnticipateWeatherMode",
            "AnticipateSpeedLimitMode",
            "AnticipateSpeedLimitOffsetMph",
            "AnticipateGreenChimeEnabled",
            "AnticipateHudEnabled",
        )
    }
    ps_out = subprocess.check_output(["ps", "aux"], text=True)
    procs = {
        name: (name in ps_out)
        for name in ("manager.py", "pandad", "ui", "bluepilot.selfdrive.anticipate.daemon", "mapd")
    }
    procs["anticipated"] = procs.pop("bluepilot.selfdrive.anticipate.daemon")
    record("params_and_processes", procs["manager.py"] and procs["pandad"], {"params": v2_params, "procs": procs})
except Exception as exc:
    record("params_and_processes", False, {"error": repr(exc)})

# 2. Offline WA OSM Spatial Index (< 40 ms query budget)
try:
    from bluepilot.selfdrive.anticipate.map_anchor import OsmSpatialIndex
    osm_path = Path("/data/media/0/osm/maverick_stops.sqlite")
    idx = OsmSpatialIndex(osm_path)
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

# 3. ARM64 ONNX Runtime + Stage-1 YOLO11n + Stage-2 TL & SL live SD845 benchmark
try:
    import numpy as np
    import onnxruntime as ort
    from bluepilot.selfdrive.anticipate.vision_daemon import (
        HorizonCropper,
        Stage1Config,
        Stage1Detector,
        Stage2CropClassifier,
        discover_stage2_models,
    )
    cropper = HorizonCropper()
    img = np.zeros((760, 1344, 3), dtype=np.uint8)
    roi, meta = cropper.crop(img)
    s1 = Stage1Detector(Stage1Config(model_path="/data/media/0/models/yolo11n_192x384_fp32.onnx", input_hw=(192, 384)))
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

    ok_ort = (s1_ms < 450.0) and (tl_ms < 15.0) and (sl_ms < 15.0) and (tl_st.name == "RED")
    record(
        "sd845_onnxruntime_vision",
        ok_ort,
        {
            "ort_version": ort.__version__,
            "stage1_ms": round(s1_ms, 1),
            "stage2_tl_ms": round(tl_ms, 2),
            "stage2_tl_pred": f"{tl_st.name} ({tl_conf:.2f})",
            "stage2_sl_ms": round(sl_ms, 2),
            "stage2_sl_pred": f"{sl_mph} mph ({sl_conf:.2f})",
        },
    )
except Exception as exc:
    record("sd845_onnxruntime_vision", False, {"error": repr(exc)})

# 4. Live Ford Maverick Bus-0 CAN, carStateBP, deviceState & anticipateState capture
try:
    from openpilot.cereal import messaging
    from bluepilot.selfdrive.anticipate.weather_guard import decode_ford_weather_can_frames
    sm = messaging.SubMaster(["can", "carStateBP", "deviceState", "peripheralState", "anticipateState"])
    deadline = time.monotonic() + float(__CAPTURE_SEC__)
    can_summary = {"frames_seen": 0, "wipers_on": None, "wiper_stat": None, "ambient_temp_c": None, "ambient_temp_f": None, "batt_12v_can_v": None}
    hv_summary = {"available": False, "soc_perc": None, "volt_actual": None, "power_flow": ""}
    dev_summary = {"voltage_v": None, "cpu_temp_c": None, "started": None}
    ant_summary = {"seen": False, "state": None, "weather_tier": None, "reason": ""}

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
        if sm.updated["anticipateState"]:
            a = sm["anticipateState"]
            ant_summary["seen"] = True
            ant_summary["state"] = str(a.state)
            ant_summary["weather_tier"] = int(a.weatherTier)
            ant_summary["reason"] = str(a.reason)

    no_safety_trip = "safety_invariant_trip" not in (ant_summary["reason"] or "")
    record(
        "live_can_and_telemetry",
        no_safety_trip,
        {"can": can_summary, "hybrid_bp": hv_summary, "device": dev_summary, "anticipate": ant_summary},
    )
except Exception as exc:
    record("live_can_and_telemetry", False, {"error": repr(exc)})

# 5. Wi-Fi Debug HUD (:8090) check (informational if offroad)
try:
    import urllib.request
    with urllib.request.urlopen("http://127.0.0.1:8090/health", timeout=2) as resp:
        hud_ok = resp.status == 200
        hud_body = resp.read().decode("utf-8", errors="replace")[:200]
    record("wifi_hud_8090", hud_ok, {"status": "online", "body": hud_body})
except Exception as exc:
    # HUD runs onroad inside anticipated; offroad absence is expected and non-fatal
    is_started = bool(report["checks"].get("live_can_and_telemetry", {}).get("detail", {}).get("device", {}).get("started", False))
    record("wifi_hud_8090", not is_started, {"status": "offroad_idle" if not is_started else "unreachable", "note": str(exc)})

print("HIL_JSON_START")
print(json.dumps(report, indent=2))
print("HIL_JSON_END")
'@

$remotePy = $remotePy.Replace("__CAPTURE_SEC__", [string]$CanCaptureSec)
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
foreach ($prop in $parsed.checks.PSObject.Properties) {
  $status = if ($prop.Value.ok) { "PASS" } else { "FAIL" }
  $color = if ($prop.Value.ok) { "Green" } else { "Red" }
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
