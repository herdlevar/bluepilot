"""Lightweight zero-dependency Wi-Fi Debug HUD server for Maverick Anticipatory Pilot.

Runs on port 8090 (`http://<comma-ip>:8090`) so it never collides with BluePilot's
portal (`8088`) or portal WebSocket (`8089`).

Zero idle overhead:
- Tracks an atomic count of connected MJPEG stream clients (`MAX_STREAM_CLIENTS = 2`)
  and exposes `has_clients() -> bool` so the vision/daemon pipeline skips JPEG encoding
  and overlay rendering completely when zero browsers are viewing the stream.
- Defers `_to_jsonable()` and dict normalization lazily until `/api/state` or
  `get_state_snapshot()` is actually requested, eliminating 10 Hz serialization churn
  on the `anticipated` control thread when idle.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import is_dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  WatchdogMode,
  WatchdogStatus,
  WeatherTier,
)

DEFAULT_HUD_HOST = "0.0.0.0"
DEFAULT_HUD_PORT = 8090
DEFAULT_STREAM_HZ = 4.0
MIN_STREAM_HZ = 1.0
MAX_STREAM_HZ = 10.0
MAX_STREAM_CLIENTS = 2
DEFAULT_SERVE_POLL_INTERVAL_S = 1.0
MJPEG_BOUNDARY = b"frame"


def _default_power_status() -> dict[str, Any]:
  return {
    "enabled": False,
    "state": "UNKNOWN",
    "voltage_lpf_v": 0.0,
    "offroad_s": 0.0,
    "energy_wh": 0.0,
    "home_wifi": False,
    "favorite_ssid": "",
    "dev_stay_awake": False,
    "ssh_active": False,
    "sync_lease_active": False,
    "shutdown_in_s": None,
    "shutdown_reason": "",
    "updated_mono_s": 0.0,
  }


def _default_system_health() -> dict[str, Any]:
  return {
    "selfdrived_lagging": False,
    "model_name": "",
    "osm_loaded": None,
    "osm_path": "",
    "openpilot_longitudinal": None,
    "critical_cpu_max_perc": None,
    "modeld_drop_perc": None,
    "worker_alive": None,
  }


def _to_jsonable(obj: Any) -> Any:
  """Convert dataclasses, IntEnums, mappings, or primitives into JSON-safe values."""
  if obj is None:
    return None
  if hasattr(obj, "to_dict") and callable(obj.to_dict):
    return _to_jsonable(obj.to_dict())
  if isinstance(obj, bool):
    return obj
  if isinstance(obj, int):
    return int(obj)
  if isinstance(obj, float):
    return obj if math.isfinite(obj) else -1.0
  if isinstance(obj, str):
    return obj
  if isinstance(obj, Mapping):
    return {str(k): _to_jsonable(v) for k, v in obj.items()}
  if is_dataclass(obj) and not isinstance(obj, type):
    return {
      f: _to_jsonable(getattr(obj, f))
      for f in obj.__dataclass_fields__
    }
  if isinstance(obj, (list, tuple)):
    return [_to_jsonable(item) for item in obj]
  return str(obj)


def _normalize_anticipate_dict(raw: dict[str, Any]) -> dict[str, Any]:
  """Ensure every field expected by the HUD dashboard is present with safe defaults."""
  base = AnticipateDecision().to_dict()
  base.setdefault("curve_active", False)
  base.setdefault("curve_v_target_mps", -1.0)
  base.setdefault("weather_tier", 0)
  base.setdefault("weather_tier_name", "DRY")
  base.setdefault("weather_shadow_latched", False)
  base.setdefault("regen_headroom", 1.0)
  base.setdefault("hv_soc_perc", -1.0)
  base.setdefault("speed_limit_mph", 0)
  base.setdefault("speed_limit_target_mps", -1.0)
  base.setdefault("green_light_ready", False)
  base.setdefault("queue_looming_active", False)
  base.setdefault("vision_stale", False)
  base.setdefault("openpilot_longitudinal", True)
  base.update(raw)
  if "state" in raw and "state_name" not in raw:
    try:
      base["state_name"] = AnticipateStateCode(int(base["state"])).name
    except (ValueError, TypeError):
      base["state_name"] = str(base["state"])
  if "watchdog_mode" in raw and "watchdog_mode_name" not in raw:
    try:
      base["watchdog_mode_name"] = WatchdogMode(int(base["watchdog_mode"])).name
    except (ValueError, TypeError):
      base["watchdog_mode_name"] = str(base["watchdog_mode"])
  if "weather_tier" in raw and "weather_tier_name" not in raw:
    try:
      base["weather_tier_name"] = WeatherTier(int(base["weather_tier"])).name
    except (ValueError, TypeError):
      base["weather_tier_name"] = str(base["weather_tier"])
  return base


def _normalize_watchdog_dict(raw: dict[str, Any]) -> dict[str, Any]:
  base = WatchdogStatus().to_dict()
  base.update(raw)
  if "mode" in raw and "mode_name" not in raw:
    try:
      base["mode_name"] = WatchdogMode(int(base["mode"])).name
    except (ValueError, TypeError):
      base["mode_name"] = str(base["mode"])
  return base


def _normalize_power_dict(raw: dict[str, Any]) -> dict[str, Any]:
  base = _default_power_status()
  base.update(raw)
  return base


def _normalize_system_health_dict(
  raw: dict[str, Any] | None,
  *,
  anticipate: dict[str, Any],
  watchdog: dict[str, Any],
  ego: dict[str, Any] | None,
) -> dict[str, Any]:
  base = _default_system_health()
  if isinstance(raw, dict):
    base.update(raw)
  if base["openpilot_longitudinal"] is None:
    if isinstance(ego, dict) and "openpilot_longitudinal" in ego:
      base["openpilot_longitudinal"] = bool(ego["openpilot_longitudinal"])
    elif "openpilot_longitudinal" in anticipate:
      base["openpilot_longitudinal"] = bool(anticipate["openpilot_longitudinal"])
  if not base["selfdrived_lagging"]:
    wd_reason = str(watchdog.get("reason", "") or "").lower()
    if bool(watchdog.get("selfdrived_lagging", False)) or "lag" in wd_reason:
      base["selfdrived_lagging"] = True
  return base


def encode_rgb_to_jpeg(rgb_frame: Any, quality: int = 75) -> bytes | None:
  """Encode an HxWx3 RGB numpy array or PIL Image to JPEG bytes.

  Returns None cleanly if neither Pillow nor OpenCV is installed or input is invalid.
  """
  if rgb_frame is None:
    return None
  clamped_q = max(20, min(95, int(quality)))
  try:
    from PIL import Image

    if isinstance(rgb_frame, Image.Image):
      img = rgb_frame.convert("RGB")
    else:
      img = Image.fromarray(rgb_frame)
      if img.mode != "RGB":
        img = img.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=clamped_q, optimize=False)
    return buf.getvalue()
  except Exception:
    pass

  try:
    import cv2

    bgr = rgb_frame[:, :, ::-1]
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), clamped_q])
    if ok:
      return bytes(encoded.tobytes())
  except Exception:
    pass
  return None


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>Maverick Anticipate HUD</title>
<style>
:root{
  --bg:#0b0f14;--card:#131a22;--card2:#1a232e;--border:#263343;
  --text:#e6edf3;--muted:#8b9bb0;--green:#22c55e;--teal:#14b8a6;
  --amber:#f59e0b;--red:#ef4444;--blue:#38bdf8;--purple:#a78bfa;
}
*{box-sizing:border-box;margin:0;padding:0}
body{
  background:var(--bg);color:var(--text);font-size:14px;line-height:1.35;padding:10px;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
}
.wrap{max-width:980px;margin:0 auto;display:grid;gap:10px}
.stale-banner{
  display:none;background:#7f1d1d;color:#fee2e2;border:1px solid #ef4444;border-radius:10px;
  padding:9px 12px;font-weight:700;font-size:13px;letter-spacing:.3px;
}
.stale-banner.show{display:flex;align-items:center;justify-content:space-between;gap:8px}
.wrap.stale .card{opacity:.72}
.hdr{
  display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;
  background:var(--card);border:1px solid var(--border);border-radius:12px;padding:10px 12px;
}
.title{font-weight:700;font-size:16px;letter-spacing:.2px;display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.badges{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.pill{
  display:inline-flex;align-items:center;gap:5px;padding:4px 10px;border-radius:999px;
  font-weight:700;font-size:12px;letter-spacing:.4px;border:1px solid transparent;
}
.st-clear{background:#1f2937;color:#cbd5e1;border-color:#334155}
.st-coast{background:#451a03;color:#fbbf24;border-color:#d97706}
.st-brake{background:#450a0a;color:#fca5a5;border-color:#dc2626}
.st-hold{background:#052e16;color:#4ade80;border-color:#16a34a}
.st-yellow{background:#422006;color:#fde047;border-color:#eab308}
.st-latch{background:#1e1b4b;color:#c4b5fd;border-color:#6366f1}
.pill-shadow{background:#312e81;color:#c7d2fe;border-color:#6366f1}
.pill-live{background:#052e16;color:#86efac;border-color:#15803d}
.pill-curve{background:#042f2e;color:#5eead4;border-color:#0d9488}
.pill-dry{background:#1f2937;color:#cbd5e1;border-color:#334155}
.pill-wet{background:#0c4a6e;color:#7dd3fc;border-color:#0284c7}
.pill-snow{background:#7c2d12;color:#fecaca;border-color:#ef4444}
.pill-sl{background:#f8fafc;color:#0f172a;border-color:#94a3b8;font-weight:800}
.pill-queue{background:#451a03;color:#fdba74;border-color:#f97316}
.pill-go{background:#052e16;color:#4ade80;border-color:#22c55e;animation:pulseGo .85s infinite}
@keyframes pulseGo{0%,100%{opacity:1;box-shadow:0 0 10px rgba(34,197,94,.75)}50%{opacity:.55;box-shadow:0 0 2px rgba(34,197,94,.25)}}
.pill-ok{background:#052e16;color:#86efac;border-color:#166534}
.pill-warn{background:#451a03;color:#fcd34d;border-color:#b45309}
.pill-bad{background:#450a0a;color:#fca5a5;border-color:#b91c1c}
.health-bar{
  display:flex;flex-wrap:wrap;align-items:center;gap:6px;
  background:var(--card);border:1px solid var(--border);border-radius:10px;padding:7px 12px;
}
.grid{display:grid;grid-template-columns:1fr;gap:10px}
@media(min-width:740px){.grid{grid-template-columns:1.25fr 1fr}}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:12px;display:grid;gap:10px}
.card-h{
  display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;
  font-size:12px;text-transform:uppercase;letter-spacing:.7px;color:var(--muted);font-weight:700;
}
.cam-box{
  position:relative;background:#05070a;border:1px solid var(--border);border-radius:10px;
  overflow:hidden;min-height:190px;display:flex;align-items:center;justify-content:center;
}
.cam-box img{width:100%;height:auto;display:block;object-fit:contain}
.cam-empty{position:absolute;color:var(--muted);font-size:13px;text-align:center;padding:16px}
.btn{background:var(--card2);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:4px 10px;font-size:12px;font-weight:600;cursor:pointer}
.btn:active{opacity:.8}
.kv-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.kv{background:var(--card2);border:1px solid var(--border);border-radius:8px;padding:8px}
.kv .k{font-size:11px;color:var(--muted);text-transform:uppercase}
.kv .v{font-size:16px;font-weight:700;margin-top:2px;font-variant-numeric:tabular-nums}
.meter{display:grid;gap:6px}
.meter-row{display:grid;grid-template-columns:68px 1fr 62px;align-items:center;gap:8px;font-variant-numeric:tabular-nums}
.track{height:10px;background:#0a0f16;border:1px solid var(--border);border-radius:999px;overflow:hidden;position:relative}
.fill{height:100%;border-radius:999px;transition:width .15s linear}
.fill-osm{background:linear-gradient(90deg,#f59e0b,#fbbf24)}
.fill-vis{background:linear-gradient(90deg,#ef4444,#f87171)}
.fill-fus{background:linear-gradient(90deg,#38bdf8,#22c55e)}
.fill-soc{background:linear-gradient(90deg,#38bdf8,#818cf8)}
.fill-headroom{background:linear-gradient(90deg,#22c55e,#14b8a6)}
.fill-headroom-warn{background:linear-gradient(90deg,#f59e0b,#fb923c)}
.fill-headroom-low{background:linear-gradient(90deg,#ef4444,#f97316)}
.hv-box{background:var(--card2);border:1px solid var(--border);border-radius:8px;padding:8px;display:grid;gap:6px}
.hv-head{display:flex;align-items:center;justify-content:space-between;font-size:11px;color:var(--muted);text-transform:uppercase;font-weight:700}
.decel-wrap{display:grid;gap:6px}
.decel-bar{position:relative;height:20px;border-radius:10px;overflow:hidden;border:1px solid var(--border);display:flex}
.z-coast{width:25%;background:#1e3a4c}
.z-regen{width:21.875%;background:#14532d}
.z-blend{width:15.625%;background:#78350f}
.z-fric{width:37.5%;background:#7f1d1d}
.needle{position:absolute;top:-2px;bottom:-2px;width:4px;background:#ffffff;border-radius:2px;box-shadow:0 0 6px #fff;left:0%;transition:left .12s linear}
.decel-labels{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 5px;border-bottom:1px solid var(--border)}
th{color:var(--muted);font-weight:600;text-transform:uppercase;font-size:11px}
.tag{display:inline-block;padding:1px 6px;border-radius:6px;background:var(--card2);border:1px solid var(--border);font-size:11px;margin-right:3px}
.muted{color:var(--muted)}
</style>
</head>
<body>
<div id="hudWrap" class="wrap">
  <div id="staleBanner" class="stale-banner" role="alert">
    <span id="staleBannerTxt">DISCONNECTED / STALE TELEMETRY (&gt;2s)</span>
    <span id="staleAgeTxt" class="pill pill-bad">OFFLINE</span>
  </div>

  <div class="hdr">
    <div class="title">
      <span>Maverick Anticipate HUD</span>
      <span id="stateBadge" class="pill st-clear">CLEAR</span>
      <span id="modeBadge" class="pill pill-shadow">SHADOW</span>
      <span id="weatherBadge" class="pill pill-dry">DRY</span>
      <span id="slBadge" class="pill pill-sl" style="display:none">SL --</span>
      <span id="greenReadyBadge" class="pill pill-go" style="display:none">GREEN READY · GO!</span>
      <span id="queueBadge" class="pill pill-queue" style="display:none">QUEUE LOOMING</span>
      <span id="curveBadge" class="pill pill-curve" style="display:none">CURVE REGEN</span>
    </div>
    <div class="badges">
      <span id="watchdogBadge" class="pill pill-ok">CPU --°C · -- Hz · -- ms</span>
      <button id="unitBtn" class="btn" type="button" title="Toggle Imperial (mph/ft) vs Metric (kph/m)">Units: US (mph/ft)</button>
      <button id="streamBtn" class="btn" type="button">Pause Cam</button>
    </div>
  </div>

  <div class="health-bar">
    <span id="opLongBadge" class="pill st-clear">OP Long: --</span>
    <span id="rtLagBadge" class="pill pill-ok">RT: OK</span>
    <span id="visFreshBadge" class="pill st-clear">Vision: --</span>
    <span id="modelBadge" class="pill st-clear">Model: --</span>
    <span id="osmBadge" class="pill st-clear">OSM: --</span>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-h">
        <span>Narrow Cam Feed (/stream.mjpg)</span>
        <span id="camMeta" class="muted">Connecting…</span>
      </div>
      <div class="cam-box">
        <img id="camImg" src="/stream.mjpg" alt="Narrow camera stream">
        <div id="camEmpty" class="cam-empty">Waiting for annotated narrow-cam frames…</div>
      </div>
      <div class="kv-grid">
        <div class="kv"><div class="k">Target Speed</div><div id="vTarget" class="v">--</div></div>
        <div class="kv"><div class="k">Stop Kind</div><div id="stopKind" class="v">NONE</div></div>
        <div class="kv"><div class="k">Light / Conf</div><div id="lightConf" class="v">--</div></div>
      </div>
    </div>

    <div style="display:grid;gap:10px">
      <div class="card">
        <div class="card-h">
          <span>OSM vs Vision Distance</span>
          <span id="nodeMeta" class="muted">Node: --</span>
        </div>
        <div class="meter">
          <div class="meter-row">
            <span class="muted">OSM Map</span>
            <div class="track"><div id="barOsm" class="fill fill-osm" style="width:0%"></div></div>
            <span id="txtOsm">--</span>
          </div>
          <div class="meter-row">
            <span class="muted">Vision</span>
            <div class="track"><div id="barVis" class="fill fill-vis" style="width:0%"></div></div>
            <span id="txtVis">--</span>
          </div>
          <div class="meter-row">
            <span><strong>Fused</strong></span>
            <div class="track"><div id="barFus" class="fill fill-fus" style="width:0%"></div></div>
            <span id="txtFus"><strong>--</strong></span>
          </div>
        </div>
        <div id="reasonTxt" class="muted" style="font-size:12px">Reason: idle</div>
      </div>

      <div class="card">
        <div class="card-h">
          <span>Hybrid Regen vs Friction Decel</span>
          <span id="decelVal">0.00 m/s²</span>
        </div>
        <div class="decel-wrap">
          <div class="decel-bar">
            <div class="z-coast" title="Coast 0 to -0.8"></div>
            <div class="z-regen" title="Hybrid Regen Sweet Spot -0.8 to -1.5"></div>
            <div class="z-blend" title="Comfort Blend -1.5 to -2.0"></div>
            <div class="z-fric" title="Friction Brake > 2.0"></div>
            <div id="decelNeedle" class="needle"></div>
          </div>
          <div class="decel-labels">
            <span>0.0</span>
            <span style="color:#4ade80">-0.8..-1.5 Regen</span>
            <span style="color:#fbbf24">-2.0</span>
            <span style="color:#f87171">-3.2 Friction</span>
          </div>
        </div>
        <div class="kv-grid">
          <div class="kv"><div class="k">Actuate</div><div id="actuateTxt" class="v">NO</div></div>
          <div class="kv"><div class="k">Virtual Stop</div><div id="vStopTxt" class="v">--</div></div>
          <div class="kv"><div class="k">Curve Cap</div><div id="curveTxt" class="v">--</div></div>
        </div>
        <div class="hv-box">
          <div class="hv-head">
            <span>Maverick Hybrid HV SOC &amp; Regen Headroom</span>
            <span id="hvMeta" class="muted">--</span>
          </div>
          <div class="meter">
            <div class="meter-row">
              <span class="muted">HV SOC</span>
              <div class="track"><div id="barHvSoc" class="fill fill-soc" style="width:0%"></div></div>
              <span id="txtHvSoc">-- %</span>
            </div>
            <div class="meter-row">
              <span class="muted">Headroom</span>
              <div class="track"><div id="barRegenHr" class="fill fill-headroom" style="width:100%"></div></div>
              <span id="txtRegenHr">100%</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-h">
        <span>Active Detections</span>
        <span id="detCount" class="muted">0 tracks</span>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>ID</th><th>Class</th><th>Light</th><th>Dist</th><th>Conf</th><th>Hits</th><th>Close</th><th>Flags</th></tr></thead>
          <tbody id="detBody"><tr><td colspan="8" class="muted">No active vision tracks</td></tr></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-h">
        <span>Maverick 12V Smart Power</span>
        <div class="badges">
          <span id="pwrSsh" class="pill st-clear" style="display:none">SSH</span>
          <span id="pwrWifi" class="pill st-clear">Wi-Fi: --</span>
        </div>
      </div>
      <div class="kv-grid">
        <div class="kv"><div class="k">12V (10s LPF)</div><div id="pwrVolt" class="v">-- V</div></div>
        <div class="kv"><div class="k">Offroad / Sleep</div><div id="pwrOff" class="v">-- s</div></div>
        <div class="kv"><div class="k">Energy</div><div id="pwrWh" class="v">-- Wh</div></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:12px;gap:8px;flex-wrap:wrap">
        <span id="pwrState" class="muted">State: UNKNOWN</span>
        <span id="pwrReason" class="muted">--</span>
      </div>
    </div>
  </div>
</div>
<script>
(function(){
  const STATE_META = {
    CLEAR: ["CLEAR", "st-clear"],
    MAP_PRE_COAST: ["MAP PRE-COAST", "st-coast"],
    VISION_CONFIRMED_BRAKING: ["BRAKING", "st-brake"],
    STOPPED_HOLD: ["HOLD", "st-hold"],
    YELLOW_COMMIT: ["YELLOW COMMIT", "st-yellow"],
    DRIVER_RELEASED_LATCHOUT: ["LATCHOUT", "st-latch"]
  };
  let streamOn = true;
  let useMetric = false;
  let lastOkMs = 0;
  let lastData = null;
  const STALE_MS = 2000;

  const wrap = document.getElementById("hudWrap");
  const staleBanner = document.getElementById("staleBanner");
  const staleBannerTxt = document.getElementById("staleBannerTxt");
  const staleAgeTxt = document.getElementById("staleAgeTxt");
  const img = document.getElementById("camImg");
  const camEmpty = document.getElementById("camEmpty");
  const streamBtn = document.getElementById("streamBtn");
  const unitBtn = document.getElementById("unitBtn");

  function esc(s){
    return String(s ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }

  function showStale(reason, ageLabel){
    wrap.classList.add("stale");
    staleBanner.classList.add("show");
    staleBannerTxt.textContent = reason;
    staleAgeTxt.textContent = ageLabel;
  }

  function clearStale(){
    wrap.classList.remove("stale");
    staleBanner.classList.remove("show");
  }

  img.onload = () => { camEmpty.style.display = "none"; };
  img.onerror = () => { if (streamOn) camEmpty.style.display = "block"; };
  streamBtn.onclick = () => {
    streamOn = !streamOn;
    if (streamOn) {
      img.src = "/stream.mjpg?t=" + Date.now();
      streamBtn.textContent = "Pause Cam";
    } else {
      img.removeAttribute("src");
      camEmpty.textContent = "Stream paused (zero encoder overhead)";
      camEmpty.style.display = "block";
      streamBtn.textContent = "Resume Cam";
    }
  };
  unitBtn.onclick = () => {
    useMetric = !useMetric;
    unitBtn.textContent = useMetric ? "Units: Metric (kph/m)" : "Units: US (mph/ft)";
    if (lastData) render(lastData);
  };

  function fmtDist(d){
    if (typeof d !== "number" || !isFinite(d) || d < 0) return "--";
    if (useMetric) return d.toFixed(1) + " m";
    return Math.round(d * 3.28084) + " ft";
  }
  function pctDist(d){ return (typeof d === "number" && isFinite(d) && d >= 0) ? Math.max(0, Math.min(100, (1 - d / 200) * 100)) : 0; }
  function fmtSpeed(mps){
    if (typeof mps !== "number" || !isFinite(mps) || mps < 0) return "--";
    if (useMetric) return (mps * 3.6).toFixed(0) + " kph";
    return (mps * 2.23694).toFixed(0) + " mph";
  }

  function render(data){
    lastData = data;
    const a = data.anticipate || {};
    const w = data.watchdog || {};
    const p = data.power || {};
    const e = data.ego || {};
    const h = data.system_health || {};
    const dets = data.detections || [];

    if (typeof data.state_age_s === "number" && data.state_age_s > 2.5) {
      showStale("STALE DAEMON TELEMETRY — anticipated stopped updating", data.state_age_s.toFixed(1) + "s old");
    } else {
      clearStale();
    }

    const stName = a.state_name || "CLEAR";
    const meta = STATE_META[stName] || [stName, "st-clear"];
    const stEl = document.getElementById("stateBadge");
    stEl.textContent = meta[0];
    stEl.className = "pill " + meta[1];

    const modeEl = document.getElementById("modeBadge");
    const safetyTripped = typeof a.reason === "string" && a.reason.indexOf("safety_invariant_trip") >= 0;
    if (safetyTripped) {
      modeEl.textContent = "SAFETY FALLBACK";
      modeEl.className = "pill pill-snow";
    } else if (!a.enabled) {
      modeEl.textContent = "DISABLED";
      modeEl.className = "pill st-clear";
    } else if (a.weather_shadow_latched) {
      modeEl.textContent = "SHADOW (WEATHER)";
      modeEl.className = "pill pill-snow";
    } else if (a.shadow_mode) {
      modeEl.textContent = "SHADOW";
      modeEl.className = "pill pill-shadow";
    } else if (h.openpilot_longitudinal === false) {
      modeEl.textContent = "ACTIVE (NO OP LONG!)";
      modeEl.className = "pill pill-warn";
    } else {
      modeEl.textContent = "ACTIVE";
      modeEl.className = "pill pill-live";
    }

    const weatherEl = document.getElementById("weatherBadge");
    const wTier = a.weather_tier_name || (a.weather_tier === 2 ? "SNOW_SHADOW" : a.weather_tier === 1 ? "WET" : "DRY");
    if (a.weather_shadow_latched || wTier === "SNOW_SHADOW") {
      weatherEl.textContent = "SNOW SHADOW";
      weatherEl.className = "pill pill-snow";
    } else if (wTier === "WET") {
      weatherEl.textContent = "WET";
      weatherEl.className = "pill pill-wet";
    } else {
      weatherEl.textContent = "DRY";
      weatherEl.className = "pill pill-dry";
    }

    const slEl = document.getElementById("slBadge");
    const slMph = typeof a.speed_limit_mph === "number" ? a.speed_limit_mph : 0;
    if (slMph > 0) {
      let off = 0;
      if (typeof a.speed_limit_target_mps === "number" && a.speed_limit_target_mps > 0) {
        off = Math.round(a.speed_limit_target_mps * 2.23694 - slMph);
      } else if (typeof e.speed_limit_offset_mph === "number") {
        off = Math.round(e.speed_limit_offset_mph);
      }
      slEl.textContent = off > 0 ? ("SL " + slMph + " (+" + off + ")") : ("SL " + slMph);
      slEl.style.display = "inline-flex";
    } else {
      slEl.style.display = "none";
    }

    document.getElementById("greenReadyBadge").style.display = a.green_light_ready ? "inline-flex" : "none";
    document.getElementById("queueBadge").style.display = a.queue_looming_active ? "inline-flex" : "none";

    const curveEl = document.getElementById("curveBadge");
    if (a.curve_active) {
      curveEl.style.display = "inline-flex";
      curveEl.textContent = "CURVE REGEN " + fmtSpeed(a.curve_v_target_mps);
    } else {
      curveEl.style.display = "none";
    }

    const wb = document.getElementById("watchdogBadge");
    const wMode = w.mode_name || a.watchdog_mode_name || "FULL_10HZ";
    const temp = (typeof w.cpu_temp_c === "number" && w.cpu_temp_c > 0) ? w.cpu_temp_c : (a.cpu_temp_c || 0);
    const hz = (typeof w.target_hz === "number") ? w.target_hz : (wMode === "FULL_10HZ" ? 10 : wMode === "THROTTLED_4HZ" ? 4 : 0);
    const inf = (typeof w.infer_ms === "number" && w.infer_ms > 0) ? w.infer_ms : (a.infer_ms || 0);
    wb.textContent = "CPU " + temp.toFixed(1) + "°C · " + hz.toFixed(0) + " Hz · " + inf.toFixed(0) + " ms";
    wb.className = "pill " + (wMode === "DISABLED" ? "pill-bad" : wMode === "THROTTLED_4HZ" ? "pill-warn" : "pill-ok");

    const opLongEl = document.getElementById("opLongBadge");
    if (h.openpilot_longitudinal === true) {
      opLongEl.textContent = "OP Long: ACTIVE";
      opLongEl.className = "pill pill-ok";
    } else if (h.openpilot_longitudinal === false) {
      opLongEl.textContent = "Stock ACC (No Braking)";
      opLongEl.className = "pill pill-warn";
    } else {
      opLongEl.textContent = "OP Long: --";
      opLongEl.className = "pill st-clear";
    }

    const rtEl = document.getElementById("rtLagBadge");
    if (h.selfdrived_lagging) {
      rtEl.textContent = "SYSTEM LAGGING!";
      rtEl.className = "pill pill-bad";
    } else if (typeof h.critical_cpu_max_perc === "number") {
      rtEl.textContent = "RT OK · Crit CPU " + Math.round(h.critical_cpu_max_perc) + "%";
      rtEl.className = "pill " + (h.critical_cpu_max_perc >= 85 ? "pill-warn" : "pill-ok");
    } else {
      rtEl.textContent = "RT: OK";
      rtEl.className = "pill pill-ok";
    }

    const visEl = document.getElementById("visFreshBadge");
    if (wMode === "DISABLED") {
      visEl.textContent = "Vision: OFF";
      visEl.className = "pill pill-bad";
    } else if (a.vision_stale) {
      visEl.textContent = "Vision: STALE";
      visEl.className = "pill pill-warn";
    } else if (h.worker_alive === false) {
      visEl.textContent = "Vision: WORKER DOWN";
      visEl.className = "pill pill-bad";
    } else {
      visEl.textContent = "Vision: " + wMode;
      visEl.className = "pill " + (wMode === "THROTTLED_4HZ" ? "pill-warn" : "pill-ok");
    }

    const mEl = document.getElementById("modelBadge");
    if (h.model_name) {
      mEl.textContent = "Model: " + h.model_name;
      mEl.className = "pill pill-ok";
    } else if (h.model_name === "") {
      mEl.textContent = "Model: --";
      mEl.className = "pill st-clear";
    } else {
      mEl.textContent = "Model: MISSING";
      mEl.className = "pill pill-bad";
    }

    const oEl = document.getElementById("osmBadge");
    if (h.osm_loaded === true) {
      oEl.textContent = "OSM: LOADED";
      oEl.className = "pill pill-ok";
    } else if (h.osm_loaded === false) {
      oEl.textContent = "OSM: MISSING";
      oEl.className = "pill pill-bad";
    } else {
      oEl.textContent = "OSM: --";
      oEl.className = "pill st-clear";
    }

    document.getElementById("camMeta").textContent = "Frame #" + (data.frame_seq || 0) + " · " + (data.active_clients || 0) + " viewer(s)";
    document.getElementById("vTarget").textContent = fmtSpeed(a.v_target_mps);
    document.getElementById("stopKind").textContent = a.stop_kind_name || "NONE";
    const confPct = typeof a.confidence === "number" ? Math.round(a.confidence * 100) + "%" : "--";
    document.getElementById("lightConf").textContent = (a.light_state_name || "UNKNOWN") + " · " + confPct;

    document.getElementById("nodeMeta").textContent = a.active_node_id ? ("OSM #" + a.active_node_id) : "Node: --";
    document.getElementById("txtOsm").textContent = fmtDist(a.map_dist_m);
    document.getElementById("txtVis").textContent = fmtDist(a.vision_dist_m);
    document.getElementById("txtFus").innerHTML = "<strong>" + esc(fmtDist(a.fused_dist_m)) + "</strong>";
    document.getElementById("barOsm").style.width = pctDist(a.map_dist_m) + "%";
    document.getElementById("barVis").style.width = pctDist(a.vision_dist_m) + "%";
    document.getElementById("barFus").style.width = pctDist(a.fused_dist_m) + "%";
    document.getElementById("reasonTxt").textContent = "Reason: " + (a.reason || "idle");

    const decel = typeof a.a_target_mps2 === "number" ? a.a_target_mps2 : 0;
    const decelMag = Math.max(0, Math.min(3.2, -decel));
    document.getElementById("decelVal").textContent = decel.toFixed(2) + " m/s²";
    document.getElementById("decelNeedle").style.left = ((decelMag / 3.2) * 100).toFixed(1) + "%";
    document.getElementById("actuateTxt").textContent = a.actuate ? "YES" : "NO";
    document.getElementById("vStopTxt").textContent = fmtDist(a.x_virtual_stop_m);
    document.getElementById("curveTxt").textContent = a.curve_active ? fmtSpeed(a.curve_v_target_mps) : "--";

    const soc = typeof a.hv_soc_perc === "number" && a.hv_soc_perc >= 0
      ? a.hv_soc_perc
      : (typeof e.hv_soc_perc === "number" && e.hv_soc_perc >= 0 ? e.hv_soc_perc : -1);
    const hr = typeof a.regen_headroom === "number" ? Math.max(0, Math.min(1, a.regen_headroom)) : 1;
    const hrPct = Math.round(hr * 100);
    document.getElementById("txtHvSoc").textContent = soc >= 0 ? soc.toFixed(0) + "%" : "-- %";
    document.getElementById("barHvSoc").style.width = (soc >= 0 ? Math.max(0, Math.min(100, soc)) : 0) + "%";
    document.getElementById("txtRegenHr").textContent = hrPct + "%";
    const hrBar = document.getElementById("barRegenHr");
    hrBar.style.width = hrPct + "%";
    hrBar.className = "fill " + (hr < 0.60 ? "fill-headroom-low" : hr < 0.85 ? "fill-headroom-warn" : "fill-headroom");
    const hvParts = [];
    if (typeof e.hv_volt_actual === "number" && e.hv_volt_actual > 0) hvParts.push(e.hv_volt_actual.toFixed(0) + "V");
    if (typeof e.hv_amps_actual === "number" && Math.abs(e.hv_amps_actual) > 0.1) hvParts.push(e.hv_amps_actual.toFixed(1) + "A");
    if (e.hv_power_flow_mode) hvParts.push(String(e.hv_power_flow_mode));
    document.getElementById("hvMeta").textContent = hvParts.length ? hvParts.join(" · ") : (soc >= 0 ? "Live HV" : "No HV telemetry");

    document.getElementById("detCount").textContent = dets.length + " track" + (dets.length === 1 ? "" : "s");
    const tbody = document.getElementById("detBody");
    if (!dets.length) {
      tbody.innerHTML = '<tr><td colspan="8" class="muted">No active vision tracks</td></tr>';
    } else {
      tbody.innerHTML = dets.map(d => {
        const flags = [];
        if (d.in_forward_cone) flags.push('<span class="tag">CONE</span>');
        if (d.right_of_path) flags.push('<span class="tag">R-PATH</span>');
        if (d.brake_lights_on) flags.push('<span class="tag">BRAKE</span>');
        if (d.speed_limit_mph > 0) flags.push('<span class="tag">SL ' + esc(d.speed_limit_mph) + '</span>');
        return "<tr><td>#" + esc(d.track_id ?? 0) + "</td><td>" + esc(d.cls || d.stop_kind_name || "--") + "</td><td>" +
          esc(d.light_state_name || "--") + "</td><td>" + esc(fmtDist(d.distance_m)) + "</td><td>" +
          Math.round((d.confidence || 0) * 100) + "%</td><td>" + esc(d.hits ?? 0) + "</td><td>" +
          ((Number(d.closing_rate_mps) || 0).toFixed(1)) + "</td><td>" + (flags.join("") || "--") + "</td></tr>";
      }).join("");
    }

    const vLpf = typeof p.voltage_lpf_v === "number" ? p.voltage_lpf_v : 0;
    const pState = p.state || "UNKNOWN";
    const isDev = Boolean(p.dev_stay_awake) || pState === "dev_stay_awake";
    const isPwrEnabled = p.enabled !== undefined ? Boolean(p.enabled) : (pState !== "disabled" && pState !== "UNKNOWN");
    document.getElementById("pwrVolt").textContent = vLpf > 0 ? vLpf.toFixed(2) + " V" : "-- V";
    const sleepIn = typeof p.shutdown_in_s === "number" && p.shutdown_in_s >= 0 ? (" · -" + Math.round(p.shutdown_in_s) + "s") : "";
    document.getElementById("pwrOff").textContent = Math.round(p.offroad_s || 0) + " s" + sleepIn;
    document.getElementById("pwrWh").textContent = (Number(p.energy_wh) || 0).toFixed(2) + " Wh";
    document.getElementById("pwrState").textContent = "State: " + pState + (isDev ? " (DEV 60m)" : "");
    document.getElementById("pwrReason").textContent = p.shutdown_reason || (isPwrEnabled ? "Guard active" : "Stock power");

    const sshEl = document.getElementById("pwrSsh");
    if (p.ssh_active || p.sync_lease_active) {
      sshEl.style.display = "inline-flex";
      sshEl.textContent = p.sync_lease_active ? "SYNC LEASE" : "SSH ACTIVE";
      sshEl.className = "pill pill-ok";
    } else {
      sshEl.style.display = "none";
    }

    const wifiEl = document.getElementById("pwrWifi");
    if (isPwrEnabled && !p.favorite_ssid && !p.home_wifi) {
      wifiEl.textContent = "NO HOME SSID!";
      wifiEl.className = "pill pill-warn";
    } else {
      wifiEl.textContent = p.home_wifi ? "Home Wi-Fi" : "Away";
      wifiEl.className = "pill " + (p.home_wifi ? "pill-ok" : "st-clear");
    }
  }

  async function poll(){
    if (!document.hidden) {
      try {
        const res = await fetch("/api/state", {cache: "no-store"});
        if (res.ok) {
          lastOkMs = Date.now();
          render(await res.json());
        } else {
          showStale("HUD API ERROR (HTTP " + res.status + ")", "ERR");
        }
      } catch (_e) {
        const ageS = lastOkMs > 0 ? ((Date.now() - lastOkMs) / 1000).toFixed(1) + "s" : "OFFLINE";
        showStale("DISCONNECTED / STALE TELEMETRY — comma four unreachable", ageS);
      }
      if (lastOkMs > 0 && (Date.now() - lastOkMs) > STALE_MS) {
        const ageS = ((Date.now() - lastOkMs) / 1000).toFixed(1) + "s";
        showStale("DISCONNECTED / STALE TELEMETRY (>2s)", ageS);
      }
    }
    setTimeout(poll, 250);
  }
  poll();
})();
</script>
</body>
</html>
"""


class HudStateStore:
  """Thread-safe telemetry & MJPEG frame store with lazy serialization when idle."""

  def __init__(self, stream_hz: float = DEFAULT_STREAM_HZ, max_stream_clients: int = MAX_STREAM_CLIENTS) -> None:
    self._start_monotonic = time.monotonic()
    self._stream_hz = max(MIN_STREAM_HZ, min(MAX_STREAM_HZ, float(stream_hz)))
    self._max_stream_clients = max(1, int(max_stream_clients))
    self._state_lock = threading.Lock()

    # Raw references updated cheaply in O(1) on 10 Hz daemon ticks (zero serialization when idle!)
    self._raw_decision: Any = None
    self._raw_watchdog: Any = None
    self._raw_power: Any = None
    self._raw_detections: tuple[Any, ...] = ()
    self._raw_map_anchor: Any = None
    self._raw_ego: Any = None
    self._raw_system_health: Any = None
    self._state_version: int = 0
    self._state_updated_mono: float | None = None

    # Lazily materialized JSON-safe snapshot cache
    self._cached_version: int = -1
    self._cached_anticipate: dict[str, Any] = _normalize_anticipate_dict({})
    self._cached_watchdog: dict[str, Any] = _normalize_watchdog_dict({})
    self._cached_power: dict[str, Any] = _normalize_power_dict({})
    self._cached_detections: list[dict[str, Any]] = []
    self._cached_map_anchor: dict[str, Any] | None = None
    self._cached_ego: dict[str, Any] | None = None
    self._cached_system_health: dict[str, Any] = _default_system_health()

    self._client_lock = threading.Lock()
    self._active_clients = 0

    self._frame_cond = threading.Condition()
    self._latest_jpeg: bytes | None = None
    self._frame_seq = 0
    self._frame_ts = 0.0
    self._closed = False

  @property
  def stream_hz(self) -> float:
    return self._stream_hz

  @property
  def max_stream_clients(self) -> int:
    return self._max_stream_clients

  def try_add_client(self) -> bool:
    with self._client_lock:
      if self._active_clients >= self._max_stream_clients:
        return False
      self._active_clients += 1
      return True

  def add_client(self) -> int:
    with self._client_lock:
      self._active_clients += 1
      return self._active_clients

  def remove_client(self) -> int:
    with self._client_lock:
      self._active_clients = max(0, self._active_clients - 1)
      return self._active_clients

  def active_client_count(self) -> int:
    with self._client_lock:
      return self._active_clients

  def has_clients(self) -> bool:
    with self._client_lock:
      return self._active_clients > 0

  def update_state(
    self,
    *,
    decision: Any = None,
    watchdog: Any = None,
    power: Any = None,
    detections: Sequence[Any] | None = None,
    map_anchor: Any = ...,
    ego: Any = ...,
    system_health: Any = ...,
  ) -> None:
    """Record latest telemetry references in O(1) without eager JSON/dict serialization."""
    now_mono = time.monotonic()
    with self._state_lock:
      if decision is not None:
        self._raw_decision = decision
      if watchdog is not None:
        self._raw_watchdog = watchdog
      if power is not None:
        self._raw_power = dict(power) if isinstance(power, Mapping) else power
      if detections is not None:
        self._raw_detections = tuple(detections)
      if map_anchor is not ...:
        self._raw_map_anchor = map_anchor
      if ego is not ...:
        self._raw_ego = ego
      if system_health is not ...:
        self._raw_system_health = dict(system_health) if isinstance(system_health, Mapping) else system_health
      self._state_version += 1
      self._state_updated_mono = now_mono

  def update_frame(self, jpeg_bytes: bytes, timestamp_s: float | None = None) -> int:
    if not jpeg_bytes:
      return self._frame_seq
    ts = time.monotonic() if timestamp_s is None else float(timestamp_s)
    with self._frame_cond:
      self._latest_jpeg = bytes(jpeg_bytes)
      self._frame_seq += 1
      self._frame_ts = ts
      seq = self._frame_seq
      self._frame_cond.notify_all()
      return seq

  def wait_for_frame(self, last_seq: int, timeout_s: float = 1.0) -> tuple[int, bytes | None]:
    with self._frame_cond:
      if not self._closed and self._frame_seq == last_seq:
        self._frame_cond.wait(timeout=timeout_s)
      if self._closed or self._latest_jpeg is None or self._frame_seq == last_seq:
        return last_seq, None
      return self._frame_seq, self._latest_jpeg

  def close(self) -> None:
    with self._frame_cond:
      self._closed = True
      self._frame_cond.notify_all()

  def _materialize_locked(self) -> None:
    if self._cached_version == self._state_version:
      return
    if self._raw_decision is not None:
      raw_d = _to_jsonable(self._raw_decision)
      self._cached_anticipate = _normalize_anticipate_dict(raw_d) if isinstance(raw_d, dict) else _normalize_anticipate_dict({})
    else:
      self._cached_anticipate = _normalize_anticipate_dict({})

    if self._raw_watchdog is not None:
      raw_w = _to_jsonable(self._raw_watchdog)
      self._cached_watchdog = _normalize_watchdog_dict(raw_w) if isinstance(raw_w, dict) else _normalize_watchdog_dict({})
    else:
      self._cached_watchdog = _normalize_watchdog_dict({})

    if self._raw_power is not None:
      raw_p = _to_jsonable(self._raw_power)
      self._cached_power = _normalize_power_dict(raw_p) if isinstance(raw_p, dict) else _normalize_power_dict({})
    else:
      self._cached_power = _normalize_power_dict({})

    self._cached_detections = [
      d for d in (_to_jsonable(item) for item in self._raw_detections) if isinstance(d, dict)
    ]

    if self._raw_map_anchor is not None:
      raw_m = _to_jsonable(self._raw_map_anchor)
      self._cached_map_anchor = raw_m if isinstance(raw_m, dict) else None
    else:
      self._cached_map_anchor = None

    if self._raw_ego is not None:
      raw_e = _to_jsonable(self._raw_ego)
      self._cached_ego = raw_e if isinstance(raw_e, dict) else None
    else:
      self._cached_ego = None

    raw_h = _to_jsonable(self._raw_system_health) if self._raw_system_health is not None else None
    self._cached_system_health = _normalize_system_health_dict(
      raw_h if isinstance(raw_h, dict) else None,
      anticipate=self._cached_anticipate,
      watchdog=self._cached_watchdog,
      ego=self._cached_ego,
    )
    self._cached_version = self._state_version

  def snapshot(self, hud_port: int) -> dict[str, Any]:
    now_mono = time.monotonic()
    with self._state_lock:
      self._materialize_locked()
      anticipate = dict(self._cached_anticipate)
      watchdog = dict(self._cached_watchdog)
      power = dict(self._cached_power)
      detections = list(self._cached_detections)
      map_anchor = dict(self._cached_map_anchor) if self._cached_map_anchor is not None else None
      ego = dict(self._cached_ego) if self._cached_ego is not None else None
      system_health = dict(self._cached_system_health)
      state_version = self._state_version
      state_age_s = (
        round(max(0.0, now_mono - self._state_updated_mono), 3)
        if self._state_updated_mono is not None
        else None
      )
    with self._frame_cond:
      frame_seq = self._frame_seq
    return {
      "ok": True,
      "uptime_s": round(now_mono - self._start_monotonic, 3),
      "hud_port": int(hud_port),
      "active_clients": self.active_client_count(),
      "max_clients": self._max_stream_clients,
      "stream_hz": self._stream_hz,
      "frame_seq": frame_seq,
      "state_version": state_version,
      "state_age_s": state_age_s,
      "anticipate": anticipate,
      "watchdog": watchdog,
      "power": power,
      "system_health": system_health,
      "map_anchor": map_anchor,
      "ego": ego,
      "detections": detections,
    }


class _AnticipateThreadingHTTPServer(ThreadingHTTPServer):
  allow_reuse_address = True
  daemon_threads = True

  def __init__(
    self,
    server_address: tuple[str, int],
    request_handler_class: type[BaseHTTPRequestHandler],
    store: HudStateStore,
    stop_event: threading.Event,
  ) -> None:
    self.store = store
    self.stop_event = stop_event
    super().__init__(server_address, request_handler_class)


class _HudRequestHandler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
    # Keep on-device daemon stdout/stderr clean during driving.
    return

  def _send_bytes(self, status: HTTPStatus, content_type: str, body: bytes) -> None:
    self.send_response(int(status))
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
    self.send_header("Connection", "close")
    self.end_headers()
    self.wfile.write(body)

  def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    self._send_bytes(status, "application/json; charset=utf-8", body)

  def _handle_mjpeg_stream(self, max_frames: int | None) -> None:
    srv: _AnticipateThreadingHTTPServer = self.server  # type: ignore[assignment]
    store = srv.store
    stop_event = srv.stop_event
    min_interval_s = 1.0 / store.stream_hz

    if not store.try_add_client():
      self._send_json(
        HTTPStatus.SERVICE_UNAVAILABLE,
        {
          "ok": False,
          "error": "max_stream_clients_reached",
          "max_clients": store.max_stream_clients,
        },
      )
      return

    try:
      self.send_response(int(HTTPStatus.OK))
      self.send_header(
        "Content-Type",
        f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY.decode('ascii')}",
      )
      self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
      self.send_header("Pragma", "no-cache")
      self.send_header("Connection", "close")
      self.end_headers()

      last_seq = 0
      last_send_t = 0.0
      sent = 0

      while not stop_event.is_set():
        if max_frames is not None and sent >= max_frames:
          break
        if sent > 0:
          elapsed = time.monotonic() - last_send_t
          if elapsed < min_interval_s and stop_event.wait(timeout=min_interval_s - elapsed):
            break

        seq, frame = store.wait_for_frame(last_seq, timeout_s=0.25)
        if frame is None:
          continue

        header = (
          b"--" + MJPEG_BOUNDARY + b"\r\n"
          + b"Content-Type: image/jpeg\r\n"
          + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
        )
        try:
          self.wfile.write(header)
          self.wfile.write(frame)
          self.wfile.write(b"\r\n")
          self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
          break

        last_seq = seq
        last_send_t = time.monotonic()
        sent += 1
    finally:
      store.remove_client()
      self.close_connection = True

  def do_GET(self) -> None:
    srv: _AnticipateThreadingHTTPServer = self.server  # type: ignore[assignment]
    parsed = urlparse(self.path)
    route = parsed.path

    if route in ("/", "/index.html"):
      self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
      return

    if route == "/health":
      self._send_json(
        HTTPStatus.OK,
        {
          "status": "ok",
          "service": "anticipate_hud",
          "port": srv.server_port,
          "active_clients": srv.store.active_client_count(),
          "max_clients": srv.store.max_stream_clients,
        },
      )
      return

    if route == "/api/state":
      self._send_json(HTTPStatus.OK, srv.store.snapshot(srv.server_port))
      return

    if route == "/stream.mjpg":
      qs = parse_qs(parsed.query)
      max_frames: int | None = None
      if "max_frames" in qs:
        try:
          max_frames = max(1, int(qs["max_frames"][0]))
        except (ValueError, TypeError):
          max_frames = None
      self._handle_mjpeg_stream(max_frames=max_frames)
      return

    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not_found", "path": route})


class AnticipateHudServer:
  """Live Wi-Fi Debug HUD HTTP/MJPEG server (default port 8090)."""

  def __init__(
    self,
    host: str = DEFAULT_HUD_HOST,
    port: int = DEFAULT_HUD_PORT,
    stream_hz: float = DEFAULT_STREAM_HZ,
    max_stream_clients: int = MAX_STREAM_CLIENTS,
    poll_interval: float = DEFAULT_SERVE_POLL_INTERVAL_S,
  ) -> None:
    self._host = host
    self._requested_port = int(port)
    self._poll_interval = max(0.1, float(poll_interval))
    self._store = HudStateStore(stream_hz=stream_hz, max_stream_clients=max_stream_clients)
    self._stop_event = threading.Event()
    self._httpd: _AnticipateThreadingHTTPServer | None = None
    self._thread: threading.Thread | None = None
    self._lifecycle_lock = threading.Lock()

  @property
  def host(self) -> str:
    return self._host

  @property
  def port(self) -> int:
    if self._httpd is not None:
      return int(self._httpd.server_port)
    return self._requested_port

  @property
  def stream_hz(self) -> float:
    return self._store.stream_hz

  @property
  def is_running(self) -> bool:
    return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

  def has_clients(self) -> bool:
    """True only when >= 1 viewer is connected to `/stream.mjpg`."""
    return self._store.has_clients()

  def active_client_count(self) -> int:
    return self._store.active_client_count()

  def update_state(
    self,
    *,
    decision: Any = None,
    watchdog: Any = None,
    power: Any = None,
    detections: Sequence[Any] | None = None,
    map_anchor: Any = ...,
    ego: Any = ...,
    system_health: Any = ...,
  ) -> None:
    self._store.update_state(
      decision=decision,
      watchdog=watchdog,
      power=power,
      detections=detections,
      map_anchor=map_anchor,
      ego=ego,
      system_health=system_health,
    )

  def update_frame(self, jpeg_bytes: bytes, timestamp_s: float | None = None) -> int:
    """Publish a pre-encoded JPEG frame to connected MJPEG clients."""
    return self._store.update_frame(jpeg_bytes, timestamp_s=timestamp_s)

  def push_rgb_frame(
    self,
    rgb_frame: Any,
    *,
    quality: int = 75,
    timestamp_s: float | None = None,
  ) -> bool:
    """Encode and publish an RGB frame ONLY when >= 1 HUD viewer is connected.

    Returns False immediately (zero encoding overhead) when `has_clients()` is False.
    """
    if not self.has_clients():
      return False
    encoded = encode_rgb_to_jpeg(rgb_frame, quality=quality)
    if not encoded:
      return False
    self._store.update_frame(encoded, timestamp_s=timestamp_s)
    return True

  def get_state_snapshot(self) -> dict[str, Any]:
    return self._store.snapshot(self.port)

  def start(self) -> None:
    with self._lifecycle_lock:
      if self._httpd is not None:
        return
      self._stop_event.clear()
      self._store = (
        HudStateStore(stream_hz=self._store.stream_hz, max_stream_clients=self._store.max_stream_clients)
        if self._store._closed
        else self._store
      )
      httpd = _AnticipateThreadingHTTPServer(
        (self._host, self._requested_port),
        _HudRequestHandler,
        self._store,
        self._stop_event,
      )
      self._httpd = httpd
      self._thread = threading.Thread(
        target=httpd.serve_forever,
        kwargs={"poll_interval": self._poll_interval},
        name="anticipate_hud_server",
        daemon=True,
      )
      self._thread.start()

  def stop(self, timeout_s: float = 3.0) -> None:
    with self._lifecycle_lock:
      self._stop_event.set()
      self._store.close()
      httpd = self._httpd
      thread = self._thread
      self._httpd = None
      self._thread = None

    if httpd is not None:
      try:
        httpd.shutdown()
      finally:
        httpd.server_close()
    if thread is not None and thread.is_alive():
      thread.join(timeout=timeout_s)

  def __enter__(self) -> AnticipateHudServer:
    self.start()
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    self.stop()
