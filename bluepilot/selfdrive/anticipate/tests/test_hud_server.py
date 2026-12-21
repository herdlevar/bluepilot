"""Unit tests for the Maverick Anticipatory Pilot Wi-Fi Debug HUD server (port 8090)."""

from __future__ import annotations

import http.client
import json
import threading
import time
import unittest
from unittest import mock

from bluepilot.selfdrive.anticipate.hud_server import (
  AnticipateHudServer,
  DEFAULT_HUD_PORT,
  encode_rgb_to_jpeg,
)
from bluepilot.selfdrive.anticipate.types import (
  AnticipateDecision,
  AnticipateStateCode,
  AudioCue,
  EgoState,
  MapAnchor,
  StopKind,
  TrafficLightState,
  VisionDetection,
  WatchdogMode,
  WatchdogStatus,
  WeatherTier,
)


def _http_get(port: int, path: str, timeout: float = 3.0) -> tuple[int, dict[str, str], bytes]:
  conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
  try:
    conn.request("GET", path)
    resp = conn.getresponse()
    body = resp.read()
    headers = {k.lower(): v for k, v in resp.getheaders()}
    return resp.status, headers, body
  finally:
    conn.close()


class TestAnticipateHudServer(unittest.TestCase):
  def setUp(self) -> None:
    self.server = AnticipateHudServer(host="127.0.0.1", port=0, stream_hz=5.0)
    self.server.start()

  def tearDown(self) -> None:
    self.server.stop()

  def test_default_port_avoids_bp_portal_conflict(self) -> None:
    self.assertEqual(DEFAULT_HUD_PORT, 8090)
    self.assertNotIn(DEFAULT_HUD_PORT, (8088, 8089))

  def test_health_endpoint_and_zero_clients(self) -> None:
    status, headers, body = _http_get(self.server.port, "/health")
    self.assertEqual(status, 200)
    self.assertIn("application/json", headers.get("content-type", ""))
    data = json.loads(body.decode("utf-8"))
    self.assertEqual(data["status"], "ok")
    self.assertEqual(data["service"], "anticipate_hud")
    self.assertEqual(data["port"], self.server.port)
    self.assertEqual(data["active_clients"], 0)
    # Health probe must never trip the active-client gate.
    self.assertFalse(self.server.has_clients())

  def test_root_dashboard_offline_html_contains_expected_sections(self) -> None:
    status, headers, body = _http_get(self.server.port, "/")
    self.assertEqual(status, 200)
    self.assertIn("text/html", headers.get("content-type", ""))
    html = body.decode("utf-8")

    # Zero external CDN dependencies (must work 100% offline on comma hotspot).
    self.assertNotIn("http://", html)
    self.assertNotIn("https://", html)
    self.assertNotIn("cdn.", html.lower())

    for marker in (
      "/stream.mjpg",
      "/api/state",
      "MAP PRE-COAST",
      "BRAKING",
      "HOLD",
      "YELLOW COMMIT",
      "SHADOW",
      "CURVE REGEN",
      "-0.8..-1.5 Regen",
      "Friction",
      "OSM vs Vision Distance",
      "Active Detections",
      "Maverick 12V Smart Power",
      "weatherBadge",
      "SNOW SHADOW",
      "HV SOC",
      "Headroom",
      "slBadge",
      "greenReadyBadge",
      "QUEUE LOOMING",
    ):
      self.assertIn(marker, html)

  def test_unknown_route_returns_404(self) -> None:
    status, _, body = _http_get(self.server.port, "/does-not-exist")
    self.assertEqual(status, 404)
    payload = json.loads(body.decode("utf-8"))
    self.assertFalse(payload["ok"])
    self.assertEqual(payload["error"], "not_found")

  def test_api_state_reflects_updated_dataclasses_and_power_dict(self) -> None:
    decision = AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=True,
      actuate=False,
      state=AnticipateStateCode.VISION_CONFIRMED_BRAKING,
      stop_kind=StopKind.STOP_SIGN,
      light_state=TrafficLightState.UNKNOWN,
      map_dist_m=64.5,
      vision_dist_m=61.2,
      fused_dist_m=62.0,
      confidence=0.91,
      v_target_mps=11.5,
      a_target_mps2=-1.25,
      x_virtual_stop_m=59.2,
      should_stop=True,
      active_node_id=987654321,
      latchout_active=False,
      watchdog_mode=WatchdogMode.FULL_10HZ,
      cpu_temp_c=63.4,
      infer_ms=42.1,
      audio_cue=AudioCue.SOFT_LOCK_TICK,
      curve_v_target_mps=14.0,
      curve_active=True,
      reason="osm+vision stop confirmed",
      timestamp_s=1234.5,
    )
    watchdog = WatchdogStatus(
      mode=WatchdogMode.FULL_10HZ,
      target_hz=10.0,
      cpu_temp_c=63.4,
      infer_ms=42.1,
      modeld_dropped_frames=0,
      modeld_exec_ms=11.2,
      healthy=True,
      reason="nominal",
      timestamp_s=1234.5,
    )
    det = VisionDetection(
      track_id=7,
      cls="stop_sign",
      stop_kind=StopKind.STOP_SIGN,
      confidence=0.91,
      distance_m=61.2,
      in_forward_cone=True,
      right_of_path=True,
      hits=9,
      closing_rate_mps=13.2,
      timestamp_s=1234.5,
    )
    anchor = MapAnchor(
      node_id=987654321,
      lat=37.3318,
      lon=-122.0312,
      kind=StopKind.STOP_SIGN,
      d_map_m=64.5,
    )
    ego = EgoState(v_ego_mps=13.5, timestamp_s=1234.5)
    power = {
      "state": "home_wifi_window",
      "voltage_lpf_v": 12.52,
      "offroad_s": 48.0,
      "energy_wh": 0.35,
      "home_wifi": True,
      "shutdown_reason": None,
    }

    self.server.update_state(
      decision=decision,
      watchdog=watchdog,
      power=power,
      detections=[det],
      map_anchor=anchor,
      ego=ego,
    )

    status, headers, body = _http_get(self.server.port, "/api/state")
    self.assertEqual(status, 200)
    self.assertIn("application/json", headers.get("content-type", ""))
    data = json.loads(body.decode("utf-8"))

    self.assertTrue(data["ok"])
    self.assertEqual(data["hud_port"], self.server.port)
    self.assertEqual(data["anticipate"]["state_name"], "VISION_CONFIRMED_BRAKING")
    self.assertEqual(data["anticipate"]["stop_kind_name"], "STOP_SIGN")
    self.assertAlmostEqual(data["anticipate"]["fused_dist_m"], 62.0, places=2)
    self.assertAlmostEqual(data["anticipate"]["a_target_mps2"], -1.25, places=2)
    self.assertTrue(data["anticipate"]["shadow_mode"])
    self.assertTrue(data["anticipate"]["curve_active"])
    self.assertAlmostEqual(data["anticipate"]["curve_v_target_mps"], 14.0, places=2)

    self.assertEqual(data["watchdog"]["mode_name"], "FULL_10HZ")
    self.assertAlmostEqual(data["watchdog"]["cpu_temp_c"], 63.4, places=1)
    self.assertEqual(data["power"]["state"], "home_wifi_window")
    self.assertAlmostEqual(data["power"]["voltage_lpf_v"], 12.52, places=2)
    self.assertTrue(data["power"]["home_wifi"])
    self.assertEqual(len(data["detections"]), 1)
    self.assertEqual(data["detections"][0]["track_id"], 7)
    self.assertEqual(data["map_anchor"]["node_id"], 987654321)
    self.assertAlmostEqual(data["ego"]["v_ego_mps"], 13.5, places=2)

  def test_api_state_exposes_v2_weather_hv_speed_limit_green_and_queue_fields(self) -> None:
    decision = AnticipateDecision(
      valid=True,
      enabled=True,
      shadow_mode=True,
      actuate=False,
      state=AnticipateStateCode.MAP_PRE_COAST,
      stop_kind=StopKind.STOPPED_VEHICLE,
      weather_tier=WeatherTier.SNOW_SHADOW,
      weather_shadow_latched=True,
      regen_headroom=0.58,
      hv_soc_perc=74.5,
      speed_limit_mph=35,
      speed_limit_target_mps=40.0 * 0.44704,
      green_light_ready=True,
      queue_looming_active=True,
      audio_cue=AudioCue.GREEN_LIGHT_CHIME,
    )
    ego = EgoState(
      v_ego_mps=16.0,
      hv_soc_perc=74.5,
      hv_volt_actual=216.0,
      hv_amps_actual=-28.5,
      hv_power_flow_mode="REGEN",
      speed_limit_offset_mph=5,
    )
    det = VisionDetection(
      track_id=12,
      cls="speed_limit",
      stop_kind=StopKind.SPEED_LIMIT,
      confidence=0.92,
      distance_m=48.0,
      speed_limit_mph=35,
    )
    self.server.update_state(decision=decision, detections=[det], ego=ego)

    status, _, body = _http_get(self.server.port, "/api/state")
    self.assertEqual(status, 200)
    data = json.loads(body.decode("utf-8"))
    ant = data["anticipate"]
    self.assertEqual(ant["weather_tier"], int(WeatherTier.SNOW_SHADOW))
    self.assertEqual(ant["weather_tier_name"], "SNOW_SHADOW")
    self.assertTrue(ant["weather_shadow_latched"])
    self.assertAlmostEqual(ant["regen_headroom"], 0.58, places=2)
    self.assertAlmostEqual(ant["hv_soc_perc"], 74.5, places=1)
    self.assertEqual(ant["speed_limit_mph"], 35)
    self.assertAlmostEqual(ant["speed_limit_target_mps"], 40.0 * 0.44704, places=3)
    self.assertTrue(ant["green_light_ready"])
    self.assertTrue(ant["queue_looming_active"])
    self.assertEqual(ant["audio_cue_name"], "GREEN_LIGHT_CHIME")
    self.assertEqual(data["detections"][0]["speed_limit_mph"], 35)
    self.assertAlmostEqual(data["ego"]["hv_volt_actual"], 216.0, places=1)

  def test_zero_client_idle_gate_skips_jpeg_encoding(self) -> None:
    self.assertFalse(self.server.has_clients())
    self.assertEqual(self.server.active_client_count(), 0)

    with mock.patch("bluepilot.selfdrive.anticipate.hud_server.encode_rgb_to_jpeg") as mock_encode:
      pushed = self.server.push_rgb_frame(object())
      self.assertFalse(pushed)
      mock_encode.assert_not_called()

  def test_encode_rgb_to_jpeg_produces_valid_jpeg_when_pillow_available(self) -> None:
    try:
      import numpy as np
      import PIL  # noqa: F401
    except ImportError:
      self.skipTest("numpy/PIL not installed")
    rgb = np.zeros((16, 24, 3), dtype=np.uint8)
    rgb[:, :, 1] = 180
    jpeg = encode_rgb_to_jpeg(rgb, quality=75)
    self.assertIsNotNone(jpeg)
    assert jpeg is not None
    self.assertTrue(jpeg.startswith(b"\xff\xd8"))
    self.assertTrue(jpeg.endswith(b"\xff\xd9"))

  def test_mjpeg_stream_tracks_clients_and_delivers_frames(self) -> None:
    frame1 = b"\xff\xd8\xff\xe0FAKE_JPEG_FRAME_ONE\xff\xd9"
    frame2 = b"\xff\xd8\xff\xe0FAKE_JPEG_FRAME_TWO\xff\xd9"

    client_connected = threading.Event()
    received_bytes: list[bytes] = []
    received_headers: dict[str, str] = {}
    errors: list[Exception] = []

    def reader() -> None:
      conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=5.0)
      try:
        conn.request("GET", "/stream.mjpg?max_frames=2")
        resp = conn.getresponse()
        received_headers.update({k.lower(): v for k, v in resp.getheaders()})
        client_connected.set()
        received_bytes.append(resp.read())
      except Exception as exc:
        errors.append(exc)
        client_connected.set()
      finally:
        conn.close()

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    # Wait until the server registers the stream viewer.
    deadline = time.monotonic() + 2.5
    while not self.server.has_clients() and time.monotonic() < deadline:
      time.sleep(0.02)

    self.assertTrue(self.server.has_clients())
    self.assertEqual(self.server.active_client_count(), 1)

    # Push frame 1 immediately, then frame 2 via push_rgb_frame while client is active.
    self.server.update_frame(frame1)
    self.assertTrue(client_connected.wait(timeout=2.5))

    with mock.patch(
      "bluepilot.selfdrive.anticipate.hud_server.encode_rgb_to_jpeg",
      return_value=frame2,
    ) as mock_encode:
      # Small delay so frame 1 is consumed before frame 2 overwrites latest buffer.
      time.sleep(0.08)
      self.assertTrue(self.server.push_rgb_frame(object()))
      mock_encode.assert_called_once()

    t.join(timeout=3.0)
    self.assertFalse(t.is_alive())
    self.assertEqual(errors, [])

    # Wait briefly for handler finally block to decrement active client count back to 0.
    deadline = time.monotonic() + 2.0
    while self.server.has_clients() and time.monotonic() < deadline:
      time.sleep(0.02)

    self.assertFalse(self.server.has_clients())
    self.assertEqual(self.server.active_client_count(), 0)

    self.assertIn("multipart/x-mixed-replace", received_headers.get("content-type", ""))
    self.assertIn("boundary=frame", received_headers.get("content-type", ""))

    stream_payload = b"".join(received_bytes)
    self.assertIn(frame1, stream_payload)
    self.assertIn(frame2, stream_payload)
    self.assertIn(f"Content-Length: {len(frame1)}".encode("ascii"), stream_payload)
    self.assertIn(f"Content-Length: {len(frame2)}".encode("ascii"), stream_payload)
    self.assertEqual(stream_payload.count(b"--frame\r\n"), 2)

  def test_stop_unblocks_active_stream_client_cleanly(self) -> None:
    done = threading.Event()

    def long_reader() -> None:
      conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=3.0)
      try:
        conn.request("GET", "/stream.mjpg")
        resp = conn.getresponse()
        resp.read()
      except Exception:
        pass
      finally:
        conn.close()
        done.set()

    t = threading.Thread(target=long_reader, daemon=True)
    t.start()

    deadline = time.monotonic() + 2.0
    while not self.server.has_clients() and time.monotonic() < deadline:
      time.sleep(0.02)
    self.assertTrue(self.server.has_clients())

    t0 = time.monotonic()
    self.server.stop(timeout_s=2.0)
    elapsed = time.monotonic() - t0
    self.assertLess(elapsed, 2.0)
    self.assertTrue(done.wait(timeout=2.0))

  def test_lazy_zero_client_serialization_system_health_and_stale_banner(self) -> None:
    import bluepilot.selfdrive.anticipate.hud_server as hud_mod

    # Calling update_state() repeatedly with 0 clients must NOT call _to_jsonable eagerly
    with mock.patch.object(hud_mod, "_to_jsonable", wraps=hud_mod._to_jsonable) as spy_jsonable:
      for i in range(25):
        self.server.update_state(
          decision=AnticipateDecision(valid=True, enabled=True, shadow_mode=True, timestamp_s=float(i)),
          ego=EgoState(v_ego_mps=15.0, timestamp_s=float(i)),
          system_health={
            "selfdrived_lagging": False,
            "openpilot_longitudinal": True,
            "model_name": "yolo11n_160x320_fp32.onnx",
            "osm_loaded": True,
            "worker_alive": True,
          },
        )
      self.assertEqual(spy_jsonable.call_count, 0)

    # Materializes lazily on /api/state request
    st, _, body = _http_get(self.server.port, "/api/state")
    self.assertEqual(st, 200)
    data = json.loads(body.decode("utf-8"))
    self.assertTrue(data["system_health"]["osm_loaded"])
    self.assertTrue(data["system_health"]["worker_alive"])
    self.assertEqual(data["system_health"]["model_name"], "yolo11n_160x320_fp32.onnx")

    # Root HTML contains stale/disconnected banner & US units toggle
    _, _, html_bytes = _http_get(self.server.port, "/")
    html = html_bytes.decode("utf-8")
    self.assertIn("DISCONNECTED", html)

  def test_mjpeg_stream_caps_at_max_two_clients_returning_503(self) -> None:
    held_conns: list[http.client.HTTPConnection] = []
    threads: list[threading.Thread] = []

    def _hold_stream() -> None:
      conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=3.0)
      held_conns.append(conn)
      try:
        conn.request("GET", "/stream.mjpg")
        resp = conn.getresponse()
        resp.read(32)
      except Exception:
        pass

    for _ in range(2):
      t = threading.Thread(target=_hold_stream, daemon=True)
      t.start()
      threads.append(t)

    deadline = time.monotonic() + 2.5
    while self.server.active_client_count() < 2 and time.monotonic() < deadline:
      time.sleep(0.02)
    self.assertEqual(self.server.active_client_count(), 2)

    st3, _, _ = _http_get(self.server.port, "/stream.mjpg")
    self.assertEqual(st3, 503)

    self.server.stop(timeout_s=2.0)
    for c in held_conns:
      try:
        c.close()
      except Exception:
        pass
    for t in threads:
      t.join(timeout=2.0)


if __name__ == "__main__":
  unittest.main()
