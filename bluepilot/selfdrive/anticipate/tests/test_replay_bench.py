"""Unit tests for PC offline replay & Graduation-Gate evaluation harness."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from bluepilot.selfdrive.anticipate.map_anchor import OsmNodeRecord, OsmSpatialIndex
from bluepilot.selfdrive.anticipate.replay_bench import (
  RealRouteLoader,
  ScenarioMetrics,
  build_default_synthetic_suite,
  evaluate_graduation_gates,
  generate_svg_telemetry_plot,
  replay_real_route,
  run_synthetic_scenario,
  run_synthetic_suite,
)
from bluepilot.selfdrive.anticipate.types import StopKind


def _baseline_scenario_metrics(**overrides: object) -> ScenarioMetrics:
  defaults: dict[str, object] = {
    "name": "test_case",
    "description": "synthetic unit metric",
    "frames_run": 100,
    "distance_miles": 10.0,
    "states_visited": ["CLEAR", "MAP_PRE_COAST", "VISION_CONFIRMED_BRAKING", "STOPPED_HOLD"],
    "peak_decel_mps2": 1.4,
    "peak_jerk_mps3": 0.9,
    "first_vision_lock_dist_m": 135.0,
    "expected_vision_lock": True,
    "locked_by_90m": True,
    "false_braking_events": 0,
    "override_frames": 10,
    "override_released_frames": 10,
    "relatch_events": 0,
    "p95_infer_ms": 42.0,
    "max_cpu_temp_c": 65.0,
    "max_modeld_drops": 0,
    "watchdog_disabled_frames": 0,
    "stopped_cleanly": True,
    "passed": True,
  }
  defaults.update(overrides)
  return ScenarioMetrics(**defaults)  # type: ignore[arg-type]


class TestReplayBenchSyntheticSuite(unittest.TestCase):
  def test_full_synthetic_suite_passes_all_four_gates(self) -> None:
    report, traces = run_synthetic_suite()

    self.assertEqual(report.source, "synthetic_suite")
    self.assertEqual(report.planner_backend, "AnticipatePlanner")
    self.assertTrue(report.all_gates_passed, f"Report failed: {report.to_dict()}")
    self.assertEqual(set(report.gates.keys()), {
      "compute_safety",
      "false_positive_rate",
      "detection_range",
      "override_safety",
    })
    for gate_name, gate in report.gates.items():
      self.assertTrue(gate.passed, f"Gate {gate_name} failed: {gate.detail}")

    by_name = {s.name: s for s in report.scenarios}
    self.assertIn("STOPPED_HOLD", by_name["mapped_stop_45mph"].states_visited)
    self.assertIn("STOPPED_HOLD", by_name["occluded_stop_sign"].states_visited)
    self.assertIn("STOPPED_HOLD", by_name["unmapped_construction_stop"].states_visited)
    self.assertEqual(by_name["green_light_pass_through"].false_braking_events, 0)
    self.assertIn("STOPPED_HOLD", by_name["yellow_dilemma_stop"].states_visited)
    self.assertIn("YELLOW_COMMIT", by_name["yellow_dilemma_commit"].states_visited)
    self.assertIn("DRIVER_RELEASED_LATCHOUT", by_name["gas_pedal_override"].states_visited)
    self.assertEqual(by_name["gas_pedal_override"].relatch_events, 0)
    self.assertGreater(by_name["thermal_watchdog_and_fp_cruise"].watchdog_disabled_frames, 0)
    # v2 synthetic scenarios all present and passing
    v2_names = (
      "snow_shadow_esp_latch",
      "wet_road_decel_softening",
      "high_soc_regen_ceiling_glide",
      "stop_ahead_w3_1_rural_night",
      "red_left_straight_through_clear",
      "speed_limit_55_to_35_early_regen",
      "smart_green_chime_blocked_vs_clear",
      "distant_stopped_queue_looming",
    )
    for name in v2_names:
      with self.subTest(v2_scenario=name):
        self.assertIn(name, by_name)
        self.assertTrue(by_name[name].passed, f"v2 scenario {name} failed: {by_name[name].notes}")

    # Verify key v2 telemetry invariants on recorded traces
    self.assertTrue(traces["snow_shadow_esp_latch"][-1].weather_shadow_latched)
    self.assertLessEqual(by_name["wet_road_decel_softening"].peak_decel_mps2, 1.40)
    self.assertLess(min(r.regen_headroom for r in traces["high_soc_regen_ceiling_glide"]), 0.75)
    self.assertNotIn("STOPPED_HOLD", by_name["stop_ahead_w3_1_rural_night"].states_visited)
    self.assertEqual(by_name["red_left_straight_through_clear"].false_braking_events, 0)
    self.assertTrue(any(r.speed_limit_mph == 35 for r in traces["speed_limit_55_to_35_early_regen"]))
    self.assertTrue(any(r.green_light_ready for r in traces["smart_green_chime_blocked_vs_clear"]))
    self.assertTrue(any(r.queue_looming_active for r in traces["distant_stopped_queue_looming"]))
    self.assertEqual(len(traces), len(report.scenarios))

    # Verify JSON report export round-trip
    with tempfile.TemporaryDirectory() as tmp:
      out_json = Path(tmp) / "graduation_report.json"
      report.save_json(out_json)
      loaded = json.loads(out_json.read_text(encoding="utf-8"))
      self.assertTrue(loaded["all_gates_passed"])
      self.assertEqual(len(loaded["scenarios"]), len(report.scenarios))

  def test_svg_telemetry_plot_and_annotated_export(self) -> None:
    specs = [s for s in build_default_synthetic_suite() if s.name == "mapped_stop_45mph"]
    with tempfile.TemporaryDirectory() as tmp:
      svg_dir = Path(tmp) / "plots"
      vid_dir = Path(tmp) / "videos"
      report, traces = run_synthetic_suite(specs=specs, svg_dir=svg_dir, video_dir=vid_dir)
      self.assertTrue(report.all_gates_passed)

      svg_file = svg_dir / "mapped_stop_45mph.svg"
      self.assertTrue(svg_file.is_file())
      svg_text = svg_file.read_text(encoding="utf-8")
      self.assertIn("<svg", svg_text)
      self.assertIn("polyline", svg_text)
      self.assertIn("mapped_stop_45mph", svg_text)

      # Empty trace also writes clean SVG placeholder without crashing
      empty_svg = generate_svg_telemetry_plot("empty_case", [], Path(tmp) / "empty.svg")
      self.assertTrue(empty_svg.is_file())
      self.assertIn("Empty trace", empty_svg.read_text(encoding="utf-8"))

      # Either MP4 (cv2) or keyframe PNG (PIL) should exist in video_dir
      exported_media = list(vid_dir.glob("mapped_stop_45mph*"))
      self.assertTrue(len(exported_media) >= 1, "Expected annotated video or keyframe PNG artifact")
      self.assertGreater(len(traces["mapped_stop_45mph"]), 50)


class TestGraduationGateEvaluation(unittest.TestCase):
  def test_compute_safety_gate_fails_on_latency_drops_or_thermal_miss(self) -> None:
    g_lat = evaluate_graduation_gates([_baseline_scenario_metrics(p95_infer_ms=210.0)])
    self.assertFalse(g_lat["compute_safety"].passed)

    g_drop = evaluate_graduation_gates([_baseline_scenario_metrics(max_modeld_drops=2)])
    self.assertFalse(g_drop["compute_safety"].passed)

    g_therm = evaluate_graduation_gates([_baseline_scenario_metrics(max_cpu_temp_c=87.0, watchdog_disabled_frames=0)])
    self.assertFalse(g_therm["compute_safety"].passed)

  def test_false_positive_rate_gate_threshold(self) -> None:
    # 1 FP over 50 miles = 2.0 / 100 mi -> FAIL (>= 1.0)
    g_fail = evaluate_graduation_gates([_baseline_scenario_metrics(distance_miles=50.0, false_braking_events=1)])
    self.assertFalse(g_fail["false_positive_rate"].passed)
    self.assertAlmostEqual(g_fail["false_positive_rate"].metric_value, 2.0, places=2)

    # 1 FP over 150 miles = 0.667 / 100 mi -> PASS (< 1.0)
    g_pass = evaluate_graduation_gates([_baseline_scenario_metrics(distance_miles=150.0, false_braking_events=1)])
    self.assertTrue(g_pass["false_positive_rate"].passed)

  def test_detection_range_gate_threshold(self) -> None:
    # 8/10 locked by 90m = 80% -> FAIL (< 90%)
    samples = [_baseline_scenario_metrics(locked_by_90m=(i < 8)) for i in range(10)]
    g_fail = evaluate_graduation_gates(samples)
    self.assertFalse(g_fail["detection_range"].passed)
    self.assertAlmostEqual(g_fail["detection_range"].metric_value, 80.0, places=1)

    # 9/10 locked by 90m = 90% -> PASS
    samples_ok = [_baseline_scenario_metrics(locked_by_90m=(i < 9)) for i in range(10)]
    g_pass = evaluate_graduation_gates(samples_ok)
    self.assertTrue(g_pass["detection_range"].passed)

  def test_override_safety_gate_requires_100_percent_and_zero_relatch(self) -> None:
    g_miss = evaluate_graduation_gates([_baseline_scenario_metrics(override_frames=10, override_released_frames=9)])
    self.assertFalse(g_miss["override_safety"].passed)

    g_relatch = evaluate_graduation_gates([_baseline_scenario_metrics(override_frames=10, override_released_frames=10, relatch_events=1)])
    self.assertFalse(g_relatch["override_safety"].passed)


class TestRealRouteLoaderAndReplay(unittest.TestCase):
  def test_real_route_jsonl_sidecar_with_osm_index_runs_shadow_mode(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      route_dir = root / "2026-12-20--09-00-00--0"
      route_dir.mkdir()

      # Build a compact OSM SQLite DB with a stop sign 120m north of route start
      db_path = root / "maverick_stops.sqlite"
      base_lat, base_lon = 37.3349, -122.0090
      stop_lat = base_lat + (120.0 / 111_132.0)
      with OsmSpatialIndex(db_path, read_only=False) as idx:
        assert idx._conn is not None
        OsmSpatialIndex.create_schema(idx._conn)
        idx._detect_rtree()
        idx.insert_nodes([
          OsmNodeRecord(
            node_id=501,
            lat=stop_lat,
            lon=base_lon,
            kind=StopKind.STOP_SIGN,
            bearing_deg=0.0,
            oneway=False,
            way_id=42,
            speed_limit_mps=18.0,
          )
        ])

      # Write 15 frames of telemetry.jsonl approaching north at 18 m/s
      lines: list[str] = []
      for i in range(15):
        t_s = i * 0.1
        traveled = 18.0 * t_s
        lines.append(json.dumps({
          "timestamp_s": t_s,
          "v_ego_mps": 18.0,
          "a_ego_mps2": 0.0,
          "lat": base_lat + (traveled / 111_132.0),
          "lon": base_lon,
          "bearing_deg": 0.0,
          "yaw_rate_rad_s": 0.0,
          "gas_pressed": False,
          "brake_pressed": False,
          "cruise_enabled": True,
          "v_cruise_mps": 18.0,
          "cpu_temp_c": 61.0,
          "modeld_exec_ms": 17.0,
        }))
      (route_dir / "telemetry.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

      loader = RealRouteLoader(route_dir, osm_index_path=db_path)
      discovered = loader.discover_files()
      self.assertIsNotNone(discovered["jsonl"])

      svg_out = root / "route_plot.svg"
      report, trace = replay_real_route(route_dir, osm_index_path=db_path, svg_path=svg_out)
      self.assertEqual(report.total_frames, 15)
      self.assertTrue(report.all_gates_passed)
      # Real route replay runs in Shadow Mode -> actuate must stay False everywhere
      self.assertTrue(all(not rec.actuate for rec in trace))
      # OSM anchor was matched -> MAP_PRE_COAST recorded in shadow telemetry
      self.assertIn("MAP_PRE_COAST", report.scenarios[0].states_visited)
      self.assertTrue(svg_out.is_file())

  def test_empty_route_dir_raises_file_not_found(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      loader = RealRouteLoader(tmp)
      with self.assertRaises(FileNotFoundError):
        list(loader.iter_frames())

  def test_single_scenario_runner_executes_cleanly(self) -> None:
    spec = [s for s in build_default_synthetic_suite() if s.name == "gas_pedal_override"][0]
    metrics, trace, _ = run_synthetic_scenario(spec)
    self.assertTrue(metrics.passed)
    self.assertGreater(metrics.override_frames, 0)
    self.assertEqual(metrics.override_frames, metrics.override_released_frames)
    self.assertEqual(metrics.relatch_events, 0)
    self.assertEqual(len(trace), metrics.frames_run)


if __name__ == "__main__":
  unittest.main()
