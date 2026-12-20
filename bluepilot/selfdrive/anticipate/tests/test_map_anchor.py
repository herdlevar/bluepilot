"""Unit tests for offline OSM spatial index, ENU/path projection, and index builder."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import urllib.error

from bluepilot.selfdrive.anticipate.build_osm_index import (
  PbfStopExtractor,
  build_index_from_json_file,
  build_index_from_pbf,
  build_overpass_query,
  fetch_overpass_json,
  main as build_osm_main,
  parse_maxspeed_mps,
  parse_overpass_json,
)
from bluepilot.selfdrive.anticipate.map_anchor import (
  MapAnchorTracker,
  OsmNodeRecord,
  OsmSpatialIndex,
  angular_diff_deg,
  enu_to_ego_frame,
  haversine_m,
  latlon_to_local_enu,
  project_point_onto_path,
)
from bluepilot.selfdrive.anticipate.types import StopKind

# Reference origin (arbitrary neutral test coordinates)
_REF_LAT = 45.500000
_REF_LON = -122.650000


def _offset_latlon(ref_lat: float, ref_lon: float, east_m: float, north_m: float) -> tuple[float, float]:
  """Inverse of local ENU for generating exact test node coordinates."""
  d_lat = north_m / 111_132.954
  d_lon = east_m / (111_319.491 * math.cos(math.radians(ref_lat)))
  return ref_lat + d_lat, ref_lon + d_lon


class TestGeoAndPathMath(unittest.TestCase):
  def test_enu_and_haversine_accuracy(self) -> None:
    lat_n, lon_n = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=100.0)
    east, north = latlon_to_local_enu(lat_n, lon_n, _REF_LAT, _REF_LON)
    self.assertAlmostEqual(east, 0.0, delta=0.2)
    self.assertAlmostEqual(north, 100.0, delta=0.5)
    self.assertAlmostEqual(haversine_m(_REF_LAT, _REF_LON, lat_n, lon_n), 100.0, delta=0.5)

    lat_e, lon_e = _offset_latlon(_REF_LAT, _REF_LON, east_m=80.0, north_m=0.0)
    east2, north2 = latlon_to_local_enu(lat_e, lon_e, _REF_LAT, _REF_LON)
    self.assertAlmostEqual(east2, 80.0, delta=0.5)
    self.assertAlmostEqual(north2, 0.0, delta=0.2)

  def test_enu_to_ego_frame_all_cardinals(self) -> None:
    # Northbound (0 deg): +North is +x forward, +East is +y right
    x, y = enu_to_ego_frame(east_m=3.0, north_m=100.0, bearing_deg=0.0)
    self.assertAlmostEqual(x, 100.0, places=5)
    self.assertAlmostEqual(y, 3.0, places=5)

    # Eastbound (90 deg): +East is +x forward, -North (South) is +y right
    x, y = enu_to_ego_frame(east_m=100.0, north_m=-3.0, bearing_deg=90.0)
    self.assertAlmostEqual(x, 100.0, places=5)
    self.assertAlmostEqual(y, 3.0, places=5)

    # Southbound (180 deg): -North is +x forward, -East (West) is +y right
    x, y = enu_to_ego_frame(east_m=-3.0, north_m=-100.0, bearing_deg=180.0)
    self.assertAlmostEqual(x, 100.0, places=5)
    self.assertAlmostEqual(y, 3.0, places=5)

    # Westbound (270 deg): -East is +x forward, +North is +y right
    x, y = enu_to_ego_frame(east_m=-100.0, north_m=3.0, bearing_deg=270.0)
    self.assertAlmostEqual(x, 100.0, places=5)
    self.assertAlmostEqual(y, 3.0, places=5)

  def test_angular_diff_wraparound(self) -> None:
    self.assertAlmostEqual(angular_diff_deg(355.0, 5.0), 10.0, places=5)
    self.assertAlmostEqual(angular_diff_deg(5.0, 355.0), 10.0, places=5)
    self.assertAlmostEqual(angular_diff_deg(0.0, 180.0), 180.0, places=5)
    self.assertAlmostEqual(angular_diff_deg(90.0, 270.0), 180.0, places=5)
    self.assertAlmostEqual(angular_diff_deg(15.0, 45.0), 30.0, places=5)

  def test_project_point_onto_curved_path(self) -> None:
    # Right-curving 90-degree arc of radius 100m in openpilot (+x fwd, +y right)
    radius = 100.0
    angles = [math.radians(a) for a in range(0, 61, 5)]
    path_x = [radius * math.sin(a) for a in angles]
    path_y = [radius * (1.0 - math.cos(a)) for a in angles]

    # Place a point at 45 deg along arc, shifted 1.5m to the right (inside of right turn)
    a_test = math.radians(45.0)
    qx = (radius - 1.5) * math.sin(a_test)
    qy = radius - (radius - 1.5) * math.cos(a_test)
    arc_s, lat_y, tan_deg = project_point_onto_path(qx, qy, path_x, path_y)

    expected_arc = radius * a_test  # ~78.54m (longer than straight chord ~76.5m)
    self.assertAlmostEqual(arc_s, expected_arc, delta=0.8)
    self.assertAlmostEqual(lat_y, 1.5, delta=0.25)
    self.assertAlmostEqual(tan_deg, 45.0, delta=3.0)


class TestOsmSpatialIndexAndTracker(unittest.TestCase):
  def test_missing_db_degrades_gracefully(self) -> None:
    idx = OsmSpatialIndex("/nonexistent/path/maverick_missing.sqlite")
    self.assertFalse(idx.is_available)
    self.assertEqual(idx.query_radius(_REF_LAT, _REF_LON, 220.0), [])
    tracker = MapAnchorTracker(idx)
    self.assertIsNone(tracker.update(_REF_LAT, _REF_LON, bearing_deg=0.0, v_ego_mps=15.0))

  def test_side_street_and_opposing_direction_rejection(self) -> None:
    # Ego driving North (bearing = 0 deg) from (_REF_LAT, _REF_LON)
    n_ego_lat, n_ego_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=1.2, north_m=110.0)
    n_side_lat, n_side_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=7.5, north_m=70.0)
    n_opp_lat, n_opp_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=-1.5, north_m=60.0)
    n_cross_lat, n_cross_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=1.0, north_m=50.0)
    n_behind_lat, n_behind_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=-15.0)
    n_far_lat, n_far_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=260.0)

    records = [
      OsmNodeRecord(node_id=101, lat=n_ego_lat, lon=n_ego_lon, kind=StopKind.STOP_SIGN, bearing_deg=5.0),
      OsmNodeRecord(node_id=102, lat=n_side_lat, lon=n_side_lon, kind=StopKind.STOP_SIGN, bearing_deg=None),
      OsmNodeRecord(node_id=103, lat=n_opp_lat, lon=n_opp_lon, kind=StopKind.STOP_SIGN, bearing_deg=180.0),
      OsmNodeRecord(node_id=104, lat=n_cross_lat, lon=n_cross_lon, kind=StopKind.TRAFFIC_SIGNAL, bearing_deg=90.0),
      OsmNodeRecord(node_id=105, lat=n_behind_lat, lon=n_behind_lon, kind=StopKind.STOP_SIGN, bearing_deg=0.0),
      OsmNodeRecord(node_id=106, lat=n_far_lat, lon=n_far_lon, kind=StopKind.STOP_SIGN, bearing_deg=0.0),
    ]
    with OsmSpatialIndex.create_in_memory(records) as idx:
      self.assertEqual(idx.count_nodes(), 6)
      tracker = MapAnchorTracker(idx, query_radius_m=220.0, max_lateral_offset_m=4.5, max_heading_delta_deg=35.0)
      candidates = tracker.query_candidates(_REF_LAT, _REF_LON, bearing_deg=0.0, v_ego_mps=15.0)
      self.assertEqual([c.node_id for c in candidates], [101])
      anchor = tracker.update(_REF_LAT, _REF_LON, bearing_deg=0.0, v_ego_mps=15.0)
      self.assertIsNotNone(anchor)
      assert anchor is not None
      self.assertEqual(anchor.node_id, 101)
      self.assertAlmostEqual(anchor.d_map_m, 110.0, delta=0.6)
      self.assertAlmostEqual(anchor.lateral_y_m, 1.2, delta=0.2)
      self.assertAlmostEqual(anchor.heading_delta_deg, 5.0, delta=0.1)

  def test_heading_delta_boundary_35_deg(self) -> None:
    lat, lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=90.0)
    records = [
      OsmNodeRecord(node_id=201, lat=lat, lon=lon, kind=StopKind.STOP_SIGN, bearing_deg=34.0),
      OsmNodeRecord(node_id=202, lat=lat, lon=lon, kind=StopKind.STOP_SIGN, bearing_deg=36.0),
    ]
    with OsmSpatialIndex.create_in_memory(records) as idx:
      tracker = MapAnchorTracker(idx, max_heading_delta_deg=35.0)
      candidates = tracker.query_candidates(_REF_LAT, _REF_LON, bearing_deg=0.0)
      self.assertEqual([c.node_id for c in candidates], [201])

  def test_curved_modelv2_path_matches_node_around_bend(self) -> None:
    # Curved road bending right (radius 120m): at 40 deg, straight-line lateral_y ~ 28m (> 4.5m!),
    # so straight-line check rejects it, while curved modelV2 path matches it accurately!
    radius = 120.0
    angles = [math.radians(a) for a in range(0, 56, 5)]
    path_x = [radius * math.sin(a) for a in angles]
    path_y = [radius * (1.0 - math.cos(a)) for a in angles]

    a_node = math.radians(40.0)
    node_north = radius * math.sin(a_node)
    node_east = radius * (1.0 - math.cos(a_node))  # ~28.1m east!
    n_lat, n_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=node_east, north_m=node_north)

    records = [
      OsmNodeRecord(node_id=301, lat=n_lat, lon=n_lon, kind=StopKind.TRAFFIC_SIGNAL, bearing_deg=40.0),
    ]
    with OsmSpatialIndex.create_in_memory(records) as idx:
      tracker = MapAnchorTracker(idx)
      # Without path: straight-line lateral_y (~28m) rejects it
      self.assertIsNone(tracker.update(_REF_LAT, _REF_LON, bearing_deg=0.0))
      # With curved modelV2 path: matches accurately with true arc distance
      anchor = tracker.update(_REF_LAT, _REF_LON, bearing_deg=0.0, path_x=path_x, path_y=path_y)
      self.assertIsNotNone(anchor)
      assert anchor is not None
      self.assertEqual(anchor.node_id, 301)
      self.assertLess(abs(anchor.lateral_y_m), 1.0)
      self.assertAlmostEqual(anchor.d_map_m, radius * a_node, delta=1.2)
      self.assertLess(anchor.heading_delta_deg, 5.0)

  def test_nearest_ordering_multiple_nodes(self) -> None:
    lat1, lon1 = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=140.0)
    lat2, lon2 = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.5, north_m=65.0)
    records = [
      OsmNodeRecord(node_id=401, lat=lat1, lon=lon1, kind=StopKind.TRAFFIC_SIGNAL),
      OsmNodeRecord(node_id=402, lat=lat2, lon=lon2, kind=StopKind.STOP_SIGN),
    ]
    with OsmSpatialIndex.create_in_memory(records) as idx:
      tracker = MapAnchorTracker(idx)
      candidates = tracker.query_candidates(_REF_LAT, _REF_LON, bearing_deg=0.0)
      self.assertEqual([c.node_id for c in candidates], [402, 401])


class TestBuildOsmIndex(unittest.TestCase):
  def test_parse_maxspeed(self) -> None:
    self.assertAlmostEqual(parse_maxspeed_mps("35 mph"), 35.0 * 0.44704, places=3)
    self.assertAlmostEqual(parse_maxspeed_mps("50 km/h"), 50.0 / 3.6, places=3)
    self.assertAlmostEqual(parse_maxspeed_mps("60"), 60.0 / 3.6, places=3)
    self.assertEqual(parse_maxspeed_mps(None), 0.0)
    self.assertEqual(parse_maxspeed_mps("signals"), 0.0)

  def test_build_overpass_query_bbox_and_state(self) -> None:
    q_bbox = build_overpass_query(bbox=(45.0, -123.0, 46.0, -122.0))
    self.assertIn("45.000000,-123.000000,46.000000,-122.000000", q_bbox)
    self.assertIn("traffic_signals", q_bbox)
    self.assertIn("level_crossing", q_bbox)

    q_state = build_overpass_query(state="Oregon")
    self.assertIn('area["name"="Oregon"]', q_state)

    with self.assertRaises(ValueError):
      build_overpass_query()

  def test_overpass_json_to_sqlite_roundtrip(self) -> None:
    n1_lat, n1_lon = _REF_LAT, _REF_LON
    n2_lat, n2_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=100.0)
    n3_lat, n3_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=150.0)

    sample_overpass = {
      "elements": [
        {"type": "node", "id": 1, "lat": n1_lat, "lon": n1_lon},
        {
          "type": "node",
          "id": 2,
          "lat": n2_lat,
          "lon": n2_lon,
          "tags": {"highway": "stop", "direction": "forward"},
        },
        {
          "type": "node",
          "id": 3,
          "lat": n3_lat,
          "lon": n3_lon,
          "tags": {"railway": "level_crossing"},
        },
        {
          "type": "way",
          "id": 5000,
          "nodes": [1, 2, 3],
          "tags": {"highway": "residential", "maxspeed": "35 mph", "oneway": "no"},
        },
      ]
    }
    records = parse_overpass_json(sample_overpass)
    self.assertEqual(len(records), 2)
    stop_rec = next(r for r in records if r.node_id == 2)
    self.assertEqual(stop_rec.kind, StopKind.STOP_SIGN)
    self.assertIsNotNone(stop_rec.bearing_deg)
    assert stop_rec.bearing_deg is not None
    self.assertAlmostEqual(stop_rec.bearing_deg, 0.0, delta=0.5)
    self.assertAlmostEqual(stop_rec.speed_limit_mps, 35.0 * 0.44704, delta=0.05)

    rail_rec = next(r for r in records if r.node_id == 3)
    self.assertEqual(rail_rec.kind, StopKind.RAILWAY_CROSSING)
    self.assertIsNone(rail_rec.bearing_deg)

    with tempfile.TemporaryDirectory() as tmpdir:
      src_json = Path(tmpdir) / "sample.osm.json"
      dst_db = Path(tmpdir) / "stops.sqlite"
      src_json.write_text(json.dumps(sample_overpass), encoding="utf-8")

      count = build_index_from_json_file(src_json, dst_db)
      self.assertEqual(count, 2)
      self.assertTrue(dst_db.is_file())

      with OsmSpatialIndex(dst_db, read_only=True) as idx:
        self.assertTrue(idx.is_available)
        self.assertEqual(idx.count_nodes(), 2)
        tracker = MapAnchorTracker(idx)
        anchor = tracker.update(n1_lat, n1_lon, bearing_deg=0.0, v_ego_mps=12.0)
        self.assertIsNotNone(anchor)
        assert anchor is not None
        self.assertEqual(anchor.node_id, 2)
        self.assertEqual(anchor.kind, StopKind.STOP_SIGN)
        self.assertAlmostEqual(anchor.d_map_m, 100.0, delta=1.0)

  def test_pbf_stop_extractor_matches_overpass_and_clips_bbox(self) -> None:
    n1_lat, n1_lon = _REF_LAT, _REF_LON
    n2_lat, n2_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=100.0)
    n3_lat, n3_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=80.0, north_m=100.0)
    n4_lat, n4_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=80.0, north_m=200.0)

    extractor = PbfStopExtractor()
    extractor.on_node(10, n2_lat, n2_lon, {"highway": "stop", "direction": "forward"})
    extractor.on_node(11, n3_lat, n3_lon, {"highway": "traffic_signals"})
    extractor.on_node(12, n4_lat, n4_lon, {"railway": "level_crossing"})
    extractor.on_node(99, n1_lat, n1_lon, {"amenity": "bench"})  # ignored

    # Northbound way (oneway=yes, 35 mph) carrying stop #10
    extractor.on_way(
      501,
      [(1, n1_lat, n1_lon), (10, n2_lat, n2_lon)],
      {"highway": "secondary", "oneway": "yes", "maxspeed": "35 mph"},
    )
    # Reverse oneway (-1) eastbound geometry carrying signal #11 -> traffic travels West (270 deg)
    extractor.on_way(
      502,
      [(10, n2_lat, n2_lon), (11, n3_lat, n3_lon)],
      {"highway": "primary", "oneway": "-1", "maxspeed": "40 mph"},
    )
    # Non-highway way ignored
    extractor.on_way(503, [(11, n3_lat, n3_lon), (12, n4_lat, n4_lon)], {"railway": "rail"})

    records = extractor.build_records()
    self.assertEqual([r.node_id for r in records], [10, 11, 12])

    rec_stop = records[0]
    self.assertEqual(rec_stop.kind, StopKind.STOP_SIGN)
    self.assertTrue(rec_stop.oneway)
    self.assertEqual(rec_stop.way_id, 501)
    assert rec_stop.bearing_deg is not None
    self.assertAlmostEqual(rec_stop.bearing_deg, 0.0, delta=0.5)
    self.assertAlmostEqual(rec_stop.speed_limit_mps, 35.0 * 0.44704, delta=0.05)

    rec_sig = records[1]
    self.assertEqual(rec_sig.kind, StopKind.TRAFFIC_SIGNAL)
    self.assertTrue(rec_sig.oneway)
    assert rec_sig.bearing_deg is not None
    self.assertAlmostEqual(rec_sig.bearing_deg, 270.0, delta=0.5)

    rec_rr = records[2]
    self.assertEqual(rec_rr.kind, StopKind.RAILWAY_CROSSING)
    self.assertIsNone(rec_rr.bearing_deg)
    self.assertEqual(rec_rr.way_id, 0)

    # Bbox clip excludes node outside box
    clipped = PbfStopExtractor(bbox=(n1_lat - 0.0005, n1_lon - 0.0005, n2_lat + 0.0002, n1_lon + 0.0005))
    clipped.on_node(10, n2_lat, n2_lon, {"highway": "stop"})
    clipped.on_node(11, n3_lat, n3_lon, {"highway": "traffic_signals"})
    self.assertEqual([r.node_id for r in clipped.build_records()], [10])

  def test_build_index_from_pbf_with_mocked_osmium_and_errors(self) -> None:
    n1_lat, n1_lon = _REF_LAT, _REF_LON
    n2_lat, n2_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=120.0)
    n3_lat, n3_lon = _offset_latlon(_REF_LAT, _REF_LON, east_m=0.0, north_m=180.0)

    def _loc(lat: float, lon: float, valid: bool = True) -> object:
      return SimpleNamespace(lat=lat, lon=lon, valid=lambda: valid)

    fake_nodes = [
      SimpleNamespace(id=1, location=_loc(n1_lat, n1_lon), tags={}),
      SimpleNamespace(id=2, location=_loc(n2_lat, n2_lon), tags={"highway": "stop", "direction": "forward"}),
      SimpleNamespace(id=3, location=_loc(n3_lat, n3_lon), tags={"highway": "crossing"}),
      SimpleNamespace(id=4, location=_loc(0.0, 0.0, valid=False), tags={"highway": "give_way"}),
    ]
    fake_ways = [
      SimpleNamespace(
        id=9001,
        tags={"highway": "tertiary", "maxspeed": "25 mph", "oneway": "no"},
        nodes=[
          SimpleNamespace(ref=1, location=_loc(n1_lat, n1_lon)),
          SimpleNamespace(ref=2, location=_loc(n2_lat, n2_lon)),
          SimpleNamespace(ref=3, location=_loc(n3_lat, n3_lon)),
        ],
      ),
      SimpleNamespace(
        id=9002,
        tags={"building": "yes"},
        nodes=[SimpleNamespace(ref=1, location=_loc(n1_lat, n1_lon))],
      ),
    ]

    apply_calls: list[tuple[str, bool]] = []

    class _FakeSimpleHandler:
      def apply_file(self, filename: str, locations: bool = False) -> None:
        apply_calls.append((filename, locations))
        for n in fake_nodes:
          self.node(n)
        for w in fake_ways:
          self.way(w)

    fake_osmium = ModuleType("osmium")
    fake_osmium.SimpleHandler = _FakeSimpleHandler  # type: ignore[attr-defined]

    with tempfile.TemporaryDirectory() as tmpdir:
      pbf_file = Path(tmpdir) / "washington-latest.osm.pbf"
      empty_pbf = Path(tmpdir) / "empty.osm.pbf"
      dst_db = Path(tmpdir) / "wa_stops.sqlite"
      pbf_file.write_bytes(b"fake-pbf-header")
      empty_pbf.write_bytes(b"")

      # Missing & 0-byte PBF errors fail clearly before importing osmium
      with self.assertRaises(FileNotFoundError):
        build_index_from_pbf(Path(tmpdir) / "missing.osm.pbf", dst_db)
      with self.assertRaises(ValueError):
        build_index_from_pbf(empty_pbf, dst_db)

      # Missing osmium raises actionable ImportError
      with mock.patch.dict(sys.modules, {"osmium": None}):
        with self.assertRaises(ImportError) as ctx:
          build_index_from_pbf(pbf_file, dst_db)
        self.assertIn("pip install osmium", str(ctx.exception))

      # Full mocked osmium round-trip via CLI --pbf -> SQLite R-Tree -> MapAnchorTracker
      with mock.patch.dict(sys.modules, {"osmium": fake_osmium}):
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
          rc = build_osm_main(["--pbf", str(pbf_file), "--output", str(dst_db)])
        self.assertEqual(rc, 0)
        self.assertEqual(len(apply_calls), 1)
        self.assertTrue(apply_calls[0][1])  # locations=True
        self.assertIn("pbf:washington-latest.osm.pbf", buf.getvalue())

      with OsmSpatialIndex(dst_db, read_only=True) as idx:
        self.assertTrue(idx.is_available)
        self.assertEqual(idx.count_nodes(), 2)
        tracker = MapAnchorTracker(idx)
        anchor = tracker.update(n1_lat, n1_lon, bearing_deg=0.0, v_ego_mps=10.0)
        self.assertIsNotNone(anchor)
        assert anchor is not None
        self.assertEqual(anchor.node_id, 2)
        self.assertEqual(anchor.kind, StopKind.STOP_SIGN)
        self.assertAlmostEqual(anchor.d_map_m, 120.0, delta=1.0)
        self.assertAlmostEqual(anchor.speed_limit_mps, 25.0 * 0.44704, delta=0.05)

  def test_overpass_mirror_fallback_and_helpful_error(self) -> None:
    attempted: list[str] = []

    class _FakeResp:
      def __init__(self, payload: bytes) -> None:
        self._payload = payload

      def read(self) -> bytes:
        return self._payload

      def __enter__(self) -> _FakeResp:
        return self

      def __exit__(self, *args: object) -> None:
        return None

    def _urlopen_fallback(req: object, timeout: int = 180) -> _FakeResp:
      del timeout
      url = getattr(req, "full_url", "")
      attempted.append(url)
      if len(attempted) == 1:
        raise urllib.error.HTTPError(url, 502, "Bad Gateway", {}, None)  # type: ignore[arg-type]
      return _FakeResp(b'{"elements": []}')

    with mock.patch("urllib.request.urlopen", side_effect=_urlopen_fallback):
      result = fetch_overpass_json(
        "[out:json];out;",
        overpass_url="https://mirror1.example/api",
        mirrors=("https://mirror1.example/api", "https://mirror2.example/api"),
      )
    self.assertEqual(result, {"elements": []})
    self.assertEqual(attempted, ["https://mirror1.example/api", "https://mirror2.example/api"])

    # When all mirrors fail with 502, raise clear error suggesting Geofabrik --pbf
    def _urlopen_all_502(req: object, timeout: int = 180) -> _FakeResp:
      del timeout
      url = getattr(req, "full_url", "")
      raise urllib.error.HTTPError(url, 502, "Bad Gateway", {}, None)  # type: ignore[arg-type]

    with mock.patch("urllib.request.urlopen", side_effect=_urlopen_all_502):
      with self.assertRaises(RuntimeError) as ctx:
        fetch_overpass_json(
          "[out:json];out;",
          overpass_url="https://mirror1.example/api",
          mirrors=("https://mirror1.example/api", "https://mirror2.example/api"),
        )
    msg = str(ctx.exception)
    self.assertIn("502", msg)
    self.assertIn("--pbf", msg)
    self.assertIn("Geofabrik", msg)


if __name__ == "__main__":
  unittest.main()
