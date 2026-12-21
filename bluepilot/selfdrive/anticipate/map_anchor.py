"""Offline Regional OSM Stop & Signal Spatial Anchor.

Reads a compact SQLite R-Tree / indexed database of OSM stop signs, traffic
signals, yield signs, railway level crossings, and pedestrian crossings, then
projects candidate nodes into local ENU and openpilot ego/path coordinates
(`+x` forward, `+y` right) while rejecting side-street and opposing-lane nodes.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3

from .types import MapAnchor, OSM_TAG_TO_STOP_KIND, STOP_KIND_TO_OSM_TAG, StopKind

# WGS84 ellipsoid constants for sub-centimeter local ENU projection
_WGS84_A = 6_378_137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)
_MEAN_EARTH_RADIUS_M = 6_371_008.8


def angular_diff_deg(a_deg: float, b_deg: float) -> float:
  """Smallest absolute angular difference in degrees within [0, 180]."""
  return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def compass_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  """Initial compass bearing in degrees [0, 360) from (lat1, lon1) to (lat2, lon2)."""
  east_m, north_m = latlon_to_local_enu(lat2, lon2, lat1, lon1)
  if abs(east_m) < 1e-9 and abs(north_m) < 1e-9:
    return 0.0
  return math.degrees(math.atan2(east_m, north_m)) % 360.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  """Great-circle distance in meters between two WGS84 coordinates."""
  phi1 = math.radians(lat1)
  phi2 = math.radians(lat2)
  dphi = math.radians(lat2 - lat1)
  dlam = math.radians(lon2 - lon1)
  sin_dphi = math.sin(dphi * 0.5)
  sin_dlam = math.sin(dlam * 0.5)
  a = sin_dphi * sin_dphi + math.cos(phi1) * math.cos(phi2) * sin_dlam * sin_dlam
  return 2.0 * _MEAN_EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def latlon_to_local_enu(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
  """Convert target (lat, lon) to local tangent-plane (east_m, north_m) from ref."""
  ref_lat_rad = math.radians(ref_lat)
  sin_lat = math.sin(ref_lat_rad)
  cos_lat = math.cos(ref_lat_rad)
  denom = math.sqrt(max(1.0 - _WGS84_E2 * sin_lat * sin_lat, 1e-12))
  prime_vertical = _WGS84_A / denom
  meridional = _WGS84_A * (1.0 - _WGS84_E2) / (denom * denom * denom)
  d_lat_rad = math.radians(lat - ref_lat)
  d_lon_rad = math.radians(lon - ref_lon)
  north_m = d_lat_rad * meridional
  east_m = d_lon_rad * prime_vertical * cos_lat
  return east_m, north_m


def enu_to_ego_frame(east_m: float, north_m: float, bearing_deg: float) -> tuple[float, float]:
  """Convert local ENU (east_m, north_m) to openpilot ego frame (along_x_m, lateral_y_m).

  Convention matches openpilot `modelV2.position`: `+x` is forward along ego
  heading (`bearing_deg`, 0=North, 90=East), `+y` is to the right of ego.
  """
  theta = math.radians(bearing_deg)
  sin_t = math.sin(theta)
  cos_t = math.cos(theta)
  along_x = east_m * sin_t + north_m * cos_t
  lateral_y = east_m * cos_t - north_m * sin_t
  return along_x, lateral_y


def _prepare_path_polyline(
  path_x: Sequence[float],
  path_y: Sequence[float],
) -> tuple[list[float], list[float], list[float]] | None:
  """Deduplicate a predicted path polyline and precompute cumulative arc lengths once per tick."""
  n = min(len(path_x), len(path_y))
  if n < 2:
    return None

  pts_x: list[float] = []
  pts_y: list[float] = []
  if math.hypot(path_x[0], path_y[0]) > 0.1:
    pts_x.append(0.0)
    pts_y.append(0.0)
  for i in range(n):
    px = float(path_x[i])
    py = float(path_y[i])
    if not pts_x or math.hypot(px - pts_x[-1], py - pts_y[-1]) > 1e-4:
      pts_x.append(px)
      pts_y.append(py)

  if len(pts_x) < 2:
    return None

  cum_s = [0.0]
  for i in range(1, len(pts_x)):
    cum_s.append(cum_s[-1] + math.hypot(pts_x[i] - pts_x[i - 1], pts_y[i] - pts_y[i - 1]))
  return pts_x, pts_y, cum_s


def _project_point_onto_prepared_path(
  qx: float,
  qy: float,
  prepared: tuple[list[float], list[float], list[float]],
) -> tuple[float, float, float]:
  """Project ego-frame point (qx, qy) onto a precomputed path polyline."""
  pts_x, pts_y, cum_s = prepared
  best_dist_sq = math.inf
  best_s = qx
  best_lat = qy
  best_tan_deg = 0.0
  last_idx = len(pts_x) - 2

  for i in range(last_idx + 1):
    x0, y0 = pts_x[i], pts_y[i]
    dx = pts_x[i + 1] - x0
    dy = pts_y[i + 1] - y0
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-9:
      continue
    seg_len = math.sqrt(seg_len_sq)
    raw_t = ((qx - x0) * dx + (qy - y0) * dy) / seg_len_sq
    # Allow forward tangent extrapolation beyond the final modelV2 point and
    # slight backward projection on the first segment for nodes right at ego.
    if i == 0 and raw_t < 0.0:
      t = raw_t
    elif i == last_idx and raw_t > 1.0:
      t = raw_t
    else:
      t = max(0.0, min(1.0, raw_t))

    cx = x0 + t * dx
    cy = y0 + t * dy
    ex = qx - cx
    ey = qy - cy
    dist_sq = ex * ex + ey * ey
    if dist_sq < best_dist_sq:
      best_dist_sq = dist_sq
      best_s = cum_s[i] + t * seg_len
      # Right-hand unit normal in (+x forward, +y right) frame is (-dy, dx) / L
      best_lat = (ex * (-dy) + ey * dx) / seg_len
      best_tan_deg = math.degrees(math.atan2(dy, dx))

  return best_s, best_lat, best_tan_deg


def project_point_onto_path(
  qx: float,
  qy: float,
  path_x: Sequence[float],
  path_y: Sequence[float],
) -> tuple[float, float, float]:
  """Project ego-frame point (qx, qy) onto a predicted path polyline.

  Returns `(arc_length_m, signed_lateral_y_m, tangent_offset_deg)` where:
  - `arc_length_m` is true along-path distance from ego origin (0, 0).
  - `signed_lateral_y_m` is signed perpendicular distance (+right, -left).
  - `tangent_offset_deg` is clockwise heading offset of the matched path segment
    relative to ego heading (+right, -left).
  """
  prepared = _prepare_path_polyline(path_x, path_y)
  if prepared is None:
    return qx, qy, 0.0
  return _project_point_onto_prepared_path(qx, qy, prepared)


def _parse_stop_kind(raw_kind: object) -> StopKind:
  if isinstance(raw_kind, StopKind):
    return raw_kind
  if isinstance(raw_kind, int):
    try:
      return StopKind(raw_kind)
    except ValueError:
      return StopKind.NONE
  if isinstance(raw_kind, str):
    cleaned = raw_kind.strip().lower()
    if cleaned in OSM_TAG_TO_STOP_KIND:
      return OSM_TAG_TO_STOP_KIND[cleaned]
    upper = cleaned.upper()
    if upper in StopKind.__members__:
      return StopKind[upper]
  return StopKind.NONE


@dataclass(slots=True)
class OsmNodeRecord:
  """Raw row stored in the compact offline OSM SQLite spatial index."""

  node_id: int
  lat: float
  lon: float
  kind: StopKind
  bearing_deg: float | None = None
  oneway: bool = False
  way_id: int = 0
  speed_limit_mps: float = 0.0


class OsmSpatialIndex:
  """Compact SQLite R-Tree / indexed spatial reader for OSM stop & signal nodes."""

  def __init__(self, db_path: str | Path | None = None, *, read_only: bool = True) -> None:
    self.db_path = None if db_path is None else str(db_path)
    self._read_only = read_only
    self._conn: sqlite3.Connection | None = None
    self._has_rtree: bool = False
    if self.db_path is not None:
      self._open()

  def _open(self) -> None:
    if self.db_path is None:
      return
    if self.db_path == ":memory:":
      self._conn = sqlite3.connect(":memory:", check_same_thread=False)
      self._detect_rtree()
      return
    path = Path(self.db_path)
    if self._read_only and not path.is_file():
      self._conn = None
      return
    try:
      if self._read_only:
        uri = f"{path.resolve().as_uri()}?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self._configure_read_only_pragmas()
      else:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
      self._detect_rtree()
    except sqlite3.Error:
      self._conn = None

  def _configure_read_only_pragmas(self) -> None:
    """Tune read-only SQLite connection for zero-jitter memory-mapped R-Tree lookups."""
    if self._conn is None:
      return
    for pragma in (
      "PRAGMA query_only = ON",
      "PRAGMA temp_store = MEMORY",
      "PRAGMA cache_size = -8192",
      "PRAGMA mmap_size = 33554432",
    ):
      try:
        self._conn.execute(pragma)
      except sqlite3.Error:
        pass

  def _detect_rtree(self) -> None:
    if self._conn is None:
      self._has_rtree = False
      return
    try:
      row = self._conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'nodes_rtree'"
      ).fetchone()
      self._has_rtree = row is not None
    except sqlite3.Error:
      self._has_rtree = False

  @property
  def is_available(self) -> bool:
    return self._conn is not None

  @property
  def has_rtree(self) -> bool:
    return self._has_rtree

  def close(self) -> None:
    if self._conn is not None:
      self._conn.close()
      self._conn = None

  def __enter__(self) -> OsmSpatialIndex:
    return self

  def __exit__(self, *args: object) -> None:
    self.close()

  @classmethod
  def create_in_memory(cls, records: Iterable[OsmNodeRecord] = ()) -> OsmSpatialIndex:
    """Create an in-memory spatial index (ideal for tests and replay)."""
    idx = cls(":memory:", read_only=False)
    assert idx._conn is not None
    cls.create_schema(idx._conn)
    idx._detect_rtree()
    if records:
      idx.insert_nodes(records)
    return idx

  @staticmethod
  def create_schema(conn: sqlite3.Connection) -> bool:
    """Create `nodes`, B-Tree fallback index, and R-Tree virtual table if supported."""
    conn.execute(
      """
      CREATE TABLE IF NOT EXISTS nodes (
        id INTEGER PRIMARY KEY,
        lat REAL NOT NULL,
        lon REAL NOT NULL,
        kind TEXT NOT NULL,
        bearing_deg REAL,
        oneway INTEGER NOT NULL DEFAULT 0,
        way_id INTEGER NOT NULL DEFAULT 0,
        speed_limit_mps REAL NOT NULL DEFAULT 0.0
      )
      """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_lat_lon ON nodes(lat, lon)")
    conn.execute(
      """
      CREATE TABLE IF NOT EXISTS metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
      )
      """
    )
    rtree_enabled = False
    try:
      conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS nodes_rtree USING rtree(
          id,
          min_lat, max_lat,
          min_lon, max_lon
        )
        """
      )
      rtree_enabled = True
    except sqlite3.OperationalError:
      rtree_enabled = False
    conn.commit()
    return rtree_enabled

  def insert_nodes(self, records: Iterable[OsmNodeRecord]) -> int:
    """Bulk-insert or replace OSM node records into the SQLite spatial index."""
    if self._conn is None:
      raise RuntimeError("OsmSpatialIndex connection is not open")
    rows: list[tuple[int, float, float, str, float | None, int, int, float]] = []
    rtree_rows: list[tuple[int, float, float, float, float]] = []
    for rec in records:
      tag = STOP_KIND_TO_OSM_TAG.get(rec.kind, rec.kind.name.lower())
      rows.append(
        (
          int(rec.node_id),
          float(rec.lat),
          float(rec.lon),
          tag,
          None if rec.bearing_deg is None else float(rec.bearing_deg) % 360.0,
          1 if rec.oneway else 0,
          int(rec.way_id),
          float(rec.speed_limit_mps),
        )
      )
      rtree_rows.append((int(rec.node_id), float(rec.lat), float(rec.lat), float(rec.lon), float(rec.lon)))

    with self._conn:
      self._conn.executemany(
        """
        INSERT OR REPLACE INTO nodes
          (id, lat, lon, kind, bearing_deg, oneway, way_id, speed_limit_mps)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
      )
      if self._has_rtree:
        self._conn.executemany(
          "INSERT OR REPLACE INTO nodes_rtree (id, min_lat, max_lat, min_lon, max_lon) VALUES (?, ?, ?, ?, ?)",
          rtree_rows,
        )
    return len(rows)

  def count_nodes(self) -> int:
    if self._conn is None:
      return 0
    row = self._conn.execute("SELECT COUNT(*) FROM nodes").fetchone()
    return int(row[0]) if row is not None else 0

  def query_radius(self, lat: float, lon: float, radius_m: float = 220.0) -> list[OsmNodeRecord]:
    """Query all OSM stop/signal nodes within a bounding box of `radius_m` meters."""
    if self._conn is None or radius_m <= 0.0:
      return []
    if not (math.isfinite(lat) and math.isfinite(lon)):
      return []

    # Add 5% safety pad on the lat/lon bbox to account for ellipsoid curvature
    pad_radius = radius_m * 1.05
    d_lat = pad_radius / 111_132.0
    cos_lat = max(math.cos(math.radians(lat)), 0.01)
    d_lon = pad_radius / (111_320.0 * cos_lat)
    min_lat, max_lat = lat - d_lat, lat + d_lat
    min_lon, max_lon = lon - d_lon, lon + d_lon

    try:
      if self._has_rtree:
        cursor = self._conn.execute(
          """
          SELECT n.id, n.lat, n.lon, n.kind, n.bearing_deg, n.oneway, n.way_id, n.speed_limit_mps
          FROM nodes_rtree AS r
          JOIN nodes AS n ON n.id = r.id
          WHERE r.max_lat >= ? AND r.min_lat <= ?
            AND r.max_lon >= ? AND r.min_lon <= ?
          """,
          (min_lat, max_lat, min_lon, max_lon),
        )
      else:
        cursor = self._conn.execute(
          """
          SELECT id, lat, lon, kind, bearing_deg, oneway, way_id, speed_limit_mps
          FROM nodes
          WHERE lat BETWEEN ? AND ?
            AND lon BETWEEN ? AND ?
          """,
          (min_lat, max_lat, min_lon, max_lon),
        )
      results: list[OsmNodeRecord] = []
      for row in cursor.fetchall():
        kind = _parse_stop_kind(row[3])
        if kind == StopKind.NONE:
          continue
        results.append(
          OsmNodeRecord(
            node_id=int(row[0]),
            lat=float(row[1]),
            lon=float(row[2]),
            kind=kind,
            bearing_deg=None if row[4] is None else float(row[4]),
            oneway=bool(row[5]),
            way_id=int(row[6]),
            speed_limit_mps=float(row[7]),
          )
        )
      return results
    except sqlite3.Error:
      return []


class MapAnchorTracker:
  """Filters OSM spatial candidates into ego-corridor stop/signal anchors ahead."""

  def __init__(
    self,
    index: OsmSpatialIndex | None = None,
    *,
    query_radius_m: float = 250.0,
    max_lateral_offset_m: float = 3.5,
    max_unoriented_lateral_offset_m: float = 2.8,
    max_heading_delta_deg: float = 35.0,
    min_ahead_m: float = -1.0,
    cache_bubble_m: float = 20.0,
  ) -> None:
    self.index = index
    self.query_radius_m = float(query_radius_m)
    self.max_lateral_offset_m = float(max_lateral_offset_m)
    self.max_unoriented_lateral_offset_m = float(max_unoriented_lateral_offset_m)
    self.max_heading_delta_deg = float(max_heading_delta_deg)
    self.min_ahead_m = float(min_ahead_m)
    self.cache_bubble_m = max(0.0, float(cache_bubble_m))
    self.last_candidates: list[MapAnchor] = []
    self._cache_index_id: int | None = None
    self._cache_lat: float = math.nan
    self._cache_lon: float = math.nan
    self._cache_fetch_radius_m: float = 0.0
    self._cache_nodes: list[OsmNodeRecord] = []
    self.sqlite_query_count: int = 0

  def invalidate_cache(self) -> None:
    """Clear the cached spatial bubble so the next lookup refreshes from SQLite."""
    self._cache_index_id = None
    self._cache_lat = math.nan
    self._cache_lon = math.nan
    self._cache_fetch_radius_m = 0.0
    self._cache_nodes = []

  def _fetch_raw_nodes(self, lat: float, lon: float) -> list[OsmNodeRecord]:
    """Return OSM nodes around `(lat, lon)` using a 20 m spatial hysteresis bubble."""
    assert self.index is not None
    idx_id = id(self.index)
    needed_radius = self.query_radius_m + self.cache_bubble_m + 10.0

    if (
      self.cache_bubble_m > 0.0
      and self._cache_index_id == idx_id
      and math.isfinite(self._cache_lat)
      and math.isfinite(self._cache_lon)
      and self._cache_fetch_radius_m >= self.query_radius_m + self.cache_bubble_m
    ):
      east_m, north_m = latlon_to_local_enu(lat, lon, self._cache_lat, self._cache_lon)
      if (east_m * east_m + north_m * north_m) <= (self.cache_bubble_m * self.cache_bubble_m):
        return self._cache_nodes

    fetch_radius = needed_radius if self.cache_bubble_m > 0.0 else self.query_radius_m
    raw_nodes = self.index.query_radius(lat, lon, fetch_radius)
    self.sqlite_query_count += 1
    self._cache_index_id = idx_id
    self._cache_lat = lat
    self._cache_lon = lon
    self._cache_fetch_radius_m = fetch_radius
    self._cache_nodes = raw_nodes
    return raw_nodes

  def query_candidates(
    self,
    lat: float,
    lon: float,
    bearing_deg: float,
    v_ego_mps: float = 0.0,
    path_x: Sequence[float] | None = None,
    path_y: Sequence[float] | None = None,
    *,
    allowed_kinds: set[StopKind] | None = None,
  ) -> list[MapAnchor]:
    """Return all valid ego-lane OSM anchors ahead, sorted nearest-first."""
    del v_ego_mps  # reserved for future speed-scaled lookahead
    if self.index is None or not self.index.is_available:
      self.last_candidates = []
      return []

    raw_nodes = self._fetch_raw_nodes(lat, lon)
    prepared_path = (
      _prepare_path_polyline(path_x, path_y)
      if (path_x is not None and path_y is not None)
      else None
    )
    anchors: list[MapAnchor] = []
    unoriented_lat_limit = min(self.max_lateral_offset_m, self.max_unoriented_lateral_offset_m)

    for node in raw_nodes:
      if allowed_kinds is not None and node.kind not in allowed_kinds:
        continue

      east_m, north_m = latlon_to_local_enu(node.lat, node.lon, lat, lon)
      along_x_m, ego_lat_y_m = enu_to_ego_frame(east_m, north_m, bearing_deg)

      if prepared_path is not None:
        d_map_m, lateral_y_m, tangent_offset_deg = _project_point_onto_prepared_path(
          along_x_m, ego_lat_y_m, prepared_path,
        )
        local_heading_deg = (bearing_deg + tangent_offset_deg) % 360.0
      else:
        d_map_m = along_x_m
        lateral_y_m = ego_lat_y_m
        local_heading_deg = bearing_deg % 360.0

      # Reject nodes behind ego or beyond lookahead range
      if d_map_m < self.min_ahead_m or d_map_m > self.query_radius_m:
        continue

      # Reject side-street / adjacent-roadway / overpass nodes outside ego lane corridor.
      # When OSM node lacks directional bearing metadata, enforce a tighter lane corridor
      # so adjacent frontage/cross-street nodes cannot leak into ego's path.
      eff_lat_limit = self.max_lateral_offset_m if node.bearing_deg is not None else unoriented_lat_limit
      if abs(lateral_y_m) > eff_lat_limit:
        continue

      # Reject opposing-lane or cross-street directional nodes
      heading_delta = 0.0
      if node.bearing_deg is not None:
        heading_delta = angular_diff_deg(local_heading_deg, node.bearing_deg)
        if heading_delta > self.max_heading_delta_deg:
          continue

      # Spatial match confidence drops gracefully with lateral and heading error
      lat_score = max(0.0, 1.0 - abs(lateral_y_m) / max(eff_lat_limit, 0.1))
      hdg_score = (
        0.75
        if node.bearing_deg is None
        else max(0.0, 1.0 - heading_delta / max(self.max_heading_delta_deg, 1.0))
      )
      confidence = round(0.5 + 0.35 * lat_score + 0.15 * hdg_score, 4)

      anchors.append(
        MapAnchor(
          node_id=node.node_id,
          lat=node.lat,
          lon=node.lon,
          kind=node.kind,
          bearing_deg=node.bearing_deg,
          oneway=node.oneway,
          way_id=node.way_id,
          speed_limit_mps=node.speed_limit_mps,
          along_x_m=along_x_m,
          lateral_y_m=lateral_y_m,
          d_map_m=d_map_m,
          heading_delta_deg=heading_delta,
          confidence=confidence,
        )
      )

    anchors.sort(key=lambda a: a.d_map_m)
    self.last_candidates = anchors
    return anchors

  def update(
    self,
    lat: float,
    lon: float,
    bearing_deg: float,
    v_ego_mps: float = 0.0,
    path_x: Sequence[float] | None = None,
    path_y: Sequence[float] | None = None,
    *,
    allowed_kinds: set[StopKind] | None = None,
  ) -> MapAnchor | None:
    """Return the nearest valid OSM anchor ahead on ego's path, or None."""
    candidates = self.query_candidates(
      lat,
      lon,
      bearing_deg,
      v_ego_mps,
      path_x,
      path_y,
      allowed_kinds=allowed_kinds,
    )
    return candidates[0] if candidates else None
