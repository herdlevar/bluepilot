"""CLI & library helper to build the offline regional OSM stop/signal SQLite index.

Pure Python stdlib (zero exotic C dependencies) so a full US state or custom
bounding box can be downloaded from Overpass API (or compiled from a local
`.osm.json` Overpass export) into a compact SQLite R-Tree database in seconds.

Examples:
  # Build from a local Overpass JSON export
  python -m bluepilot.selfdrive.anticipate.build_osm_index \
      --input my_area.osm.json \
      --output maverick_stops.sqlite

  # Build directly from Overpass API for a bounding box (south,west,north,east)
  python -m bluepilot.selfdrive.anticipate.build_osm_index \
      --bbox 45.35,-122.90,45.65,-122.45 \
      --output portland_stops.sqlite

  # Build directly from Overpass API for an entire US state
  python -m bluepilot.selfdrive.anticipate.build_osm_index \
      --state "Oregon" \
      --output oregon_stops.sqlite
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import re
import sqlite3
from typing import Any
import urllib.parse
import urllib.request

from .map_anchor import OsmNodeRecord, OsmSpatialIndex, compass_bearing_deg
from .types import OSM_TAG_TO_STOP_KIND, StopKind

DEFAULT_OVERPASS_URL = "https://overpass-api.de/api/interpreter"
_MPH_TO_MPS = 0.44704
_KPH_TO_MPS = 1.0 / 3.6
_SPEED_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kph|kmh)?\s*$", re.IGNORECASE)


def parse_maxspeed_mps(raw: str | None) -> float:
  """Parse an OSM `maxspeed` tag value into meters per second (0.0 if unknown)."""
  if not raw:
    return 0.0
  match = _SPEED_RE.match(raw)
  if not match:
    return 0.0
  value = float(match.group(1))
  unit = (match.group(2) or "km/h").lower()
  if unit == "mph":
    return value * _MPH_TO_MPS
  return value * _KPH_TO_MPS


def build_overpass_query(
  *,
  bbox: tuple[float, float, float, float] | None = None,
  state: str | None = None,
  timeout_s: int = 180,
) -> str:
  """Build an Overpass QL query fetching stop/signal/crossing nodes and parent ways."""
  if (bbox is None) == (state is None):
    raise ValueError("Specify exactly one of `bbox` or `state`")

  if bbox is not None:
    south, west, north, east = bbox
    area_prefix = ""
    filt = f"({south:.6f},{west:.6f},{north:.6f},{east:.6f})"
  else:
    assert state is not None
    escaped = state.replace('"', '\\"')
    area_prefix = f'area["name"="{escaped}"]["admin_level"="4"]["boundary"="administrative"]->.searchArea;\n'
    filt = "(area.searchArea)"

  return (
    f"[out:json][timeout:{int(timeout_s)}];\n"
    f"{area_prefix}"
    "(\n"
    f'  node["highway"~"^(stop|traffic_signals|give_way|crossing)$"]{filt};\n'
    f'  node["railway"="level_crossing"]{filt};\n'
    ")->.targets;\n"
    "way(bn.targets)[\"highway\"]->.parent_ways;\n"
    "(\n"
    "  .targets;\n"
    "  .parent_ways;\n"
    "  node(w.parent_ways);\n"
    ");\n"
    "out body;\n"
  )


def _extract_node_kind(tags: dict[str, Any]) -> StopKind:
  highway = str(tags.get("highway", "")).strip().lower()
  if highway in OSM_TAG_TO_STOP_KIND:
    return OSM_TAG_TO_STOP_KIND[highway]
  railway = str(tags.get("railway", "")).strip().lower()
  if railway in OSM_TAG_TO_STOP_KIND:
    return OSM_TAG_TO_STOP_KIND[railway]
  return StopKind.NONE


def _compute_way_bearing_at_index(
  node_ids: list[int],
  idx: int,
  coords: dict[int, tuple[float, float]],
) -> float | None:
  """Estimate forward bearing along a way at `node_ids[idx]`."""
  lat_c, lon_c = coords[node_ids[idx]]
  # Prefer incoming segment (approaching the stop line), fall back to outgoing
  if idx > 0 and node_ids[idx - 1] in coords:
    lat_p, lon_p = coords[node_ids[idx - 1]]
    if abs(lat_c - lat_p) > 1e-9 or abs(lon_c - lon_p) > 1e-9:
      return compass_bearing_deg(lat_p, lon_p, lat_c, lon_c)
  if idx + 1 < len(node_ids) and node_ids[idx + 1] in coords:
    lat_n, lon_n = coords[node_ids[idx + 1]]
    if abs(lat_n - lat_c) > 1e-9 or abs(lon_n - lon_c) > 1e-9:
      return compass_bearing_deg(lat_c, lon_c, lat_n, lon_n)
  return None


def parse_overpass_json(data: dict[str, Any]) -> list[OsmNodeRecord]:
  """Convert Overpass API JSON (`elements`) into typed `OsmNodeRecord` rows."""
  elements = data.get("elements", [])
  coords: dict[int, tuple[float, float]] = {}
  target_nodes: dict[int, tuple[float, float, StopKind, dict[str, Any]]] = {}
  ways: list[dict[str, Any]] = []

  for elem in elements:
    etype = elem.get("type")
    if etype == "node" and "lat" in elem and "lon" in elem:
      nid = int(elem["id"])
      lat = float(elem["lat"])
      lon = float(elem["lon"])
      coords[nid] = (lat, lon)
      tags = elem.get("tags") or {}
      kind = _extract_node_kind(tags)
      if kind != StopKind.NONE:
        target_nodes[nid] = (lat, lon, kind, tags)
    elif etype == "way":
      ways.append(elem)

  # Map each target node to its primary parent highway way (if present)
  parent_info: dict[int, tuple[int, float | None, bool, float]] = {}
  for way in ways:
    w_tags = way.get("tags") or {}
    if "highway" not in w_tags:
      continue
    way_id = int(way["id"])
    w_nodes = [int(n) for n in way.get("nodes", [])]
    oneway_raw = str(w_tags.get("oneway", "")).strip().lower()
    is_oneway = oneway_raw in ("yes", "true", "1", "-1")
    reverse_oneway = oneway_raw == "-1"
    speed_mps = parse_maxspeed_mps(w_tags.get("maxspeed"))

    for idx, nid in enumerate(w_nodes):
      if nid not in target_nodes or nid in parent_info:
        continue
      way_bearing = _compute_way_bearing_at_index(w_nodes, idx, coords)
      if reverse_oneway and way_bearing is not None:
        way_bearing = (way_bearing + 180.0) % 360.0
      parent_info[nid] = (way_id, way_bearing, is_oneway, speed_mps)

  records: list[OsmNodeRecord] = []
  for nid, (lat, lon, kind, tags) in target_nodes.items():
    way_id, way_bearing, is_oneway, speed_mps = parent_info.get(nid, (0, None, False, 0.0))

    # Determine effective directional bearing from node direction tags or oneway way
    dir_tag = str(
      tags.get("traffic_signals:direction")
      or tags.get("direction")
      or ""
    ).strip().lower()
    stop_scope = str(tags.get("stop", "")).strip().lower()

    bearing_deg: float | None = None
    if stop_scope == "all" and not is_oneway:
      bearing_deg = None
    elif dir_tag == "forward" and way_bearing is not None:
      bearing_deg = way_bearing
    elif dir_tag == "backward" and way_bearing is not None:
      bearing_deg = (way_bearing + 180.0) % 360.0
    elif dir_tag:
      try:
        bearing_deg = float(dir_tag) % 360.0
      except ValueError:
        bearing_deg = way_bearing if is_oneway else None
    elif is_oneway and way_bearing is not None:
      bearing_deg = way_bearing

    records.append(
      OsmNodeRecord(
        node_id=nid,
        lat=lat,
        lon=lon,
        kind=kind,
        bearing_deg=bearing_deg,
        oneway=is_oneway,
        way_id=way_id,
        speed_limit_mps=speed_mps,
      )
    )

  records.sort(key=lambda r: r.node_id)
  return records


def write_osm_index(
  records: list[OsmNodeRecord],
  output_path: str | Path,
  *,
  source: str = "unknown",
) -> int:
  """Write `OsmNodeRecord` list to a clean SQLite R-Tree database atomically."""
  out = Path(output_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_suffix(out.suffix + ".tmp")
  if tmp.exists():
    tmp.unlink()

  with OsmSpatialIndex(tmp, read_only=False) as idx:
    assert idx._conn is not None
    rtree_ok = OsmSpatialIndex.create_schema(idx._conn)
    idx._detect_rtree()
    count = idx.insert_nodes(records)
    built_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with idx._conn:
      idx._conn.executemany(
        "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
        [
          ("source", source),
          ("built_utc", built_iso),
          ("node_count", str(count)),
          ("rtree", "1" if rtree_ok else "0"),
          ("schema_version", "1"),
        ],
      )
    idx._conn.execute("VACUUM")

  if out.exists():
    out.unlink()
  tmp.replace(out)
  return count


def build_index_from_json_file(input_path: str | Path, output_path: str | Path) -> int:
  """Compile a local `.osm.json` Overpass export into an offline SQLite index."""
  src = Path(input_path)
  data = json.loads(src.read_text(encoding="utf-8"))
  records = parse_overpass_json(data)
  return write_osm_index(records, output_path, source=f"file:{src.name}")


def fetch_overpass_json(
  query: str,
  *,
  overpass_url: str = DEFAULT_OVERPASS_URL,
  timeout_s: int = 180,
) -> dict[str, Any]:
  """Execute an Overpass QL query using stdlib urllib and return parsed JSON."""
  payload = urllib.parse.urlencode({"data": query}).encode("utf-8")
  req = urllib.request.Request(
    overpass_url,
    data=payload,
    headers={
      "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
      "User-Agent": "BluePilot-MaverickAnticipate/1.0",
    },
    method="POST",
  )
  with urllib.request.urlopen(req, timeout=timeout_s) as resp:
    raw = resp.read().decode("utf-8")
  return json.loads(raw)


def build_index_from_overpass(
  output_path: str | Path,
  *,
  bbox: tuple[float, float, float, float] | None = None,
  state: str | None = None,
  overpass_url: str = DEFAULT_OVERPASS_URL,
  timeout_s: int = 180,
) -> int:
  """Download OSM stop/signal nodes from Overpass API and build SQLite DB."""
  query = build_overpass_query(bbox=bbox, state=state, timeout_s=timeout_s)
  data = fetch_overpass_json(query, overpass_url=overpass_url, timeout_s=timeout_s)
  records = parse_overpass_json(data)
  src_label = f"overpass:state={state}" if state else f"overpass:bbox={bbox}"
  return write_osm_index(records, output_path, source=src_label)


def _parse_bbox_arg(raw: str) -> tuple[float, float, float, float]:
  parts = [float(p.strip()) for p in raw.split(",")]
  if len(parts) != 4:
    raise argparse.ArgumentTypeError("bbox must be 'south,west,north,east'")
  south, west, north, east = parts
  if south >= north or west >= east:
    raise argparse.ArgumentTypeError("bbox requires south < north and west < east")
  return south, west, north, east


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
    description="Build BluePilot Maverick Anticipate offline OSM stop/signal SQLite index."
  )
  src_group = parser.add_mutually_exclusive_group(required=True)
  src_group.add_argument("--input", type=Path, help="Local Overpass .osm.json export file")
  src_group.add_argument("--bbox", type=_parse_bbox_arg, help="Overpass bbox: south,west,north,east")
  src_group.add_argument("--state", type=str, help="US state name (e.g. 'Oregon', 'California')")
  parser.add_argument(
    "--output",
    type=Path,
    default=Path("maverick_stops.sqlite"),
    help="Output SQLite DB path (deploy to /data/media/0/osm/maverick_stops.sqlite)",
  )
  parser.add_argument("--overpass-url", type=str, default=DEFAULT_OVERPASS_URL, help="Overpass API endpoint URL")
  parser.add_argument("--timeout", type=int, default=180, help="HTTP & Overpass query timeout in seconds")
  args = parser.parse_args(argv)

  if args.input is not None:
    count = build_index_from_json_file(args.input, args.output)
  else:
    count = build_index_from_overpass(
      args.output,
      bbox=args.bbox,
      state=args.state,
      overpass_url=args.overpass_url,
      timeout_s=args.timeout,
    )

  with sqlite3.connect(str(args.output)) as conn:
    meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
  print(f"Built {args.output} with {count} nodes (rtree={meta.get('rtree', '0')}, source={meta.get('source', '?')})")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
