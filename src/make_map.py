"""Build a small county GeoJSON and state outlines for the dashboard.

Source: US Census cartographic boundary file, 1:20,000,000 (public domain).
Geometry is simplified and rounded to 0.01 degree to keep the page small.
"""
import json
import sys
from pathlib import Path

import shapefile
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
from prepare import FIPS_STATE, RAW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def rounded(geom, nd=2):
    m = mapping(geom)

    def r(c):
        if isinstance(c[0], (int, float)):
            return [round(c[0], nd), round(c[1], nd)]
        out = [r(x) for x in c]
        if out and isinstance(out[0][0], (int, float)):  # ring: drop repeated points
            out = [p for i, p in enumerate(out) if i == 0 or p != out[i - 1]]
        return out

    return {"type": m["type"], "coordinates": r(m["coordinates"])}


sf = shapefile.Reader(str(RAW / "census" / "cb_2023_us_county_20m.shp"))
features, by_state = [], {}
for sr in sf.iterShapeRecords():
    rec = sr.record.as_dict()
    if rec["STATEFP"] not in FIPS_STATE:
        continue
    g = shape(sr.shape.__geo_interface__)
    by_state.setdefault(FIPS_STATE[rec["STATEFP"]], []).append(g)
    s = g.simplify(0.01, preserve_topology=True)
    features.append({"type": "Feature", "properties": {"name": rec["GEOID"]}, "geometry": rounded(s)})

dst = ROOT / "web/counties.geojson"
json.dump({"type": "FeatureCollection", "features": features}, open(dst, "w"), separators=(",", ":"))
print(dst.name, dst.stat().st_size // 1024, "KB", len(features), "counties")

# state outlines as polylines, drawn on top of the county fill
lines = []
for st, geoms in by_state.items():
    u = unary_union([g.buffer(0.002) for g in geoms]).simplify(0.02)
    polys = [u] if u.geom_type == "Polygon" else list(u.geoms)
    for p in polys:
        if p.area < 0.05:
            continue
        lines.append([[round(x, 2), round(y, 2)] for x, y in p.exterior.coords])
dst = ROOT / "web/states.json"
json.dump(lines, open(dst, "w"), separators=(",", ":"))
print(dst.name, dst.stat().st_size // 1024, "KB", len(lines), "outlines")
