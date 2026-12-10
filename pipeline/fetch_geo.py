"""Fetch and simplify official Statistics Canada 2021 Cartographic Boundary GeoJSON files."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx

from pipeline.config import GEO_DIR, STATCAN_GEO_MAPSERVER

HEADERS = {
    "User-Agent": "OFA-Canadian-Farm-Income-Explorer/1.0 (https://ofa.on.ca)",
}

# Simplify tolerances in decimal degrees (outSR=4326) to keep web GeoJSON crisp yet lightweight
LAYERS = {
    "provinces": {
        "layer_id": 0,
        "where": "PRUID IN ('10','11','12','13','24','35','46','47','48','59')",
        "out_fields": "PRUID,PRNAME,PRENAME",
        "max_offset": 0.08,
        "dp_tolerance": 0.06,
        "min_ring_area": 0.04,
        "name_field": "PRENAME",
        "code_field": "PRUID",
    },
    "car": {
        "layer_id": 1,
        "where": "PRUID IN ('10','11','12','13','24','35','46','47','48','59')",
        "out_fields": "CARUID,CARENAME,PRUID",
        "max_offset": 0.04,
        "dp_tolerance": 0.025,
        "min_ring_area": 0.008,
        "name_field": "CARENAME",
        "code_field": "CARUID",
    },
    "cd": {
        "layer_id": 4,
        "where": "PRUID IN ('10','11','12','13','24','35','46','47','48','59')",
        "out_fields": "CDUID,CDNAME,CDTYPE,PRUID",
        "max_offset": 0.025,
        "dp_tolerance": 0.015,
        "min_ring_area": 0.003,
        "name_field": "CDNAME",
        "code_field": "CDUID",
    },
}


def _perp_dist(p: list[float], a: list[float], b: list[float]) -> float:
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if dx == 0.0 and dy == 0.0:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    proj_x = a[0] + t * dx
    proj_y = a[1] + t * dy
    return math.hypot(p[0] - proj_x, p[1] - proj_y)


def _douglas_peucker(pts: list[list[float]], eps: float) -> list[list[float]]:
    if len(pts) <= 3:
        return pts
    # Iterative stack-based Douglas-Peucker to avoid recursion limits on detailed coastlines
    keep = [False] * len(pts)
    keep[0] = True
    keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        s, e = stack.pop()
        if e - s <= 1:
            continue
        max_d = -1.0
        idx = s
        a, b = pts[s], pts[e]
        for i in range(s + 1, e):
            d = _perp_dist(pts[i], a, b)
            if d > max_d:
                max_d = d
                idx = i
        if max_d > eps:
            keep[idx] = True
            stack.append((s, idx))
            stack.append((idx, e))
    return [pts[i] for i, k in enumerate(keep) if k]


def _ring_area(ring: list[list[float]]) -> float:
    if len(ring) < 4:
        return 0.0
    area = 0.0
    for i in range(len(ring) - 1):
        area += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1]
    return abs(area) * 0.5


def _simplify_ring(ring: list[list[float]], eps: float, decimals: int = 3) -> list[list[float]]:
    simp = _douglas_peucker(ring, eps)
    if len(simp) < 4:
        # Keep minimal closed triangle/quad from original
        step = max(1, len(ring) // 4)
        simp = [ring[0], ring[min(step, len(ring) - 1)], ring[min(step * 2, len(ring) - 1)], ring[0]]
    rounded = [[round(p[0], decimals), round(p[1], decimals)] for p in simp]
    if rounded[0] != rounded[-1]:
        rounded.append(rounded[0])
    return rounded


def _simplify_geometry(geom: dict[str, Any], eps: float, min_area: float) -> dict[str, Any]:
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not coords:
        return geom

    if gtype == "Polygon":
        out_rings = [_simplify_ring(coords[0], eps)]
        for hole in coords[1:]:
            if _ring_area(hole) >= min_area:
                out_rings.append(_simplify_ring(hole, eps))
        return {"type": "Polygon", "coordinates": out_rings}

    if gtype == "MultiPolygon":
        # Keep the largest polygon always, plus any islands above min_area
        scored = [(_ring_area(poly[0]), poly) for poly in coords if poly]
        scored.sort(key=lambda x: x[0], reverse=True)
        kept = []
        for idx, (area, poly) in enumerate(scored):
            if idx == 0 or area >= min_area:
                rings = [_simplify_ring(poly[0], eps)]
                for hole in poly[1:]:
                    if _ring_area(hole) >= min_area:
                        rings.append(_simplify_ring(hole, eps))
                kept.append(rings)
        if len(kept) == 1:
            return {"type": "Polygon", "coordinates": kept[0]}
        return {"type": "MultiPolygon", "coordinates": kept}

    return geom


def simplify_existing_boundaries() -> dict[str, int]:
    """Simplify cached raw GeoJSON files in data/geo/ to web-fast sizes (<600KB)."""
    sizes: dict[str, int] = {}
    for key, cfg in LAYERS.items():
        path = GEO_DIR / f"{key}.geojson"
        if not path.exists():
            continue
        gj = json.loads(path.read_text(encoding="utf-8"))
        for feat in gj.get("features", []):
            if feat.get("geometry"):
                feat["geometry"] = _simplify_geometry(
                    feat["geometry"], cfg["dp_tolerance"], cfg["min_ring_area"]
                )
        out = json.dumps(gj, separators=(",", ":"))
        path.write_text(out, encoding="utf-8")
        sizes[key] = len(out)

        if key == "cd":
            on_feats = [f for f in gj["features"] if str(f["properties"].get("PRUID")) == "35"]
            on_out = json.dumps({"type": "FeatureCollection", "features": on_feats}, separators=(",", ":"))
            (GEO_DIR / "ontario_cd.geojson").write_text(on_out, encoding="utf-8")
            sizes["ontario_cd"] = len(on_out)
    return sizes


def fetch_boundary_layer(key: str, force: bool = False) -> Path:
    GEO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GEO_DIR / f"{key}.geojson"
    if out_path.exists() and not force:
        return out_path

    cfg = LAYERS[key]
    url = f"{STATCAN_GEO_MAPSERVER}/{cfg['layer_id']}/query"
    params = {
        "where": cfg["where"],
        "outFields": cfg["out_fields"],
        "returnGeometry": "true",
        "outSR": "4326",
        "maxAllowableOffset": str(cfg["max_offset"]),
        "geometryPrecision": "4",
        "f": "geojson",
    }

    with httpx.Client(timeout=120.0, headers=HEADERS, follow_redirects=True) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        geojson = resp.json()

    if "features" not in geojson:
        raise RuntimeError(f"StatCan GeoServer error for {key}: {str(geojson)[:400]}")

    for feat in geojson["features"]:
        props = feat.get("properties") or {}
        props["code"] = str(props.get(cfg["code_field"], ""))
        props["name"] = str(props.get(cfg["name_field"], props["code"]))
        feat["properties"] = props
        if feat.get("geometry"):
            feat["geometry"] = _simplify_geometry(
                feat["geometry"], cfg["dp_tolerance"], cfg["min_ring_area"]
            )

    out_path.write_text(json.dumps(geojson, separators=(",", ":")), encoding="utf-8")

    if key == "cd":
        on_features = [f for f in geojson["features"] if str(f["properties"].get("PRUID")) == "35"]
        on_geo = {"type": "FeatureCollection", "features": on_features}
        (GEO_DIR / "ontario_cd.geojson").write_text(
            json.dumps(on_geo, separators=(",", ":")), encoding="utf-8"
        )

    return out_path


def fetch_all_boundaries(force: bool = False) -> dict[str, Path]:
    paths = {}
    for key in LAYERS:
        paths[key] = fetch_boundary_layer(key, force=force)
    return paths
