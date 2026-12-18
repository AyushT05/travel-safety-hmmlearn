"""Where could a silent traveller be? A reachable-terrain search region around the last reliable fix.

posterior(cell) is proportional to  reachable(cell)  x  prior(cell)  x  P(silent | cell)
  reachable : walking time from the last fix over the terrain (Tobler's hiking function on a DEM) <= elapsed time
  prior     : distance decay (people rarely get far), boosted near the planned route
  P(silent) : 1.0 in a known dead zone, 0.5 gray, 0.4 unmapped, small epsilon where signal is known good
              (epsilon comes from the classifier's battery / app-killed / deliberate probabilities)

The 50% and 90% contours and a few "look here first" points go on the dashboard and into the E-FIR.
It is a SEARCH PRIOR, not a prediction of distress, and is labelled "Reachable-Terrain Heuristic - Not Locally
Calibrated": the decay scale comes from general lost-person statistics, not from local police/SDRF records.
"""
from __future__ import annotations

import io
import math
from typing import List, Optional

import numpy as np

from .geo import haversine_m

LABEL = "Reachable-Terrain Heuristic - Not Locally Calibrated"
M_PER_DEG_LAT = 111_320.0
VEHICLE_MS = {"car": 8.0, "bus": 7.0, "bike": 7.0, "cycle": 3.0, "train": 15.0}


# ------------------------------------------------------------------------------------------------------ terrain
class FlatDem:
    name = "flat"

    def elevation_grid(self, lat, lon, radius_m, step_m):
        n = int(2 * radius_m // step_m) + 1
        return np.zeros((n, n))


class TerrainTilesDem:
    """AWS Terrain Tiles (Terrarium PNG), free, no key. elevation = (R*256 + G + B/256) - 32768 metres."""
    name = "terrain-tiles"
    URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"

    def __init__(self, zoom: int = 12, client=None):
        self.zoom, self._client, self._tiles = zoom, client, {}

    @staticmethod
    def decode(rgb: np.ndarray) -> np.ndarray:
        rgb = rgb.astype(np.float64)
        return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0

    def _tile(self, x, y):
        key = (x, y)
        if key not in self._tiles:
            import httpx
            from PIL import Image
            c = self._client or httpx.Client(timeout=15)
            r = c.get(self.URL.format(z=self.zoom, x=x, y=y))
            r.raise_for_status()
            self._tiles[key] = self.decode(np.array(Image.open(io.BytesIO(r.content)).convert("RGB")))
        return self._tiles[key]

    def _px(self, lat, lon):
        n = 2 ** self.zoom
        fx = (lon + 180.0) / 360.0 * n
        lr = math.radians(lat)
        fy = (1.0 - math.asinh(math.tan(lr)) / math.pi) / 2.0 * n
        return fx, fy

    def elevation_grid(self, lat, lon, radius_m, step_m):
        n = int(2 * radius_m // step_m) + 1
        half = (n - 1) / 2.0
        dlat = step_m / M_PER_DEG_LAT
        dlon = step_m / (M_PER_DEG_LAT * math.cos(math.radians(lat)))
        out = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                la, lo = lat + (half - i) * dlat, lon + (j - half) * dlon
                fx, fy = self._px(la, lo)
                tx, ty = int(fx), int(fy)
                t = self._tile(tx, ty)
                out[i, j] = t[min(255, int((fy - ty) * 256)), min(255, int((fx - tx) * 256))]
        return out


# ------------------------------------------------------------------------------------------------------- physics
def tobler_ms(slope: np.ndarray) -> np.ndarray:
    """Tobler's hiking function: W = 6 exp(-3.5 |S + 0.05|) km/h, S = rise/run. Returns m/s, floored for scrambling."""
    return np.maximum(6.0 * np.exp(-3.5 * np.abs(slope + 0.05)) / 3.6, 0.08)


def travel_time_grid(elev: np.ndarray, step_m: float, start, speed_fn=tobler_ms) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    n = elev.shape[0]
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, wts = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)):
        i0, i1 = max(0, -di), min(n, n - di)
        j0, j1 = max(0, -dj), min(n, n - dj)
        a = idx[i0:i1, j0:j1]
        b = idx[i0 + di:i1 + di, j0 + dj:j1 + dj]
        dist = step_m * math.hypot(di, dj)
        dh = elev[i0 + di:i1 + di, j0 + dj:j1 + dj] - elev[i0:i1, j0:j1]
        slope = np.clip(dh / dist, -0.6, 0.6)
        rows.append(a.ravel()); cols.append(b.ravel()); wts.append((dist / speed_fn(slope)).ravel())
    g = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tocsr()
    return dijkstra(g, directed=True, indices=start[0] * n + start[1]).reshape(n, n)


# ------------------------------------------------------------------------------------------------- the region
def _grid_latlon(lat, lon, n, step_m):
    half = (n - 1) / 2.0
    dlat = step_m / M_PER_DEG_LAT
    dlon = step_m / (M_PER_DEG_LAT * math.cos(math.radians(lat)))
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return lat + (half - ii) * dlat, lon + (jj - half) * dlon, dlat, dlon


def _contour(lats, lons, dlat, dlon, mask) -> dict:
    """MultiPolygon of the selected cells; consecutive cells in a row are merged into one rectangle."""
    polys = []
    for i in range(mask.shape[0]):
        j = 0
        while j < mask.shape[1]:
            if mask[i, j]:
                k = j
                while k + 1 < mask.shape[1] and mask[i, k + 1]:
                    k += 1
                n, s = lats[i, j] + dlat / 2, lats[i, j] - dlat / 2
                w, e = lons[i, j] - dlon / 2, lons[i, k] + dlon / 2
                polys.append([[[round(w, 6), round(s, 6)], [round(e, 6), round(s, 6)], [round(e, 6), round(n, 6)],
                               [round(w, 6), round(n, 6)], [round(w, 6), round(s, 6)]]])
                j = k + 1
            else:
                j += 1
    return {"type": "MultiPolygon", "coordinates": polys}


def silence_region(last_lat: float, last_lon: float, elapsed_s: float, dem=None, mode: str = "walk", coverage=None,
                   mode_probs: Optional[dict] = None, polyline: Optional[List[List[float]]] = None,
                   max_radius_m: float = 6000.0, step_m: float = 150.0, decay_m: float = 1500.0) -> dict:
    mode = (mode or "walk").lower()
    dem_used = dem or FlatDem()
    try:
        elev = dem_used.elevation_grid(last_lat, last_lon, max_radius_m, step_m)
        dem_name = getattr(dem_used, "name", "dem")
    except Exception:  # noqa: BLE001  network/PIL missing: degrade to flat terrain, and say so
        elev = FlatDem().elevation_grid(last_lat, last_lon, max_radius_m, step_m)
        dem_name = "flat (terrain tiles unavailable)"
    n = elev.shape[0]
    c = (n - 1) // 2
    lats, lons, dlat, dlon = _grid_latlon(last_lat, last_lon, n, step_m)

    if mode in VEHICLE_MS:       # no road network here: straight-line speed cap, heavy weight on the planned route
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        times = np.hypot(ii - c, jj - c) * step_m / VEHICLE_MS[mode]
        note = "vehicle mode: straight-line speed cap (no road network)"
    else:
        times = travel_time_grid(elev, step_m, (c, c))
        note = "walking: Tobler hiking function over DEM"
    reach = times <= max(elapsed_s, step_m / 0.8)
    dist = np.hypot((lats - last_lat) * M_PER_DEG_LAT, (lons - last_lon) * M_PER_DEG_LAT * math.cos(math.radians(last_lat)))
    prior = np.exp(-dist / decay_m)

    if polyline and len(polyline) >= 2:
        pts = np.array([[float(p[0]), float(p[1])] for p in polyline])
        # densify roughly every 200 m so the distance-to-route is meaningful
        dense = []
        for a, b in zip(pts, pts[1:]):
            m = max(1, int(haversine_m(a[0], a[1], b[0], b[1]) // 200))
            for t in np.linspace(0, 1, m, endpoint=False):
                dense.append(a + (b - a) * t)
        dense.append(pts[-1])
        d = np.array(dense)
        dr = np.full((n, n), 1e9)
        for la, lo in d:
            dr = np.minimum(dr, np.hypot((lats - la) * M_PER_DEG_LAT, (lons - lo) * M_PER_DEG_LAT * math.cos(math.radians(last_lat))))
        prior = prior * (1.0 + 2.0 * np.exp(-(dr / 300.0) ** 2))

    mp = mode_probs or {}
    eps = min(0.6, max(0.05, mp.get("battery", 0) + mp.get("app_killed", 0) + mp.get("deliberate", 0)))
    like = np.full((n, n), 0.4)
    if coverage is not None:
        status = {"dead": 1.0, "gray": 0.5, "covered": eps, "unknown": 0.4}
        for i in range(n):
            for j in range(n):
                like[i, j] = status[coverage.lookup(float(lats[i, j]), float(lons[i, j]), min_users=3)]

    post = np.where(reach, prior * like, 0.0)
    if post.sum() <= 0:
        post[c, c] = 1.0
    post = post / post.sum()
    order = np.argsort(post.ravel())[::-1]
    cum = np.cumsum(post.ravel()[order])
    feats, props = [], {}
    for level in (0.5, 0.9):
        k = int(np.searchsorted(cum, level)) + 1
        mask = np.zeros(n * n, dtype=bool)
        mask[order[:k]] = True
        mask = mask.reshape(n, n)
        area = round(mask.sum() * (step_m / 1000.0) ** 2, 2)
        props[f"area_km2_{int(level * 100)}"] = area
        feats.append({"type": "Feature", "properties": {"level": level, "area_km2": area},
                      "geometry": _contour(lats, lons, dlat, dlon, mask)})

    picks, taken = [], np.zeros((n, n), dtype=bool)
    for flat in order[:4000]:
        i, j = divmod(int(flat), n)
        if taken[max(0, i - 4):i + 5, max(0, j - 4):j + 5].any():        # keep picks about 600 m apart
            continue
        taken[i, j] = True
        picks.append({"lat": round(float(lats[i, j]), 6), "lon": round(float(lons[i, j]), 6), "weight": round(float(post[i, j]), 4)})
        if len(picks) == 3:
            break
    truncated = bool(reach[0, :].any() or reach[-1, :].any() or reach[:, 0].any() or reach[:, -1].any())
    return {"type": "FeatureCollection", "features": feats,
            "look_first": picks,
            "properties": {"label": LABEL, "mode": mode, "elapsed_s": round(elapsed_s), "dem": dem_name, "note": note,
                           "truncated_at_max_radius": truncated, "max_radius_m": max_radius_m, **props}}
