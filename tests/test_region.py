"""Silence Forensics search region: terrain-aware reachable set, coverage likelihood, GeoJSON output."""
import numpy as np

from agent import region as rg
from agent.coverage import CoverageMap, CELL_DEG
from agent.util import iso

NOW = 1_800_000_000.0
LAT, LON = 27.3, 88.6


def test_terrarium_decode():
    rgb = np.array([[[131, 232, 0], [128, 0, 0]]], dtype=np.uint8)
    out = rg.TerrainTilesDem.decode(rgb)
    assert abs(out[0, 0] - 1000.0) < 1e-6 and abs(out[0, 1] - 0.0) < 1e-6


def test_tobler_flat_and_slope():
    flat = rg.tobler_ms(np.array([0.0]))[0] * 3.6
    assert 5.0 < flat < 5.2                              # 6 exp(-0.175) = 5.04 km/h
    peak = rg.tobler_ms(np.array([-0.05]))[0] * 3.6
    assert abs(peak - 6.0) < 1e-6                        # gentle downhill is the fastest
    assert rg.tobler_ms(np.array([0.5]))[0] < rg.tobler_ms(np.array([0.0]))[0] / 5


def test_travel_time_on_flat_ground_matches_walking_speed():
    n = 41
    t = rg.travel_time_grid(np.zeros((n, n)), 150.0, (20, 20))
    expect = 3000 / (6 * np.exp(-3.5 * 0.05) / 3.6)      # 3 km due east
    assert abs(t[20, 40] - expect) / expect < 0.05


class SlopeDem:
    name = "test-slope"

    def elevation_grid(self, lat, lon, radius_m, step_m):
        n = int(2 * radius_m // step_m) + 1
        return np.tile(np.linspace(0, 40 * n, n), (n, 1))        # 27% grade rising to the east


def test_steep_terrain_shrinks_the_reachable_area():
    flat = rg.silence_region(LAT, LON, 3600, rg.FlatDem(), "walk")
    steep = rg.silence_region(LAT, LON, 3600, SlopeDem(), "walk")
    assert steep["properties"]["area_km2_90"] < flat["properties"]["area_km2_90"]


def test_output_shape_label_and_nesting():
    r = rg.silence_region(LAT, LON, 5400, rg.FlatDem(), "walk")
    p = r["properties"]
    assert p["label"] == rg.LABEL and p["area_km2_50"] < p["area_km2_90"]
    assert [f["properties"]["level"] for f in r["features"]] == [0.5, 0.9]
    assert r["features"][0]["geometry"]["type"] == "MultiPolygon" and 1 <= len(r["look_first"]) <= 3


def test_dead_zone_attracts_probability_mass():
    rows = []
    for k in range(-20, 21):
        for j in range(-20, 21):
            lat, lon = LAT + k * CELL_DEG, LON + j * CELL_DEG
            dead = 4 <= j <= 7 and -2 <= k <= 2                  # a dead pocket about 2-4 km east
            for u in range(6):
                rows.append({"lat": lat + 1e-4, "lon": lon + 1e-4, "user_id": u, "accuracy": 5,
                             "network_type": "none" if dead else "cellular", "cellular_generation": None if dead else "4g",
                             "recorded_at": iso(NOW - 3600), "received_at": iso(NOW - 3600)})
    cov = CoverageMap.from_rows(rows, NOW)
    r = rg.silence_region(LAT, LON, 3 * 3600, rg.FlatDem(), "walk", coverage=cov,
                          mode_probs={"battery": 0.02, "app_killed": 0.05, "deliberate": 0.0})
    top = r["look_first"][0]
    assert cov.lookup(top["lat"], top["lon"], min_users=3) == "dead"


def test_vehicle_mode_follows_the_planned_route():
    poly = [[LAT, LON], [LAT, LON + 0.15]]
    r = rg.silence_region(LAT, LON, 1800, rg.FlatDem(), "car", polyline=poly)
    assert "vehicle" in r["properties"]["note"]
    assert abs(r["look_first"][0]["lat"] - LAT) < 0.01


def test_terrain_failure_degrades_to_flat_and_says_so():
    class Broken:
        def elevation_grid(self, *a):
            raise RuntimeError("no network")
    r = rg.silence_region(LAT, LON, 1800, Broken(), "walk")
    assert "flat" in r["properties"]["dem"]
