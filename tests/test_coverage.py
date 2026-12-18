"""Dead-Zone Radio Twin: coverage map, route scan, expected re-emergence, correlated outages."""
import numpy as np

from agent import coverage as cv
from agent.util import iso

NOW = 1_800_000_000.0


def row(lat, lon, user, net="cellular", gen="4g", delay=0.0, age_days=0.0):
    t = NOW - age_days * 86400
    return {"lat": lat, "lon": lon, "user_id": user, "network_type": net, "cellular_generation": gen, "accuracy": 10,
            "recorded_at": iso(t), "received_at": iso(t + delay)}


def test_classify_fix():
    assert cv.classify_fix(row(1, 1, 1, net="none", gen=None)) == "dead"
    assert cv.classify_fix(row(1, 1, 1, delay=600)) == "dead"            # queued offline, uploaded 10 min later
    assert cv.classify_fix(row(1, 1, 1, gen="3g")) == "gray"
    assert cv.classify_fix(row(1, 1, 1, delay=45)) == "gray"
    assert cv.classify_fix(row(1, 1, 1)) == "covered"
    assert cv.classify_fix(row(1, 1, 1, net="wifi", gen=None)) is None   # says nothing about cellular
    assert cv.classify_fix({"lat": 1, "lon": 1, "recorded_at": iso(NOW), "received_at": iso(NOW)}) is None


def test_k_anonymity_unknown_below_k_users():
    rows = [row(12.3, 76.6, u, net="none", gen=None) for u in range(4) for _ in range(3)]
    assert cv.CoverageMap.from_rows(rows, NOW).lookup(12.3, 76.6) == "unknown"
    rows += [row(12.3, 76.6, 99, net="none", gen=None)] * 3
    assert cv.CoverageMap.from_rows(rows, NOW).lookup(12.3, 76.6) == "dead"


def test_no_data_is_unknown_never_covered():
    assert cv.CoverageMap.from_rows([], NOW).lookup(12.3, 76.6) == "unknown"


def test_old_observations_decay():
    old = [row(12.3, 76.6, u, age_days=90) for u in range(6)]                        # covered, 3 half-lives ago
    new = [row(12.3, 76.6, u, net="none", gen=None) for u in range(6)]               # dead now (a tower was removed)
    assert cv.CoverageMap.from_rows(old + new, NOW).lookup(12.3, 76.6) == "dead"


def _map_with(dead_lon_range, lat=12.3):
    rows = []
    for k in range(60):
        lon = 76.60 + k * cv.CELL_DEG
        dead = dead_lon_range[0] <= lon <= dead_lon_range[1]
        for u in range(6):
            rows.append(row(lat + 0.0001, lon + 0.0001, u, net="none" if dead else "cellular", gen=None if dead else "4g"))
    return cv.CoverageMap.from_rows(rows, NOW)


def test_next_weak_segment_ahead_on_route():
    cov = _map_with((76.66, 76.70))
    poly = [[12.3001, 76.60], [12.3001, 76.75]]
    seg = cv.next_weak_segment(cov, poly, 12.3001, 76.61)
    assert seg and seg["state"] == "dead"
    assert 4000 < seg["enter_m"] < 7000 and 3000 < seg["length_m"] < 6500
    assert cv.next_weak_segment(cov, poly, 12.3001, 76.72) is None           # already past it
    assert cv.remaining_weak_m(cov, poly, 12.3001, 76.68) > 0                 # inside it
    assert cv.remaining_weak_m(cov, poly, 12.3001, 76.61) is None


def test_unknown_cells_are_not_treated_as_weak():
    cov = cv.CoverageMap.from_rows([], NOW)
    assert cv.next_weak_segment(cov, [[12.3, 76.6], [12.3, 76.7]], 12.3, 76.6) is None


def test_expected_reemergence_formula():
    e = cv.expected_reemergence(0.0, 12000, "car")
    assert round(e["t_min"]) == round(12000 / 22) and round(e["t_max"]) == round(12000 / 4 + 900)
    slow = cv.expected_reemergence(0.0, 12000, "car", gamma=cv.weather_factor("very_heavy"))
    assert slow["t_max"] > e["t_max"] and cv.weather_factor(None) == 1.0
    walk = cv.expected_reemergence(0.0, 3000, "walk")
    assert walk["buffer_s"] == 25 * 60 and walk["t_max"] > 3000 / 0.6


def _st(i, lat, lon, seen, silent=True):
    return {"card_id": f"c{i}", "lat": lat, "lon": lon, "last_seen": seen, "silent": silent}


def test_three_trips_dark_together_is_one_corridor_outage():
    s = [_st(i, 12.30 + i * 0.001, 76.60, NOW + i * 120) for i in range(3)]
    out = cv.detect_corridor_outages(s)
    assert len(out) == 1 and len(out[0]["card_ids"]) == 3


def test_two_of_five_or_spread_out_silences_are_not_an_outage():
    s = [_st(0, 12.3, 76.6, NOW), _st(1, 12.3, 76.6, NOW + 60)] + [_st(i, 12.3, 76.6, NOW, silent=False) for i in range(2, 5)]
    assert cv.detect_corridor_outages(s) == []
    spread = [_st(i, 12.3, 76.6, NOW + i * 3600) for i in range(3)]
    assert cv.detect_corridor_outages(spread) == []


def test_half_of_three_active_trips_counts():
    s = [_st(0, 12.3, 76.6, NOW), _st(1, 12.3, 76.6, NOW + 60), _st(2, 12.3, 76.6, NOW, silent=False)]
    assert len(cv.detect_corridor_outages(s)) == 1


def test_route_outlook_lists_weak_stretches_and_known_share():
    cov = _map_with((76.66, 76.70))
    o = cv.route_outlook(cov, [[12.3001, 76.60], [12.3001, 76.75]])
    assert len(o["segments"]) == 1 and o["segments"][0]["state"] == "dead"
    s = o["segments"][0]
    assert 4000 < s["start_m"] < 7000 and s["end_m"] > s["start_m"] + 3000 and o["total_m"] > 15000
    assert 0 < o["known_share"] <= 1
    assert cv.route_outlook(cv.CoverageMap.from_rows([], NOW), [[12.3, 76.6], [12.3, 76.7]])["segments"] == []
    assert cv.route_outlook(cov, []) is None
