"""Silence Forensics: loss-mode classifier, triage and self-labelling."""
from agent import silence as sl
from agent.coverage import CoverageMap
from agent.util import iso

NOW = 1_800_000_000.0


def fixes(n, step=30, **kw):
    """n fixes ending 10 s before NOW; kw values may be callables of i (0 = oldest)."""
    out = []
    for i in range(n):
        t = NOW - 10 - (n - 1 - i) * step
        d = {"lat": 26.1, "lon": 91.7, "accuracy": 8, "speed": 0.0, "recorded_at": iso(t), "received_at": iso(t)}
        for k, v in kw.items():
            d[k] = v(i) if callable(v) else v
        out.append(d)
    return out


def snap(locs, events=None, device=None):
    return {"locations": locs, "device_events": events or [], "device": device or {}}


def top(s, now=NOW + 400, cov=None):
    r = sl.analyse_silence(s, now, cov)
    return r["top"], r


def test_dying_battery_is_battery():
    locs = fixes(40, battery_level=lambda i: max(2, 24 - i // 2), battery_charging=False, network_type="cellular",
                 cellular_generation="4g", signal_bars=3)
    t, r = top(snap(locs))
    assert t == "battery" and r["triage"]["action"] == "notify_low"
    assert any("battery" in x for x in r["reasons"])


def test_signal_falling_into_a_known_dead_zone_is_a_hole():
    rows = []
    for u in range(6):
        for _ in range(3):
            rows.append({"lat": 26.1, "lon": 91.7, "user_id": u, "network_type": "none", "accuracy": 5,
                         "recorded_at": iso(NOW - 86400), "received_at": iso(NOW - 86400)})
    cov = CoverageMap.from_rows(rows, NOW)
    locs = fixes(40, battery_level=70, battery_charging=False, network_type="cellular", cellular_generation="4g",
                 signal_bars=lambda i: 3 if i < 30 else 1)
    t, r = top(snap(locs), cov=cov)
    assert t == "coverage_hole" and r["triage"]["action"] == "hold" and r["triage"]["grace_s"] >= 900


def test_healthy_phone_strong_signal_abrupt_stop_is_the_worrying_case():
    locs = fixes(40, battery_level=82, battery_charging=False, network_type="cellular", cellular_generation="5g", signal_bars=4)
    t, r = top(snap(locs))
    assert t == "abrupt_cut" and r["triage"]["action"] == "fast" and r["triage"]["check_in_s"] <= 180


def test_sharp_deceleration_then_silence_is_fall_like():
    locs = fixes(40, speed=lambda i: 1.5 if i < 36 else 0.0, battery_level=70, network_type="cellular",
                 cellular_generation="4g", signal_bars=3)
    t, r = top(snap(locs))
    assert t == "fall_like" and r["triage"]["action"] == "fast" and r["triage"]["check_in_s"] <= 120


def test_detected_fall_event_dominates_and_a_cancelled_one_does_not():
    base = dict(battery_level=70, network_type="cellular", cellular_generation="4g", signal_bars=3)
    ev = [{"kind": "fall_detected", "at": iso(NOW - 30)}]
    assert top(snap(fixes(40, **base), ev))[0] == "fall_like"
    ev2 = ev + [{"kind": "fall_cancelled", "at": iso(NOW - 10)}]
    assert top(snap(fixes(40, **base), ev2))[0] != "fall_like"


def test_stop_tracking_event_is_deliberate_and_closes():
    ev = [{"kind": "tracking_stopped", "at": iso(NOW - 5)}]
    t, r = top(snap(fixes(40, battery_level=60, network_type="cellular", signal_bars=3), ev))
    assert t == "deliberate" and r["triage"]["action"] == "close"


def test_oem_prior_only_matters_when_nothing_else_is_known():
    t, _ = top(snap(fixes(10), device={"manufacturer": "Xiaomi"}))
    assert t == "app_killed"
    t2, _ = top(snap(fixes(10)))
    assert t2 == "app_killed"          # baseline: with no telemetry at all, Android killing the app is the likeliest cause
    r = sl.analyse_silence(snap(fixes(10)), NOW + 400)
    assert r["triage"]["action"] == "normal"


def test_probabilities_sum_to_one_and_no_rows_gives_none():
    r = sl.analyse_silence(snap(fixes(10, battery_level=50)), NOW + 400)
    assert abs(sum(r["probs"].values()) - 1) < 0.01
    assert sl.analyse_silence({"locations": []}, NOW) is None


# ------------------------------------------------------------------------------------------- self-labelling
def _rows(spec):
    """spec: [(recorded_t, received_t, battery, charging)]"""
    return sl.normalise_rows([{"lat": 26.1, "lon": 91.7, "recorded_at": iso(t), "received_at": iso(rt),
                               "battery_level": b, "battery_charging": c} for t, rt, b, c in spec])


def test_backfilled_fixes_prove_a_coverage_hole():
    rows = _rows([(1000, 1000, 60, False), (1030, 1030, 60, False),
                  (1300, 2000, 59, False), (1500, 2001, 59, False), (1700, 2002, 58, False), (2000, 2003, 58, False)])
    sils = sl.find_silences(rows)
    assert len(sils) == 1 and len(sils[0]["backfill"]) >= 2
    assert sl.label_silence(sils[0], [])["label"] == "coverage_hole"


def test_battery_death_is_labelled_from_charging_on_return():
    rows = _rows([(1000, 1000, 6, False), (1030, 1030, 3, False), (5000, 5000, 9, True)])
    s = sl.find_silences(rows)[0]
    assert s["backfill"] == [] and sl.label_silence(s, [])["label"] == "battery_death"


def test_process_restart_means_app_killed_and_stop_event_means_deliberate():
    rows = _rows([(1000, 1000, 80, False), (1030, 1030, 80, False), (5000, 5000, 79, False)])
    s = sl.find_silences(rows)[0]
    assert sl.label_silence(s, [{"kind": "app_started", "t": 4990}])["label"] == "app_killed"
    assert sl.label_silence(s, [{"kind": "tracking_stopped", "t": 1100}])["label"] == "deliberate_stop"
    assert sl.label_silence(s, [])["label"] == "unresolved"
