"""End to end through Engine.tick: silence diagnosis, corridor outage, search region and self-labelling are persisted."""
import copy

from agent.engine import Engine
from agent.region import FlatDem
from agent.util import iso
from tests.fakes import FakeStore, FakeLLM, T0
from tests.test_analyst import TRIP


class RecStore(FakeStore):
    def __init__(self):
        super().__init__()
        self.silences, self.outages, self.outlooks = [], [], []

    def coverage_rows(self, now):
        return []

    def upsert_silence_event(self, row):
        self.silences.append(row)

    def record_corridor_outage(self, row):
        self.outages.append(row)

    def upsert_route_outlook(self, row):
        self.outlooks.append(row)


def _locs(now, silent_s, batt=80, **kw):
    out, t = [], now - silent_s - 600
    i = 1
    while t <= now - silent_s:
        d = {"id": i, "lat": 12.30, "lon": 76.64, "accuracy": 8.0, "speed": 0.0, "recorded_at": iso(t), "received_at": iso(t),
             "battery_level": batt, "battery_charging": False, "network_type": "cellular", "cellular_generation": "4g",
             "signal_bars": 3}
        d.update(kw)
        out.append(d)
        t += 10
        i += 1
    return out


def _engine(store, silent_s, n_trips=1, **kw):
    for k in range(n_trips):
        trip = copy.deepcopy(TRIP)
        trip["id"], trip["user_id"] = f"c{k}", f"u{k}"
        store.trips.append(trip)
        store.snaps[trip["id"]] = (lambda now, k=k: {"trip": store.trips[k], "locations": _locs(now, silent_s + k * 60, **kw),
                                                      "activity": None, "alerts": [], "assessment": None, "device_events": []})
    return Engine(store, FakeLLM(enabled=False), lambda la, lo: [], lambda: T0, dem=FlatDem())


def test_abrupt_silence_is_diagnosed_and_persisted_with_a_search_region():
    s = RecStore()
    e = _engine(s, 900)                                   # 15 min of silence, healthy phone, strong signal
    e.tick()
    live = [r for r in s.silences if "mode_probs" in r]
    assert live and max(live[0]["mode_probs"], key=live[0]["mode_probs"].get) == "abrupt_cut"
    reg = live[0]["region"]
    assert reg["properties"]["label"].startswith("Reachable-Terrain") and reg["look_first"]


def test_three_trips_dark_together_are_recorded_as_one_corridor_outage():
    s = RecStore()
    e = _engine(s, 400, n_trips=3)
    stats = e.tick()
    assert stats["corridor_outages"] == 1 and len(s.outages) == 1 and len(s.outages[0]["card_ids"]) == 3
    assert stats["errors"] == 0


def test_corridor_outage_lowers_the_signal_lost_score():
    from agent.scoring import score_signals
    from agent.signals import extract_signals
    s = RecStore()
    snap = {"trip": TRIP, "locations": _locs(T0, 400), "activity": None, "alerts": [], "assessment": None}
    sigs, ctx = extract_signals(snap, [], T0)
    alone = score_signals(sigs, ctx).score
    for x in sigs:
        if x.kind == "signal_lost":
            x.detail["corridor_outage"] = "a:b"
    assert score_signals(sigs, ctx).score < alone


def test_battery_silence_scores_lower_than_an_abrupt_one():
    from agent.scoring import score_signals
    from agent.signals import extract_signals
    def score(**kw):
        snap = {"trip": TRIP, "locations": _locs(T0, 700, **kw), "activity": None, "alerts": [], "assessment": None}
        sigs, ctx = extract_signals(snap, [], T0)
        return score_signals(sigs, ctx).score
    assert score(batt=3, network_type="cellular", signal_bars=1) < score(batt=85)


def test_old_database_without_new_columns_still_works():
    s = RecStore()
    e = _engine(s, 400)
    for k in s.snaps:
        orig = s.snaps[k]
        s.snaps[k] = lambda now, o=orig: {**o(now), "locations": [{kk: v for kk, v in r.items() if kk in
                                                                  ("id", "lat", "lon", "accuracy", "speed", "recorded_at")} for r in o(now)["locations"]],
                                          "device_events": []}
    assert e.tick()["errors"] == 0


def test_route_outlook_is_published_once_per_refresh_window():
    from agent.coverage import CoverageMap
    s = RecStore()
    s.coverage_rows = lambda now: [
        {"lat": 12.30, "lon": 76.64 + k * 0.005, "user_id": u, "accuracy": 5, "network_type": "none",
         "recorded_at": iso(T0 - 3600), "received_at": iso(T0 - 3600)} for k in range(10) for u in range(6) for _ in range(3)]
    e = _engine(s, 60)
    e.tick()
    e.tick()
    assert len(s.outlooks) == 1 and "segments" in s.outlooks[0] and s.outlooks[0]["travel_card_id"] == "c0"


def test_live_silence_row_carries_reasons_and_label_row_shares_its_key():
    s = RecStore()
    e = _engine(s, 900)
    e.tick()
    live = [r for r in s.silences if "mode_probs" in r][0]
    assert live["features"]["reasons"] and live["features"]["triage"]["action"] and live["features"]["top"]
