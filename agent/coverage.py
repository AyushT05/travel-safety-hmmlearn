"""Dead-Zone Radio Twin: a crowd-sourced, decaying, k-anonymous map of where cellular data works.

Built only from fixes the app already uploads. Each fix carries the network the phone had at that moment
(`network_type`, `cellular_generation`) and two clocks (`recorded_at` on the device, `received_at` on the server).
A fix recorded OFFLINE arrives late, so `received_at - recorded_at` is a direct measure of "no data here":

    dead     network_type == 'none', or the fix arrived 2+ minutes after it was recorded (queued offline)
    gray     2G/3G, or a 20-120 s upload delay (connected, but barely)
    covered  4G/5G with a normal upload delay
    unknown  too few independent travellers have been there (k-anonymity AND honesty: no data is not "covered")

Wi-Fi fixes say nothing about cellular coverage and are ignored. All parameters are proposed starting values:
tune them in shadow mode before they influence alert timing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .geo import haversine_m
from .util import parse_ts

CELL_DEG = 1 / 200                 # about 550 m x 480 m in India; plain grid, no PostGIS / H3 needed
COARSE = 4                         # corridor grouping uses cells 4x larger
HALF_LIFE_DAYS = 30.0              # new towers / monsoon damage: old observations fade
MIN_OBS = 3
MIN_USERS = 5                      # k-anonymity: never reveal a cell seen by fewer distinct travellers
DEAD_DELAY_S = 120
GRAY_DELAY_S = 20


def cell_id(lat: float, lon: float, size: float = CELL_DEG) -> str:
    return f"{math.floor(lat / size)}:{math.floor(lon / size)}"


def cell_center(cid: str, size: float = CELL_DEG) -> Tuple[float, float]:
    a, b = cid.split(":")
    return (int(a) + 0.5) * size, (int(b) + 0.5) * size


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def classify_fix(row: dict) -> Optional[str]:
    """'covered' | 'gray' | 'dead' | None (no information)."""
    net = (row.get("network_type") or "").lower() or None
    if net == "wifi":
        return None
    delay = None
    if row.get("received_at") and row.get("recorded_at"):
        try:
            delay = parse_ts(row["received_at"]) - parse_ts(row["recorded_at"])
        except Exception:  # noqa: BLE001
            delay = None
    if net == "none":
        return "dead"
    if delay is not None and delay >= DEAD_DELAY_S:
        return "dead"
    gen = (row.get("cellular_generation") or "").lower()
    if net == "cellular":
        if gen in ("2g", "3g"):
            return "gray"
        if delay is not None and delay >= GRAY_DELAY_S:
            return "gray"
        return "covered"
    if delay is not None and delay >= GRAY_DELAY_S:
        return "gray"
    return None            # old rows without network columns and a normal delay: no information


@dataclass
class _Cell:
    w: Dict[str, float] = field(default_factory=lambda: {"covered": 0.0, "gray": 0.0, "dead": 0.0})
    users: set = field(default_factory=set)
    n: int = 0


class CoverageMap:
    def __init__(self, cells: Dict[str, _Cell], min_users: int = MIN_USERS, built_at: float = 0.0):
        self._cells = cells
        self.min_users = min_users
        self.built_at = built_at

    @classmethod
    def from_rows(cls, rows: List[dict], now: float, half_life_days: float = HALF_LIFE_DAYS,
                  min_users: int = MIN_USERS) -> "CoverageMap":
        cells: Dict[str, _Cell] = {}
        for r in rows or []:
            lat, lon = _num(r.get("lat")), _num(r.get("lon"))
            acc = _num(r.get("accuracy"))
            if lat is None or lon is None or (acc is not None and acc > 150):
                continue
            st = classify_fix(r)
            if st is None or not r.get("recorded_at"):
                continue
            age_days = max(0.0, (now - parse_ts(r["recorded_at"])) / 86400.0)
            w = 0.5 ** (age_days / half_life_days)
            c = cells.setdefault(cell_id(lat, lon), _Cell())
            c.w[st] += w
            c.n += 1
            if r.get("user_id") is not None:
                c.users.add(r["user_id"])
        return cls(cells, min_users=min_users, built_at=now)

    def status_of(self, cid: str, min_users: Optional[int] = None) -> str:
        k = self.min_users if min_users is None else min_users
        c = self._cells.get(cid)
        if not c or c.n < MIN_OBS or len(c.users) < k:
            return "unknown"
        tot = sum(c.w.values())
        if tot <= 0:
            return "unknown"
        if c.w["dead"] / tot >= 0.5:
            return "dead"
        if (c.w["dead"] + c.w["gray"]) / tot >= 0.5:
            return "gray"
        return "covered"

    def lookup(self, lat: float, lon: float, min_users: Optional[int] = None) -> str:
        return self.status_of(cell_id(lat, lon), min_users)

    def cells(self, min_users: Optional[int] = None) -> Dict[str, str]:
        return {cid: self.status_of(cid, min_users) for cid in self._cells}

    def __len__(self):
        return len(self._cells)


# ------------------------------------------------------------------------------------------------ along a route
def _densify(poly: List[List[float]], step_m: float = 100.0) -> List[Tuple[float, float, float]]:
    from geofence.route import densify
    return densify([(float(p[0]), float(p[1])) for p in poly], step_m)


def _states(cov: CoverageMap, dense):
    return [cov.lookup(la, lo) for la, lo, _ in dense]


def _nearest_idx(dense, lat, lon) -> int:
    best, bi = 1e18, 0
    for i, (la, lo, _) in enumerate(dense):
        d = haversine_m(lat, lon, la, lo)
        if d < best:
            best, bi = d, i
    return bi


WEAK = ("dead", "gray")


def next_weak_segment(cov: CoverageMap, polyline, lat: float, lon: float, horizon_m: float = 15000.0):
    """First dead/gray stretch AHEAD of the traveller along the planned route, within horizon_m.
    'unknown' is never treated as weak (we cannot claim what we have not observed).
    Returns {'enter_m', 'length_m', 'state', 'enter': (lat, lon), 'exit': (lat, lon)} or None."""
    if not polyline or len(polyline) < 2:
        return None
    dense = _densify(polyline)
    st = _states(cov, dense)
    i0 = _nearest_idx(dense, lat, lon)
    base = dense[i0][2]
    i = i0
    while i < len(dense) and dense[i][2] - base <= horizon_m:
        if st[i] in WEAK:
            j = i
            while j + 1 < len(dense) and st[j + 1] in WEAK:
                j += 1
            return {"enter_m": round(dense[i][2] - base), "length_m": round(dense[j][2] - dense[i][2] + 100),
                    "state": "dead" if "dead" in st[i:j + 1] else "gray",
                    "enter": (dense[i][0], dense[i][1]), "exit": (dense[j][0], dense[j][1])}
        i += 1
    return None


def route_outlook(cov: CoverageMap, polyline) -> Optional[dict]:
    """Every dead/gray stretch of the WHOLE planned route, in metres from the route start. The phone downloads this
    once (while it has data), keeps it, and works out 'weak signal ahead' on its own, so the warning still works
    after it has gone offline. known_share = fraction of the route that has enough observations to say anything."""
    if not polyline or len(polyline) < 2:
        return None
    dense = _densify(polyline)
    st = _states(cov, dense)
    segs, i = [], 0
    while i < len(dense):
        if st[i] in WEAK:
            j = i
            while j + 1 < len(dense) and st[j + 1] in WEAK:
                j += 1
            segs.append({"state": "dead" if "dead" in st[i:j + 1] else "gray",
                         "start_m": round(dense[i][2]), "end_m": round(dense[j][2] + 100),
                         "enter": [round(dense[i][0], 5), round(dense[i][1], 5)],
                         "exit": [round(dense[j][0], 5), round(dense[j][1], 5)]})
            i = j + 1
        else:
            i += 1
    known = sum(1 for x in st if x != "unknown") / max(1, len(st))
    return {"segments": segs, "total_m": round(dense[-1][2]), "known_share": round(known, 2)}


def remaining_weak_m(cov: CoverageMap, polyline, lat: float, lon: float):
    """If the traveller's position is INSIDE a weak stretch of the route: metres left until it ends, else None."""
    if not polyline or len(polyline) < 2:
        return None
    dense = _densify(polyline)
    st = _states(cov, dense)
    i0 = _nearest_idx(dense, lat, lon)
    if st[i0] not in WEAK:
        return None
    j = i0
    while j + 1 < len(dense) and st[j + 1] in WEAK:
        j += 1
    return round(dense[j][2] - dense[i0][2] + 100)


# ------------------------------------------------------------------------------------------ expected re-emergence
# (v_min, v_max) in m/s: conservative bounds for hill roads and trails in the North-East. Refine from recent speed.
MODE_SPEED = {
    "walk": (0.6, 1.7), "cycle": (2.0, 7.0), "bike": (3.0, 16.0), "car": (4.0, 22.0),
    "bus": (3.0, 18.0), "train": (8.0, 35.0), "flight": (50.0, 250.0),
}
BUFFER_MIN = {"walk": 25.0, "cycle": 20.0, "flight": 30.0}      # others 15 min of rest/stop slack


def weather_factor(rain: Optional[str]) -> float:
    """Slow-down factor gamma >= 1 from an IMD-style rain level ('heavy', 'very_heavy'); 1.0 when unknown."""
    return {"heavy": 1.25, "very_heavy": 1.6, "extreme": 1.6}.get((rain or "").lower(), 1.0)


def expected_reemergence(t_enter: float, length_m: float, mode: Optional[str], gamma: float = 1.0,
                         v_recent: Optional[float] = None) -> dict:
    """When the traveller should be back online after entering a dead stretch of length_m at epoch t_enter.
       t_min = t_enter + L / v_max ;  t_max = t_enter + gamma * L / v_min + buffer."""
    vmin, vmax = MODE_SPEED.get((mode or "").lower(), MODE_SPEED["car"])
    if v_recent and v_recent > 0:                    # tighten the bounds around how fast this trip is really going
        vmin = max(vmin, min(0.5 * v_recent, vmax * 0.9))
        vmax = min(vmax, max(1.6 * v_recent, vmin * 1.1))
    buf = BUFFER_MIN.get((mode or "").lower(), 15.0) * 60.0
    return {"t_min": t_enter + length_m / vmax, "t_max": t_enter + max(1.0, gamma) * length_m / vmin + buf,
            "v_min": vmin, "v_max": vmax, "gamma": max(1.0, gamma), "buffer_s": buf}


# ---------------------------------------------------------------------------------------------- correlated outage
def detect_corridor_outages(states: List[dict], window_s: float = 900.0, min_trips: int = 3,
                            min_share: float = 0.5) -> List[dict]:
    """states: [{'card_id', 'lat', 'lon', 'last_seen' (epoch), 'silent' (bool)}] for every ACTIVE trip.
    Several trips going dark together in one area within +-15 min is a probable infrastructure outage, not N emergencies.
    A group is an outage when >=3 trips are silent, or >=50% of >=3 trips (and at least 2) are."""
    groups: Dict[str, List[dict]] = {}
    for s in states:
        if s.get("lat") is None or s.get("lon") is None:
            continue
        groups.setdefault(cell_id(s["lat"], s["lon"], CELL_DEG * COARSE), []).append(s)
    out = []
    for gid, members in groups.items():
        silent = sorted((m for m in members if m.get("silent")), key=lambda m: m["last_seen"])
        if len(silent) < 2:
            continue
        # keep the largest subset that went dark within +-window of each other
        best: List[dict] = []
        for i, a in enumerate(silent):
            sub = [b for b in silent[i:] if b["last_seen"] - a["last_seen"] <= 2 * window_s]
            if len(sub) > len(best):
                best = sub
        n, k = len(members), len(best)
        if k >= min_trips or (n >= 3 and k >= 2 and k / n >= min_share):
            out.append({"area": gid, "card_ids": [m["card_id"] for m in best], "n_active": n,
                        "first_dark": best[0]["last_seen"], "last_dark": best[-1]["last_seen"],
                        "share": round(k / n, 2)})
    return out
