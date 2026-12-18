"""Silence Forensics: when a traveller's data stops, work out WHY from the app's own telemetry.

Output is a probability over loss modes plus the human-readable evidence behind it, and a triage decision (how long
to wait, when to check in). It is deliberately rule-based and fully explainable: the rules are written down as scores,
every number is a proposed starting value, and the labels produced by `label_silence` (what really happened, learnt
when the phone reconnects) are what you tune and later calibrate them against. Silence alone NEVER triggers an
automatic SOS: this module only changes how long we wait and how we ask.

Loss modes
  battery        phone died / is about to
  coverage_hole  entered a dead or gray zone
  app_killed     the OS or the user stopped the app (aggressive OEM battery managers are a known cause)
  abrupt_cut     everything looked healthy and the stream just stopped: the worrying one
  fall_like      sharp deceleration to rest, or a detected fall, then silence
  deliberate     the traveller stopped tracking on purpose
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from .util import parse_ts

MODES = ("battery", "coverage_hole", "app_killed", "abrupt_cut", "fall_like", "deliberate")
# Vendors documented to kill background apps (dontkillmyapp.com). A prior, never proof.
AGGRESSIVE_OEMS = ("xiaomi", "redmi", "poco", "oneplus", "oppo", "realme", "vivo", "huawei", "honor", "samsung")


def _num(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _ts(v):
    try:
        return parse_ts(v) if v else None
    except Exception:  # noqa: BLE001
        return None


def normalise_rows(locations) -> List[dict]:
    out = []
    for r in locations or []:
        t = _ts(r.get("recorded_at"))
        if t is None or r.get("lat") is None or r.get("lon") is None:
            continue
        out.append({
            "t": t, "rt": _ts(r.get("received_at")) or t, "lat": float(r["lat"]), "lon": float(r["lon"]),
            "speed": _num(r.get("speed")), "acc": _num(r.get("accuracy")),
            "batt": _num(r.get("battery_level")), "charging": r.get("battery_charging"), "saver": r.get("battery_saver"),
            "net": (r.get("network_type") or "").lower() or None, "gen": (r.get("cellular_generation") or "").lower() or None,
            "bars": _num(r.get("signal_bars")), "user_id": r.get("user_id"),
        })
    out.sort(key=lambda f: f["t"])
    return out


def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else None


def _events(snap) -> List[dict]:
    ev = []
    for e in snap.get("device_events") or []:
        t = _ts(e.get("at"))
        if t is not None:
            ev.append({"kind": e.get("kind"), "t": t, "data": e.get("data") or {}})
    return sorted(ev, key=lambda e: e["t"])


def build_features(snap: dict, now: float, coverage=None) -> Optional[dict]:
    rows = normalise_rows(snap.get("locations"))
    if not rows:
        return None
    last = rows[-1]
    f: dict = {"age_s": now - last["t"], "last_t": last["t"], "lat": last["lat"], "lon": last["lon"]}

    # --- battery
    w = [r for r in rows if r["batt"] is not None and r["t"] >= last["t"] - 1800]
    f["battery_known"] = last["batt"] is not None
    f["batt"] = last["batt"]
    f["charging"] = last["charging"]
    f["saver"] = last["saver"]
    f["batt_slope"] = None                            # percent per minute, positive = draining
    if len(w) >= 3 and w[-1]["t"] - w[0]["t"] >= 300:
        f["batt_slope"] = (w[0]["batt"] - w[-1]["batt"]) / ((w[-1]["t"] - w[0]["t"]) / 60.0)

    # --- radio
    f["net"], f["gen"], f["bars"] = last["net"], last["gen"], last["bars"]
    early = [r["bars"] for r in rows if r["bars"] is not None and last["t"] - 900 <= r["t"] <= last["t"] - 300]
    tail = [r["bars"] for r in rows[-3:] if r["bars"] is not None]
    f["bars_drop"] = (_median(early) - _median(tail)) if early and tail else 0.0
    f["radio_known"] = last["net"] is not None

    # --- motion just before the stop
    prev = [r["speed"] for r in rows if r["speed"] is not None and last["t"] - 150 <= r["t"] <= last["t"] - 45]
    fin = [r["speed"] for r in rows[-3:] if r["speed"] is not None]
    f["decel"] = bool(prev and fin and _median(prev) >= 1.0 and _median(fin) < 0.5)

    # --- device and events
    man = ((snap.get("device") or {}).get("manufacturer") or "").lower()
    f["oem_aggressive"] = any(o in man for o in AGGRESSIVE_OEMS)
    ev = _events(snap)
    recent = [e for e in ev if e["t"] >= last["t"] - 1200]
    f["battery_critical_event"] = any(e["kind"] == "battery_critical" for e in recent)
    stops = [e for e in ev if e["kind"] == "tracking_stopped" and e["t"] >= last["t"] - 120]
    f["tracking_stopped"] = bool(stops)
    falls = [e for e in recent if e["kind"] == "fall_detected"]
    cancels = [e for e in recent if e["kind"] == "fall_cancelled"]
    f["fall_event"] = bool(falls) and not (cancels and cancels[-1]["t"] > falls[-1]["t"])

    # --- predicted coverage at the last position
    f["hole"] = coverage.lookup(last["lat"], last["lon"]) if coverage is not None else "unknown"
    return f


def classify_loss(f: dict) -> dict:
    s: Dict[str, float] = {m: 0.0 for m in MODES}
    s["app_killed"] = 0.8                              # weak baseline: Android does this a lot
    why: Dict[str, List[str]] = {m: [] for m in MODES}

    def add(mode, pts, text):
        s[mode] += pts
        why[mode].append(text)

    b, chg = f.get("batt"), f.get("charging")
    if f.get("battery_known"):
        if b <= 5 and not chg:
            add("battery", 4.0, f"battery was {int(b)}% and not charging")
        elif b <= 10 and not chg:
            add("battery", 2.5, f"battery was {int(b)}%")
        if f.get("batt_slope") is not None and f["batt_slope"] >= 0.5 and b <= 25 and not chg:
            add("battery", 1.5, f"draining {f['batt_slope']:.1f}%/min")
        if f.get("saver") and b <= 20:
            add("battery", 0.5, "battery saver on")
        if b >= 30:
            add("battery", -3.0, f"battery healthy ({int(b)}%)")
    if f.get("battery_critical_event"):
        add("battery", 2.0, "app logged a battery-critical event")

    hole = f.get("hole")
    if hole == "dead":
        add("coverage_hole", 3.0, "last position is in a known dead zone")
    elif hole == "gray":
        add("coverage_hole", 1.5, "last position is in a known weak-signal zone")
    if f.get("radio_known"):
        if f.get("net") == "none" or (f.get("bars") is not None and f["bars"] <= 1):
            add("coverage_hole", 2.5, "signal was already gone or at 1 bar at the last fix")
        if f.get("bars_drop", 0) >= 2:
            add("coverage_hole", 1.5, "signal was falling before the stop")

    healthy = f.get("battery_known") and b >= 25 and f.get("radio_known") and (f.get("bars") or 0) >= 3
    if healthy and hole not in ("dead", "gray"):
        add("abrupt_cut", 3.0, f"battery {int(b)}% and strong signal at the last fix, in covered or unmapped ground")
        if f.get("bars_drop", 0) <= 0:
            add("abrupt_cut", 1.0, "signal was stable up to the last fix")
        add("coverage_hole", -2.0, "signal was strong and no hole is known here")

    if f.get("oem_aggressive"):
        add("app_killed", 1.5, "this phone brand is known to kill background apps")

    if f.get("fall_event"):
        add("fall_like", 5.0, "the phone detected a fall shortly before the stop")
    elif f.get("decel") and (not f.get("battery_known") or b >= 15):
        add("fall_like", 4.5, "speed dropped sharply to rest in the last minute before the stop")

    if f.get("tracking_stopped"):
        add("deliberate", 6.0, "the traveller pressed stop tracking")

    z = {m: math.exp(v) for m, v in s.items()}
    tot = sum(z.values())
    probs = {m: round(z[m] / tot, 3) for m in MODES}
    top = max(probs, key=probs.get)
    return {"probs": probs, "top": top, "confidence": probs[top],
            "reasons": why[top][:3] or ["no strong evidence either way"], "scores": {m: round(v, 2) for m, v in s.items()}}


def triage(res: dict, hole_remaining_s: Optional[float] = None) -> dict:
    """How patient to be. Starting values, tune in shadow mode. grace_s = extra wait before escalating."""
    top, p = res["top"], res["confidence"]
    if top == "deliberate" and p >= 0.6:
        return {"action": "close", "grace_s": 0, "text": "Tracking was stopped on purpose: no alarm."}
    if top == "battery" and p >= 0.5:
        return {"action": "notify_low", "grace_s": 1800,
                "text": "Phone battery most likely ended: tell contacts the phone died, not SOS."}
    if top == "coverage_hole" and p >= 0.5:
        g = max(900.0, hole_remaining_s) if hole_remaining_s else 1800.0
        return {"action": "hold", "grace_s": round(g), "text": "Probably in a dead zone: hold until the expected exit time."}
    if top == "fall_like" and p >= 0.4:
        return {"action": "fast", "grace_s": 0, "check_in_s": 120, "contact_poll_s": 300,
                "text": "Stopped sharply or a fall was detected, then silence: check in fast."}
    if top == "abrupt_cut" and p >= 0.4:
        return {"action": "fast", "grace_s": 0, "check_in_s": 180, "contact_poll_s": 480,
                "text": "Abrupt silence with a healthy phone and strong signal: check in fast."}
    return {"action": "normal", "grace_s": 0, "text": "Cause unclear: normal escalation."}


def analyse_silence(snap: dict, now: float, coverage=None, hole_remaining_s: Optional[float] = None) -> Optional[dict]:
    f = build_features(snap, now, coverage)
    if f is None:
        return None
    res = classify_loss(f)
    res["triage"] = triage(res, hole_remaining_s)
    res["features"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in f.items()
                       if k in ("age_s", "batt", "charging", "net", "gen", "bars", "bars_drop", "batt_slope", "decel", "hole",
                                "oem_aggressive", "fall_event", "tracking_stopped")}
    return res


# --------------------------------------------------------------------------------------------- self-labelling
def find_silences(rows: List[dict], min_gap_s: float = 180.0) -> List[dict]:
    """Gaps in what the SERVER received (received_at). Rows are normalise_rows() output.
    backfill = fixes the phone recorded INSIDE the gap and uploaded when it reconnected: proof the phone was alive."""
    rs = sorted(rows, key=lambda r: r["rt"])
    out = []
    for a, b in zip(rs, rs[1:]):
        if b["rt"] - a["rt"] <= min_gap_s:
            continue
        burst = [r for r in rs if b["rt"] <= r["rt"] <= b["rt"] + 120 and a["rt"] < r["t"] < b["rt"] - 30]
        out.append({"start": a["rt"], "end": b["rt"], "last_before": a, "first_after": b, "backfill": burst})
    return out


def label_silence(sil: dict, events: List[dict]) -> dict:
    """What really happened, learnt after the fact. Every resolved silence is a free, real label."""
    a, b = sil["last_before"], sil["first_after"]
    if any(e["kind"] == "tracking_stopped" and a["t"] - 60 <= e["t"] <= sil["end"] for e in events):
        return {"label": "deliberate_stop", "label_source": "tracking_stopped"}
    if len(sil["backfill"]) >= 2:
        return {"label": "coverage_hole", "label_source": "backfill"}
    if any(e["kind"] == "app_started" and sil["start"] < e["t"] <= sil["end"] + 120 for e in events):
        return {"label": "app_killed", "label_source": "process_restart"}
    if (a["batt"] is not None and a["batt"] <= 8 and not a["charging"]
            and (b["charging"] is True or (b["batt"] is not None and b["batt"] >= a["batt"] + 5))):
        return {"label": "battery_death", "label_source": "battery"}
    return {"label": "unresolved", "label_source": None}
