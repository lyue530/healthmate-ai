"""Evidence packs: the only material the language model is allowed to talk about.

An evidence pack is a list of numbered items. Each item states one fact with
its metric, its time window, its value and (where it makes sense) a personal
baseline, the signed difference, and the direction of that difference already
put into words. Items also carry the set of numbers a sentence citing them may
legitimately contain; the verifier uses that set to catch invented figures.

Item id prefixes:
    P  forecasts from the prediction model       (P1 fatigue, P2 readiness, ...)
    D  the model's largest drivers for a forecast
    A  how accurate the forecast is on unseen people
    E  wearable measurements against the person's own baseline
    R  most recent self-reports
    W  weekly comparison (this week vs. the week before)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import WELLNESS_COLS
from .features import FEATURE_META, PRIMARY_TARGETS, TARGET_META, TARGETS
from .store import ROOT, DataStore

# Which direction is "better" for each metric (None = neither).
HIGHER_IS_BETTER = {
    "sleep_minutes": True, "sleep_efficiency": True, "deep_minutes": True, "rem_minutes": True,
    "sleep_score": True, "sleep_rhr": False, "resting_hr": False, "steps": None,
    "very_active_minutes": None, "training_load": None, "acwr": None,
    **{t: True for t in WELLNESS_COLS},
}

METRIC_LABELS = {
    "sleep_minutes": ("time asleep", "min", 0),
    "sleep_efficiency": ("sleep efficiency", "%", 0),
    "deep_minutes": ("deep sleep", "min", 0),
    "rem_minutes": ("REM sleep", "min", 0),
    "sleep_score": ("Fitbit sleep score", "points", 0),
    "sleep_rhr": ("resting heart rate during sleep", "bpm", 0),
    "resting_hr": ("daytime resting heart rate", "bpm", 1),
    "steps": ("steps", "steps", 0),
    "very_active_minutes": ("very active minutes", "min", 0),
    "training_load": ("training load (session RPE x minutes)", "AU", 0),
}

REPORT_LABELS = {
    "fatigue": "fatigue (1-5, higher = fresher)",
    "mood": "mood (1-5, higher = better)",
    "readiness": "readiness to train (0-10)",
    "sleep_duration_h": "self-reported sleep duration (hours)",
    "sleep_quality": "sleep quality (1-5, higher = more restful)",
    "soreness": "muscle soreness (1-5, higher = less sore)",
    "stress": "stress (1-5, higher = more relaxed)",
}

# Words a sentence must use to be talking about a metric. Checked most specific
# first, so "deep_minutes" requires "deep", not just "sleep".
KEYWORDS = [
    ("sleep_quality", ["sleep quality", "restful", "quality"]),
    ("deep", ["deep"]), ("rem", ["rem"]), ("efficiency", ["efficien"]), ("score", ["score"]),
    ("rhr", ["heart", "pulse", "bpm"]), ("resting_hr", ["heart", "pulse", "bpm"]),
    ("sleep", ["sleep", "slept", "asleep"]), ("steps", ["step", "walk"]),
    ("very_active", ["active", "activity", "exercise"]), ("zone", ["zone", "heart"]),
    ("acwr", ["load", "train"]), ("training", ["train", "load", "session", "workout", "exercise"]),
    ("sessions", ["session", "train", "workout"]), ("fatigue", ["fatigue", "tired", "fresh", "energ"]),
    ("readiness", ["ready", "readiness"]), ("stress", ["stress", "relax"]), ("mood", ["mood"]),
    ("soreness", ["sore", "muscle"]), ("reports", ["report", "check-in", "form"]),
]


def keywords_for(metric: str) -> list[str]:
    for key, words in KEYWORDS:
        if key in metric:
            return words
    return [metric.split("_")[0]]


WORDS = {"above": "higher than", "below": "lower than", "same": "about the same as"}


@dataclass
class Item:
    id: str
    kind: str
    metric: str
    label: str
    window: str
    value: float | None
    unit: str = ""
    baseline: float | None = None
    baseline_window: str | None = None
    delta: float | None = None
    direction: str | None = None   # above / below / same, relative to the baseline
    valence: str | None = None     # better / worse / None
    text: str = ""
    numbers: list[float] = field(default_factory=list)
    about: str | None = None       # for drivers: the forecast target they push

    @property
    def keywords(self) -> list[str]:
        return keywords_for(self.metric)


@dataclass
class EvidencePack:
    pid: str
    date: str
    kind: str
    items: list[Item]
    not_available: list[str]

    def by_id(self) -> dict[str, Item]:
        return {i.id: i for i in self.items}

    def render(self) -> str:
        lines = [f"[{i.id}] {i.text}" for i in self.items]
        if self.not_available:
            lines.append("Not available in this person's data: " + ", ".join(self.not_available) + ".")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"pid": self.pid, "date": self.date, "kind": self.kind,
                "items": [asdict(i) for i in self.items], "not_available": self.not_available}


# ---------------------------------------------------------------------------
# helpers


def _fmt(x: float, dec: int) -> str:
    if dec == 0:
        return f"{int(round(x)):,}"
    return f"{x:,.{dec}f}"


def _r(x: float, dec: int) -> float:
    return round(float(x), dec) if dec else float(int(round(x)))


def _direction(delta: float, baseline: float, tol_abs: float, tol_rel: float = 0.03) -> str:
    if abs(delta) <= max(tol_abs, tol_rel * abs(baseline)):
        return "same"
    return "above" if delta > 0 else "below"


def _valence(metric: str, direction: str) -> str | None:
    hib = HIGHER_IS_BETTER.get(metric)
    if hib is None or direction == "same":
        return None
    return "better" if (direction == "above") == hib else "worse"


def _numbers(*vals: float | None, minutes: bool = False) -> list[float]:
    out: list[float] = []
    for v in vals:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        out += [float(v), abs(float(v)), round(float(v), 1), round(abs(float(v)), 1),
                float(round(v)), float(abs(round(v)))]
        if minutes:  # allow the same duration expressed in hours
            h = abs(float(v)) / 60
            out += [round(h, 1), round(h, 2), float(int(h)), float(round(abs(v) - 60 * int(h)))]
    return sorted(set(out))


def _load_metrics(root: Path) -> dict:
    p = root / "artifacts/metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _hm(minutes: float) -> str:
    h, m = divmod(int(round(minutes)), 60)
    return f"{h} h {m} min"


# ---------------------------------------------------------------------------
# daily pack


def daily_pack(store: DataStore, pid: str, date: pd.Timestamp, root: Path = ROOT,
               all_reports: bool = False) -> EvidencePack:
    """Evidence for one morning. Self-reports that match the person's usual level are left
    out of the brief's pack to keep the prompt short; chat passes all_reports=True so
    "are my muscles more sore than usual?" can be answered with "no, about the same"."""
    days = store.days(pid)
    days = days[days["date"] <= date]
    today = days[days["date"] == date]
    if today.empty:
        raise KeyError(f"no data for {pid} on {date.date()}")
    today = today.iloc[0]
    prior = days[days["date"] < date]
    prior28 = prior.tail(28)
    prior7 = prior.tail(7)
    preds = store.predict(pid, date)
    metrics = _load_metrics(root)

    items: list[Item] = []
    missing: list[str] = []

    # --- forecasts ---------------------------------------------------------
    for k, t in enumerate(TARGETS, 1):
        if t not in preds:
            continue
        p = preds[t]
        meta = TARGET_META[t]
        val, avg = p["prediction_rounded"], round(p["recent_average"], 1)
        d = val - avg
        direction = "same" if abs(d) < 0.5 else ("above" if d > 0 else "below")
        val_word = {"fatigue": ("fresher", "more tired"), "readiness": ("more ready", "less ready"),
                    "sleep_quality": ("more restful", "less restful"),
                    "stress": ("more relaxed", "more stressed")}[t]
        rel = (f"{WORDS[direction]} your recent level"
               + ("" if direction == "same" else f" ({val_word[0] if direction == 'above' else val_word[1]})"))
        items.append(Item(
            id=f"P{k}", kind="forecast", metric=t, label=f"forecast {meta['label']}",
            window="this morning", value=val, unit=f"on a {meta['scale']} scale",
            baseline=avg, baseline_window="your reports from the past 7 days", delta=round(d, 1),
            direction=direction, valence=_valence(t, direction),
            text=(f"{_cap(meta['label'])} forecast for this morning: {val} (scale {meta['scale']}, "
                  f"{meta['note']}). Your past-7-day average is {avg}, so the forecast is {rel}."),
            numbers=_numbers(val, avg, d, meta["lo"], meta["hi"], 3) + [7.0],
        ))

    # --- accuracy --------------------------------------------------------------
    for k, t in enumerate(PRIMARY_TARGETS, 1):
        if t in preds and t in metrics:
            dep = metrics[t].get("deployed_model", "lgbm")
            mae = metrics[t]["results"][dep]["mae"]
            base = metrics[t]["results"]["personal_7d_mean"]["mae"]
            items.append(Item(
                id=f"A{k}", kind="accuracy", metric=t, label=f"{t} forecast accuracy",
                window="tested on 16 people the model never saw", value=round(mae, 2), unit="points",
                baseline=round(base, 2), baseline_window="just repeating the 7-day average",
                text=(f"The {TARGET_META[t]['label']} forecast is typically off by {mae:.2f} points on "
                      f"people the model never saw ({base:.2f} for simply repeating the 7-day average), "
                      f"so treat it as a rough guide."),
                numbers=_numbers(round(mae, 2), round(base, 2), 7, 16),
            ))

    # --- drivers --------------------------------------------------------------
    k = 1
    for t in PRIMARY_TARGETS:
        if t not in preds:
            continue
        contrib = [(f, c) for f, c in preds[t]["contributions"].items()
                   if c["value"] is not None and not f.startswith(f"{t}_")
                   and f not in ("weekday", "days_since_report")]
        contrib.sort(key=lambda fc: -abs(fc[1]["contribution"]))
        up, down = {"fatigue": ("fresher", "more tired"),
                    "readiness": ("more ready", "less ready")}[t]
        for feat, c in contrib[:3]:
            if abs(c["contribution"]) < 0.02:
                continue
            fm = FEATURE_META[feat]
            v = _r(c["value"], fm["decimals"])
            push = up if c["contribution"] > 0 else down
            unit = f" {fm['unit']}" if fm["unit"] else ""
            items.append(Item(
                id=f"D{k}", kind="driver", metric=feat, label=fm["label"], window=fm["window"],
                value=v, unit=fm["unit"],
                direction="above" if c["contribution"] > 0 else "below",
                text=(f"{_cap(TARGET_META[t]['label'])} forecast driver: {fm['label']} ({fm['window']}) "
                      f"= {_fmt(v, fm['decimals'])}{unit}, pushing the forecast toward {push}."),
                numbers=_numbers(v, minutes=fm["unit"] == "min") + [7.0, 28.0],
                about=t,
            ))
            k += 1

    # --- measurements vs. personal baseline ---------------------------------
    k = 1

    def add_measure(metric: str, value, base, window: str, base_window: str, tol: float):
        nonlocal k
        label, unit, dec = METRIC_LABELS[metric]
        if value is None or pd.isna(value):
            missing.append(f"{label} ({window})")
            return
        value = _r(value, dec)
        if base is None or pd.isna(base):
            text = f"{_cap(label)} ({window}): {_fmt(value, dec)} {unit}."
            if unit == "min" and value >= 60:
                text = text[:-1] + f" ({_hm(value)})."
            items.append(Item(id=f"E{k}", kind="measurement", metric=metric, label=label,
                              window=window, value=value, unit=unit, text=text,
                              numbers=_numbers(value, minutes=unit == "min")))
            k += 1
            return
        base = _r(base, dec)
        d = _r(value - base, dec)
        direction = _direction(d, base, tol)
        val = _valence(metric, direction)
        hm = f" ({_hm(value)})" if unit == "min" and value >= 60 else ""
        diff = "" if direction == "same" else f", {_fmt(abs(d), dec)} {unit} {'more' if d > 0 else 'less'}"
        if direction != "same" and unit in ("bpm", "%", "points", "AU"):
            diff = f", {_fmt(abs(d), dec)} {unit} {'higher' if d > 0 else 'lower'}"
        text = (f"{_cap(label)} ({window}): {_fmt(value, dec)} {unit}{hm}. "
                f"Your {base_window} is {_fmt(base, dec)} {unit}, so this is {WORDS[direction]} usual{diff}.")
        items.append(Item(id=f"E{k}", kind="measurement", metric=metric, label=label, window=window,
                          value=value, unit=unit, baseline=base, baseline_window=base_window,
                          delta=d, direction=direction, valence=val, text=text,
                          numbers=_numbers(value, base, d, minutes=unit == "min") + [7.0, 28.0]))
        k += 1

    def mean(df, c):
        return df[c].mean() if c in df and df[c].notna().sum() >= 3 else None

    for m, tol in [("sleep_minutes", 15), ("sleep_score", 2), ("deep_minutes", 5),
                   ("rem_minutes", 5), ("sleep_efficiency", 1), ("sleep_rhr", 1)]:
        add_measure(m, today.get(m), mean(prior28, m), "last night", "average over the previous 28 nights", tol)

    yday = prior.iloc[-1] if len(prior) and prior.iloc[-1]["date"] == date - pd.Timedelta(days=1) else None
    add_measure("steps", None if yday is None else yday.get("steps"),
                mean(prior7.iloc[:-1], "steps") if yday is not None else None,
                "yesterday", "daily average over the 6 days before that", 500)
    add_measure("very_active_minutes", None if yday is None else yday.get("very_active_minutes"),
                None, "yesterday", "", 0)
    add_measure("training_load", None if yday is None else yday.get("training_load"),
                None, "yesterday", "", 0)
    if "resting_hr" in prior and prior["resting_hr"].tail(7).notna().sum() >= 3 \
            and prior["resting_hr"].tail(28).notna().sum() >= 10:
        add_measure("resting_hr", prior["resting_hr"].tail(7).mean(), prior["resting_hr"].tail(28).mean(),
                    "past 7 days, daily average", "average over the past 28 days", 0.5)
    else:
        missing.append("daytime resting heart rate (past 7 days)")

    # Training-load context: acute:chronic ratio.
    frow = store.feature_row(pid, date).iloc[0]
    if pd.notna(frow.get("acwr")):
        a = round(float(frow["acwr"]), 2)
        band = ("well above your usual load (a spike)" if a > 1.5 else
                "above your usual load" if a > 1.2 else
                "below your usual load" if a < 0.8 else "close to your usual load")
        items.append(Item(id=f"E{k}", kind="measurement", metric="acwr",
                          label="acute:chronic training load ratio",
                          window="past 7 days vs. past 28 days", value=a, unit="ratio",
                          text=(f"Training load over the past 7 days is {a} times your 28-day average "
                                f"(acute:chronic ratio {a}), which is {band}."),
                          numbers=_numbers(a, 7, 28, 1.5, 1.2, 0.8, 1)))
        k += 1

    # --- self-reports ---------------------------------------------------------
    k = 1
    for c in ["mood", "soreness", "stress", "sleep_quality", "fatigue", "readiness"]:
        s = prior[["date", c]].dropna()
        if s.empty:
            continue
        last = s.iloc[-1]
        ago = (date - last["date"]).days
        when = "yesterday" if ago == 1 else f"{ago} days ago"
        avg = s[c].tail(28).mean()
        v = int(last[c])
        dirn = _direction(v - avg, avg, 0.4, 0)
        if dirn == "same" and not all_reports:
            continue
        items.append(Item(id=f"R{k}", kind="report", metric=c, label=REPORT_LABELS[c],
                          window=f"most recent report, {when}", value=v,
                          baseline=round(avg, 1), baseline_window="average of your last 28 reports",
                          delta=round(v - avg, 1), direction=dirn, valence=_valence(c, dirn),
                          text=(f"Last self-reported {REPORT_LABELS[c]} ({when}): {v}, "
                                f"{WORDS[dirn]} your average of {avg:.1f} over your last 28 reports."),
                          numbers=_numbers(v, round(avg, 1), v - avg, ago, 28, 1, 5, 3, 10, 0)))
        k += 1

    return EvidencePack(pid=pid, date=str(date.date()), kind="daily", items=items,
                        not_available=missing + ["blood pressure", "blood glucose", "body temperature",
                                                 "heart-rate variability", "blood oxygen", "medications",
                                                 "medical history", "diagnoses"])


# ---------------------------------------------------------------------------
# weekly pack


def weekly_pack(store: DataStore, pid: str, date: pd.Timestamp) -> EvidencePack:
    days = store.days(pid)
    this = days[(days["date"] > date - pd.Timedelta(days=7)) & (days["date"] <= date)]
    last = days[(days["date"] > date - pd.Timedelta(days=14)) & (days["date"] <= date - pd.Timedelta(days=7))]
    items: list[Item] = []
    missing: list[str] = []
    k = 1
    spec = [
        ("sleep_minutes", "time asleep, nightly average", "min", 0, 15),
        ("sleep_score", "Fitbit sleep score, average", "points", 0, 2),
        ("sleep_rhr", "resting heart rate during sleep, average", "bpm", 0, 1),
        ("resting_hr", "daytime resting heart rate, average", "bpm", 1, 0.5),
        ("steps", "steps, daily average", "steps", 0, 500),
        ("training_load", "training load, weekly total", "AU", 0, 50),
        ("fatigue", "self-reported fatigue (1-5, higher = fresher), average", "", 1, 0.2),
        ("readiness", "self-reported readiness (0-10), average", "", 1, 0.3),
        ("mood", "self-reported mood (1-5), average", "", 1, 0.2),
        ("stress", "self-reported stress (1-5, higher = more relaxed), average", "", 1, 0.2),
        ("soreness", "self-reported soreness (1-5, higher = less sore), average", "", 1, 0.2),
        ("sleep_quality", "self-reported sleep quality (1-5), average", "", 1, 0.2),
    ]
    for m, label, unit, dec, tol in spec:
        agg = "sum" if m == "training_load" else "mean"
        a = getattr(this[m], agg)() if this[m].notna().sum() >= 3 else None
        b = getattr(last[m], agg)() if last[m].notna().sum() >= 3 else None
        if a is None:
            missing.append(f"{label} (this week)")
            continue
        a = _r(a, dec)
        u = f" {unit}" if unit else ""
        if b is None:
            items.append(Item(id=f"W{k}", kind="weekly", metric=m, label=label, window="past 7 days",
                              value=a, unit=unit, text=f"{_cap(label)} over the past 7 days: {_fmt(a, dec)}{u}.",
                              numbers=_numbers(a, 7, minutes=unit == "min")))
        else:
            b = _r(b, dec)
            d = _r(a - b, dec)
            direction = _direction(d, b, tol)
            items.append(Item(
                id=f"W{k}", kind="weekly", metric=m, label=label, window="past 7 days",
                value=a, unit=unit, baseline=b, baseline_window="the 7 days before", delta=d,
                direction=direction, valence=_valence(m, direction),
                text=(f"{_cap(label)} over the past 7 days: {_fmt(a, dec)}{u}, versus "
                      f"{_fmt(b, dec)}{u} the week before ({WORDS[direction]} the week before"
                      + ("" if direction == "same" else f", a change of {d:+,.{dec}f}{u}") + ")."),
                numbers=_numbers(a, b, d, 7, 14, minutes=unit == "min")))
        k += 1
    sessions = int((this["training_load"] > 0).sum())
    items.append(Item(id=f"W{k}", kind="weekly", metric="sessions", label="training sessions logged",
                      window="past 7 days", value=sessions,
                      text=f"Training sessions logged in the past 7 days: {sessions}.",
                      numbers=_numbers(sessions, 7)))
    reports = int(this["fatigue"].notna().sum())
    items.append(Item(id=f"W{k + 1}", kind="weekly", metric="reports", label="self-reports filled in",
                      window="past 7 days", value=reports,
                      text=f"Self-reports filled in during the past 7 days: {reports} of 7.",
                      numbers=_numbers(reports, 7)))
    return EvidencePack(pid=pid, date=str(date.date()), kind="weekly", items=items,
                        not_available=missing + ["blood pressure", "blood glucose", "medications", "diagnoses"])
