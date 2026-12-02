"""Turn raw PMData files into one tidy daily table per participant.

Every row is one participant-day in local (Europe/Oslo) time. Columns fall into
three groups:

* wearable measurements for that calendar day (steps, activity minutes, heart
  rate zones, resting heart rate) and for the night that *ended* that morning
  (sleep duration, stages, efficiency, sleep score);
* training load from PMSys sRPE logs (session RPE x minutes, summed per day);
* the morning self-report (fatigue, mood, readiness, sleep quality, soreness,
  stress, self-reported sleep hours).

Self-report scales, per the PMData paper: fatigue, mood, sleep quality,
soreness and stress are 1-5 where 3 is normal, 1-2 below normal and 4-5 above
normal, so **higher is always better** (a fatigue score of 5 means very fresh).
Readiness is 0-10. A handful of 0 values on the 1-5 scales are out of range and
are treated as missing.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "Europe/Oslo"

WELLNESS_1_5 = ["fatigue", "mood", "sleep_quality", "soreness", "stress"]
WELLNESS_COLS = WELLNESS_1_5 + ["readiness", "sleep_duration_h"]


def _local_date(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(TZ).dt.normalize().dt.tz_localize(None)


def _fitbit_daily(path: Path, name: str, value=lambda v: float(v)) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float, name=name)
    rows = json.loads(path.read_text())
    s = pd.Series(
        {pd.Timestamp(r["dateTime"][:10]): value(r["value"]) for r in rows}, name=name, dtype=float
    )
    return s


def _steps(path: Path) -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float, name="steps")
    rows = json.loads(path.read_text())
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["dateTime"].str[:10])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.groupby("date")["value"].sum().rename("steps")


def _sleep(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    recs = []
    for r in json.loads(path.read_text()):
        if not r.get("mainSleep", True):
            continue
        summ = r.get("levels", {}).get("summary", {})
        recs.append(
            {
                "date": pd.Timestamp(r["dateOfSleep"]),
                "sleep_minutes": r["minutesAsleep"],
                "time_in_bed": r["timeInBed"],
                "sleep_efficiency": r["efficiency"],
                "deep_minutes": summ.get("deep", {}).get("minutes"),
                "rem_minutes": summ.get("rem", {}).get("minutes"),
                "light_minutes": summ.get("light", {}).get("minutes"),
                "wake_minutes": summ.get("wake", {}).get("minutes"),
            }
        )
    if not recs:
        return pd.DataFrame()
    df = pd.DataFrame(recs)
    # A few nights are split into two main-sleep logs; add up the minutes and
    # recompute efficiency (summing two percentages would exceed 100).
    out = df.drop(columns="sleep_efficiency").groupby("date").sum(min_count=1)
    eff = df.groupby("date")["sleep_efficiency"].agg(["mean", "size"])
    out["sleep_efficiency"] = np.where(
        eff["size"] > 1,
        np.minimum(100, 100 * out["sleep_minutes"] / out["time_in_bed"]).round(),
        eff["mean"],
    )
    return out


def _sleep_score(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["date"] = _local_date(df["timestamp"])
    df = df.rename(
        columns={"overall_score": "sleep_score", "resting_heart_rate": "sleep_rhr"}
    )[["date", "sleep_score", "sleep_rhr", "restlessness"]]
    return df.groupby("date").last()


def _hr_zones(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    recs = []
    for r in json.loads(path.read_text()):
        z = r["value"]["valuesInZones"]
        recs.append(
            {
                "date": pd.Timestamp(r["dateTime"][:10]),
                "zone1_minutes": z.get("IN_DEFAULT_ZONE_1"),
                "zone2_minutes": z.get("IN_DEFAULT_ZONE_2"),
                "zone3_minutes": z.get("IN_DEFAULT_ZONE_3"),
            }
        )
    return pd.DataFrame(recs).groupby("date").last()


def _training_load(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df = df.dropna(subset=["perceived_exertion", "duration_min"])
    df["date"] = _local_date(df["end_date_time"])
    df["load"] = df["perceived_exertion"] * df["duration_min"]
    return df.groupby("date")["load"].sum().rename("training_load")


def _wellness(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = _local_date(df["effective_time_frame"])
    for c in WELLNESS_1_5:
        df.loc[df[c] == 0, c] = np.nan
    df.loc[df["sleep_duration_h"] == 0, "sleep_duration_h"] = np.nan
    # Keep the last report of a day when someone filled the form twice.
    df = df.sort_values("effective_time_frame").groupby("date").last()
    return df[WELLNESS_COLS]


def build_participant(pdir: Path) -> pd.DataFrame:
    fb, pm = pdir / "fitbit", pdir / "pmsys"
    rhr = _fitbit_daily(
        fb / "resting_heart_rate.json", "resting_hr", lambda v: v.get("value") or np.nan
    )
    rhr = rhr.where(rhr > 0)
    parts = [
        rhr,
        _steps(fb / "steps.json"),
        _fitbit_daily(fb / "very_active_minutes.json", "very_active_minutes"),
        _fitbit_daily(fb / "moderately_active_minutes.json", "moderately_active_minutes"),
        _fitbit_daily(fb / "lightly_active_minutes.json", "lightly_active_minutes"),
        _fitbit_daily(fb / "sedentary_minutes.json", "sedentary_minutes"),
        _hr_zones(fb / "time_in_heart_rate_zones.json"),
        _sleep(fb / "sleep.json"),
        _sleep_score(fb / "sleep_score.csv"),
        _training_load(pm / "srpe.csv"),
        _wellness(pm / "wellness.csv"),
    ]
    parts = [p for p in parts if len(p)]
    df = pd.concat(parts, axis=1)
    start, end = df.index.min(), df.index.max()
    df = df.reindex(pd.date_range(start, end, freq="D"))
    df.index.name = "date"
    # Days without a logged session had zero training load.
    df["training_load"] = df.get("training_load", pd.Series(index=df.index)).fillna(0.0)
    # A Fitbit day with no steps recorded means the watch was not worn.
    if "steps" in df:
        df.loc[df["steps"] == 0, "steps"] = np.nan
    return df.reset_index()


def build_daily(raw_root: Path) -> pd.DataFrame:
    frames = []
    for pdir in sorted(p for p in raw_root.glob("p*") if p.is_dir()):
        d = build_participant(pdir)
        d.insert(0, "pid", pdir.name)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)
