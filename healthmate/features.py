"""Past-only features for predicting a morning self-report.

Prediction setting: on the morning of day D the watch has synced last night's
sleep, but the person has not yet filled in the wellness form. We predict that
form (fatigue, readiness, ...) from information available at that moment:

* last night's sleep (the night that ended on the morning of D);
* activity, heart rate and training load up to and including day D-1;
* the person's own earlier self-reports (up to D-1).

Nothing from day D's daytime activity or from D's report enters the features,
so the "last report" baseline and every model see exactly the same history.

Each feature has an entry in FEATURE_META describing it in plain words with
its time window. The evidence pack and the grounded generator use those
descriptions, so every number the LLM sees carries its metric and window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import WELLNESS_COLS

TARGETS = ["fatigue", "readiness", "sleep_quality", "stress"]
PRIMARY_TARGETS = ["fatigue", "readiness"]

TARGET_META = {
    "fatigue": {"label": "fatigue", "scale": "1-5", "lo": 1, "hi": 5,
                "note": "3 = normal, higher = fresher"},
    "readiness": {"label": "readiness to train", "scale": "0-10", "lo": 0, "hi": 10,
                  "note": "higher = more ready"},
    "sleep_quality": {"label": "sleep quality", "scale": "1-5", "lo": 1, "hi": 5,
                      "note": "3 = normal, higher = more restful"},
    "stress": {"label": "stress", "scale": "1-5", "lo": 1, "hi": 5,
               "note": "3 = normal, higher = more relaxed"},
}

NIGHT = ["sleep_minutes", "sleep_efficiency", "deep_minutes", "rem_minutes",
         "sleep_score", "sleep_rhr"]
DAY = ["steps", "very_active_minutes", "zone2_minutes", "zone3_minutes",
       "training_load", "resting_hr"]

# label, unit, window, decimals
FEATURE_META: dict[str, dict] = {}


def _meta(name, label, unit, window, dec=0):
    FEATURE_META[name] = {"label": label, "unit": unit, "window": window, "decimals": dec}


_NIGHT_LABELS = {
    "sleep_minutes": ("time asleep", "min"),
    "sleep_efficiency": ("sleep efficiency", "%"),
    "deep_minutes": ("deep sleep", "min"),
    "rem_minutes": ("REM sleep", "min"),
    "sleep_score": ("Fitbit sleep score", "points"),
    "sleep_rhr": ("resting heart rate during sleep", "bpm"),
}
_DAY_LABELS = {
    "steps": ("steps", "steps"),
    "very_active_minutes": ("very active minutes", "min"),
    "zone2_minutes": ("minutes in heart-rate zone 2", "min"),
    "zone3_minutes": ("minutes in heart-rate zone 3", "min"),
    "training_load": ("training load (session RPE x minutes)", "AU"),
    "resting_hr": ("daytime resting heart rate", "bpm"),
}

for c, (lab, unit) in _NIGHT_LABELS.items():
    _meta(f"{c}_last_night", lab, unit, "last night")
    _meta(f"{c}_z", f"{lab}, deviation from personal 28-day baseline", "SD",
          "last night vs. prior 28 days", 2)
for c, (lab, unit) in _DAY_LABELS.items():
    _meta(f"{c}_yesterday", lab, unit, "yesterday", 1 if c == "resting_hr" else 0)
    _meta(f"{c}_7d", f"{lab}, daily average", unit, "past 7 days", 1)
_meta("resting_hr_trend", "daytime resting heart rate, 7-day average minus 28-day average",
      "bpm", "past 7 days vs. past 28 days", 1)
_meta("sleep_minutes_7d", "time asleep, nightly average", "min", "past 7 nights", 0)
_meta("acwr", "acute:chronic training load ratio", "ratio", "7-day vs. 28-day average load", 2)
_meta("days_since_training", "days since last logged training session", "days", "as of yesterday", 0)
for t in WELLNESS_COLS:
    _meta(f"{t}_last_report", f"self-reported {t.replace('_', ' ')}", "score", "most recent report", 0)
    _meta(f"{t}_7d_report", f"self-reported {t.replace('_', ' ')}, average", "score", "reports from past 7 days", 2)
    _meta(f"{t}_personal_mean", f"self-reported {t.replace('_', ' ')}, personal average", "score",
          "all earlier reports", 2)
_meta("days_since_report", "days since last self-report", "days", "as of today", 0)
_meta("weekday", "day of week (0 = Monday)", "", "today", 0)


def _z_past(s: pd.Series, window: int = 28, min_periods: int = 7) -> pd.Series:
    past = s.shift(1).rolling(window, min_periods=min_periods)
    sd = past.std().replace(0, np.nan)
    return (s - past.mean()) / sd


def participant_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.sort_values("date").reset_index(drop=True)
    f = pd.DataFrame({"pid": d["pid"], "date": d["date"]})

    for c in NIGHT:
        if c in d:
            f[f"{c}_last_night"] = d[c]
            f[f"{c}_z"] = _z_past(d[c])
        else:
            f[f"{c}_last_night"] = np.nan
            f[f"{c}_z"] = np.nan
    f["sleep_minutes_7d"] = d["sleep_minutes"].rolling(7, min_periods=3).mean() if "sleep_minutes" in d else np.nan

    for c in DAY:
        col = d[c] if c in d else pd.Series(np.nan, index=d.index)
        f[f"{c}_yesterday"] = col.shift(1)
        f[f"{c}_7d"] = col.shift(1).rolling(7, min_periods=3).mean()

    rhr = d["resting_hr"] if "resting_hr" in d else pd.Series(np.nan, index=d.index)
    f["resting_hr_trend"] = (rhr.shift(1).rolling(7, min_periods=3).mean()
                             - rhr.shift(1).rolling(28, min_periods=10).mean())
    load = d["training_load"].shift(1)
    acute = load.rolling(7, min_periods=7).mean()
    chronic = load.rolling(28, min_periods=14).mean()
    f["acwr"] = (acute / chronic.replace(0, np.nan))
    trained = d["training_load"].shift(1) > 0
    last_train = d["date"].where(trained).ffill()
    f["days_since_training"] = (d["date"] - pd.Timedelta(days=1) - last_train).dt.days

    reported = d["fatigue"].notna() | d["readiness"].notna()
    last_rep_date = d["date"].where(reported).shift(1).ffill()
    f["days_since_report"] = (d["date"] - last_rep_date).dt.days
    for t in WELLNESS_COLS:
        prev = d[t].shift(1)
        f[f"{t}_last_report"] = prev.ffill(limit=7)
        f[f"{t}_7d_report"] = prev.rolling(7, min_periods=1).mean()
        f[f"{t}_personal_mean"] = prev.expanding(min_periods=1).mean()

    f["weekday"] = d["date"].dt.day_of_week
    for t in TARGETS:
        f[f"y_{t}"] = d[t]
    return f


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [participant_features(g) for _, g in daily.groupby("pid")], ignore_index=True
    )


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c in FEATURE_META]
