"""Leakage test: features for day D must not change when anything from day D onward changes."""

import numpy as np
import pandas as pd

from healthmate.features import participant_features

NIGHT_COLS = ["sleep_minutes", "sleep_efficiency", "deep_minutes", "rem_minutes", "sleep_score", "sleep_rhr"]


def synthetic(n=60, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"pid": "p00", "date": pd.date_range("2020-01-01", periods=n)})
    for c in NIGHT_COLS + ["steps", "very_active_minutes", "zone2_minutes", "zone3_minutes", "resting_hr"]:
        d[c] = rng.normal(100, 10, n)
    d["training_load"] = rng.choice([0, 300, 500], n)
    for c in ["fatigue", "mood", "readiness", "sleep_duration_h", "sleep_quality", "soreness", "stress"]:
        d[c] = rng.integers(1, 6, n).astype(float)
    return d


def test_no_future_leakage():
    d = synthetic()
    D = 40
    base = participant_features(d).iloc[D]
    changed = d.copy()
    # Alter today's daytime activity, today's report and every later day.
    day_cols = ["steps", "very_active_minutes", "zone2_minutes", "zone3_minutes", "resting_hr", "training_load",
                "fatigue", "mood", "readiness", "sleep_duration_h", "sleep_quality", "soreness", "stress"]
    changed.loc[D:, day_cols] = changed.loc[D:, day_cols] * 3 + 7
    changed.loc[D + 1:, NIGHT_COLS] = changed.loc[D + 1:, NIGHT_COLS] * 3 + 7
    new = participant_features(changed).iloc[D]
    feat_cols = [c for c in base.index if not c.startswith("y_") and c not in ("pid", "date")]
    pd.testing.assert_series_equal(base[feat_cols], new[feat_cols], check_names=False)
