"""Loads processed data and fitted models and answers per participant-day queries."""

from __future__ import annotations

import os
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import TARGETS

ROOT = Path(os.environ.get("HEALTHMATE_ROOT", Path(__file__).resolve().parent.parent))


class DataStore:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.daily = pd.read_parquet(self.root / "data/processed/daily.parquet")
        self.features = pd.read_parquet(self.root / "data/processed/features.parquet")
        self._models: dict[tuple[str, str], object] = {}

    # ------------------------------------------------------------------ lookup
    @cached_property
    def participants(self) -> list[str]:
        return sorted(self.daily["pid"].unique())

    def days(self, pid: str) -> pd.DataFrame:
        return self.daily[self.daily["pid"] == pid].sort_values("date").reset_index(drop=True)

    def feature_row(self, pid: str, date: pd.Timestamp) -> pd.DataFrame:
        f = self.features
        row = f[(f["pid"] == pid) & (f["date"] == date)]
        if row.empty:
            raise KeyError(f"no data for {pid} on {date.date()}")
        return row

    def forecast_dates(self, pid: str) -> list[pd.Timestamp]:
        """Days on which a forecast can be made (at least one earlier report)."""
        f = self.features[self.features["pid"] == pid]
        ok = f["fatigue_7d_report"].notna()
        return list(f.loc[ok, "date"])

    def default_date(self, pid: str) -> pd.Timestamp:
        """Latest forecastable day with last night's sleep and an actual report,
        preferring days that also have a sleep score."""
        f = self.features[(self.features["pid"] == pid) & self.features["fatigue_7d_report"].notna()]
        for cond in (
            f["sleep_minutes_last_night"].notna() & f["sleep_score_last_night"].notna() & f["y_fatigue"].notna(),
            f["sleep_minutes_last_night"].notna() & f["y_fatigue"].notna(),
            f["sleep_minutes_last_night"].notna(),
        ):
            if cond.any():
                return f.loc[cond, "date"].max()
        return f["date"].max()

    # ------------------------------------------------------------------ models
    def model(self, target: str, pid: str | None):
        """The leave-this-person-out model for a PMData participant, else the all-data model."""
        name = pid if pid in self.participants else "all"
        key = (target, name)
        if key not in self._models:
            path = self.root / "artifacts/models" / target / f"{name}.joblib"
            if not path.exists():
                path = self.root / "artifacts/models" / target / "all.joblib"
            self._models[key] = joblib.load(path)
        return self._models[key]

    def predict(self, pid: str, date: pd.Timestamp) -> dict:
        row = self.feature_row(pid, date)
        out = {}
        for t in TARGETS:
            if pd.isna(row[f"{t}_7d_report"].iloc[0]):
                continue
            m = self.model(t, pid)
            pred = float(m.predict(row)[0])
            contrib, bias = m.contributions(row)
            contrib = contrib[0]
            out[t] = {
                "prediction": pred,
                "prediction_rounded": int(np.round(pred)),
                "recent_average": float(row[f"{t}_7d_report"].iloc[0]),
                "last_report": _f(row[f"{t}_last_report"].iloc[0]),
                "actual": _f(row[f"y_{t}"].iloc[0]),
                "model": m.kind,
                "contributions": {
                    feat: {"value": _f(row[feat].iloc[0]), "contribution": float(c)}
                    for feat, c in zip(m.features, contrib)
                },
            }
        return out


def _f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else float(x)
