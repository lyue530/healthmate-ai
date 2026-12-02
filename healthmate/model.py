"""Prediction models, baselines and leave-one-participant-out evaluation.

Models predict the *change* from the person's own recent level: the target is
``y - <target>_7d_report`` (today's score minus the average of their reports
over the past week) and the prediction is added back afterwards. Working in
deviations lets a model trained on 15 people transfer to a 16th whose
personal "normal" sits elsewhere on the scale.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_META, TARGET_META


def modelling_rows(feats: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rows with a label and at least one earlier report to anchor on."""
    df = feats[feats[f"y_{target}"].notna() & feats[f"{target}_7d_report"].notna()]
    return df.reset_index(drop=True)


_CONTEXT = ["acwr", "days_since_training", "resting_hr_trend", "sleep_minutes_7d",
            "days_since_report", "weekday"]


def feature_list(feats: pd.DataFrame, target: str) -> list[str]:
    """Compact feature set: last night's sleep (raw and vs. personal baseline),
    yesterday's activity and load, load/heart-rate context, and the person's
    own history of *this* target. With 16 people, using all 51 columns made
    every model worse in leave-one-participant-out validation."""
    cols = [
        c for c in feats.columns
        if c in FEATURE_META and (
            c.endswith("_last_night") or c.endswith("_z") or c.endswith("_yesterday")
            or c in _CONTEXT or c.startswith(f"{target}_")
        )
    ]
    # Drop columns that are entirely empty (can happen in a single-person fit).
    return [c for c in cols if feats[c].notna().any()]


# ---------------------------------------------------------------------------
# Baselines


def baseline_last(df: pd.DataFrame, target: str) -> np.ndarray:
    return df[f"{target}_last_report"].fillna(df[f"{target}_7d_report"]).to_numpy()


def baseline_7d(df: pd.DataFrame, target: str) -> np.ndarray:
    return df[f"{target}_7d_report"].to_numpy()


# ---------------------------------------------------------------------------
# Models


@dataclass
class FittedModel:
    kind: str
    target: str
    features: list[str]
    model: object

    def _anchor(self, X: pd.DataFrame) -> np.ndarray:
        return X[f"{self.target}_7d_report"].to_numpy()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict(X[self.features]) + self._anchor(X)
        m = TARGET_META[self.target]
        return np.clip(raw, m["lo"], m["hi"])

    def contributions(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Per-feature contributions to the predicted change, plus the bias term.

        LightGBM: exact TreeSHAP values. Ridge: coefficient x standardised value
        (median-imputed), i.e. the linear model's own additive decomposition.
        """
        Xf = X[self.features]
        if self.kind == "lgbm":
            c = self.model.predict(Xf, pred_contrib=True)
            return c[:, :-1], c[:, -1]
        imp, sc, ridge = (self.model.named_steps[k] for k in ("simpleimputer", "standardscaler", "ridge"))
        Z = sc.transform(imp.transform(Xf))
        return Z * ridge.coef_, np.full(len(Xf), ridge.intercept_)


def fit(kind: str, df: pd.DataFrame, target: str, features: list[str]) -> FittedModel:
    y = df[f"y_{target}"].to_numpy() - df[f"{target}_7d_report"].to_numpy()
    X = df[features]
    if kind == "ridge":
        m = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            Ridge(alpha=300.0),
        )
        m.fit(X, y)
    elif kind == "lgbm":
        m = lgb.LGBMRegressor(
            n_estimators=150, learning_rate=0.03, num_leaves=6, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
            verbose=-1, random_state=0,
        )
        m.fit(X, y)
    else:
        raise ValueError(kind)
    return FittedModel(kind, target, features, m)


# ---------------------------------------------------------------------------
# Evaluation


def _metrics(y: np.ndarray, p: np.ndarray, pid: np.ndarray) -> dict:
    # Labels are integer questionnaire answers, so a forecast is reported as an
    # integer too: MAE is computed on rounded predictions (rounding never hurts
    # an integer baseline and helps every continuous one, so this is the fair
    # comparison). Rank correlations use the unrounded scores.
    mae = float(np.mean(np.abs(y - np.round(p))))
    mae_cont = float(np.mean(np.abs(y - p)))
    rho = float(spearmanr(y, p).statistic)
    within = []
    for g in np.unique(pid):
        m = pid == g
        if m.sum() > 10 and np.std(y[m]) > 0 and np.std(p[m]) > 0:
            within.append(spearmanr(y[m], p[m]).statistic)
    return {"mae": mae, "mae_unrounded": mae_cont, "spearman": rho, "within_person_spearman": float(np.nanmean(within))}


def lopo_evaluate(feats: pd.DataFrame, target: str, kinds=("ridge", "lgbm")) -> dict:
    df = modelling_rows(feats, target)
    features = feature_list(df, target)
    y = df[f"y_{target}"].to_numpy()
    pid = df["pid"].to_numpy()
    preds = {"last_report": baseline_last(df, target), "personal_7d_mean": baseline_7d(df, target)}
    for k in kinds:
        out = np.empty(len(df))
        for g in np.unique(pid):
            test = pid == g
            m = fit(k, df[~test], target, features)
            out[test] = m.predict(df[test])
        preds[k] = out

    results = {name: _metrics(y, p, pid) for name, p in preds.items()}
    # Per-participant MAE, to see whether gains are broad or carried by a few people.
    per = {}
    for name, p in preds.items():
        per[name] = {g: float(np.mean(np.abs(y[pid == g] - np.round(p[pid == g])))) for g in np.unique(pid)}
    ref = "personal_7d_mean"
    for k in kinds:
        results[k]["participants_better_than_7d_mean"] = int(
            sum(per[k][g] < per[ref][g] for g in per[k])
        )
        # Paired bootstrap over participants for the MAE difference vs. the 7-day mean.
        rng = np.random.default_rng(0)
        groups = np.unique(pid)
        err_m = np.abs(y - np.round(preds[k]))
        err_b = np.abs(y - np.round(preds[ref]))
        diffs = []
        for _ in range(2000):
            s = rng.choice(groups, size=len(groups), replace=True)
            idx = np.concatenate([np.flatnonzero(pid == g) for g in s])
            diffs.append(err_m[idx].mean() - err_b[idx].mean())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        results[k]["mae_diff_vs_7d_mean_ci95"] = [float(lo), float(hi)]
    return {
        "n_rows": int(len(df)),
        "n_participants": int(len(np.unique(pid))),
        "n_features": len(features),
        "results": results,
        "per_participant_mae": per,
        "predictions": {"pid": pid.tolist(), "date": df["date"].dt.strftime("%Y-%m-%d").tolist(),
                        "y": y.tolist(), **{k: np.asarray(v).tolist() for k, v in preds.items()}},
    }
