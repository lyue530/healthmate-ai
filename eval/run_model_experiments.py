"""Additional prediction experiments (all leave-one-participant-out).

    python eval/run_model_experiments.py

1. Model families      anchored ridge / LightGBM (deployed design), unanchored ridge,
                       L1-loss LightGBM, multiclass LightGBM (labels are ordinal integers)
2. Feature ablation    drop one feature group at a time from the deployed model
3. Per participant     where the model wins and loses against the 7-day average
4. March 2020          error before vs. after 12 March 2020 (Norwegian lockdown)
5. Nested CV           choose model kind and hyperparameters inside each outer fold,
                       to check that the headline numbers are not tuned to the test folds

Writes eval/experiments/*.csv|json and figures to eval/experiments/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from healthmate.features import TARGET_META, TARGETS
from healthmate.model import feature_list, modelling_rows

OUT = Path("eval/experiments")
FIG = OUT / "figures"
DEPLOYED = json.loads(Path("artifacts/metrics.json").read_text())


def ridge(alpha=300.0):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                         Ridge(alpha=alpha))


def lgbm(**kw):
    p = dict(n_estimators=150, learning_rate=0.03, num_leaves=6, min_child_samples=60, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, verbose=-1, random_state=0)
    p.update(kw)
    return lgb.LGBMRegressor(**p)


def lopo(df, t, feats, make, anchored=True, classify=False):
    y = df[f"y_{t}"].to_numpy()
    a = df[f"{t}_7d_report"].to_numpy()
    pid = df["pid"].to_numpy()
    out = np.empty(len(df))
    lo, hi = TARGET_META[t]["lo"], TARGET_META[t]["hi"]
    for g in np.unique(pid):
        te = pid == g
        X_tr, X_te = df.loc[~te, feats], df.loc[te, feats]
        if classify:
            m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=6, min_child_samples=40,
                                   verbose=-1, random_state=0)
            m.fit(X_tr, y[~te].astype(int))
            proba = m.predict_proba(X_te)
            out[te] = proba @ m.classes_  # expected value of the predicted distribution
            continue
        m = make()
        target = y[~te] - a[~te] if anchored else y[~te]
        m.fit(X_tr, target)
        out[te] = m.predict(X_te) + (a[te] if anchored else 0)
    return np.clip(out, lo, hi)


def score(y, p, pid):
    within = [spearmanr(y[pid == g], p[pid == g]).statistic for g in np.unique(pid)
              if np.std(y[pid == g]) > 0 and np.std(p[pid == g]) > 0]
    return {"mae": float(np.mean(np.abs(y - np.round(p)))), "within_rho": float(np.nanmean(within))}


GROUPS = {
    "last night's sleep": lambda c: c.endswith("_last_night") or c.endswith("_z") or c == "sleep_minutes_7d",
    "activity and training load": lambda c: any(c.startswith(x) for x in (
        "steps", "very_active", "zone2", "zone3", "training_load")) or c in ("acwr", "days_since_training"),
    "resting heart rate": lambda c: c.startswith("resting_hr"),
    "own report history": lambda c: any(c.startswith(f"{t}_") for t in TARGETS) or c == "days_since_report",
}


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    feats_all = pd.read_parquet("data/processed/features.parquet")
    fam_rows, abl_rows, nested_rows, march_rows = [], [], [], []
    per_person = {}

    for t in TARGETS:
        df = modelling_rows(feats_all, t)
        feats = feature_list(df, t)
        y, pid = df[f"y_{t}"].to_numpy(), df["pid"].to_numpy()
        base = df[f"{t}_7d_report"].to_numpy()
        dep = DEPLOYED[t]["deployed_model"]
        make_dep = ridge if dep == "ridge" else lgbm

        # 1. families ---------------------------------------------------------
        preds = {
            "7-day average (baseline)": base,
            "ridge, anchored (deployed design)": lopo(df, t, feats, ridge),
            "LightGBM, anchored": lopo(df, t, feats, lgbm),
            "ridge, not anchored": lopo(df, t, feats, ridge, anchored=False),
            "LightGBM L1 loss, anchored": lopo(df, t, feats, lambda: lgbm(objective="l1")),
            "LightGBM multiclass (ordinal labels)": lopo(df, t, feats, None, classify=True),
        }
        for name, p in preds.items():
            fam_rows.append({"target": t, "model": name, **score(y, p, pid)})

        # 2. ablation -----------------------------------------------------------
        full = preds["ridge, anchored (deployed design)"] if dep == "ridge" else preds["LightGBM, anchored"]
        full_mae = score(y, full, pid)["mae"]
        for g, test in GROUPS.items():
            keep = [c for c in feats if not test(c)]
            p = lopo(df, t, keep, make_dep)
            s = score(y, p, pid)
            abl_rows.append({"target": t, "dropped": g, "features_left": len(keep), "mae": s["mae"],
                             "mae_change": s["mae"] - full_mae})

        # 3. per participant ----------------------------------------------------------
        pp = pd.DataFrame({"pid": pid, "y": y, "model": np.round(full), "base": np.round(base)})
        pp["err_model"] = (pp["y"] - pp["model"]).abs()
        pp["err_base"] = (pp["y"] - pp["base"]).abs()
        g = pp.groupby("pid").agg(n=("y", "size"), mae_model=("err_model", "mean"),
                                  mae_base=("err_base", "mean"), label_sd=("y", "std"))
        g["gain"] = g["mae_base"] - g["mae_model"]
        per_person[t] = g

        # 4. March 2020 ----------------------------------------------------------------
        after = (df["date"] >= "2020-03-12").to_numpy()
        for period, m in (("1 Nov 2019 - 11 Mar 2020", ~after), ("12 - 31 Mar 2020", after)):
            march_rows.append({"target": t, "period": period, "rows": int(m.sum()),
                               "mae_model": float(np.mean(np.abs(y[m] - np.round(full[m])))),
                               "mae_7d_average": float(np.mean(np.abs(y[m] - np.round(base[m])))),
                               "mean_label": float(y[m].mean())})

        # 5. nested CV ---------------------------------------------------------------------
        configs = {"ridge a=30": lambda: ridge(30), "ridge a=100": lambda: ridge(100),
                   "ridge a=300": lambda: ridge(300), "ridge a=1000": lambda: ridge(1000),
                   "lgbm small": lgbm, "lgbm l1": lambda: lgbm(objective="l1")}
        outer = np.empty(len(df))
        chosen = []
        for g_out in np.unique(pid):
            te = pid == g_out
            inner = df[~te].reset_index(drop=True)
            best, best_mae = None, np.inf
            for name, mk in configs.items():
                p = lopo(inner, t, feats, mk)
                mae = score(inner[f"y_{t}"].to_numpy(), p, inner["pid"].to_numpy())["mae"]
                if mae < best_mae:
                    best, best_mae = name, mae
            chosen.append(best)
            m = configs[best]()
            m.fit(df.loc[~te, feats], (y - base)[~te])
            outer[te] = np.clip(m.predict(df.loc[te, feats]) + base[te], TARGET_META[t]["lo"], TARGET_META[t]["hi"])
        s = score(y, outer, pid)
        nested_rows.append({"target": t, "nested_mae": s["mae"], "nested_within_rho": s["within_rho"],
                            "reported_mae": DEPLOYED[t]["results"][dep]["mae"],
                            "baseline_mae": DEPLOYED[t]["results"]["personal_7d_mean"]["mae"],
                            "configs_chosen": dict(pd.Series(chosen).value_counts())})
        print(t, "done", flush=True)

    fam = pd.DataFrame(fam_rows)
    abl = pd.DataFrame(abl_rows)
    march = pd.DataFrame(march_rows)
    nested = pd.DataFrame(nested_rows)
    fam.to_csv(OUT / "model_families.csv", index=False)
    abl.to_csv(OUT / "feature_ablation.csv", index=False)
    march.to_csv(OUT / "march_2020.csv", index=False)
    nested.to_json(OUT / "nested_cv.json", orient="records", indent=2)
    pd.concat(per_person, names=["target"]).to_csv(OUT / "per_participant.csv")
    pd.set_option("display.width", 200)
    print(fam.pivot(index="model", columns="target", values="mae").round(3))
    print(abl.round(3).to_string(index=False))
    print(march.round(3).to_string(index=False))
    print(nested.to_string(index=False))
    for t, g in per_person.items():
        print(t, "wins", int((g["gain"] > 0).sum()), "ties", int((g["gain"] == 0).sum()),
              "losses", int((g["gain"] < 0).sum()),
              "corr(gain, label sd)", round(float(spearmanr(g["gain"], g["label_sd"]).statistic), 2))
    figures(per_person, abl, feats_all)


def figures(per_person, abl, feats_all):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, GREY, INK, MUTED = "#257de0", "#a8a8a8", "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                         "grid.linewidth": 0.8, "axes.axisbelow": True})

    # Per-participant MAE, fatigue and sleep quality
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=False)
    for ax, t in zip(axes, ["fatigue", "sleep_quality"]):
        g = per_person[t].sort_index()
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["mae_base"], 0.38, color=GREY, label="7-day average")
        ax.bar(x + 0.2, g["mae_model"], 0.38, color=BLUE, label="model")
        ax.set_xticks(x, g.index, rotation=90)
        ax.set_title(f"{TARGET_META[t]['label'].capitalize()}: error per held-out participant", fontsize=10, color=INK, loc="left")
        ax.set_ylabel("MAE (points)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "per_participant_mae.png", dpi=200)
    plt.close(fig)

    # Ablation
    fig, ax = plt.subplots(figsize=(7, 3.2))
    piv = abl.pivot(index="dropped", columns="target", values="mae_change")[TARGETS]
    y = np.arange(len(piv))
    colors = [BLUE, "#f47230", "#00b894", "#6a4ce2"]
    for i, (t, c) in enumerate(zip(TARGETS, colors)):
        ax.barh(y + (i - 1.5) * 0.2, piv[t], 0.18, color=c, label=TARGET_META[t]["label"])
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, piv.index)
    ax.set_xlabel("change in MAE when the group is removed (positive = group helps)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "feature_ablation.png", dpi=200)
    plt.close(fig)

    # Label distributions
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.4))
    for ax, t in zip(axes, TARGETS):
        v = feats_all[f"y_{t}"].dropna().astype(int).value_counts().sort_index()
        ax.bar(v.index, v.values, color=BLUE, width=0.7)
        ax.set_title(f"{TARGET_META[t]['label']} ({TARGET_META[t]['scale']})", fontsize=9, loc="left", color=INK)
        ax.set_xticks(v.index)
    axes[0].set_ylabel("reports")
    fig.tight_layout()
    fig.savefig(FIG / "label_distributions.png", dpi=200)
    plt.close(fig)


def figures_from_saved() -> None:
    pp = pd.read_csv(OUT / "per_participant.csv")
    per_person = {t: g.drop(columns="target").set_index("pid") for t, g in pp.groupby("target")}
    figures(per_person, pd.read_csv(OUT / "feature_ablation.csv"), pd.read_parquet("data/processed/features.parquet"))


if __name__ == "__main__":
    import sys

    figures_from_saved() if "--figures-only" in sys.argv else main()
