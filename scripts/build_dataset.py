"""Build the daily table and the feature table from data/raw, and write a data audit.

    python scripts/build_dataset.py
"""

import json
from pathlib import Path

import pandas as pd

from healthmate.data import WELLNESS_COLS, build_daily
from healthmate.features import TARGETS, build_features

RAW = Path("data/raw/pmdata")
OUT = Path("data/processed")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    daily = build_daily(RAW)
    feats = build_features(daily)
    daily.to_parquet(OUT / "daily.parquet", index=False)
    feats.to_parquet(OUT / "features.parquet", index=False)

    # ---- audit -------------------------------------------------------------
    raw_w = pd.concat(pd.read_csv(p) for p in sorted(RAW.glob("p*/pmsys/wellness.csv")))
    raw_s = pd.concat(pd.read_csv(p) for p in sorted(RAW.glob("p*/pmsys/srpe.csv")))
    inj = pd.concat(
        pd.read_csv(p).assign(pid=p.parts[-3]) for p in sorted(RAW.glob("p*/pmsys/injury.csv"))
    )
    nonempty = inj[inj["injuries"] != "{}"]
    rep = daily.dropna(subset=["fatigue"])
    cov = daily.groupby("pid").agg(
        days=("date", "size"),
        reports=("fatigue", lambda s: s.notna().sum()),
        sleep_nights=("sleep_minutes", lambda s: s.notna().sum()),
        rhr_days=("resting_hr", lambda s: s.notna().sum()),
        step_days=("steps", lambda s: s.notna().sum()),
        sessions_days=("training_load", lambda s: (s > 0).sum()),
    )
    audit = {
        "participants": int(daily["pid"].nunique()),
        "date_range": [str(daily["date"].min().date()), str(daily["date"].max().date())],
        "raw_wellness_rows": int(len(raw_w)),
        "raw_srpe_rows": int(len(raw_s)),
        "daily_rows_with_report": int(len(rep)),
        "duplicate_report_days_collapsed": int(len(raw_w) - daily[WELLNESS_COLS].notna().any(axis=1).sum()),
        "reports_per_participant": [int(cov["reports"].min()), int(cov["reports"].max())],
        "injury_rows": int(len(inj)),
        "injury_nonempty": int(len(nonempty)),
        "injury_nonempty_top": nonempty["pid"].value_counts().head(3).to_dict(),
        "missing_files": sorted(
            f"{p.name}/{sub}/{f}"
            for p in RAW.glob("p*") if p.is_dir()
            for sub, fs in {"pmsys": ["injury.csv"], "fitbit": ["resting_heart_rate.json", "lightly_active_minutes.json"]}.items()
            for f in fs
            if not (p / sub / f).exists()
        ),
        "target_distributions": {
            t: rep[t].value_counts().sort_index().astype(int).to_dict() for t in TARGETS
        },
        "modelling_rows": {t: int(feats[f"y_{t}"].notna().sum()) for t in TARGETS},
    }
    audit["target_distributions"] = {
        t: {str(int(k)): v for k, v in d.items()} for t, d in audit["target_distributions"].items()
    }
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2))
    cov.to_csv(OUT / "coverage.csv")
    print(json.dumps(audit, indent=2))
    print(cov.to_string())


if __name__ == "__main__":
    main()
