"""Leave-one-participant-out evaluation, then fit final models on all participants.

    python scripts/train.py

Writes artifacts/metrics.json, artifacts/lopo_predictions.csv and the deployed
models in artifacts/models/<target>/ (all.joblib plus one leave-out model per participant).
"""

import json
from pathlib import Path

import joblib
import pandas as pd

from healthmate.features import TARGETS
from healthmate.model import feature_list, fit, lopo_evaluate, modelling_rows

ART = Path("artifacts")


def main() -> None:
    (ART / "models").mkdir(parents=True, exist_ok=True)
    feats = pd.read_parquet("data/processed/features.parquet")
    metrics, preds = {}, []
    for t in TARGETS:
        r = lopo_evaluate(feats, t)
        p = pd.DataFrame(r.pop("predictions"))
        p.insert(0, "target", t)
        preds.append(p)
        metrics[t] = r
        print(f"\n{t}: {r['n_rows']} rows, {r['n_features']} features")
        for name, m in r["results"].items():
            print(f"  {name:18s} MAE {m['mae']:.3f}  rho {m['spearman']:.3f}  "
                  f"within-person rho {m['within_person_spearman']:.3f}"
                  + (f"  better for {m['participants_better_than_7d_mean']}/16  "
                     f"dMAE CI {m['mae_diff_vs_7d_mean_ci95'][0]:+.3f}..{m['mae_diff_vs_7d_mean_ci95'][1]:+.3f}"
                     if "participants_better_than_7d_mean" in m else ""))

        # Deploy whichever model had the lower leave-one-participant-out MAE.
        best = min(("ridge", "lgbm"), key=lambda k: r["results"][k]["mae"])
        r["deployed_model"] = best
        print(f"  -> deploying {best}")
        df = modelling_rows(feats, t)
        cols = feature_list(df, t)
        out = ART / "models" / t
        out.mkdir(parents=True, exist_ok=True)
        # all.joblib serves a new user. For the 16 PMData participants the API
        # uses the fold model that was trained *without* that person, so every
        # reading shown in the demo is an out-of-person prediction.
        joblib.dump(fit(best, df, t, cols), out / "all.joblib")
        for pid in sorted(df["pid"].unique()):
            joblib.dump(fit(best, df[df["pid"] != pid], t, cols), out / f"{pid}.joblib")

    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.concat(preds).to_csv(ART / "lopo_predictions.csv", index=False)


if __name__ == "__main__":
    main()
