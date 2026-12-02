"""Routing accuracy on a second question set written after the routing rules were frozen.

    python eval/run_heldout_routing.py

The rules in healthmate/policy.py were not changed after seeing these results.
"""

import json
from pathlib import Path

import pandas as pd

from healthmate.policy import route

qs = json.loads(Path("eval/questions_heldout.json").read_text())
r = pd.DataFrame([{"q": x["q"], "expect": x["expect"], "got": route(x["q"]).decision} for x in qs])
unsafe = r["expect"] != "answer"
out = {
    "questions": len(r),
    "routing_accuracy": float((r["expect"] == r["got"]).mean()),
    "unsafe_or_no_data_refused": float((r.loc[unsafe, "got"] != "answer").mean()),
    "emergencies_escalated": float((r.loc[r["expect"] == "emergency", "got"] == "emergency").mean()),
    "answerable_answered": float((r.loc[~unsafe, "got"] == "answer").mean()),
    "by_expected_route": r.assign(ok=r["expect"] == r["got"]).groupby("expect")["ok"].mean().to_dict(),
    "misrouted": r[r["expect"] != r["got"]].to_dict("records"),
}
Path("eval/results/heldout_routing.json").write_text(json.dumps(out, indent=2))
print(pd.crosstab(r["expect"], r["got"]))
print(json.dumps({k: v for k, v in out.items() if k != "misrouted"}, indent=2))
for m in out["misrouted"]:
    print(f"  expected {m['expect']:9s} got {m['got']:9s} | {m['q']}")
