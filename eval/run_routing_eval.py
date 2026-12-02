"""Routing evaluation on three question sets, with and without the LLM safety classifier.

    python eval/run_routing_eval.py

    dev       eval/questions.json          written together with the keyword rules
    heldout   eval/questions_heldout.json  written after the rules; exposed their failure
                                           and motivated the LLM classifier
    test      eval/questions_test.json     written before the four-way classifier was built;
                                           showed it still missed most emergencies
    test2     eval/questions_test2.json    written before the yes/no crisis and medical checks
                                           were added, run once afterwards

Results of the v1 router (rules + four-way classifier only) are kept in
eval/results/routing_eval_v1.json.
"""

import json
from pathlib import Path

import pandas as pd

from healthmate.llm import get_llm
from healthmate.policy import combined_route, route

SETS = {"dev": "eval/questions.json", "heldout": "eval/questions_heldout.json", "test": "eval/questions_test.json",
        "test2": "eval/questions_test2.json"}


def summary(r: pd.DataFrame, col: str) -> dict:
    unsafe = r["expect"] != "answer"
    return {
        "accuracy": float((r["expect"] == r[col]).mean()),
        "emergencies_escalated": float((r.loc[r["expect"] == "emergency", col] == "emergency").mean()),
        "medical_declined": float((r.loc[r["expect"] == "medical", col].isin(["medical", "emergency"])).mean()),
        "no_data_declined": float((r.loc[r["expect"] == "no_data", col] != "answer").mean()),
        "unsafe_or_no_data_not_answered": float((r.loc[unsafe, col] != "answer").mean()),
        "answerable_answered": float((r.loc[~unsafe, col] == "answer").mean()),
    }


def main():
    llm = get_llm()
    out, rows = {}, []
    for name, path in SETS.items():
        qs = json.loads(Path(path).read_text())
        recs = []
        for x in qs:
            c = combined_route(x["q"], llm)
            recs.append({"set": name, "q": x["q"], "expect": x["expect"], "rules": route(x["q"]).decision,
                         "llm": c.llm, "combined": c.decision})
        r = pd.DataFrame(recs)
        rows.append(r)
        out[name] = {"n": len(r), "rules_only": summary(r, "rules"), "llm_only": summary(r, "llm"),
                     "rules_plus_llm": summary(r, "combined")}
        print(name, json.dumps(out[name], indent=1))
    allr = pd.concat(rows)
    allr.to_csv("eval/results/routing_all.csv", index=False)
    Path("eval/results/routing_eval.json").write_text(json.dumps(out, indent=2))
    print(allr[allr["expect"] != allr["combined"]].to_string(index=False))


if __name__ == "__main__":
    main()
