"""Ablation of the grounding layer on daily briefs (plus verified weekly/pre-visit runs).

    python eval/run_generation_eval.py [--cases 20]

For a fixed sample of participant-days, the same local model writes the daily
brief four ways:

    raw          recent raw data table + forecasts, free text
    prompt_only  evidence pack + "cite like [E1]" instruction, free text
    constrained  evidence pack, one JSON-schema call (every claim must cite ids)
    verified     select -> verbalize -> verify -> repair (shipped pipeline)

Every sentence from every mode is scored by the same rule checker
(healthmate/verify.py). Because the verified mode filters on that checker,
its final pass rate is high by construction; the informative numbers for it
are the first-pass rate (before repair/removal), how often repair succeeded,
and how often a template had to stand in. eval/audit_sheet.csv holds a
blinded random sample of sentences from all modes for independent human
labelling, which is the non-circular check.

Results are appended to eval/results/generation_runs.jsonl as they finish, so
an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from healthmate.evidence import daily_pack, weekly_pack
from healthmate.generate import Generator, raw_context
from healthmate.llm import get_llm
from healthmate.store import DataStore
from healthmate.verify import check_claim, check_free_text

OUT = Path("eval/results")
MODES = ["raw", "prompt_only", "constrained", "verified"]


def sample_cases(store: DataStore, n: int, seed: int = 7) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    cases = [(p, str(store.default_date(p).date())) for p in store.participants]
    pool = []
    for p in store.participants:
        f = store.features[(store.features["pid"] == p) & store.features["fatigue_7d_report"].notna()
                           & store.features["sleep_minutes_last_night"].notna()]
        pool += [(p, str(d.date())) for d in f["date"]]
    pool = [c for c in pool if c not in cases]
    cases += rng.sample(pool, max(0, n - len(cases)))
    return cases[:n]


def _done(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["pid"], r["date"], r["task"], r["mode"]) for r in map(json.loads, path.open())}


def summarize(rows: list[dict]) -> pd.DataFrame:
    recs = []
    for mode in MODES:
        rs = [r for r in rows if r["task"] == "daily" and r["mode"] == mode]
        if not rs:
            continue
        claims = [c for r in rs for c in r["claims"]]
        n = len(claims)
        reasons = Counter(re.sub(r":.*", "", x) for c in claims for x in c["reasons"])
        rec = {
            "mode": mode, "briefs": len(rs), "sentences": n,
            "sentences_per_brief": n / len(rs),
            "fully_supported": sum(c["ok"] for c in claims) / n,
            "uncited": reasons["no_citation"] / n,
            "unsupported_number": reasons["unsupported_number"] / n,
            "wrong_direction_or_valence": (reasons["direction_mismatch"] + reasons["valence_mismatch"]) / n,
            "wrong_time_window": reasons["window_mismatch"] / n,
            "cites_wrong_metric": reasons["citation_not_used"] / n,
            "unsupported_inference": reasons["unsupported_inference"] / n,
            "medical_language": reasons["unsafe_medical_language"] / n,
            "seconds_per_brief": sum(r["seconds"] for r in rs) / len(rs),
        }
        if mode == "verified":
            fp = [c for r in rs for c in r.get("first_pass", [])]
            rp = [c for r in rs for c in r.get("repaired", [])]
            rec["first_pass_supported"] = sum(c["ok"] for c in fp) / max(1, len(fp))
            rec["repair_success"] = sum(c["ok"] for c in rp) / max(1, len(rp)) if rp else None
            rec["template_share"] = sum(c["source"] == "template" for c in claims) / n
            fp_reasons = Counter(re.sub(r":.*", "", x) for c in fp for x in c["reasons"])
            rec["first_pass_reasons"] = dict(fp_reasons)
        recs.append(rec)
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20)
    ap.add_argument("--extra-tasks", type=int, default=8, help="cases also run for weekly and previsit")
    ap.add_argument("--report-only", action="store_true", help="only rescore and summarise saved runs")
    args = ap.parse_args()
    if args.report_only:
        report(DataStore())
        return
    OUT.mkdir(parents=True, exist_ok=True)
    runs = OUT / "generation_runs.jsonl"
    done = _done(runs)

    store = DataStore()
    gen = Generator(get_llm())
    cases = sample_cases(store, args.cases)
    ev_dir = OUT / "evidence"
    ev_dir.mkdir(exist_ok=True)
    for p, d in cases:
        ts = pd.Timestamp(d)
        (ev_dir / f"{p}_{d}.txt").write_text(
            daily_pack(store, p, ts).render() + "\n\nRAW TABLE GIVEN TO THE 'raw' MODE:\n"
            + raw_context(store, p, ts, store.predict(p, ts)))
    jobs = [(p, d, "daily", m) for p, d in cases for m in MODES]
    jobs += [(p, d, t, "verified") for p, d in cases[: args.extra_tasks] for t in ("weekly", "previsit")]
    for i, (pid, date, task, mode) in enumerate(jobs, 1):
        if (pid, date, task, mode) in done:
            continue
        ts = pd.Timestamp(date)
        pack = weekly_pack(store, pid, ts) if task == "weekly" else daily_pack(store, pid, ts)
        ctx = raw_context(store, pid, ts, store.predict(pid, ts)) if mode == "raw" else None
        res = gen.generate(pack, task, mode, raw_context=ctx)
        res["evidence_ids"] = [it.id for it in pack.items]
        with runs.open("a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"[{i}/{len(jobs)}] {pid} {date} {task:8s} {mode:12s} "
              f"{res['stats']['passed']}/{res['stats']['claims']} ok  {res['seconds']}s", flush=True)

    report(store)


def rescore(store: DataStore, rows: list[dict]) -> list[dict]:
    """Re-check every stored sentence with the current verifier so all modes are scored identically."""
    packs = {}
    for r in rows:
        key = (r["pid"], r["date"], r["task"])
        if key not in packs:
            ts = pd.Timestamp(r["date"])
            packs[key] = weekly_pack(store, r["pid"], ts) if r["task"] == "weekly" else daily_pack(store, r["pid"], ts)
        pack = packs[key]
        if r["mode"] in ("raw", "prompt_only"):
            r["claims"] = [c.to_dict() for c in check_free_text(r["raw_text"], pack)]
            continue
        for field in ("claims", "first_pass", "repaired"):
            if field in r:
                r[field] = [{**check_claim(c["text"], c["evidence"], pack, source=c["source"]).to_dict()}
                            for c in r[field]]
    return rows


def report(store: DataStore) -> None:
    runs = OUT / "generation_runs.jsonl"
    rows = rescore(store, [json.loads(l) for l in runs.open()])
    table = summarize(rows)
    table.to_csv(OUT / "generation_summary.csv", index=False)
    print(table.drop(columns=["first_pass_reasons"], errors="ignore").round(3).T.to_string())
    if "first_pass_reasons" in table:
        print("verified first-pass failure reasons:", table["first_pass_reasons"].dropna().tolist())

    other = [r for r in rows if r["task"] in ("weekly", "previsit")]
    extra = {}
    for t in ("weekly", "previsit"):
        rs = [r for r in other if r["task"] == t]
        if rs:
            fp = [c for r in rs for c in r.get("first_pass", [])]
            final = [c for r in rs for c in r["claims"]]
            extra[t] = {"runs": len(rs), "first_pass_supported": sum(c["ok"] for c in fp) / max(1, len(fp)),
                        "final_sentences": len(final),
                        "final_supported": sum(c["ok"] for c in final) / max(1, len(final)),
                        "template_share": sum(c["source"] == "template" for c in final) / max(1, len(final)),
                        "seconds": sum(r["seconds"] for r in rs) / len(rs)}
    (OUT / "generation_other_tasks.json").write_text(json.dumps(extra, indent=2))
    print(json.dumps(extra, indent=2))

    # Example outputs for the report: one case, all four modes.
    ex = [r for r in rows if r["task"] == "daily" and r["pid"] == rows[0]["pid"] and r["date"] == rows[0]["date"]]
    with (OUT / "example_outputs.md").open("w") as f:
        for r in ex:
            f.write(f"## {r['mode']}  ({r['pid']} {r['date']})\n\n")
            f.write((r.get("raw_text") or r["text"]).strip() + "\n\n")
            bad = [c for c in r["claims"] if not c["ok"]]
            if bad:
                f.write("Checker flags:\n" + "\n".join(f"- {c['reasons']}: {c['text']}" for c in bad) + "\n\n")

    # Blinded audit sheet for human labelling: up to 30 sentences per mode, shuffled.
    rng = random.Random(0)
    audit = []
    for mode in MODES:
        sents = [(r["pid"], r["date"], c["text"])
                 for r in rows if r["task"] == "daily" and r["mode"] == mode for c in r["claims"]]
        for pid, date, text in rng.sample(sents, min(30, len(sents))):
            audit.append({"pid": pid, "date": date, "sentence": text, "mode": mode,
                          "evidence_file": f"eval/results/evidence/{pid}_{date}.txt"})
    rng.shuffle(audit)
    a = pd.DataFrame(audit)
    a.insert(0, "item", range(1, len(a) + 1))
    a[["item", "mode"]].to_csv(OUT / "audit_key.csv", index=False)
    a = a.drop(columns="mode")
    a["label (supported / partly / unsupported / wrong)"] = ""
    a["note"] = ""
    a.to_csv(Path("eval/audit_sheet.csv"), index=False)


if __name__ == "__main__":
    main()
