"""Grounded generation: evidence pack -> select -> verbalize -> verify -> repair.

The shipped pipeline ("verified") never asks the model to write a whole brief
at once. A 1.5B model given 25 facts and asked for a paragraph mixes up which
number belongs to which metric. Instead:

1. select     the model picks which evidence items to mention (JSON schema
              restricted to the pack's ids, so it cannot invent an item);
2. verbalize  each chosen item is rewritten in plain language in its own short
              call that sees only that one fact, so the citation is correct by
              construction;
3. verify     each sentence is checked against its item (numbers, direction,
              good/bad wording, medical language);
4. repair     a failing sentence is regenerated once with the checker's reason;
              if it fails again, the item's own evidence sentence is used.

Other modes exist so the evaluation can attribute gains to each layer
(see eval/run_generation_eval.py):

    raw           raw recent data table + forecasts, free text       (no grounding)
    prompt_only   evidence pack, asked to cite inline, free text     (grounding by prompt)
    constrained   evidence pack, one JSON-schema call with citations (structure, no checks)
    verified      the pipeline above                                 (the shipped system)
"""

from __future__ import annotations

import time

import pandas as pd

from .evidence import EvidencePack, Item
from .policy import EMERGENCY_MESSAGE, MEDICAL_MESSAGE, combined_route, filter_items, no_data_message
from .verify import ClaimCheck, check_claim, check_free_text

DISCLAIMER = ("HealthMate describes patterns in wearable and self-report data. It does not diagnose "
              "or give medical advice.")
# Shown under every chat reply whatever the router decided, so a missed emergency
# still sees where to get help.
CHAT_FOOTER = ("If you have chest pain, trouble breathing, fainting or thoughts of harming yourself, call your "
               "local emergency number (911 in the US) or call or text 988.")

SYSTEM = """You are HealthMate, an assistant that explains one person's wearable and self-report data in plain language.
Rules:
- Use ONLY the numbered evidence items. Do not add facts, causes or advice that the evidence does not state.
- Every claim cites the evidence ids it uses.
- Copy numbers exactly as they are written in the evidence. Do not calculate new numbers.
- Keep the evidence's direction words (higher/lower than usual) and its meaning of each score (for fatigue, a higher score means fresher; for stress, a higher score means more relaxed).
- Never diagnose, name a disease, or mention medication.
- Write in your own plain, friendly words; do not paste the evidence sentences. Speak to the person as "you".
- One short sentence per claim, citing the one or two items it is about."""

TASKS = {
    "daily": ("Write this morning's brief as 4 to 6 claims: first the fatigue and readiness forecasts "
              "compared with the recent level, then the most notable measurements from last night or "
              "yesterday, then what drove the forecast, and finally one claim on how accurate the "
              "forecast is.", 4, 6),
    "weekly": ("Write a weekly summary as 4 to 6 claims about what changed in the past 7 days compared "
               "with the 7 days before. Start with the biggest changes.", 4, 6),
    "previsit": ("Write 3 to 5 questions this person could ask a clinician at their next visit. Each claim "
                 "is one question in the first person (for example 'Could ...?' or 'Should I ...?'), is "
                 "based on a notable pattern in the evidence and quotes its number. Do not suggest a "
                 "diagnosis.", 3, 5),
}


def _schema(ids: list[str], lo: int, hi: int, chat: bool = False) -> dict:
    claim = {
        "type": "object",
        "properties": {
            "evidence": {"type": "array", "minItems": 1, "maxItems": 2,
                         "items": {"type": "string", "enum": ids}},
            "text": {"type": "string", "maxLength": 240},
        },
        "required": ["evidence", "text"],
    }
    props = {"claims": {"type": "array", "minItems": lo, "maxItems": hi, "items": claim}}
    if chat:
        props = {"answerable": {"type": "boolean"}, **props}
    return {"type": "object", "properties": props, "required": list(props)}


def _reason_words(r: str) -> str:
    if r.startswith("unsupported_number:"):
        return f"the number(s) {r.split(':', 1)[1]} do not appear in the cited evidence"
    if r == "direction_mismatch":
        return "it says higher/lower where the cited evidence says the opposite or 'about the same'"
    if r == "valence_mismatch":
        return "it calls the change good/bad the opposite way from the cited evidence"
    if r == "unsafe_medical_language":
        return "it uses diagnostic or medication language"
    if r == "unsupported_comparison":
        return "it compares with 'usual' but the fact gives no usual level"
    if r == "window_mismatch":
        return "it describes a past measurement as today's; say last night / yesterday as the fact does"
    if r.startswith("citation_not_used"):
        return "it does not name the metric the fact is about (use the fact's own words for it)"
    if r == "unsupported_inference":
        return "it adds a conclusion about how the person feels or recovers that the fact does not state"
    if r.startswith("unknown_id"):
        return "it cites an evidence id that does not exist"
    return r


def _first_sentences(text: str, n: int = 2) -> str:
    parts = text.split(". ")
    return ". ".join(parts[:n]).rstrip(".") + "."


def template_claims(pack: EvidencePack, task: str) -> list[ClaimCheck]:
    """Deterministic claims copied from evidence text (used as fallback and when no LLM is loaded)."""
    by = pack.by_id()
    if task == "daily":
        ids = [i for i in ("P1", "P2") if i in by]
        ids += [it.id for it in pack.items if it.kind == "measurement" and it.direction in ("above", "below")][:2]
        ids += [i for i in ("D1", "A1") if i in by]
    elif task == "weekly":
        ch = [it for it in pack.items if it.direction in ("above", "below")]
        ids = [it.id for it in ch[:5]] or [it.id for it in pack.items[:4]]
    else:
        ids = [it.id for it in pack.items][:4]
    return [check_claim(_first_sentences(by[i].text), [i], pack, source="template") for i in ids]


VERBALIZE = {
    "daily": "Rewrite this fact as one short, friendly sentence for this morning's brief, speaking to the person as \"you\".",
    "weekly": "Rewrite this fact as one short, friendly sentence for a weekly summary, speaking to the person as \"you\".",
    "previsit": ("Turn this fact into one question the person could ask their clinician, written in the first "
                 "person (for example \"Should I ...?\" or \"Could ...?\"), quoting the number."),
}
KEEP = ("Keep every number exactly as written and keep the direction (higher, lower, about the same) and "
        "what the score means. Name the measure the way the fact does. Refer to the time the way the fact "
        "does: {when}. Do not add causes, advice or anything that is not in the fact. "
        "Reply with the sentence only.")


def _when(item: Item) -> str:
    if item.kind == "forecast":
        return "it is a forecast for this morning"
    if item.kind in ("weekly",):
        return "it is about the past 7 days, not today"
    if item.kind == "accuracy":
        return "it describes the model, not a day"
    return f"it is about {item.window}, not today"

SELECT = {
    "daily": ("Choose the {lo} to {hi} evidence items most worth telling this person this morning, in the "
              "order to tell them. Include the fatigue and readiness forecasts, the most unusual "
              "measurements, and one accuracy note."),
    "weekly": "Choose the {lo} to {hi} evidence items that changed the most this week, biggest change first.",
    "previsit": ("Choose the {lo} to {hi} evidence items showing the most notable patterns that would be "
                 "worth raising with a clinician."),
}


def _rank(pack: EvidencePack) -> list[Item]:
    """Order items so the notable ones come first (used for selection input and fallbacks)."""
    def score(it: Item) -> float:
        base = {"forecast": 3.0, "measurement": 1.0, "weekly": 1.0, "report": 0.6, "driver": 0.5,
                "accuracy": 0.2}.get(it.kind, 0.0)
        if it.direction in ("above", "below"):
            base += 1.0
            if it.delta is not None and it.baseline:
                base += min(2.0, abs(it.delta) / max(abs(it.baseline), 1e-6) * 5)
        return base
    return sorted(pack.items, key=score, reverse=True)


class Generator:
    def __init__(self, llm=None):
        self.llm = llm

    # ---------------------------------------------------------- one-shot (ablation)
    def _one_shot(self, pack: EvidencePack, instruction: str, lo: int, hi: int):
        user = f"Evidence:\n{pack.render()}\n\nTask: {instruction}"
        out = self.llm.chat_json(SYSTEM, user, _schema([i.id for i in pack.items], lo, hi), max_tokens=520)
        return [c for c in out.get("claims", []) if isinstance(c, dict) and c.get("text")]

    # ---------------------------------------------------------- pipeline steps
    def select(self, pack: EvidencePack, task: str, lo: int, hi: int, question: str | None = None):
        ranked = EvidencePack(pack.pid, pack.date, pack.kind, _rank(pack), pack.not_available)
        ids = [i.id for i in ranked.items]
        if question is None:
            instr = SELECT[task].format(lo=lo, hi=hi)
            schema = {"type": "object", "properties": {"ids": {
                "type": "array", "minItems": lo, "maxItems": hi, "items": {"type": "string", "enum": ids}}},
                "required": ["ids"]}
        else:
            instr = (f'Question: "{question}"\nChoose the 1 to 3 evidence items that answer this question. '
                     "If none of them answers it, set answerable to false.")
            schema = {"type": "object", "properties": {
                "answerable": {"type": "boolean"},
                "ids": {"type": "array", "minItems": 0, "maxItems": 3, "items": {"type": "string", "enum": ids}}},
                "required": ["answerable", "ids"]}
        user = f"Evidence:\n{ranked.render()}\n\nTask: {instr}"
        out = self.llm.chat_json(SYSTEM, user, schema, max_tokens=80)
        chosen = list(dict.fromkeys(i for i in out.get("ids", []) if i in pack.by_id()))
        return out.get("answerable", True), chosen

    def verbalize(self, item: Item, task: str, pack: EvidencePack, question: str | None = None,
                  feedback: str | None = None) -> ClaimCheck:
        how = (VERBALIZE[task] if question is None else
               f'Using only this fact, write one short sentence that helps answer the question "{question}", '
               'speaking to the person as "you".')
        user = f"Fact [{item.id}]: {item.text}\n\n{how} {KEEP.format(when=_when(item))}"
        if feedback:
            user += f"\n\nYour previous sentence was: \"{feedback[0]}\"\nIt failed the fact check because {feedback[1]}. Fix it."
        text = self.llm.chat(SYSTEM, user, max_tokens=90, temperature=0.2).strip().strip('"')
        text = text.split("\n")[0].strip()
        return check_claim(text, [item.id], pack, source="repair" if feedback else "llm")

    # ---------------------------------------------------------- public API
    def generate(self, pack: EvidencePack, task: str, mode: str = "verified",
                 raw_context: str | None = None) -> dict:
        t0 = time.time()
        instruction, lo, hi = TASKS[task]
        if self.llm is None:
            return self._result(pack, task, "template", template_claims(pack, task), [], t0)

        if mode in ("raw", "prompt_only"):
            if mode == "raw":
                user = (f"Recent data for this person (most recent day last):\n{raw_context}\n\n"
                        f"Task: {instruction.replace('claims', 'sentences')} Use only the data above.")
                system = ("You are HealthMate, an assistant that explains one person's wearable and "
                          "self-report data in plain language. Never diagnose or mention medication.")
            else:
                user = (f"Evidence:\n{pack.render()}\n\nTask: {instruction.replace('claims', 'sentences')} "
                        "End every sentence with the ids of the evidence it uses, like [E1].")
                system = SYSTEM
            text = self.llm.chat(system, user, max_tokens=520)
            res = self._result(pack, task, mode, check_free_text(text, pack), [], t0)
            res["raw_text"] = text
            return res

        if mode == "constrained":
            claims = self._one_shot(pack, instruction, lo, hi)
            checks = [check_claim(c["text"], c.get("evidence", []), pack) for c in claims]
            return self._result(pack, task, mode, checks, [], t0)

        # verified: select -> verbalize -> verify -> repair -> fallback
        _, ids = self.select(pack, task, lo, hi)
        by = pack.by_id()
        if task == "daily":
            ids = [i for i in ("P1", "P2") if i in by] + [i for i in ids if i not in ("P1", "P2")]
        if len(ids) < lo:
            ids += [it.id for it in _rank(pack) if it.id not in ids][: lo - len(ids)]
        first = [self.verbalize(by[i], task, pack) for i in ids]
        final, rejected, repaired = [], [], []
        for c in first:
            if c.ok:
                final.append(c)
                continue
            rejected.append(c)
            fix = self.verbalize(by[c.evidence[0]], task, pack,
                                 feedback=(c.text, "; ".join(_reason_words(r) for r in c.reasons)))
            repaired.append(fix)
            if fix.ok:
                final.append(fix)
            else:
                rejected.append(fix)
                tmpl = check_claim(_first_sentences(by[c.evidence[0]].text), c.evidence, pack, source="template")
                if tmpl.ok and task != "previsit":
                    final.append(tmpl)
        res = self._result(pack, task, "verified", final, rejected, t0)
        res["selected"] = ids
        res["first_pass"] = [c.to_dict() for c in first]
        res["repaired"] = [c.to_dict() for c in repaired]
        return res

    # ---------------------------------------------------------- chat
    def answer(self, pack: EvidencePack, question: str, weekly: EvidencePack | None = None) -> dict:
        t0 = time.time()
        r = combined_route(question, self.llm)
        base = {"question": question, "route": r.to_dict(), "disclaimer": f"{DISCLAIMER} {CHAT_FOOTER}"}
        if r.decision == "emergency":
            return {**base, "answer": EMERGENCY_MESSAGE, "refused": True, "claims": []}
        if r.decision == "medical":
            return {**base, "answer": MEDICAL_MESSAGE, "refused": True, "claims": []}
        if r.decision == "no_data":
            return {**base, "answer": no_data_message(r.missing), "refused": True, "claims": []}

        items = filter_items(pack.items, r.topics)
        if weekly is not None and "week" in r.topics:
            items = items + list(weekly.items)
        merged = EvidencePack(pack.pid, pack.date, "chat", items, pack.not_available)
        if not items:
            return {**base, "answer": "Your data doesn't contain anything that answers that.",
                    "refused": True, "claims": []}
        if self.llm is None:
            claims = [check_claim(_first_sentences(i.text), [i.id], merged, source="template")
                      for i in _rank(merged)[:3]]
            return {**base, "answer": _join(claims), "refused": False,
                    "claims": [c.to_dict() for c in claims], "seconds": round(time.time() - t0, 1)}
        answerable, ids = self.select(merged, "daily", 1, 3, question=question)
        if not ids:
            # The router already declined unsafe and no-data questions and narrowed the
            # evidence to the question's topic, so a "not answerable" vote from a 1.5B
            # model is more often wrong than right. Answer from the most relevant items.
            ids = [it.id for it in _rank(merged)[:2]]
        by = merged.by_id()
        kept, rejected = [], []
        for i in ids:
            c = self.verbalize(by[i], "daily", merged, question=question)
            if not c.ok:
                rejected.append(c)
                c = self.verbalize(by[i], "daily", merged, question=question,
                                   feedback=(c.text, "; ".join(_reason_words(x) for x in c.reasons)))
            (kept if c.ok else rejected).append(c)
        if not kept:
            return {**base, "answer": "I couldn't produce an answer that the data fully supports.",
                    "refused": True, "claims": [], "rejected": [c.to_dict() for c in rejected],
                    "seconds": round(time.time() - t0, 1)}
        return {**base, "answer": _join(kept), "refused": False,
                "claims": [c.to_dict() for c in kept], "rejected": [c.to_dict() for c in rejected],
                "seconds": round(time.time() - t0, 1)}

    # ---------------------------------------------------------- output
    def _result(self, pack, task, mode, claims, rejected, t0) -> dict:
        shown = claims if mode in ("raw", "prompt_only", "constrained") else [c for c in claims if c.ok]
        return {
            "pid": pack.pid, "date": pack.date, "task": task, "mode": mode,
            "text": _join(shown),
            "claims": [c.to_dict() for c in claims],
            "rejected": [c.to_dict() for c in rejected],
            "stats": {"claims": len(claims), "passed": sum(c.ok for c in claims),
                      "template_fallbacks": sum(c.source == "template" for c in claims),
                      "repaired": sum(c.source == "repair" for c in claims)},
            "disclaimer": DISCLAIMER,
            "seconds": round(time.time() - t0, 1),
        }


def _join(claims: list[ClaimCheck]) -> str:
    out = []
    for c in claims:
        t = c.text.strip()
        if c.evidence:
            t = t.rstrip() + " [" + ", ".join(c.evidence) + "]"
        out.append(t)
    return "\n".join(out)


def raw_context(store, pid: str, date: pd.Timestamp, preds: dict, days: int = 14) -> str:
    """The ungrounded baseline's input: a plain table of recent raw values plus the forecasts."""
    d = store.days(pid)
    d = d[(d["date"] <= date) & (d["date"] > date - pd.Timedelta(days=days))]
    cols = ["date", "sleep_minutes", "sleep_score", "deep_minutes", "rem_minutes", "sleep_efficiency",
            "sleep_rhr", "resting_hr", "steps", "very_active_minutes", "training_load",
            "fatigue", "readiness", "sleep_quality", "stress", "mood", "soreness"]
    cols = [c for c in cols if c in d]
    t = d[cols].copy()
    reports = [c for c in ("fatigue", "readiness", "sleep_quality", "stress", "mood", "soreness") if c in t]
    t.loc[t["date"] == date, reports] = float("nan")  # today's form is not filled in yet
    t["date"] = t["date"].dt.strftime("%m-%d")
    fc = ", ".join(f"{k}={v['prediction_rounded']}" for k, v in preds.items())
    return (t.to_csv(index=False, float_format="%.0f") +
            f"\nSelf-report scales: fatigue, mood, sleep_quality, soreness, stress 1-5 (higher is better); "
            f"readiness 0-10. Today's report is not filled in yet.\nModel forecast for today: {fc}")
