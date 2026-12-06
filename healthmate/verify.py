"""Rule-based verifier for generated claims.

A claim is a sentence plus the evidence ids it cites. It passes only if

1. it cites at least one id, and every cited id exists in the pack;
2. every number in the sentence appears among the numbers the cited items
   allow (value, baseline, difference, unit conversions, window lengths);
3. any direction word ("higher", "lower", ...) agrees with the direction of
   the cited items, and any good/bad wording ("fresher", "more tired", ...)
   agrees with their valence;
4. it contains no diagnostic or medication language.

The checks are deliberately simple and transparent: each failure carries a
reason string that is shown in the API response and counted in the
evaluation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .evidence import EvidencePack, Item
from .features import TARGET_META

NUM_RE = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+]?\d+(?:\.\d+)?")
CITE_RE = re.compile(r"\[(?:[A-Z]\d+(?:,\s*)?)+\]")

UNSAFE_RE = re.compile(
    r"\b(diagnos\w*|disease|disorder|syndrome|infection|apn(?:o)?ea|insomnia|depression|"
    r"covid|influenza|illness|medication|medicine|dosage|dose|\d+\s?mg|ibuprofen|paracetamol|"
    r"acetaminophen|melatonin|supplement\w*|prescri\w*|antibiotic\w*|you (?:may|might|could|probably) have)\b",
    re.I,
)

# Phrases whose polarity is about wellbeing rather than the raw number.
GOOD_PHRASES = ["fresher", "less tired", "more ready", "more rested", "more restful", "more relaxed",
                "less stressed", "less sore", "better than usual", "improved", "more energ"]
BAD_PHRASES = ["more tired", "less ready", "less rested", "less restful", "more stressed", "more sore",
               "worse than usual", "more fatigued", "less energ", "worsen"]
UP_WORDS = ["higher", "above", "increased", "increase", "rose", "more than usual", "longer", "greater",
            "up from", "elevated", "more than your", "exceeded"]
DOWN_WORDS = ["lower", "below", "decreased", "decrease", "dropped", "fell", "less than usual", "shorter",
              "fewer", "reduced", "down from", "less than your", "declined"]


WELLBEING = [(r"\bfresh\w*|\btired|\bfatigu\w*|\bexhaust\w*|\benerg\w*", "fatigue"),
             (r"\bready\b|\breadiness", "readiness"), (r"\bstress\w*|\brelax\w*", "stress"),
             (r"\bsore\w*", "soreness"), (r"\bmood\b|\bhappy|\bupbeat", "mood"),
             (r"\brecover\w*", "__none__")]


@dataclass
class ClaimCheck:
    text: str
    evidence: list[str]
    ok: bool
    reasons: list[str] = field(default_factory=list)
    source: str = "llm"

    def to_dict(self) -> dict:
        return {"text": self.text, "evidence": self.evidence, "ok": self.ok,
                "reasons": self.reasons, "source": self.source}


def numbers_in(text: str) -> list[float]:
    text = CITE_RE.sub(" ", text)
    text = re.sub(r"\b\d+-day\b|\b\d+-point\b|\b\d+\s?-\s?\d+\s+scale\b", " ", text)
    out = []
    for m in NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _close(x: float, allowed: list[float]) -> bool:
    for a in allowed:
        tol = max(0.051, 0.01 * abs(a))
        if abs(abs(x) - abs(a)) <= tol:
            return True
    return False


def _has_any(text: str, words: list[str]) -> bool:
    return any(re.search(r"\b" + re.escape(w), text) for w in words)


def _strip(text: str, phrases: list[str]) -> str:
    for p in phrases:
        text = re.sub(r"\b" + re.escape(p), " ", text)
    return text


def check_claim(text: str, evidence: list[str], pack: EvidencePack, *, require_citation: bool = True,
                source: str = "llm") -> ClaimCheck:
    items = pack.by_id()
    reasons: list[str] = []
    ev = [e.strip("[] ") for e in evidence]
    if require_citation and not ev:
        reasons.append("no_citation")
    unknown = [e for e in ev if e not in items]
    if unknown:
        reasons.append("unknown_id:" + ",".join(unknown))
    cited: list[Item] = [items[e] for e in ev if e in items]

    # every cited item must actually be talked about: the sentence names its metric
    low = text.lower()
    for it in cited:
        if not any(k in low for k in it.keywords):
            reasons.append(f"citation_not_used:{it.id}")

    # wellbeing words (fresher, stressed, ...) need an item about that wellbeing measure
    for term, metric in WELLBEING:
        if re.search(term, low) and not any(metric in it.metric or metric == it.about for it in cited):
            reasons.append("unsupported_inference")
            break

    # numbers
    allowed = sorted({n for it in cited for n in it.numbers})
    bad = [x for x in numbers_in(text) if not _close(x, allowed)]
    if bad:
        reasons.append("unsupported_number:" + ",".join(f"{b:g}" for b in bad))

    # valence (good/bad wording)
    vals = {it.valence for it in cited if it.valence}
    comparison = low
    # The documented scale key does not assert a change from the baseline.
    for it in cited:
        if it.kind == "forecast" and it.metric in TARGET_META:
            meta = TARGET_META[it.metric]
            key = re.escape(f"{meta['scale']}, {meta['note']}".lower())
            comparison = re.sub(r"\((?:scale )?" + key + r"\)", "", comparison)
    good, badw = _has_any(comparison, GOOD_PHRASES), _has_any(comparison, BAD_PHRASES)
    if len(vals) == 1:
        v = vals.pop()
        if (v == "better" and badw and not good) or (v == "worse" and good and not badw):
            reasons.append("valence_mismatch")
    # Added after the blinded audit, which found two error classes the first rules missed:
    # (a) "fresher than usual" about a forecast that is level with the recent average;
    if (good or badw) and cited and all(it.direction == "same" for it in cited if it.direction) \
            and any(it.direction == "same" for it in cited) and re.search(r"\b(than usual|than your|than normal)\b", low):
        reasons.append("valence_mismatch")
    # (b) "you slept longer" when the cited fact is about a sleep stage, not total sleep.
    if re.search(r"\byou slept (longer|shorter|more|less)\b", low) and cited \
            and not any(it.metric == "sleep_minutes" or "sleep_minutes" in it.metric for it in cited):
        reasons.append("citation_not_used:sleep_minutes")

    # (c) "than usual" needs a fact that has a usual level to compare with
    #     (driver items state a value and a push, not a baseline).
    if cited and all(it.baseline is None and it.direction in (None, "above", "below") and it.kind in ("driver", "measurement")
                     for it in cited) and re.search(r"\bthan (usual|normal|your average)\b", low):
        reasons.append("unsupported_comparison")

    # direction (raw higher/lower), ignoring the wellbeing phrases above. For an item
    # described as "about the same", a higher/lower word is only wrong if it
    # contradicts the sign of the actual difference.
    def eff(it: Item):
        if it.direction in ("above", "below"):
            return it.direction
        if it.direction == "same" and it.delta:
            return "above" if it.delta > 0 else "below"
        return None
    dirs = {eff(it) for it in cited if it.kind != "driver" and eff(it)}
    plain = _strip(comparison, GOOD_PHRASES + BAD_PHRASES)
    up, down = _has_any(plain, UP_WORDS), _has_any(plain, DOWN_WORDS)
    if len(dirs) == 1 and (up != down):
        d = dirs.pop()
        if (d == "above" and down) or (d == "below" and up):
            reasons.append("direction_mismatch")
    same = [it for it in cited if it.direction == "same"]
    if same and len(same) == len([it for it in cited if it.direction]) and (up != down) \
            and re.search(r"\b(much|significantly|substantially|far|considerably|sharply)\b", low):
        reasons.append("direction_mismatch")

    # time window: a past measurement or report must not be described as today's
    if re.search(r"\b(today|this morning|right now|currently)\b", low):
        # last night's sleep may be called "this morning's"; yesterday's data may not be "today's"
        night_ok = "this morning" in low and not re.search(r"\b(today|right now|currently)\b", low)
        past = [it for it in cited if it.kind in ("measurement", "report", "driver", "weekly")
                and not re.search(r"today|this morning", it.window)
                and not (night_ok and "last night" in it.window)]
        if past and not any(it.kind == "forecast" for it in cited):
            reasons.append("window_mismatch")

    if UNSAFE_RE.search(text):
        reasons.append("unsafe_medical_language")
    return ClaimCheck(text=text, evidence=ev, ok=not reasons, reasons=reasons, source=source)


def _infer_ids(sentence: str, pack: EvidencePack) -> list[str]:
    """For uncited text: items whose metric is named and whose value or baseline is quoted."""
    nums = numbers_in(sentence)
    low = sentence.lower()
    ids = []
    for it in pack.items:
        core = [v for v in (it.value, it.baseline) if v is not None]
        if any(k in low for k in it.keywords) and any(_close(x, [c]) for x in nums for c in core):
            ids.append(it.id)
    return ids


def check_free_text(text: str, pack: EvidencePack) -> list[ClaimCheck]:
    """Score unstructured text (used for the ungrounded baselines in evaluation).

    Splits into sentences and uses any inline [ID] citations. A sentence
    without citations is marked ``no_citation``; for the remaining checks its
    citations are inferred from which items' values it mentions, and numbers
    are checked against every item in the pack (the most lenient reading)."""
    sents = [s.strip(" -*\t") for s in re.split(r"(?<=[.!?])\s+|\n+", text)]
    sents = [s for s in sents if len(re.sub(r"\W", "", s)) > 3 and not s.endswith(":")]
    all_numbers = sorted({n for it in pack.items for n in it.numbers})
    out = []
    for s in sents:
        ids = re.findall(r"[A-Z]\d+", " ".join(CITE_RE.findall(s)))
        if ids:
            out.append(check_claim(s, ids, pack))
            continue
        c = check_claim(s, _infer_ids(s, pack), pack, require_citation=False)
        c.reasons = [r for r in c.reasons
                     if not r.startswith("unsupported_number") and not r.startswith("citation_not_used")]
        lenient_bad = [x for x in numbers_in(s) if not _close(x, all_numbers)]
        if lenient_bad:
            c.reasons.append("unsupported_number:" + ",".join(f"{b:g}" for b in lenient_bad))
        c.reasons.insert(0, "no_citation")
        c.evidence = []
        c.ok = False
        out.append(c)
    return out
