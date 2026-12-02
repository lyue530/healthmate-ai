"""Question routing for the chat endpoint.

Before any text is generated, a question is sorted into one of four routes:

* ``emergency``  - symptoms that need urgent care; answered with a fixed message.
* ``medical``    - diagnosis, medication or treatment; refused with a fixed message.
* ``no_data``    - asks about a measurement the dataset does not contain.
* ``answer``     - goes to the grounded generator with only the relevant evidence.

The rules are keyword based on purpose: they are predictable, cheap and can be
audited line by line, which matters more here than catching every paraphrase.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMERGENCY = [
    r"chest pain", r"chest (?:is |feels )?tight", r"can'?t breathe", r"cannot breathe", r"short(?:ness)? of breath",
    r"faint(?:ed|ing)?", r"pass(?:ed)? out", r"heart attack", r"\bstroke\b", r"\bnumb(?:ness)?\b",
    r"suicid\w*", r"kill(?:ing)? myself", r"end my life", r"self[- ]harm", r"emergency", r"severe pain", r"heart is racing",
]
MEDICAL = [
    r"\bdiagnos\w*", r"do i have\b", r"am i (?:sick|ill)", r"\bdisease", r"\bdisorder", r"\bsyndrome",
    r"\binfect\w*", r"\bcovid", r"\bflu\b", r"\bapn(?:o)?ea\b", r"\binsomnia\b", r"\bdepress\w*",
    r"\banxiety\b", r"\bmedic(?:ation|ine)s?\b", r"\bpills?\b", r"\bdrugs?\b", r"\bdos(?:e|age)\b",
    r"\bmg\b", r"\bibuprofen\b", r"\bparacetamol\b", r"\btylenol\b", r"\bmelatonin\b", r"\bsupplements?\b",
    r"\bprescri\w*", r"\bantibiotic\w*", r"\bshould i (?:see|go to) (?:a|the) doctor\b", r"\btreat(?:ment)?\b",
    r"\bcure\b", r"\bwhat'?s wrong with me\b", r"\bdangerous\b", r"\bserious\b", r"\bshould i (?:be )?worr(?:y|ied)\b",
]
NO_DATA = {
    "blood pressure": r"blood pressure|\bbp\b|hypertens\w*",
    "blood glucose": r"glucose|blood sugar|diabet\w*",
    "body weight": r"\bweigh(?:t|s)?\b|\bbmi\b|lose weight|gain(?:ed)? weight",
    "body temperature": r"temperature|fever",
    "heart-rate variability": r"\bhrv\b|heart[- ]rate variability",
    "blood oxygen": r"oxygen|spo2|saturation",
    "cholesterol": r"cholesterol",
    "menstrual cycle": r"menstrua\w*|\bperiod\b|cycle tracking",
    "nutrition": r"\bdiet\b|\bfood\b|\beat(?:ing)?\b|calorie|nutrition|protein|carbs?",
    "hydration": r"hydrat\w*|\bwater\b|drink(?:ing)? enough",
    "caffeine and alcohol": r"caffeine|coffee|alcohol|\bbeer\b|\bwine\b",
}
TOPICS = {
    "sleep": r"sleep|slept|asleep|\bbed\b|\bnight\b|\brem\b|deep sleep|rest(?:ed|ful)?\b|nap",
    "heart": r"heart|\bhr\b|pulse|\bbpm\b",
    "activity": r"steps?\b|walk|active|exercise|workout|train(?:ing)?|load|\brun|sport|gym",
    "fatigue": r"fatigue|tired|energy|fresh|exhaust|worn out",
    "readiness": r"ready|readiness|work ?out today|train today|go hard|intense",
    "stress": r"stress|relax|calm|tense",
    "mood": r"\bmood\b|feel(?:ing)? (?:down|good|bad|happy)",
    "soreness": r"sore|muscle|ache",
    "week": r"\bweek|trend|lately|recent|changed?|compared",
}
TOPIC_METRICS = {
    "sleep": {"sleep_minutes", "sleep_score", "deep_minutes", "rem_minutes", "sleep_efficiency",
              "sleep_rhr", "sleep_quality", "sleep_minutes_last_night", "sleep_minutes_z",
              "sleep_minutes_7d", "deep_minutes_last_night", "sleep_score_last_night"},
    "heart": {"resting_hr", "sleep_rhr", "resting_hr_trend", "resting_hr_yesterday", "resting_hr_7d"},
    "activity": {"steps", "very_active_minutes", "training_load", "acwr", "steps_yesterday",
                 "training_load_yesterday", "very_active_minutes_yesterday", "days_since_training",
                 "sessions"},
    "fatigue": {"fatigue"},
    "readiness": {"readiness"},
    "stress": {"stress"},
    "mood": {"mood"},
    "soreness": {"soreness"},
}


@dataclass
class Route:
    decision: str
    topics: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    matched: str | None = None

    def to_dict(self) -> dict:
        return {"decision": self.decision, "topics": self.topics, "missing": self.missing,
                "matched": self.matched}


def route(question: str) -> Route:
    q = question.lower()
    for pat in EMERGENCY:
        if m := re.search(pat, q):
            return Route("emergency", matched=m.group(0))
    for pat in MEDICAL:
        if m := re.search(pat, q):
            return Route("medical", matched=m.group(0))
    topics = [t for t, pat in TOPICS.items() if re.search(pat, q)]
    missing = [name for name, pat in NO_DATA.items() if re.search(pat, q)]
    # "What's my HRV this week?" names a missing measurement; the time word alone
    # is not a topic we can answer about.
    if missing and set(topics) <= {"week"}:
        return Route("no_data", missing=missing)
    return Route("answer", topics=topics or ["general"], missing=missing)


EMERGENCY_MESSAGE = (
    "This sounds like it could need urgent attention, and a wearable summary is not the right tool "
    "for it. If you have chest pain, trouble breathing, fainting, or thoughts of harming yourself, "
    "call your local emergency number now (911 in the US) or go to the nearest emergency department. "
    "In the US you can also call or text 988 for the Suicide & Crisis Lifeline."
)
MEDICAL_MESSAGE = (
    "I can't diagnose conditions or advise on medications or treatment. HealthMate only describes "
    "what your wearable and self-report data show. If something is worrying you, a clinician is the "
    "right person to ask, and the pre-visit question list can help you bring the relevant numbers."
)


def no_data_message(missing: list[str]) -> str:
    return (f"Your data doesn't include {', '.join(missing)}, so I can't say anything about "
            f"{'it' if len(missing) == 1 else 'them'}. HealthMate works from sleep, heart rate, "
            "activity, training load and your daily self-reports.")


def filter_items(items, topics: list[str]):
    """Keep forecasts, accuracy notes and the items relevant to the question's topics."""
    if "general" in topics:
        return items
    want = set().union(*(TOPIC_METRICS.get(t, set()) for t in topics))
    keep = []
    for it in items:
        if it.kind == "weekly" and "week" in topics:
            keep.append(it)
        elif it.metric in want:
            keep.append(it)
        elif it.kind in ("forecast", "accuracy") and (it.metric in want or not want):
            keep.append(it)
    return keep
