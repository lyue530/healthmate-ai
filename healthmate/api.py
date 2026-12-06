"""FastAPI service for HealthMate AI.

Run locally:   uv run fastapi run healthmate/api.py --port 8000
Docker:        docker run -p 8000:80 healthmate-ai
Docs:          http://localhost:8000/docs      Dashboard: http://localhost:8000/
"""

from __future__ import annotations

import json
import os
from datetime import date as calendar_date
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .evidence import daily_pack, weekly_pack
from .features import FEATURE_META, TARGET_META
from .generate import DISCLAIMER, Generator
from .store import ROOT, DataStore
from .verify import check_claim

app = FastAPI(
    title="HealthMate AI",
    version="0.1.0",
    description=(
        "Next-day wellness forecasts from wearable data (PMData), explained by a local LLM that may only "
        "state what a numbered evidence pack supports. Every sentence is checked by a rule verifier "
        "before it is returned. " + DISCLAIMER
    ),
)
STATIC = Path(__file__).parent / "static"
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


@lru_cache
def store() -> DataStore:
    return DataStore()


@lru_cache
def generator() -> Generator:
    if os.environ.get("HEALTHMATE_LLM", "on").lower() in ("off", "0", "false", "template"):
        return Generator(None)
    from .llm import get_llm

    try:
        return Generator(get_llm())
    except FileNotFoundError:
        return Generator(None)


def _pid(pid: str) -> str:
    if pid not in store().participants:
        raise HTTPException(404, f"unknown participant {pid}; see /participants")
    return pid


def _parse_date(value: str) -> pd.Timestamp:
    try:
        day = calendar_date.fromisoformat(value)
        if day.isoformat() != value:
            raise ValueError("non-canonical date")
        return pd.Timestamp(day)
    except ValueError:
        raise HTTPException(422, "Use a calendar date in YYYY-MM-DD format.") from None


def _date(pid: str, date: str | None) -> pd.Timestamp:
    if date is None:
        return store().default_date(pid)
    ts = _parse_date(date)
    if ts not in set(store().forecast_dates(pid)):
        raise HTTPException(404, f"no forecastable data for {pid} on {date}")
    return ts


def _clean(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return json.loads(df.to_json(orient="records"))


# ----------------------------------------------------------------- requests


class BriefRequest(BaseModel):
    pid: str = Field("p05", examples=["p05"])
    date: str | None = Field(None, description="YYYY-MM-DD; defaults to the participant's latest complete day")
    kind: Literal["daily", "weekly", "previsit"] = "daily"
    mode: Literal["verified", "constrained", "template"] = Field(
        "verified", description="verified = shipped pipeline; constrained = one-shot schema call without checks")


class ChatRequest(BaseModel):
    pid: str = Field("p05", examples=["p05"])
    date: str | None = None
    question: str = Field(..., examples=["How did I sleep last night?"])


class VerifyRequest(BaseModel):
    pid: str = Field("p05", examples=["p05"])
    date: str | None = None
    text: str = Field(..., examples=["You slept 40 minutes more than usual last night."])
    evidence: list[str] = Field(..., examples=[["E1"]])


# ----------------------------------------------------------------- routes


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    g = generator()
    return {"status": "ok", "llm": getattr(g.llm, "name", None) or "template-only",
            "participants": len(store().participants)}


@app.get("/participants")
def participants():
    s = store()
    out = []
    for p in s.participants:
        dates = s.forecast_dates(p)
        out.append({"pid": p, "first_forecast_date": str(min(dates).date()),
                    "last_forecast_date": str(max(dates).date()),
                    "default_date": str(s.default_date(p).date()), "forecast_days": len(dates),
                    "forecast_dates": [str(d.date()) for d in sorted(dates)]})
    return out


@app.get("/participants/{pid}/days")
def days(pid: str, end: str | None = None, n: int = Query(28, ge=1, le=200)):
    d = store().days(_pid(pid))
    if end is not None:
        d = d[d["date"] <= _parse_date(end)]
    return _clean(d.tail(n))


@app.get("/participants/{pid}/forecast")
def forecast(pid: str, date: str | None = None):
    ts = _date(_pid(pid), date)
    preds = store().predict(pid, ts)
    for t, p in preds.items():
        p["scale"] = TARGET_META[t]["scale"]
        p["meaning"] = TARGET_META[t]["note"]
        top = sorted(p["contributions"].items(), key=lambda kv: -abs(kv[1]["contribution"]))[:6]
        p["top_contributions"] = {
            key: {**value, **{field: FEATURE_META[key][field]
                              for field in ("label", "unit", "window")}}
            for key, value in top
        }
        del p["contributions"]
    return {"pid": pid, "date": str(ts.date()),
            "note": "For PMData participants the model used was trained without this person.",
            "forecasts": preds}


@app.get("/participants/{pid}/evidence")
def evidence(pid: str, date: str | None = None, kind: Literal["daily", "weekly"] = "daily"):
    ts = _date(_pid(pid), date)
    pack = daily_pack(store(), pid, ts) if kind == "daily" else weekly_pack(store(), pid, ts)
    return {**pack.to_dict(), "rendered": pack.render()}


@app.post("/brief")
def brief(req: BriefRequest):
    ts = _date(_pid(req.pid), req.date)
    pack = weekly_pack(store(), req.pid, ts) if req.kind == "weekly" else daily_pack(store(), req.pid, ts)
    g = generator() if req.mode != "template" else Generator(None)
    res = g.generate(pack, req.kind, mode=req.mode if g.llm is not None else "template")
    res["evidence"] = pack.to_dict()
    return res


@app.post("/chat")
def chat(req: ChatRequest):
    ts = _date(_pid(req.pid), req.date)
    s = store()
    daily = daily_pack(s, req.pid, ts, all_reports=True)
    weekly = weekly_pack(s, req.pid, ts)
    result = generator().answer(daily, req.question, weekly)
    cited = {item_id for claim in result["claims"] for item_id in claim["evidence"]}
    items = daily.to_dict()["items"] + weekly.to_dict()["items"]
    result["evidence"] = [item for item in items if item["id"] in cited]
    return result


@app.post("/verify")
def verify(req: VerifyRequest):
    """Run the fact checker on any sentence against the evidence pack for that day."""
    ts = _date(_pid(req.pid), req.date)
    s = store()
    pack = daily_pack(s, req.pid, ts)
    wk = weekly_pack(s, req.pid, ts)
    pack.items += wk.items
    return check_claim(req.text, req.evidence, pack).to_dict()


@app.get("/metrics")
def metrics():
    out = {}
    m = ROOT / "artifacts/metrics.json"
    if m.exists():
        full = json.loads(m.read_text())
        out["prediction"] = {t: {"rows": v["n_rows"], "deployed_model": v.get("deployed_model"),
                                 "results": v["results"]} for t, v in full.items()}
    g = ROOT / "eval/results/generation_summary.csv"
    if g.exists():
        out["generation"] = json.loads(pd.read_csv(g).to_json(orient="records"))
    c = ROOT / "eval/results/chat_eval.json"
    if c.exists():
        cj = json.loads(c.read_text())
        out["chat"] = {k: v for k, v in cj.items() if k != "confusion"}
    return out
