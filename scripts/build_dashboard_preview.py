"""Capture a standalone demo from a local FastAPI session in template mode."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

STATIC = Path(__file__).resolve().parents[1] / "healthmate/static"
PARTICIPANTS = {"p05", "p09", "p12"}
QUESTIONS = ("How did I sleep last night?", "How many steps did I take yesterday?", "What is my HRV?")


def capture_preview(base_url, destination):
    endpoint = urlsplit(base_url)
    if endpoint.scheme != "http" or endpoint.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Use a local HealthMate server.")
    samples = {}

    def capture(path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = Request(base_url.rstrip("/") + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
        key = ["GET", path] if body is None else ["POST", path, body]
        samples[json.dumps(key, separators=(",", ":"), ensure_ascii=False)] = result
        return result

    if capture("/health")["llm"] != "template-only":
        raise ValueError("Start the capture server with HEALTHMATE_LLM=off.")
    people = []
    for person in capture("/participants"):
        if person["pid"] not in PARTICIPANTS:
            continue
        default = person["default_date"]
        earlier = [day for day in person["forecast_dates"] if day < default]
        dates = sorted({default, earlier[max(0, len(earlier) - 7)]}) if earlier else [default]
        people.append({**person, "forecast_dates": dates})
    samples['["GET","/participants"]'] = people

    for person in people:
        pid = person["pid"]
        prefix = f"/participants/{pid}"
        for day in person["forecast_dates"]:
            capture(f"{prefix}/forecast?date={day}")
            capture(f"{prefix}/days?n=28&end={day}")
            for kind in ("daily", "weekly"):
                capture(f"{prefix}/evidence?kind={kind}&date={day}")
            for kind in ("daily", "weekly", "previsit"):
                capture("/brief", {"pid": pid, "date": day, "kind": kind})
            for question in QUESTIONS:
                capture("/chat", {"pid": pid, "date": day, "question": question})

    html = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "wellness.css").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="/assets/wellness.css">', f"<style>{css}</style>")
    data = json.dumps(samples, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    for filename in ("locale.js", "wellness.js"):
        script = (STATIC / filename).read_text(encoding="utf-8")
        before = f"<script>window.HEALTHMATE_RECORDED={data};</script>\n" if filename == "locale.js" else ""
        html = html.replace(f'<script src="/assets/{filename}"></script>', before + f"<script>{script}</script>")
    destination.write_text(html, encoding="utf-8")
    print(f"Recorded {len(samples)} API responses for {len(people)} participants.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    capture_preview(args.url, args.destination)
