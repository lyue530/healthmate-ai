"""Download the subset of PMData (https://osf.io/vx4bk/) that HealthMate AI uses.

PMData is published on OSF under CC BY-NC 4.0. The full release is several GB,
mostly per-second heart-rate and per-minute calorie/distance streams that this
project does not use. This script walks the OSF storage tree through the public
API and fetches only the files listed in WANTED, mirroring the original folder
layout under data/raw/pmdata/.

Usage:
    python scripts/download_pmdata.py [--out data/raw]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

ROOT = "https://api.osf.io/v2/nodes/vx4bk/files/osfstorage/"

WANTED = {
    "pmsys": {"wellness.csv", "srpe.csv", "injury.csv"},
    "fitbit": {
        "resting_heart_rate.json",
        "sleep.json",
        "sleep_score.csv",
        "steps.json",
        "time_in_heart_rate_zones.json",
        "very_active_minutes.json",
        "moderately_active_minutes.json",
        "lightly_active_minutes.json",
        "sedentary_minutes.json",
    },
}


def _get(url: str) -> dict:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:  # transient OSF errors are common
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def _children(url: str):
    while url:
        page = _get(url)
        yield from page["data"]
        url = page["links"].get("next")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    out = Path(args.out)

    root = {c["attributes"]["name"]: c for c in _children(ROOT)}
    pm = root["pmdata"]
    for p in _children(pm["relationships"]["files"]["links"]["related"]["href"]):
        name = p["attributes"]["name"]
        if p["attributes"]["kind"] == "file":
            if name == "participant-overview.xlsx":
                _download(p["links"]["download"], out / "pmdata" / name)
            continue
        for sub in _children(p["relationships"]["files"]["links"]["related"]["href"]):
            sname = sub["attributes"]["name"]
            if sname not in WANTED:
                continue
            for f in _children(sub["relationships"]["files"]["links"]["related"]["href"]):
                fname = f["attributes"]["name"]
                if fname in WANTED[sname]:
                    dest = out / "pmdata" / name / sname / fname
                    if dest.exists() and dest.stat().st_size == f["attributes"]["size"]:
                        continue
                    print(f"{name}/{sname}/{fname} ({f['attributes']['size'] / 1e6:.1f} MB)")
                    _download(f["links"]["download"], dest)


if __name__ == "__main__":
    main()
