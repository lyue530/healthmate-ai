# HealthMate AI Dashboard

This project bundles the responsive dashboard, the existing FastAPI service, the processed PMData tables, and 68 fitted models. The models were rebuilt from the project’s tracked features using the versions in `requirements-dashboard.txt`.

## Run the complete dashboard locally

Use Python 3.13 for the bundled models. From the folder containing this file:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
HEALTHMATE_LLM=off python -m uvicorn healthmate.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`. The initial dependency installation uses the internet, and the service runs locally afterward. LightGBM may require the OpenMP runtime (`libomp` on macOS or `libgomp1` on Debian/Ubuntu).

Template mode runs the actual forecasts, evidence packs, fact checker and rules-based chat without downloading the language model. It shows evidence wording when producing a pre-visit reading. To enable the offline language model and its additional chat checks after the model weights have been installed, follow the original project's Docker or local model setup in [README.md](README.md).

## Development

- The dashboard lives in `healthmate/static/index.html` and is served by the existing FastAPI root route.
- `GET /participants` includes each participant’s available forecast dates. The selected date drives the cards, trend lines, and evidence.
- `POST /brief` feeds the daily, weekly, and pre-visit panels. `POST /chat` includes the evidence referenced by that reply so the UI can open the exact source.
- Tested on the tracked PMData data in template mode. The 17 backend tests passed. The API audit sampled three forecastable dates for each of the 16 participants and compared forecasts, recorded self-reports, evidence, and citations.

The separately supplied standalone HTML preview includes recorded API responses for three study participants across two dates each. You can open that file directly in a browser with no installation. Free-form question answering is available in the FastAPI version. The standalone preview supports the two example questions and the unavailable-HRV example.

Based on the [HealthMate AI team repository](https://github.com/ym3137/healthmate-ai). The processed tables derive from [PMData](https://osf.io/vx4bk/) under the CC BY-NC 4.0 license.

## Dashboard pages and localization

Overview uses four morning forecasts, actual reports, personal baselines, a daily summary, wearable readings, and the largest signed model contributions. Trends shows calendar-aligned sleep, activity, heart rate, training load, and self-reports with 7-, 14-, and 28-day windows. The archive contains nightly sleep totals and efficiency, so Trends uses aggregate measurements.

Health Insights provides daily, weekly, and pre-visit readings with check results. Evidence Library filters and searches the exact source facts. Health Assistant keeps per-participant/day conversation history for the current browser session and opens citations from the specific reply. In template mode, the pre-visit panel is labeled as evidence for a visit.

English, Simplified Chinese and Spanish localize the interface. Language persists in browser storage. The original English evidence, replies and backend safety messages are displayed as returned. Suggested questions are submitted in English.

To rebuild the downloadable HTML from the local server after starting it in template mode:

```bash
python scripts/build_dashboard_preview.py HealthMate_Dashboard_Preview.html
```

The first Docker build trains the forecast models from the tracked PMData feature table and downloads the language model. The built image serves the local dashboard and API with both models available offline.
