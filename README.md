# Chicago 311 SLA Risk Platform

**Plain-English version:** Every day, Chicago residents file thousands of 311
requests — potholes, rodent complaints, street lights out, tree debris. Some
get fixed in a day; others sit for weeks. By the time a request is obviously
stuck, it has already breached any reasonable service promise. This project
predicts, **at the moment a request arrives**, whether it will still be open
after 7 days — so an operations manager can expedite the riskiest requests
first instead of working the queue first-in-first-out.

## The decision it informs

Crew capacity is finite. If a department can only expedite, say, 20% of
incoming requests, which 20%? On the future test period (Jul–Oct 2026),
expediting the model's riskiest 20% would have caught **47.9% of all eventual
7-day breaches** (73.9% of flagged requests did breach) — 2.39× better than
flagging at random, and better than the logistic baseline's 41.2%.

## Headline measured results

- **587,232** completed field-service requests analysed (Jan 2025 – Oct 2026,
  10 request types); overall 21.5% closed after 7 days; median resolution
  1.25 days, p90 15.9 days.
- Time-based evaluation: train on requests created before 2026-07-01
  (472,308), test on the future Jul–Oct 2026 (114,924). No random split —
  the model is judged the way it would actually be used.
- **LightGBM: ROC-AUC 0.875, PR-AUC 0.729, Brier 0.135** (after Platt
  recalibration) vs **logistic baseline: ROC-AUC 0.803, PR-AUC 0.576,
  Brier 0.170**.
- Capacity table (test): riskiest 5% → 13.8% of breaches caught at 85.0%
  precision; 10% → 26.8%; 20% → 47.9%; 30% → 66.9%.

## What the analytics found

- **The queue is not one queue.** Breach rates by type range from 0.3%
  (graffiti removal, median 0.65 days) to 55.8% (tree debris, median 8.8
  days) and 51.6% (potholes, p90 90 days). A single citywide SLA number hides
  everything that matters.
- **A regime shift happened mid-2026.** Volume spiked to 54,394 requests in
  June 2026 and the breach rate jumped from 19.2% (train) to 30.9% (test).
  Rodent baiting went from 19.0% breaching in training to **80.0%** in the
  test period (+61 points); potholes 48.1% → 77.0%. The model still ranks
  well (ROC-AUC 0.875) but its raw probabilities under-predict in the new
  regime — which is why recalibration and drift monitoring are built in,
  not bolted on (see `reports/model_card.md`).
- **Backlog pressure matters.** After request type (51.5% of split gain),
  prior-28-day citywide volume for the type is the next strongest signal
  (18.7%), ahead of ward, channel, and location. Surges predict breaches.
- **Equity check:** across 50 wards, the share flagged in the riskiest 20%
  correlates 0.74 with the ward's actual breach rate — flagging follows
  measured risk, but flag rates range 2.3%–41.8% by ward, so any deployment
  should audit outcomes by ward, not just accuracy overall.

![Monthly volume and breach rate](reports/figures/monthly_volume_breach.svg)
![Breach rate by type](reports/figures/breach_by_type.svg)
![Capacity-constrained triage](reports/figures/capacity_lift.svg)
![Calibration](reports/figures/calibration.svg)

## How it works

```
Chicago Data Portal (Socrata API, dataset v6vf-nfxy)
        │  reproducible query in src/sla_risk/pipeline.py
        ▼
Clean + label: breach = closed > 7 days after creation
        ▼
Intake-only features (no leakage):
  type / department / channel / ward / community area / ZIP
  hour, weekday, month, coarse location grid
  backlog pressure: prior 7d / 28d volume (strictly earlier days),
  ward-level volume, surge ratio
        ▼
Logistic baseline  vs  LightGBM (native categoricals, early stopping
on May–Jun 2026 validation)  →  Platt recalibration on validation
        ▼
FastAPI /score (probability + triage band + plain-English reasons)
Streamlit dashboard (analytics, capacity table, ward audit, queue)
```

Triage bands: `expedite` ≥ 0.60, `watch` ≥ 0.35, else `standard`.

## Data

- Source: City of Chicago Data Portal, *311 Service Requests*
  (dataset `v6vf-nfxy`), via the Socrata API. Public open data; no personal
  data used (street addresses are not downloaded; location is a coarse
  ~1 km grid). Raw extract is not committed — the pipeline re-downloads it
  with the exact query, so results are reproducible.
- Cohort: 10 field-service request types (graffiti, rodent, tree emergency,
  pothole, street light, tree debris, traffic signal, water in basement,
  water on street, alley light), completed, non-duplicate, created
  2025-01-01 to 2026-10-31. Information-only calls and aircraft-noise
  complaints are excluded — they are not dispatch decisions.
- Refresh: re-run the pipeline; it re-queries the portal. In production this
  should retrain monthly, because the drift analysis shows the process
  itself changes.

## Run it

```bash
pip install -e ".[dev,dashboard]"
python -m sla_risk.pipeline          # download, train, evaluate, charts
pytest -q                            # 4 tests
uvicorn sla_risk.api:app --port 8000 # POST /score, GET /health, /types
streamlit run app/streamlit_app.py   # dashboard
docker build -t sla-risk . && docker run -p 8000:8000 sla-risk
```

Example score request:

```bash
curl -X POST localhost:8000/score -H 'Content-Type: application/json' -d '{
  "sr_type": "Pothole in Street Complaint", "ward": "38", "month": 8,
  "type_volume_prior_7d": 600, "type_volume_prior_28d": 1800}'
```

## Limitations (honest ones)

- **Completed-only cohort:** requests still open at download time are
  excluded, which understates breach rates for the most recent weeks
  (right-censoring). A production version should model open requests with
  survival methods instead of dropping them.
- **7 days is a chosen SLA, not the city's official target** for each type;
  some types legitimately take longer. Per-type SLAs would be the next step.
- **Closure ≠ resolution quality.** `closed_date` can reflect administrative
  close-outs; the label measures time-to-close, not resident satisfaction.
- **Drift is real:** rodent/pothole behaviour changed sharply in 2026. The
  shipped model is the holdout-evaluated one; probabilities for shifted
  types will lag until retraining. Monthly retrain + drift alerts are
  required, not optional.
- Backlog features are computed from the completed cohort, a proxy for true
  open-queue depth, which the public dataset does not directly provide.

## Next steps

Per-type SLA targets; survival analysis for open requests; crew-capacity
optimisation that assigns flagged requests to wards/departments under a
daily budget; drift dashboard with automatic recalibration triggers.

## Tech stack

Python, pandas, scikit-learn (logistic baseline, Platt calibration),
LightGBM, FastAPI + Pydantic, Streamlit, matplotlib, Docker, pytest,
GitHub Actions (template in `docs/ci.yml.template`).
