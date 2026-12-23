# Model card — 311 SLA breach risk (7-day)

## Intended use
Rank newly created Chicago 311 field-service requests by probability of
closing more than 7 days after creation, to prioritise expediting under
limited crew capacity. Not intended for resident-facing promises or for
judging individual employees/wards without the equity audit.

## Training / evaluation
- Train: created 2025-01-01 to 2026-06-30 (472,308 requests, breach 19.2%).
- Validation (early stopping + Platt recalibration): 2026-05-01 to 2026-06-30.
- Test (future, untouched during fitting): 2026-07-01 to 2026-10-31
  (114,924 requests, breach 30.9%).
- Features are intake-only; backlog features use strictly prior days
  (unit-tested: first-day volume = 0, no same-day leakage).

## Measured performance (test)
| Model | ROC-AUC | PR-AUC | Brier | Precision@0.5 | Recall@0.5 | F1@0.5 |
|---|---|---|---|---|---|---|
| Logistic baseline | 0.803 | 0.576 | 0.170 | 0.647 | 0.386 | 0.484 |
| LightGBM raw | 0.875 | 0.729 | 0.150 | 0.759 | 0.430 | 0.549 |
| LightGBM + Platt | 0.875 | 0.729 | 0.135 | 0.726 | 0.557 | 0.630 |

Capacity: flagging the riskiest 20% catches 47.9% of breaches at 73.9%
precision (baseline: 41.2% at 63.6%).

## Calibration & drift — the main failure mode
The process shifted in mid-2026 (June volume spike; rodent breach
19.0% → 80.0%, potholes 48.1% → 77.0% train→test). Raw LightGBM
probabilities systematically under-predicted in the test regime.
Platt recalibration fitted only on May–Jun validation improved Brier
0.150 → 0.135 and F1@0.5 0.549 → 0.630 with ranking unchanged.
Residual miscalibration remains at the low end (predicted ~7% vs observed
~0% in the safest deciles, dominated by graffiti requests that almost
never breach) — acceptable for triage ranking, not for quoting exact
probabilities to residents.

Mitigation in production: monthly retraining, per-type drift monitoring
(`data/processed/drift_by_type.csv`), recalibration trigger when observed
vs predicted breach diverges by >5 points over a rolling 28 days.

## Equity audit
50 wards with ≥200 test requests. Flag rate (riskiest 20%) ranges
2.3%–41.8% and correlates 0.74 with ward breach rate. Because ward is a
feature, deployment must monitor whether expediting actually equalises
resolution times or merely follows historical under-service; the audit
table is regenerated every pipeline run (`ward_equity.csv`).

## Limitations
Completed-only cohort (right-censoring understates recent breaches);
7-day SLA is an analytical choice, not an official per-type target;
closure time ≠ resolution quality; backlog features proxy open-queue
depth from completed-cohort volume.
