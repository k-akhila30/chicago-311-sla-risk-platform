"""FastAPI scoring service: POST /score a new 311 request at intake."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .features import triage_band

ROOT = Path(__file__).resolve().parents[2]
_schema = json.loads((ROOT / "models" / "feature_schema.json").read_text())
_booster = lgb.Booster(model_file=str(ROOT / "models" / "sla_risk_lightgbm.txt"))

app = FastAPI(title="Chicago 311 SLA Risk", version="0.1.0")


class ScoreRequest(BaseModel):
    sr_type: str = Field(examples=["Pothole in Street Complaint"])
    owner_department: str = "CDOT - Department of Transportation"
    origin: str = "Internet"
    ward: str = "unknown"
    community_area: str = "unknown"
    zip_code: str = "unknown"
    created_hour: int = Field(default=10, ge=0, le=23)
    day_of_week: int = Field(default=2, ge=0, le=6)
    month: int = Field(default=7, ge=1, le=12)
    latitude: float | None = None
    longitude: float | None = None
    type_volume_prior_7d: float = 0
    type_volume_prior_28d: float = 0
    ward_type_volume_prior_7d: float = 0
    ward_volume_prior_7d: float = 0


class ScoreResponse(BaseModel):
    breach_probability_7d: float
    triage_band: str
    reasons: list[str]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "sla_days": _schema["sla_days"]}


@app.get("/types")
def types() -> dict:
    return {"service_types": sorted(_schema["type_breach_rate_train"].keys())}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest) -> ScoreResponse:
    row = {
        "sr_type": req.sr_type, "owner_department": req.owner_department,
        "origin": req.origin, "ward": req.ward,
        "community_area": req.community_area, "zip_code": req.zip_code,
        "created_hour": req.created_hour, "day_of_week": req.day_of_week,
        "month": req.month, "is_weekend": int(req.day_of_week >= 5),
        "is_business_hours": int(8 <= req.created_hour <= 16),
        "lat_grid": float(round(req.latitude * 100)) if req.latitude else float("nan"),
        "lon_grid": float(round(req.longitude * 100)) if req.longitude else float("nan"),
        "type_volume_prior_7d": req.type_volume_prior_7d,
        "type_volume_prior_28d": req.type_volume_prior_28d,
        "ward_type_volume_prior_7d": req.ward_type_volume_prior_7d,
        "ward_volume_prior_7d": req.ward_volume_prior_7d,
        "backlog_ratio_7d_vs_28d": (req.type_volume_prior_7d / 7)
        / ((req.type_volume_prior_28d / 28) + 1),
    }
    frame = pd.DataFrame([row])[_schema["features"]]
    for col in _schema["categorical"]:
        frame[col] = pd.Categorical(frame[col].astype(str),
                                    categories=_schema["categories"][col])
    raw = float(_booster.predict(frame)[0])
    # Platt recalibration fitted on the May-Jun 2026 validation window.
    import math
    clipped = min(max(raw, 1e-6), 1 - 1e-6)
    logit = math.log(clipped / (1 - clipped))
    a, b = _schema["platt"]["a"], _schema["platt"]["b"]
    prob = 1 / (1 + math.exp(-(a * logit + b)))

    reasons: list[str] = []
    base = _schema["type_breach_rate_train"].get(req.sr_type)
    if base is not None:
        reasons.append(f"{req.sr_type} historically breached 7 days {base:.0%} of the time in training data")
    median_backlog = _schema["backlog_prior_7d_median_by_type"].get(req.sr_type)
    if median_backlog and req.type_volume_prior_7d > 1.5 * median_backlog:
        reasons.append("Citywide volume for this type in the prior 7 days is >1.5x its typical week (surge)")
    if req.day_of_week >= 5:
        reasons.append("Created on a weekend, when field crews are thinner")
    if not reasons:
        reasons.append("No single dominant risk driver; score reflects the combined intake profile")
    return ScoreResponse(breach_probability_7d=round(prob, 4),
                         triage_band=triage_band(prob), reasons=reasons)
