import pandas as pd
from fastapi.testclient import TestClient

from sla_risk.api import app
from sla_risk.features import add_features, clean, triage_band


def _raw(n_days=40):
    rows = []
    for i in range(n_days):
        created = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i, hours=10)
        rows.append({
            "sr_type": "Pothole in Street Complaint",
            "owner_department": "CDOT - Department of Transportation",
            "origin": "Internet", "created_date": created,
            "closed_date": created + pd.Timedelta(days=3 if i % 2 else 10),
            "ward": "1", "community_area": "1", "zip_code": "60601",
            "latitude": "41.88", "longitude": "-87.63",
        })
    return pd.DataFrame(rows)


def test_clean_labels_breach():
    df = clean(_raw())
    assert set(df["breach_7d"].unique()) == {0, 1}
    assert (df["resolution_days"] >= 0).all()


def test_backlog_uses_only_prior_days():
    df = add_features(clean(_raw()))
    first_day = df[df["created_date"].dt.date == pd.Timestamp("2026-01-01").date()]
    assert (first_day["type_volume_prior_7d"] == 0).all()  # no same-day leakage
    later = df[df["created_date"] >= "2026-01-20"]
    assert (later["type_volume_prior_7d"] == 7).all()  # one per day, prior 7 days


def test_triage_bands():
    assert triage_band(0.9) == "expedite"
    assert triage_band(0.5) == "watch"
    assert triage_band(0.1) == "standard"


def test_api_score_contract():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    resp = client.post("/score", json={
        "sr_type": "Pothole in Street Complaint", "ward": "1",
        "type_volume_prior_7d": 900, "type_volume_prior_28d": 2000,
    })
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["breach_probability_7d"] <= 1.0
    assert body["triage_band"] in {"expedite", "watch", "standard"}
    assert body["reasons"]
