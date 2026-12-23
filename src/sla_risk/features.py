"""Intake-only feature engineering.

Every feature here is knowable at the moment a request is created:
request type/department/channel, ward/community area/ZIP, time of
creation, coarse location grid, and *prior* request volume (backlog
pressure) computed from strictly earlier days. Nothing derived from
closed_date or status is used as a feature, so there is no label leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["sr_type", "owner_department", "origin", "ward", "community_area", "zip_code"]
NUMERIC = [
    "created_hour", "day_of_week", "month", "is_weekend", "is_business_hours",
    "lat_grid", "lon_grid",
    "type_volume_prior_7d", "type_volume_prior_28d",
    "ward_type_volume_prior_7d", "ward_volume_prior_7d",
    "backlog_ratio_7d_vs_28d",
]
FEATURES = CATEGORICAL + NUMERIC

SERVICE_TYPES = [
    "Graffiti Removal Request",
    "Rodent Baiting/Rat Complaint",
    "Tree Emergency",
    "Pothole in Street Complaint",
    "Street Light Out Complaint",
    "Tree Debris Clean-Up Request",
    "Traffic Signal Out Complaint",
    "Water in Basement Complaint",
    "Water On Street Complaint",
    "Alley Light Out Complaint",
]

SLA_DAYS = 7


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
    df["closed_date"] = pd.to_datetime(df["closed_date"], errors="coerce")
    df = df.dropna(subset=["created_date", "closed_date", "sr_type"])
    df = df[df["sr_type"].isin(SERVICE_TYPES)]
    df["resolution_days"] = (df["closed_date"] - df["created_date"]).dt.total_seconds() / 86400
    # Drop impossible / administrative closures: negative durations are data
    # errors; >365 days are almost always bulk administrative close-outs.
    df = df[(df["resolution_days"] >= 0) & (df["resolution_days"] <= 365)]
    df["breach_7d"] = (df["resolution_days"] > SLA_DAYS).astype(int)
    for col in ["ward", "community_area", "zip_code"]:
        df[col] = df[col].astype("string").fillna("unknown").str.replace(r"\.0$", "", regex=True)
    df["origin"] = df["origin"].fillna("unknown").astype(str)
    df["owner_department"] = df["owner_department"].fillna("unknown").astype(str)
    df = df.sort_values("created_date").reset_index(drop=True)
    return df


def _prior_volume(df: pd.DataFrame, keys: list[str], window: int, name: str) -> pd.DataFrame:
    """Count of requests in the `window` days strictly before each date, per key."""
    daily = (
        df.assign(date=df["created_date"].dt.normalize())
        .groupby(keys + ["date"]).size().rename("n").reset_index()
    )
    # Reindex to a full date range per key so rolling windows are calendar-true.
    frames = []
    all_dates = pd.date_range(df["created_date"].dt.normalize().min(),
                              df["created_date"].dt.normalize().max(), freq="D")
    for key_vals, grp in daily.groupby(keys, dropna=False):
        s = grp.set_index("date")["n"].reindex(all_dates, fill_value=0)
        prior = s.shift(1).rolling(window, min_periods=1).sum().fillna(0)
        out = pd.DataFrame({"date": all_dates, name: prior.values})
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        for k, v in zip(keys, key_vals):
            out[k] = v
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = df["created_date"].dt.normalize()
    df["created_hour"] = df["created_date"].dt.hour
    df["day_of_week"] = df["created_date"].dt.dayofweek
    df["month"] = df["created_date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_business_hours"] = df["created_hour"].between(8, 16).astype(int)
    df["lat_grid"] = (pd.to_numeric(df["latitude"], errors="coerce") * 100).round()
    df["lon_grid"] = (pd.to_numeric(df["longitude"], errors="coerce") * 100).round()

    df = df.merge(_prior_volume(df, ["sr_type"], 7, "type_volume_prior_7d"),
                  on=["sr_type", "date"], how="left")
    df = df.merge(_prior_volume(df, ["sr_type"], 28, "type_volume_prior_28d"),
                  on=["sr_type", "date"], how="left")
    df = df.merge(_prior_volume(df, ["ward", "sr_type"], 7, "ward_type_volume_prior_7d"),
                  on=["ward", "sr_type", "date"], how="left")
    df = df.merge(_prior_volume(df, ["ward"], 7, "ward_volume_prior_7d"),
                  on=["ward", "date"], how="left")
    for col in ["type_volume_prior_7d", "type_volume_prior_28d",
                "ward_type_volume_prior_7d", "ward_volume_prior_7d"]:
        df[col] = df[col].fillna(0)
    # Surge signal: this week's pace vs the 28-day daily average pace.
    df["backlog_ratio_7d_vs_28d"] = (
        (df["type_volume_prior_7d"] / 7) / ((df["type_volume_prior_28d"] / 28) + 1)
    )
    return df


def triage_band(probability: float) -> str:
    """Operational bands: expedite / watch / standard queue."""
    if probability >= 0.60:
        return "expedite"
    if probability >= 0.35:
        return "watch"
    return "standard"
