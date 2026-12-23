"""End-to-end pipeline: download -> clean -> features -> train -> evaluate -> report.

Run:  python -m sla_risk.pipeline
Outputs land in data/processed/, models/, reports/ (relative to repo root).
Raw data is downloaded to data/raw_311.csv and is NOT committed (see .gitignore);
the Socrata query below fully reproduces it.
"""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import CATEGORICAL, FEATURES, NUMERIC, SERVICE_TYPES, add_features, clean, triage_band

ROOT = Path(__file__).resolve().parents[2]
TEST_START = "2026-07-01"   # time-based split: train on the past, test on the future
CAPACITY_FRACTIONS = [0.05, 0.10, 0.20, 0.30]


def download_raw(path: Path) -> None:
    where = (
        "created_date between '2025-01-01T00:00:00' and '2026-10-31T23:59:59' "
        "AND status='Completed' AND duplicate=false AND sr_type in ("
        + ",".join("'" + t + "'" for t in SERVICE_TYPES) + ")"
    )
    params = {
        "$select": "sr_type,owner_department,origin,created_date,closed_date,"
                   "ward,community_area,zip_code,latitude,longitude",
        "$where": where, "$order": "created_date", "$limit": 700000,
    }
    url = "https://data.cityofchicago.org/resource/v6vf-nfxy.csv?" + urllib.parse.urlencode(params)
    print(f"Downloading Chicago 311 extract -> {path}")
    urllib.request.urlretrieve(url, path)


def metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "precision_at_0.5": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall_at_0.5": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1_at_0.5": round(float(f1_score(y, pred, zero_division=0)), 4),
    }


def capacity_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """If crews can only expedite the riskiest X% of intake, how many breaches do we catch?"""
    order = np.argsort(-p)
    y_sorted = y[order]
    rows = []
    for frac in CAPACITY_FRACTIONS:
        k = int(len(y) * frac)
        caught = int(y_sorted[:k].sum())
        rows.append({
            "capacity_fraction": frac,
            "flagged": k,
            "breaches_caught": caught,
            "breach_recall": round(caught / max(int(y.sum()), 1), 4),
            "precision_in_flagged": round(caught / max(k, 1), 4),
            "lift_vs_random": round((caught / max(int(y.sum()), 1)) / frac, 2),
        })
    return pd.DataFrame(rows)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins)
    out = df.groupby("bin", observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index(drop=True)
    return out.round(4)


def save_charts(df, test, y_test, p_lgb, calib, capacity, importance, ward_equity):
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "font.size": 9})

    monthly = (df.assign(month=df["created_date"].dt.to_period("M").dt.to_timestamp())
               .groupby("month").agg(n=("breach_7d", "size"), breach=("breach_7d", "mean")))
    fig, ax1 = plt.subplots(figsize=(8, 3.2))
    ax1.bar(monthly.index, monthly["n"], width=22, alpha=0.35, label="Requests")
    ax1.set_ylabel("Requests / month")
    ax2 = ax1.twinx()
    ax2.plot(monthly.index, monthly["breach"] * 100, color="crimson", marker="o", ms=3)
    ax2.set_ylabel("% closing after 7 days")
    ax1.set_title("Chicago 311 field-service volume and 7-day breach rate")
    fig.tight_layout(); fig.savefig(fig_dir / "monthly_volume_breach.svg"); plt.close(fig)

    by_type = (df.groupby("sr_type").agg(n=("breach_7d", "size"), breach=("breach_7d", "mean"),
                                         median_days=("resolution_days", "median"))
               .sort_values("breach"))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(by_type.index, by_type["breach"] * 100)
    ax.set_xlabel("% closing after 7 days")
    ax.set_title("Breach rate by request type (the queue is not one queue)")
    fig.tight_layout(); fig.savefig(fig_dir / "breach_by_type.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
    ax.plot(calib["predicted"], calib["observed"], marker="o", label="LightGBM")
    ax.set_xlabel("Predicted breach probability"); ax.set_ylabel("Observed breach rate")
    ax.set_title("Calibration on future test period"); ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "calibration.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(capacity["capacity_fraction"] * 100, capacity["breach_recall"] * 100, marker="o")
    ax.plot([0, 30], [0, 30], "--", color="grey", label="Random flagging")
    ax.set_xlabel("% of intake expedited"); ax.set_ylabel("% of breaches caught")
    ax.set_title("Capacity-constrained triage: breaches caught vs crew capacity"); ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "capacity_lift.svg"); plt.close(fig)

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(top["feature"], top["importance_gain_share"] * 100)
    ax.set_xlabel("% of total split gain")
    ax.set_title("LightGBM feature importance (gain share)")
    fig.tight_layout(); fig.savefig(fig_dir / "feature_importance.svg"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.scatter(ward_equity["breach_rate"] * 100, ward_equity["flag_rate_top20"] * 100, s=28)
    for _, r in ward_equity.iterrows():
        ax.annotate(str(r["ward"]), (r["breach_rate"] * 100, r["flag_rate_top20"] * 100), fontsize=6)
    ax.set_xlabel("Ward breach rate % (test)")
    ax.set_ylabel("Ward share flagged in riskiest 20%")
    ax.set_title("Equity check: flagging follows breach risk by ward")
    fig.tight_layout(); fig.savefig(fig_dir / "ward_equity.svg"); plt.close(fig)


def main() -> None:
    raw_path = ROOT / "data" / "raw_311.csv"
    if not raw_path.exists():
        download_raw(raw_path)
    raw = pd.read_csv(raw_path, dtype=str, low_memory=False)
    print(f"Raw rows: {len(raw):,}")
    df = add_features(clean(raw))
    print(f"Clean rows: {len(df):,}  breach rate: {df['breach_7d'].mean():.3f}")

    train = df[df["created_date"] < TEST_START].copy()
    test = df[df["created_date"] >= TEST_START].copy()
    print(f"Train {len(train):,} (<{TEST_START})  Test {len(test):,} (>={TEST_START})")

    # ---- Baseline: logistic regression on one-hot categoricals + scaled numerics
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200), CATEGORICAL),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIC),
    ])
    baseline = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, C=0.5))])
    baseline.fit(train[FEATURES], train["breach_7d"])
    p_base = baseline.predict_proba(test[FEATURES])[:, 1]

    # ---- Advanced: LightGBM with native categoricals, early stopping on a
    # validation slice taken from the *end* of train (never from test).
    cat_maps: dict[str, list[str]] = {}
    def encode(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[FEATURES].copy()
        for col in CATEGORICAL:
            out[col] = out[col].astype(str)
            if col not in cat_maps:
                cat_maps[col] = sorted(out[col].unique().tolist())
            out[col] = pd.Categorical(out[col], categories=cat_maps[col])
        return out

    X_train_full = encode(train)
    val_mask = train["created_date"] >= "2026-05-01"
    X_tr, y_tr = X_train_full[~val_mask.values], train.loc[~val_mask, "breach_7d"]
    X_val, y_val = X_train_full[val_mask.values], train.loc[val_mask, "breach_7d"]
    X_test = encode(test)

    model = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.05, num_leaves=63,
        min_child_samples=80, subsample=0.85, subsample_freq=1,
        colsample_bytree=0.85, reg_lambda=1.0, random_state=42, n_jobs=4, verbose=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(80, verbose=False)])
    print(f"LightGBM best iteration: {model.best_iteration_}")
    p_lgb_raw = model.predict_proba(X_test)[:, 1]

    # Platt recalibration fitted ONLY on the May-Jun 2026 validation window
    # (the most recent slice of train). Ranking is unchanged; the reported
    # probability becomes trustworthy under the regime shift seen in test.
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    p_val = model.predict_proba(X_val)[:, 1]
    platt = LogisticRegression(max_iter=1000)
    platt.fit(_logit(p_val), y_val)
    platt_a, platt_b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    p_lgb = platt.predict_proba(_logit(p_lgb_raw))[:, 1]
    print(f"Platt recalibration: a={platt_a:.3f} b={platt_b:.3f}")

    y_test = test["breach_7d"].to_numpy()
    results = {
        "cohort": {
            "rows_clean": int(len(df)), "train_rows": int(len(train)),
            "test_rows": int(len(test)), "test_start": TEST_START,
            "created_min": str(df["created_date"].min().date()),
            "created_max": str(df["created_date"].max().date()),
            "breach_rate_overall": round(float(df["breach_7d"].mean()), 4),
            "breach_rate_train": round(float(train["breach_7d"].mean()), 4),
            "breach_rate_test": round(float(test["breach_7d"].mean()), 4),
            "median_resolution_days": round(float(df["resolution_days"].median()), 2),
            "p90_resolution_days": round(float(df["resolution_days"].quantile(0.9)), 2),
        },
        "baseline_logistic": metrics(y_test, p_base),
        "lightgbm_uncalibrated": metrics(y_test, p_lgb_raw),
        "lightgbm": metrics(y_test, p_lgb),
        "platt_calibration": {"a": round(platt_a, 4), "b": round(platt_b, 4),
                              "fitted_on": "validation 2026-05-01 to 2026-06-30"},
        "lightgbm_best_iteration": int(model.best_iteration_ or 0),
    }

    capacity = capacity_table(y_test, p_lgb)
    capacity_base = capacity_table(y_test, p_base)
    calib = calibration_table(y_test, p_lgb)
    results["capacity_lightgbm"] = capacity.to_dict("records")
    results["capacity_baseline"] = capacity_base.to_dict("records")
    results["calibration_max_abs_gap"] = round(
        float((calib["predicted"] - calib["observed"]).abs().max()), 4)

    # ---- Error analysis by type (test period)
    test_scored = test.assign(score=p_lgb, band=[triage_band(p) for p in p_lgb])
    by_type_test = (test_scored.groupby("sr_type")
                    .agg(n=("breach_7d", "size"), breach_rate=("breach_7d", "mean"),
                         mean_score=("score", "mean"),
                         median_days=("resolution_days", "median"))
                    .sort_values("breach_rate", ascending=False).round(4))

    # ---- Ward equity audit at a 20%-capacity flagging rule
    cutoff = np.quantile(p_lgb, 0.80)
    test_scored["flagged_top20"] = (test_scored["score"] >= cutoff).astype(int)
    ward = (test_scored[test_scored["ward"] != "unknown"].groupby("ward")
            .agg(n=("breach_7d", "size"), breach_rate=("breach_7d", "mean"),
                 flag_rate_top20=("flagged_top20", "mean"),
                 median_days=("resolution_days", "median"))
            .reset_index())
    ward = ward[ward["n"] >= 200].round(4)
    results["ward_equity"] = {
        "wards_audited": int(len(ward)),
        "flag_rate_min": float(ward["flag_rate_top20"].min()),
        "flag_rate_max": float(ward["flag_rate_top20"].max()),
        "corr_breach_vs_flag_rate": round(
            float(ward["breach_rate"].corr(ward["flag_rate_top20"])), 4),
    }

    gain = model.booster_.feature_importance(importance_type="gain").astype(float)
    importance = (pd.DataFrame({"feature": FEATURES, "gain": gain})
                  .assign(importance_gain_share=lambda d: d["gain"] / d["gain"].sum())
                  .sort_values("gain", ascending=False).round(4))

    # ---- Persist artifacts
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(ROOT / "models" / "sla_risk_lightgbm.txt"),
                               num_iteration=model.best_iteration_)
    schema = {
        "features": FEATURES, "categorical": CATEGORICAL, "numeric": NUMERIC,
        "categories": cat_maps, "sla_days": 7,
        "type_breach_rate_train": train.groupby("sr_type")["breach_7d"].mean().round(4).to_dict(),
        "backlog_prior_7d_median_by_type": train.groupby("sr_type")["type_volume_prior_7d"].median().to_dict(),
        "test_score_quantiles": {str(q): round(float(np.quantile(p_lgb, q)), 4)
                                 for q in [0.5, 0.8, 0.9, 0.95]},
        "platt": {"a": platt_a, "b": platt_b},
    }
    (ROOT / "models" / "feature_schema.json").write_text(json.dumps(schema, indent=2))
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(results, indent=2))

    by_type_all = (df.groupby(["sr_type", "owner_department"])
                   .agg(n=("breach_7d", "size"), breach_rate=("breach_7d", "mean"),
                        median_days=("resolution_days", "median"),
                        p90_days=("resolution_days", lambda s: s.quantile(0.9)))
                   .reset_index().sort_values("breach_rate", ascending=False).round(3))
    by_type_all.to_csv(ROOT / "data" / "processed" / "breach_by_type.csv", index=False)
    by_type_test.to_csv(ROOT / "data" / "processed" / "test_by_type.csv")
    capacity.to_csv(ROOT / "data" / "processed" / "capacity_table.csv", index=False)
    calib.to_csv(ROOT / "data" / "processed" / "calibration.csv", index=False)
    importance.to_csv(ROOT / "data" / "processed" / "feature_importance.csv", index=False)
    ward.to_csv(ROOT / "data" / "processed" / "ward_equity.csv", index=False)
    pd.DataFrame([{"model": "logistic_baseline", **results["baseline_logistic"]},
                  {"model": "lightgbm", **results["lightgbm"]}]).to_csv(
        ROOT / "data" / "processed" / "model_metrics.csv", index=False)
    monthly = (df.assign(month=df["created_date"].dt.strftime("%Y-%m"))
               .groupby("month").agg(n=("breach_7d", "size"), breach_rate=("breach_7d", "mean"),
                                     median_days=("resolution_days", "median"))
               .reset_index().round(4))
    monthly.to_csv(ROOT / "data" / "processed" / "monthly_summary.csv", index=False)
    # Drift audit: breach rate by type, train vs future test period.
    drift = pd.DataFrame({
        "train_breach_rate": train.groupby("sr_type")["breach_7d"].mean(),
        "test_breach_rate": test.groupby("sr_type")["breach_7d"].mean(),
        "train_n": train.groupby("sr_type").size(),
        "test_n": test.groupby("sr_type").size(),
    })
    drift["change_pp"] = (drift["test_breach_rate"] - drift["train_breach_rate"]) * 100
    drift.sort_values("change_pp", ascending=False).round(4).to_csv(
        ROOT / "data" / "processed" / "drift_by_type.csv")
    sample = test_scored.sort_values("score", ascending=False).head(200)[
        ["created_date", "sr_type", "owner_department", "ward", "origin",
         "score", "band", "breach_7d", "resolution_days"]]
    sample.to_csv(ROOT / "data" / "processed" / "triage_queue_sample.csv", index=False)

    save_charts(df, test, y_test, p_lgb, calib, capacity, importance, ward)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
