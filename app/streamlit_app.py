"""Streamlit dashboard: breach analytics + triage queue + what-if scorer.

Run: streamlit run app/streamlit_app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

st.set_page_config(page_title="Chicago 311 SLA Risk", layout="wide")
st.title("Chicago 311 SLA Risk — triage before requests age")
st.caption("Which field-service requests will still be open after 7 days, "
           "predicted at intake so crews can expedite the riskiest first.")

monthly = pd.read_csv(PROC / "monthly_summary.csv")
by_type = pd.read_csv(PROC / "breach_by_type.csv")
capacity = pd.read_csv(PROC / "capacity_table.csv")
ward = pd.read_csv(PROC / "ward_equity.csv")
queue = pd.read_csv(PROC / "triage_queue_sample.csv")

c1, c2, c3 = st.columns(3)
c1.metric("Requests analysed", f"{monthly['n'].sum():,}")
c2.metric("Overall 7-day breach rate", f"{(monthly['n']*monthly['breach_rate']).sum()/monthly['n'].sum():.1%}")
c3.metric("Median resolution (latest month)", f"{monthly.iloc[-1]['median_days']:.1f} days")

st.subheader("Volume and breach rate by month")
st.line_chart(monthly.set_index("month")[["breach_rate"]])
st.bar_chart(monthly.set_index("month")[["n"]])

st.subheader("Breach rate by request type")
st.dataframe(by_type, use_container_width=True)

st.subheader("If crews can only expedite the riskiest slice…")
st.dataframe(capacity, use_container_width=True)
st.caption("Read: expediting the riskiest 20% of intake catches far more than "
           "20% of eventual breaches — that gap is the value of triage.")

st.subheader("Ward equity audit (test period)")
st.dataframe(ward.sort_values("breach_rate", ascending=False), use_container_width=True)

st.subheader("Highest-risk queue sample (test period, actual outcome shown)")
st.dataframe(queue.head(50), use_container_width=True)
