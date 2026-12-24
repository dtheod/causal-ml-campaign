"""Streamlit dashboard shell (five pages)."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Discount uplift engine", layout="wide")

PAGES = [
    "Experiment overview",
    "Model comparison",
    "Who responds",
    "Policy simulator",
    "Try the endpoint",
]

page = st.sidebar.radio("Pages", PAGES)
st.title("Discount uplift engine")
st.caption("Synthetic Pareanight lapsed-host winback · not live Pareanight facts")

if page == "Experiment overview":
    st.header("Experiment overview")
    st.write(
        "Arm sizes, balance checks, and average effects on 30-day return, "
        "90-day revenue and day-90 retention will render from BigQuery `results`."
    )
elif page == "Model comparison":
    st.header("Model comparison")
    st.write("Qini / gain curves, AUUC table, and champion rationale.")
elif page == "Who responds":
    st.header("Who responds")
    st.write("Uplift by lapse reason, lapse type, days since lapse, group size, platform, channel.")
elif page == "Policy simulator":
    st.header("Policy simulator")
    cost = st.slider("Sending cost (EUR)", 0.0, 2.0, 0.05, 0.01)
    floor = st.slider("Revenue floor (EUR)", 0.0, 5.0, 0.0, 0.05)
    st.write({"sending_cost_eur": cost, "revenue_floor_eur": floor})
    st.info("Live recomputation against scored test results lands after day 4.")
else:
    st.header("Try the endpoint")
    endpoint = st.text_input("API URL", "http://localhost:8080/offer")
    st.write("Form posts customer features to `/offer` and shows the decision.")
    st.code(endpoint)
