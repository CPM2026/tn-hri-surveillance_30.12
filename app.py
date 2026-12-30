import json
import os
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="TN Heat-Related Illness EBS", layout="wide")
st.title("🌡️ Tamil Nadu Heat-Related Illness (HRI) Event-Based Surveillance")
st.caption("Aligned with NCDC/NPCCHH 2026 Guidelines, TNGCC 2026 UHI Hotspots & WHO Mass Gathering Risk Tiers (Zero-API-Key Edition)")

def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []

events = load_json("data/tn_hri_events.json")
weather = load_json("data/tn_weather.json")

df_events = pd.DataFrame(events)
df_weather = pd.DataFrame(weather)

col1, col2, col3, col4, col5 = st.columns(5)
deaths = df_events[df_events["incident_category"] == "Suspected Heatstroke Death"]["count"].sum() if not df_events.empty else 0
cases = df_events[df_events["incident_category"] == "Suspected Heatstroke / HRI Case"]["count"].sum() if not df_events.empty else 0
uhi_hits = len(df_events[df_events["uhi_hotspot_ward"] != "None"]) if not df_events.empty and "uhi_hotspot_ward" in df_events else 0
hot_districts = len(df_weather[df_weather["imd_rule_status"] != "Normal"]) if not df_weather.empty else 0

col1.metric("Suspected HRI Deaths", int(deaths))
col2.metric("Suspected HRI Cases", int(cases))
col3.metric("UHI Hotspot Ward Signals", int(uhi_hits))
col4.metric("Unique Deduplicated Events", len(df_events))
col5.metric("TN Districts on Heat Watch", f"{hot_districts} / 38")

if not df_events.empty:
    dist_deaths = df_events[df_events["incident_category"] == "Suspected Heatstroke Death"].groupby("district")["count"].sum()
    clusters = dist_deaths[dist_deaths > 5]
    if not clusters.empty:
        st.error(f"🚨 NCDC 24-HOUR CLUSTER TRIGGER (>5 Deaths): {', '.join(clusters.index)} — Initiate District Nodal Officer (DNO-CC) Verbal Autopsy Protocol!")

tab1, tab2, tab3 = st.tabs(["📰 Live Bilingual Media Signals", "🌡️ 38 Districts Weather & WBGT", "📋 NCDC & TNGCC Reference Rules"])

with tab1:
    if df_events.empty:
        st.info("No active heat-related illness media signals detected yet. Run the GitHub Action workflow to populate data.")
    else:
        c1, c2, c3 = st.columns(3)
        dist_filter = c1.multiselect("Filter by District", options=sorted(df_events["district"].unique()))
        cohort_filter = c2.multiselect("Filter by Vulnerable Group", options=sorted(df_events["vulnerable_cohort"].unique()))
        uhi_only = c3.checkbox("Show TNGCC UHI Hotspot Wards Only")

        filtered = df_events.copy()
        if dist_filter:
            filtered = filtered[filtered["district"].isin(dist_filter)]
        if cohort_filter:
            filtered = filtered[filtered["vulnerable_cohort"].isin(cohort_filter)]
        if uhi_only and "uhi_hotspot_ward" in filtered:
            filtered = filtered[filtered["uhi_hotspot_ward"] != "None"]

        cols = ["district", "uhi_hotspot_ward", "incident_category", "count", "vulnerable_cohort", "who_risk_tier", "english_normalized", "original_headline", "source_outlet", "corroborating_sources", "url"]
        st.dataframe(filtered[[c for c in cols if c in filtered.columns]], use_container_width=True)

with tab2:
    if not df_weather.empty:
        fig = px.bar(
            df_weather.sort_values("wbgt_est", ascending=False),
            x="district", y="wbgt_est", color="imd_rule_status",
            title="Estimated Wet-Bulb Globe Temperature (WBGT °C) Across All 38 TN Districts",
            labels={"wbgt_est": "Est. WBGT (°C)", "district": "District"}
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_weather, use_container_width=True)

with tab3:
    st.markdown("""
    * **IMD Tamil Nadu Thresholds:** Coastal Districts `>37°C` | Plain/Interior Districts `>40°C` | Hilly Regions (Nilgiris/Kodaikanal) `>30°C`.
    * **TNGCC 2026 UHI Hotspots:** Automated backward geo-mapping flags industrial estates, dump yards, markets, and coastal slums in **Chennai (GCC)**, **Coimbatore (CCMC)**, **Tiruchirappalli (TCMC)**, and **Tirunelveli (TCMC)**.
    * **Maternal Heat Trigger:** Ambient temp `≥30°C` + Relative Humidity `≥35%` (3x first-trimester miscarriage risk).
    * **NCDC 2026 Death Confirmation:** Autopsy is **not** mandatory; clinical diagnosis, verbal autopsy (NAPHRI Ch. 7), or 3-member death committee confirmation suffices.
    """)
