import json
import os
from datetime import datetime
import pandas as pd
import requests
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="TN Heat-Related Illness EBS", layout="wide")
st.title("🌡️ Tamil Nadu Heat-Related Illness (HRI) Event-Based Surveillance")
st.caption("Aligned with NCDC/NPCCHH 2026 Guidelines, TNGCC 2026 UHI Hotspots & WHO Mass Gathering Risk Tiers (Zero-API-Key Edition)")

TN_GEOJSON_URL = "https://githubusercontent.com"

def load_json(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []

@st.cache_data(ttl=86400)
def load_tn_geojson():
    try:
        return requests.get(TN_GEOJSON_URL, timeout=15).json()
    except Exception:
        return None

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

tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ TN District GIS Map",
    "📰 Live Bilingual Media Signals",
    "📥 NCDC / IHIP Format 3(B) & 4(A) Export",
    "📋 NCDC & TNGCC Reference Rules"
])

with tab1:
    if df_weather.empty:
        st.info("Weather & WBGT data not yet generated. Run the GitHub Action workflow first.")
    else:
        geojson = load_tn_geojson()
        if geojson:
            prop_key = next((k for k in geojson["features"][0]["properties"].keys() if "dist" in k.lower() or "name" in k.lower()), "DISTRICT")
            fig_map = px.choropleth(
                df_weather,
                geojson=geojson,
                locations="district",
                featureidkey=f"properties.{prop_key}",
                color="wbgt_est",
                color_continuous_scale="YlOrRd",
                hover_data=["zone", "t_max_c", "t_min_c", "humidity_pct", "imd_rule_status"],
                title="Tamil Nadu District-Wise Estimated WBGT (°C) & IMD Heat Threshold Status"
            )
            fig_map.update_geos(fitbounds="locations", visible=False)
            fig_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0}, height=550)
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.warning("Could not load DataMeet TN GeoJSON boundary file; displaying bar chart fallback.")
            fig_bar = px.bar(df_weather.sort_values("wbgt_est", ascending=False), x="district", y="wbgt_est", color="imd_rule_status")
            st.plotly_chart(fig_bar, use_container_width=True)
        st.dataframe(df_weather, use_container_width=True)

with tab2:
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

with tab3:
    st.subheader("Official NCDC / NPCCHH Daily Compilation Export (Nil Reporting = 0)")
    report_date = datetime.now().strftime("%d-%m-%Y")
    all_districts = sorted(df_weather["district"].unique()) if not df_weather.empty else ["Chennai"]

    rows_4a = []
    for idx, dist in enumerate(all_districts, start=1):
        d_sub = df_events[df_events["district"] == dist] if not df_events.empty else pd.DataFrame()
        new_cases = int(d_sub[d_sub["incident_category"] == "Suspected Heatstroke / HRI Case"]["count"].sum()) if not d_sub.empty else 0
        susp_deaths = int(d_sub[d_sub["incident_category"] == "Suspected Heatstroke Death"]["count"].sum()) if not d_sub.empty else 0
        rows_4a.append({
            "S.No": idx,
            "Date of Reporting": report_date,
            "Name of District": dist,
            "New Suspected Heatstroke Cases (A)": new_cases,
            "Suspected Heatstroke Deaths (a)": susp_deaths,
            "Confirmed CVD Deaths (b) [Facility Input]": 0,
            "Others Including Unknown (c) [Facility Input]": 0,
            "Total All-Cause Deaths (a+b+c)": susp_deaths,
            "New Confirmed Heatstroke Deaths (Committee/Verbal Autopsy)": 0
        })

    df_4a = pd.DataFrame(rows_4a)
    st.dataframe(df_4a, use_container_width=True)

    col_dl1, col_dl2 = st.columns(2)
    col_dl1.download_button(
        label="⬇️ Download State Format 4(A) CSV (District-Wise Daily Compilation)",
        data=df_4a.to_csv(index=False).encode("utf-8"),
        file_name=f"TN_IHIP_Format_4A_{report_date}.csv",
        mime="text/csv"
    )
    sel_dist = col_dl2.selectbox("Select District for Format 3(B) Export", options=all_districts)
    df_3b = df_4a[df_4a["Name of District"] == sel_dist].drop(columns=["S.No"])
    col_dl2.download_button(
        label=f"⬇️ Download District Format 3(B) CSV ({sel_dist})",
        data=df_3b.to_csv(index=False).encode("utf-8"),
        file_name=f"{sel_dist}_IHIP_Format_3B_{report_date}.csv",
        mime="text/csv"
    )

with tab4:
    st.markdown("""
    * **IMD Tamil Nadu Thresholds:** Coastal Districts `>37°C` | Plain/Interior Districts `>40°C` | Hilly Regions (Nilgiris/Kodaikanal) `>30°C`.
    * **TNGCC 2026 UHI Hotspots:** Automated backward geo-mapping flags industrial estates, dump yards, markets, and coastal slums in **Chennai (GCC)**, **Coimbatore (CCMC)**, **Tiruchirappalli (TCMC)**, and **Tirunelveli (TCMC)**.
    * **Daily Surveillance Clock:** Facility Format 2 (`12:00 PM`) → DNO Format 3 (`01:00 PM`) → State Format 3(B) (`04:00 PM`) → Central Format 4(A) (`05:00 PM`).
    * **NCDC 2026 Death Confirmation:** Autopsy is **not** mandatory; clinical diagnosis, verbal autopsy (NAPHRI Ch. 7), or 3-member death committee confirmation suffices.
    """)
