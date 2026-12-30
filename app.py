import json
import os
from datetime import datetime
import pandas as pd
import requests
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="TN Heat-Related Illness EBS & NIE Analytics", layout="wide")
st.title("🌡️ Tamil Nadu Heat-Related Illness (HRI) Surveillance & Early Warning")
st.caption("For TN DPH State/District Nodal Officers & ICMR–NIE Scientists | NCDC 2026, WHO Mass Gatherings & 3-Year Baseline (2024–2026)")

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
source_health = load_json("data/source_health.json")

df_events = pd.DataFrame(events)
df_weather = pd.DataFrame(weather)
df_sources = pd.DataFrame(source_health)

last_sync = df_weather["last_updated_ist"].iloc[0] if not df_weather.empty and "last_updated_ist" in df_weather else datetime.now().strftime("%d-%b-%Y")
st.info(f"📅 **Surveillance Report Date:** {datetime.now().strftime('%A, %d %B %Y')} | **Last Automated Sync:** {last_sync}")

col1, col2, col3, col4, col5 = st.columns(5)
deaths = df_events[df_events["incident_category"] == "Suspected Heatstroke Death"]["count"].sum() if not df_events.empty else 0
cases = df_events[df_events["incident_category"] == "Suspected Heatstroke / HRI Case"]["count"].sum() if not df_events.empty else 0
uhi_hits = len(df_events[df_events["uhi_hotspot_ward"] != "None"]) if not df_events.empty and "uhi_hotspot_ward" in df_events else 0
hot_districts = len(df_weather[df_weather["imd_rule_status"] != "Normal"]) if not df_weather.empty else 0

col1.metric("Suspected HRI Deaths", int(deaths))
col2.metric("Suspected HRI Cases", int(cases))
col3.metric("UHI Hotspot Ward Hits", int(uhi_hits))
col4.metric("Unique Media Events", len(df_events))
col5.metric("Districts on Heat/WBGT Watch", f"{hot_districts} / 38")

if not df_events.empty:
    dist_deaths = df_events[df_events["incident_category"] == "Suspected Heatstroke Death"].groupby("district")["count"].sum()
    clusters = dist_deaths[dist_deaths > 5]
    if not clusters.empty:
        st.error(f"🚨 NCDC 24-HOUR CLUSTER TRIGGER (>5 Deaths): {', '.join(clusters.index)} — Initiate DNO Verbal Autopsy & DMTF Review!")
tab_news, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📰 Bilingual News Signals",
    "🗺️ Live GIS & 4-Day Streaks",
    "📈 3-Year Day-Wise Baseline (2024–2026)",
    "⚡ DNO Rapid Response & Verbal Autopsy",
    "🔬 NIE Epidemiological Audit (RKI)",
    "📥 NCDC IHIP 3(B) & 4(A) Export"
])

with tab_news:
    st.subheader("Live & 2024–2026 Tamil Nadu Heat-Health News Signals (Tamil → English Normalized)")
    if df_events.empty:
        st.info("No news signals captured yet. Click 'Run workflow' in GitHub Actions to fetch headlines.")
    else:
        f1, f2, f3, f4 = st.columns(4)
        dist_sel = f1.multiselect("Filter District", options=sorted(df_events["district"].unique()))
        cat_sel = f2.multiselect("Filter Incident Type", options=sorted(df_events["incident_category"].unique()))
        lang_sel = f3.multiselect("Source Language", options=sorted(df_events["source_lang"].unique()))
        uhi_only = f4.checkbox("UHI Hotspot Wards Only")

        view = df_events.copy()
        if dist_sel:
            view = view[view["district"].isin(dist_sel)]
        if cat_sel:
            view = view[view["incident_category"].isin(cat_sel)]
        if lang_sel:
            view = view[view["source_lang"].isin(lang_sel)]
        if uhi_only and "uhi_hotspot_ward" in view:
            view = view[view["uhi_hotspot_ward"] != "None"]

        show_cols = ["timestamp", "district", "uhi_hotspot_ward", "incident_category", "count", "vulnerable_cohort", "who_risk_tier", "english_normalized", "original_headline", "source_outlet", "url"]
        st.dataframe(
            view[[c for c in show_cols if c in view.columns]],
            column_config={"url": st.column_config.LinkColumn("Read Article")},
            use_container_width=True,
            height=520
        )

with tab1:
    if df_weather.empty:
        st.info("Run the GitHub Action workflow once to populate live weather and 4-day heat streaks.")
    else:
        geojson = load_tn_geojson()
        if geojson:
            prop_key = next((k for k in geojson["features"][0]["properties"].keys() if "dist" in k.lower() or "name" in k.lower()), "DISTRICT")
            fig_map = px.choropleth(
                df_weather, geojson=geojson, locations="district", featureidkey=f"properties.{prop_key}",
                color="wbgt_est", color_continuous_scale="YlOrRd",
                hover_data=["zone", "t_max_c", "t_min_c", "wbgt_z_score_3yr", "heat_streak_4d", "imd_rule_status"],
                title="Tamil Nadu District WBGT (°C), 3-Year Z-Score Anomaly & 4-Day Heat Streak"
            )
            fig_map.update_geos(fitbounds="locations", visible=False)
            fig_map.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0}, height=500)
            st.plotly_chart(fig_map, use_container_width=True)
        st.subheader("4-Day Predictive Heat-Health & Facility Readiness Watch")
        st.dataframe(df_weather.sort_values("wbgt_est", ascending=False), use_container_width=True)

with tab2:
    st.subheader("3-Year Day-Wise District Climatology & Threshold Breaches (2024–2026)")
    hist_path = "data/tn_weather_2024_2026.parquet"
    if os.path.exists(hist_path):
        df_hist = pd.read_parquet(hist_path)
        sel_d = st.selectbox("Select District for 3-Year Day-Wise Trajectory", options=sorted(df_hist["district"].unique()), index=4)
        sub_h = df_hist[df_hist["district"] == sel_d].sort_values("date")

        c_y1, c_y2, c_y3 = st.columns(3)
        for col_obj, yr in zip([c_y1, c_y2, c_y3], [2024, 2025, 2026]):
            yr_df = sub_h[sub_h["year"] == yr]
            col_obj.metric(f"{yr} Heat Threshold Breach Days ({sel_d})", int(yr_df["threshold_breach"].sum()), f"Warm Nights: {int(yr_df['warm_night'].sum())}")

        fig_ts = px.line(
            sub_h, x="date", y=["t_max_c", "wbgt_est", "t_min_c"],
            title=f"{sel_d}: Daily Max Temp, Estimated WBGT & Nighttime Min Temp (Jan 2024 – Dec 2026)"
        )
        st.plotly_chart(fig_ts, use_container_width=True)
        st.download_button("⬇️ Download 3-Year Day-Wise CSV for Selected District", sub_h.to_csv(index=False).encode("utf-8"), f"{sel_d}_2024_2026_daily.csv", "text/csv")
    else:
        st.warning("Run `python backfill_3yr.py` once to generate the 2024–2026 day-wise Parquet file.")


with tab3:
    st.subheader("District Nodal Officer (DDHS) Rapid Response & Verbal Autopsy Kit")
    if df_events.empty:
        st.info("No active signals yet. Showing template generator below.")
    else:
        st.dataframe(df_events[["district", "uhi_hotspot_ward", "incident_category", "count", "vulnerable_cohort", "confidence", "english_normalized", "original_headline", "url"]], use_container_width=True)

    st.markdown("---")
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### 1. Copy-Paste Bilingual Collectorate / WhatsApp Alert (WHO 2026 Microcopy)")
        target_dist = st.selectbox("Target District for Public Alert", options=sorted(df_weather["district"].unique()) if not df_weather.empty else ["Chennai"])
        tier_choice = st.radio("Select WHO Risk Tier", ["H - High Risk (A13/L7)", "E - Extreme Risk (A9/L6)"], horizontal=True)
        if "Extreme" in tier_choice:
            msg_box = (
                f"🚨 EXTREME HEAT ALERT – {target_dist.upper()} DISTRICT 🚨\n"
                f"Dangerous heat conditions today. Avoid direct sun between 11:00 AM and 3:00 PM. Drink water/ORS regularly. "
                f"Confusion, collapse, or stopped sweating is a medical emergency — Call 112 or 108 immediately.\n\n"
                f"🚨 அதிதீவிர வெப்ப அலை எச்சரிக்கை – {target_dist} மாவட்டம் 🚨\n"
                f"இன்று கடும் வெப்பம் நிலவுகிறது. பகல் 11 முதல் 3 மணி வரை வெயிலில் செல்வதை தவிர்க்கவும். ஓ.ஆர்.எஸ் / குடிநீர் பருகவும். "
                f"மயக்கம், குழப்பம் அல்லது வியர்வை நின்றுவிடுதல் ஏற்பட்டால் உடனடியாக 112 அல்லது 108 அழைக்கவும்."
            )
        else:
            msg_box = (
                f"⚠️ HIGH HEAT RISK NOTICE – {target_dist.upper()} DISTRICT ⚠️\n"
                f"Sustained high heat and humidity today. Use Thaneerpandal cooling areas, pace outdoor work, and check on elderly/pregnant family members. First aid: nearest PHC/GH.\n\n"
                f"⚠️ வெப்ப அழுத்த எச்சரிக்கை – {target_dist} மாவட்டம் ⚠️\n"
                f"வெப்பம் அதிகரித்துள்ளதால் தண்ணீர் பந்தல் மற்றும் நிழல் பகுதிகளைப் பயன்படுத்தவும். கர்ப்பிணிகள், குழந்தைகள், முதியவர்களை பாதுகாப்பாக வைத்திருக்கவும்."
            )
        st.text_area("Ready to Forward (WhatsApp / SMS / PA System)", value=msg_box, height=210)

    with c_right:
        st.markdown("#### 2. Pre-Filled NAPHRI Chapter 7 Verbal Autopsy Form")
        w_row = df_weather[df_weather["district"] == target_dist].iloc[0].to_dict() if not df_weather.empty else {}
        va_md = (
            f"# NAPHRI CHAPTER 7: SUSPECTED HEATSTROKE DEATH INVESTIGATION FORM\n"
            f"- **State / District:** Tamil Nadu / {target_dist}\n"
            f"- **Date of Investigation:** {datetime.now().strftime('%d-%m-%Y')}\n"
            f"- **Section H (IMD / Open-Meteo Weather Record):** T_max = {w_row.get('t_max_c', 'N/A')}°C | T_min = {w_row.get('t_min_c', 'N/A')}°C | RH = {w_row.get('humidity_pct', 'N/A')}% | Est. WBGT = {w_row.get('wbgt_est', 'N/A')}°C | 3-Yr Z-Score = {w_row.get('wbgt_z_score_3yr', 'N/A')}\n"
            f"- **Section A (Deceased Details):** Name: _________ | Age/Sex: _____ | Occupation (last 7 days): _________\n"
            f"- **Section B (Place Found / Hospital):** Location: _________ | Brought Dead (Y/N): ___\n"
            f"- **Section C (24-Hr Clinical History):** Antemortem Temp: _____°C | CNS Dysfunction (Delirium/Seizure/Coma): ___ | Prior Cooling Attempted: ___\n"
            f"- **Section D/E (Exposure Setting):** Outdoor Exertion / Unventilated Room / Mass Gathering: _________\n"
            f"- **Section F (Comorbidities & Heat-Sensitizing Drugs):** CVD / Renal / Diuretics / Beta-blockers / Psychotropics: _________\n"
            f"- **Committee Final Classification:** [ ] Confirmed Heatstroke Death  [ ] Suspected Heatstroke Death  [ ] Non-HRI\n"
        )
        st.download_button(f"⬇️ Download Pre-Filled Verbal Autopsy Form ({target_dist})", va_md.encode("utf-8"), f"NAPHRI_Verbal_Autopsy_{target_dist}.md", "text/markdown")

with tab4:
    st.subheader("ICMR–NIE Surveillance Quality & RKI 2026 Evaluation Scorecard")
    if not df_sources.empty:
        st.dataframe(df_sources, use_container_width=True)
    if not df_weather.empty:
        anomalies = df_weather[df_weather["wbgt_z_score_3yr"] >= 2.0]
        st.markdown(f"**EARS 3-Year Statistical Anomalies (Z ≥ 2.0 today):** {len(anomalies)} districts")
        if not anomalies.empty:
            st.dataframe(anomalies[["district", "wbgt_est", "wbgt_z_score_3yr", "heat_streak_4d", "warm_nights_4d"]], use_container_width=True)

with tab5:
    st.subheader("Official NCDC / NPCCHH Daily Compilation Export (Nil Reporting = 0)")
    report_date = datetime.now().strftime("%d-%m-%Y")
    all_districts = sorted(df_weather["district"].unique()) if not df_weather.empty else ["Chennai"]
    rows_4a = []
    for idx, dist in enumerate(all_districts, start=1):
        d_sub = df_events[df_events["district"] == dist] if not df_events.empty else pd.DataFrame()
        new_cases = int(d_sub[d_sub["incident_category"] == "Suspected Heatstroke / HRI Case"]["count"].sum()) if not d_sub.empty else 0
        susp_deaths = int(d_sub[d_sub["incident_category"] == "Suspected Heatstroke Death"]["count"].sum()) if not d_sub.empty else 0
        rows_4a.append({
            "S.No": idx, "Date of Reporting": report_date, "Name of District": dist,
            "New Suspected Heatstroke Cases (A)": new_cases, "Suspected Heatstroke Deaths (a)": susp_deaths,
            "Confirmed CVD Deaths (b) [Facility]": 0, "Others/Unknown Deaths (c) [Facility]": 0,
            "Total All-Cause Deaths (a+b+c)": susp_deaths, "Confirmed Heatstroke Deaths (Committee)": 0
        })
    df_4a = pd.DataFrame(rows_4a)
    st.dataframe(df_4a, use_container_width=True)
    st.download_button("⬇️ Download State Format 4(A) CSV", df_4a.to_csv(index=False).encode("utf-8"), f"TN_IHIP_Format_4A_{report_date}.csv", "text/csv")
