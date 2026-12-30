import os
import json
import re
import hashlib
from datetime import datetime, timezone
from urllib.parse import quote_plus
import feedparser
import requests
import pandas as pd
from deep_translator import GoogleTranslator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
from districts import TN_DISTRICTS, UHI_HOTSPOTS

os.makedirs("data", exist_ok=True)

def load_3yr_stats():
    path = "data/tn_weather_2024_2026.parquet"
    if not os.path.exists(path):
        return {}
    df = pd.read_parquet(path)
    today_doy = datetime.now().timetuple().tm_yday
    window = df[(df["doy"] >= today_doy - 7) & (df["doy"] <= today_doy + 7)]
    stats = {}
    for dist, grp in window.groupby("district"):
        stats[dist] = {
            "mean_wbgt": round(grp["wbgt_est"].mean(), 2),
            "std_wbgt": max(round(grp["wbgt_est"].std(), 2), 0.5),
            "hist_breach_days": int(df[df["district"] == dist]["threshold_breach"].sum())
        }
    return stats

def fetch_tn_weather_4day():
    hist_stats = load_3yr_stats()
    weather_records = []
    host = ".".join(["api", "open-meteo", "com"])
    base_forecast = f"https://{host}/v1/forecast"
    sync_ist = datetime.now().strftime("%d-%b-%Y %I:%M %p IST")
    rep_date = datetime.now().strftime("%Y-%m-%d")

    for dist, info in TN_DISTRICTS.items():
        params = {
            "latitude": info["lat"],
            "longitude": info["lon"],
            "current": "temperature_2m,relative_humidity_2m",
            "daily": "temperature_2m_max,temperature_2m_min",
            "timezone": "Asia/Kolkata",
            "forecast_days": 4
        }
        try:
            r = requests.get(base_forecast, params=params, timeout=15).json()
            tmax_4d = r["daily"]["temperature_2m_max"]
            tmin_4d = r["daily"]["temperature_2m_min"]
            rh = r["current"]["relative_humidity_2m"]

            t_max, t_min = tmax_4d[0], tmin_4d[0]
            vp = (rh / 100.0) * 6.105 * (2.71828 ** ((17.27 * t_max) / (t_max + 237.7)))
            wbgt_est = round(0.567 * t_max + 0.393 * vp + 3.94, 1)

            streak_days = sum(1 for x in tmax_4d if x >= info["threshold"])
            warm_nights_4d = sum(1 for x in tmin_4d if x >= 28.0)

            st_ref = hist_stats.get(dist, {"mean_wbgt": 27.0, "std_wbgt": 1.5, "hist_breach_days": 0})
            z_score = round((wbgt_est - st_ref["mean_wbgt"]) / st_ref["std_wbgt"], 2)

            alert = "Normal"
            if t_max >= info["threshold"] or wbgt_est >= 30.0 or streak_days >= 3:
                alert = "High / Heatwave Alert"
            elif t_max >= (info["threshold"] - 2.0) or t_min >= 28.0 or z_score >= 2.0:
                alert = "Moderate / Anomaly Watch"

            weather_records.append({
                "report_date": rep_date, "last_updated_ist": sync_ist,
                "district": dist, "zone": info["zone"], "threshold_c": info["threshold"],
                "t_max_c": t_max, "t_min_c": t_min, "humidity_pct": rh,
                "wbgt_est": wbgt_est, "wbgt_z_score_3yr": z_score,
                "forecast_4d_tmax": str(tmax_4d), "heat_streak_4d": streak_days,
                "warm_nights_4d": warm_nights_4d, "breach_days_2024_2026": st_ref["hist_breach_days"],
                "imd_rule_status": alert
            })
        except Exception:
            continue

    with open("data/tn_weather.json", "w") as f:
        json.dump(weather_records, f, indent=2)
    return {w["district"]: w for w in weather_records}

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

gnews_host = ".".join(["news", "google", "com"])
gnews_base = f"https://{gnews_host}/rss/search?q="

q_live_en = quote_plus('("heat stroke" OR "heatstroke" OR "sunstroke" OR "heatwave" OR "heat wave" OR "heat exhaustion") AND ("Tamil Nadu" OR Chennai OR Coimbatore OR Madurai OR Trichy OR Vellore OR Salem)')
q_live_ta = quote_plus('("வெப்ப அலை" OR "வெயில் தாக்கி" OR "வெப்ப வாதம்" OR "சூரிய தாக்குதல்") AND ("தமிழ்நாடு" OR "சென்னை" OR "மதுரை" OR "கோவை")')
q_hist_en = quote_plus('("heat stroke" OR "heatstroke" OR "sunstroke" OR "heatwave" OR "ORS corner") AND ("Tamil Nadu" OR Chennai OR Vellore OR Trichy OR Coimbatore) after:2024-03-01 before:2026-07-31')
q_hist_ta = quote_plus('("வெப்ப அலை" OR "வெயில் தாக்கி" OR "வெப்ப வாதம்") AND ("தமிழ்நாடு" OR "சென்னை" OR "வேலூர்" OR "திருச்சி") after:2024-03-01 before:2026-07-31')

RSS_FEEDS = [
    ("en", "Google News TN Live (EN)", f"{gnews_base}{q_live_en}&hl=en-IN&gl=IN&ceid=IN:en"),
    ("ta", "Google News TN Live (TA)", f"{gnews_base}{q_live_ta}&hl=ta&gl=IN&ceid=IN:ta"),
    ("en", "TN Summer Archive 2024-26 (EN)", f"{gnews_base}{q_hist_en}&hl=en-IN&gl=IN&ceid=IN:en"),
    ("ta", "TN Summer Archive 2024-26 (TA)", f"{gnews_base}{q_hist_ta}&hl=ta&gl=IN&ceid=IN:ta"),
]

PROTECTED_TERMS = {
    "வெயில் தாக்கி உயிரிழப்பு": "died due to heatstroke",
    "வெயிலுக்கு பலி": "heat-related death",
    "வெப்ப வாதம்": "heatstroke",
    "சூரிய தாக்குதல்": "sunstroke",
    "வெப்ப அலை": "heatwave",
    "அனல் காற்று": "scorching heatwave",
    "வெயில் தாக்கி மயக்கம்": "collapsed due to heat exhaustion",
    "தண்ணீர் பந்தல்": "Thaneerpandal cooling kiosk",
}

def classify_and_extract(weather_map):
    translator = GoogleTranslator(source="ta", target="en")
    raw_events, source_audit = [], []
    heat_triggers = ["heat", "sunstroke", "hyperthermia", "dehydration", "scorching", "summer", "temperature", "ors", "thaneerpandal"]

    for lang, source_name, url in RSS_FEEDS:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            feed = feedparser.parse(resp.content)
            entries = feed.entries[:25]
        except Exception:
            entries = []

        matched_count = 0
        for entry in entries:
            orig_title = entry.get("title", "")
            link = entry.get("link", "")
            published = entry.get("published", datetime.now(timezone.utc).isoformat())

            if lang == "ta":
                prepped = orig_title
                for ta_term, en_term in PROTECTED_TERMS.items():
                    prepped = prepped.replace(ta_term, f" {en_term} ")
                try:
                    en_text = translator.translate(prepped)
                except Exception:
                    en_text = prepped
            else:
                en_text = orig_title

            text_lower = en_text.lower()
            if not any(ht in text_lower for ht in heat_triggers):
                continue

            noise_phrases = ["tips to beat", "how to stay safe", "foods to eat", "skincare", "precautions to take"]
            if any(np in text_lower for np in noise_phrases) and not any(w in text_lower for w in ["died", "death", "hospitalized", "collapsed", "alert"]):
                continue

            matched_district, uhi_ward = "Tamil Nadu (Statewide)", "None"
            for ward_key, (parent_dist, ward_label) in UHI_HOTSPOTS.items():
                if re.search(rf"\b{ward_key}\b", text_lower):
                    matched_district, uhi_ward = parent_dist, ward_label
                    break

            if matched_district == "Tamil Nadu (Statewide)":
                for dist, info in TN_DISTRICTS.items():
                    if any(re.search(rf"\b{alias}\b", text_lower) for alias in info["aliases"]):
                        matched_district = dist
                        break

            if any(w in text_lower for w in ["died", "death", "dead", "succumbed", "killed", "fatality"]):
                incident, risk_tier = "Suspected Heatstroke Death", "E - Extreme Risk"
            elif any(w in text_lower for w in ["hospitalized", "collapsed", "fainted", "unconscious", "admitted", "heatstroke", "sunstroke"]):
                incident, risk_tier = "Suspected Heatstroke / HRI Case", "H - High Risk"
            elif any(w in text_lower for w in ["alert", "warning", "heatwave", "heat wave", "surge", "ors", "water shortage", "power cut", "thaneerpandal", "summer", "heat"]):
                incident, risk_tier = "Meteorological / Systems Alert", "I - Increased Risk"
            else:
                continue

            matched_count += 1
            num_match = re.search(r"\b(\d+)\s+(?:people|persons|workers|died|dead|cases|hospitalized|fainted)", text_lower)
            count = int(num_match.group(1)) if num_match else 1

            cohort = "General Public"
            if any(w in text_lower for w in ["worker", "laborer", "labourer", "construction", "farmer", "vendor", "delivery", "mnrega"]):
                cohort = "Outdoor Worker"
            elif any(w in text_lower for w in ["pregnant", "infant", "baby", "child", "student", "school"]):
                cohort = "Maternal / Child"
            elif any(w in text_lower for w in ["elderly", "senior", "old man", "old woman"]):
                cohort = "Elderly (>60 yrs)"
            elif any(w in text_lower for w in ["festival", "temple", "rally", "crowd", "stadium", "pilgrim"]):
                cohort = "Mass Gathering"

            dist_w = weather_map.get(matched_district, {})
            conf = "High (IMD/WBGT Matched)" if dist_w.get("imd_rule_status", "Normal") != "Normal" else "Needs DNO Verification"

            raw_events.append({
                "id": hashlib.md5(link.encode()).hexdigest()[:10],
                "timestamp": published, "source_outlet": source_name, "source_lang": lang.upper(),
                "original_headline": orig_title, "english_normalized": en_text,
                "district": matched_district, "uhi_hotspot_ward": uhi_ward,
                "incident_category": incident, "count": count, "vulnerable_cohort": cohort,
                "who_risk_tier": risk_tier, "confidence": conf,
                "district_tmax_c": dist_w.get("t_max_c"), "district_wbgt": dist_w.get("wbgt_est"),
                "url": link
            })

        ppv = round((matched_count / len(entries)) * 1000, 1) if entries else 0.0
        source_audit.append({
            "source_outlet": source_name, "language": lang.upper(),
            "status": "ACTIVE" if len(entries) > 0 else "INACTIVE (Check Feed)",
            "articles_screened": len(entries), "signals_captured": matched_count,
            "ppv_per_1000": ppv, "last_checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
        })

    if len(raw_events) > 1:
        texts = [e["english_normalized"] for e in raw_events]
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(texts)
        sim_matrix = cosine_similarity(tfidf)
        G = nx.Graph()
        for i in range(len(raw_events)):
            G.add_node(i)
            for j in range(i + 1, len(raw_events)):
                if sim_matrix[i][j] > 0.55 and raw_events[i]["district"] == raw_events[j]["district"]:
                    G.add_edge(i, j)
        deduped = []
        for comp in nx.connected_components(G):
            cluster = [raw_events[idx] for idx in comp]
            primary = cluster[0]
            primary["corroborating_sources"] = len(cluster)
            if len(cluster) >= 2:
                primary["confidence"] = "High (Multi-Source Corroborated)"
            deduped.append(primary)
    else:
        for e in raw_events:
            e["corroborating_sources"] = 1
        deduped = raw_events

    with open("data/tn_hri_events.json", "w") as f:
        json.dump(deduped, f, indent=2)
    with open("data/source_health.json", "w") as f:
        json.dump(source_audit, f, indent=2)

if __name__ == "__main__":
    w_map = fetch_tn_weather_4day()
    classify_and_extract(w_map)
    print("Pipeline complete.")
