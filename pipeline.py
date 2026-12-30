import os
import json
import re
import hashlib
from datetime import datetime, timezone
import feedparser
import requests
from deep_translator import GoogleTranslator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

os.makedirs("data", exist_ok=True)

TN_DISTRICTS = {
    "Chennai": {"lat": 13.08, "lon": 80.27, "zone": "Coastal", "threshold": 37.0, "aliases": ["chennai", "madras", "ambattur", "manali", "koyambedu"]},
    "Chengalpattu": {"lat": 12.69, "lon": 79.97, "zone": "Coastal", "threshold": 37.0, "aliases": ["chengalpattu", "tambaram", "pallavaram"]},
    "Tiruvallur": {"lat": 13.14, "lon": 79.91, "zone": "Coastal", "threshold": 37.0, "aliases": ["tiruvallur", "thiruvallur", "avadi", "annanur"]},
    "Vellore": {"lat": 12.92, "lon": 79.13, "zone": "Plain", "threshold": 40.0, "aliases": ["vellore", "katpadi"]},
    "Ranipet": {"lat": 12.93, "lon": 79.33, "zone": "Plain", "threshold": 40.0, "aliases": ["ranipet", "arcot", "arakkonam"]},
    "Tirupattur": {"lat": 12.49, "lon": 78.56, "zone": "Plain", "threshold": 40.0, "aliases": ["tirupattur", "thirupattur", "ambur", "vaniyambadi"]},
    "Tiruvannamalai": {"lat": 12.23, "lon": 79.07, "zone": "Plain", "threshold": 40.0, "aliases": ["tiruvannamalai", "thiruvannamalai", "cheyyar"]},
    "Kanchipuram": {"lat": 12.83, "lon": 79.70, "zone": "Plain", "threshold": 40.0, "aliases": ["kanchipuram", "kancheepuram", "sriperumbudur"]},
    "Villupuram": {"lat": 11.94, "lon": 79.49, "zone": "Coastal", "threshold": 37.0, "aliases": ["villupuram", "viluppuram", "tindivanam"]},
    "Kallakurichi": {"lat": 11.74, "lon": 78.96, "zone": "Plain", "threshold": 40.0, "aliases": ["kallakurichi"]},
    "Cuddalore": {"lat": 11.75, "lon": 79.75, "zone": "Coastal", "threshold": 37.0, "aliases": ["cuddalore", "chidambaram", "neyveli"]},
    "Salem": {"lat": 11.66, "lon": 78.15, "zone": "Plain", "threshold": 40.0, "aliases": ["salem", "attur", "mettur"]},
    "Namakkal": {"lat": 11.22, "lon": 78.17, "zone": "Plain", "threshold": 40.0, "aliases": ["namakkal", "tiruchengode"]},
    "Dharmapuri": {"lat": 12.12, "lon": 78.16, "zone": "Plain", "threshold": 40.0, "aliases": ["dharmapuri"]},
    "Krishnagiri": {"lat": 12.52, "lon": 78.21, "zone": "Plain", "threshold": 40.0, "aliases": ["krishnagiri", "hosur"]},
    "Erode": {"lat": 11.34, "lon": 77.72, "zone": "Plain", "threshold": 40.0, "aliases": ["erode", "gobichettipalayam"]},
    "Tiruppur": {"lat": 11.11, "lon": 77.34, "zone": "Plain", "threshold": 40.0, "aliases": ["tiruppur", "tirupur", "avinashi"]},
    "Coimbatore": {"lat": 11.02, "lon": 76.96, "zone": "Plain", "threshold": 40.0, "aliases": ["coimbatore", "kovai", "ganapathy", "pollachi"]},
    "The Nilgiris": {"lat": 11.41, "lon": 76.70, "zone": "Hilly", "threshold": 30.0, "aliases": ["nilgiris", "ooty", "udhagamandalam", "coonoor"]},
    "Karur": {"lat": 10.96, "lon": 78.08, "zone": "Plain", "threshold": 40.0, "aliases": ["karur"]},
    "Tiruchirappalli": {"lat": 10.79, "lon": 78.70, "zone": "Plain", "threshold": 40.0, "aliases": ["tiruchirappalli", "trichy", "srirangam"]},
    "Perambalur": {"lat": 11.23, "lon": 78.88, "zone": "Plain", "threshold": 40.0, "aliases": ["perambalur"]},
    "Ariyalur": {"lat": 11.14, "lon": 79.08, "zone": "Plain", "threshold": 40.0, "aliases": ["ariyalur"]},
    "Mayiladuthurai": {"lat": 11.10, "lon": 79.65, "zone": "Coastal", "threshold": 37.0, "aliases": ["mayiladuthurai"]},
    "Nagapattinam": {"lat": 10.77, "lon": 79.84, "zone": "Coastal", "threshold": 37.0, "aliases": ["nagapattinam"]},
    "Tiruvarur": {"lat": 10.77, "lon": 79.64, "zone": "Coastal", "threshold": 37.0, "aliases": ["tiruvarur", "thiruvarur"]},
    "Thanjavur": {"lat": 10.79, "lon": 79.14, "zone": "Coastal", "threshold": 37.0, "aliases": ["thanjavur", "tanjore", "kumbakonam"]},
    "Pudukkottai": {"lat": 10.38, "lon": 78.82, "zone": "Coastal", "threshold": 37.0, "aliases": ["pudukkottai", "aranthangi"]},
    "Madurai": {"lat": 9.93, "lon": 78.12, "zone": "Plain", "threshold": 40.0, "aliases": ["madurai"]},
    "Dindigul": {"lat": 10.37, "lon": 77.98, "zone": "Plain", "threshold": 40.0, "aliases": ["dindigul", "palani", "kodaikanal"]},
    "Theni": {"lat": 10.01, "lon": 77.48, "zone": "Plain", "threshold": 40.0, "aliases": ["theni"]},
    "Virudhunagar": {"lat": 9.59, "lon": 77.96, "zone": "Plain", "threshold": 40.0, "aliases": ["virudhunagar", "sivakasi"]},
    "Sivaganga": {"lat": 9.84, "lon": 78.48, "zone": "Plain", "threshold": 40.0, "aliases": ["sivaganga", "sivagangai", "karaikudi"]},
    "Ramanathapuram": {"lat": 9.37, "lon": 78.83, "zone": "Coastal", "threshold": 37.0, "aliases": ["ramanathapuram", "ramnad", "rameswaram"]},
    "Thoothukudi": {"lat": 8.76, "lon": 78.13, "zone": "Coastal", "threshold": 37.0, "aliases": ["thoothukudi", "tuticorin", "kovilpatti"]},
    "Tirunelveli": {"lat": 8.71, "lon": 77.76, "zone": "Coastal", "threshold": 37.0, "aliases": ["tirunelveli", "nellai", "palayamkottai"]},
    "Tenkasi": {"lat": 8.96, "lon": 77.31, "zone": "Plain", "threshold": 40.0, "aliases": ["tenkasi"]},
    "Kanniyakumari": {"lat": 8.09, "lon": 77.54, "zone": "Coastal", "threshold": 37.0, "aliases": ["kanniyakumari", "kanyakumari", "nagercoil"]},
}

def fetch_tn_weather():
    weather_records = []
    for dist, info in TN_DISTRICTS.items():
        url = (
            f"https://open-meteo.com{info['lat']}&longitude={info['lon']}"
            "&current=temperature_2m,relative_humidity_2m&daily=temperature_2m_max,temperature_2m_min"
            "&timezone=Asia%2FKolkata&forecast_days=1"
        )
        try:
            r = requests.get(url, timeout=10).json()
            t_max = r["daily"]["temperature_2m_max"][0]
            t_min = r["daily"]["temperature_2m_min"][0]
            rh = r["current"]["relative_humidity_2m"]
            vp = (rh / 100.0) * 6.105 * (2.71828 ** ((17.27 * t_max) / (t_max + 237.7)))
            wbgt_est = round(0.567 * t_max + 0.393 * vp + 3.94, 1)
            alert = "Normal"
            if t_max >= info["threshold"] or wbgt_est >= 30.0:
                alert = "High / Heatwave Alert"
            elif t_max >= (info["threshold"] - 2.0) or t_min >= 28.0:
                alert = "Moderate / Warm Night Watch"
            weather_records.append({
                "district": dist, "zone": info["zone"], "threshold_c": info["threshold"],
                "t_max_c": t_max, "t_min_c": t_min, "humidity_pct": rh,
                "wbgt_est": wbgt_est, "imd_rule_status": alert
            })
        except Exception:
            continue
    with open("data/tn_weather.json", "w") as f:
        json.dump(weather_records, f, indent=2)
    return {w["district"]: w for w in weather_records}

RSS_FEEDS = [
    ("en", "https://google.com"),
    ("ta", "https://google.com"),
]

PROTECTED_TERMS = {
    "வெயில் தாக்கி உயிரிழப்பு": "died due to heatstroke",
    "வெயிலுக்கு பலி": "heat-related death",
    "வெப்ப வாதம்": "heatstroke",
    "சூரிய தாக்குதல்": "sunstroke",
    "வெப்ப அலை": "heatwave",
    "வெயில் தாக்கி மயக்கம்": "collapsed due to heat exhaustion",
    "தண்ணீர் பந்தல்": "Thaneerpandal cooling kiosk",
}

def classify_and_extract(weather_map):
    translator = GoogleTranslator(source="ta", target="en")
    raw_events = []

    for lang, url in RSS_FEEDS:
        feed = feedparser.parse(url)
        for entry in feed.entries[:30]:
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
            noise_phrases = ["tips to beat", "how to stay safe", "foods to eat", "skincare", "precautions to take"]
            if any(np in text_lower for np in noise_phrases) and not any(w in text_lower for w in ["died", "death", "hospitalized", "collapsed", "alert"]):
                continue

            matched_district = "Tamil Nadu (Statewide)"
            for dist, info in TN_DISTRICTS.items():
                if any(re.search(rf"\b{alias}\b", text_lower) for alias in info["aliases"]):
                    matched_district = dist
                    break

            if any(w in text_lower for w in ["died", "death", "dead", "succumbed", "killed", "fatality"]):
                incident, risk_tier = "Suspected Heatstroke Death", "E - Extreme Risk"
            elif any(w in text_lower for w in ["hospitalized", "collapsed", "fainted", "unconscious", "admitted", "heatstroke", "sunstroke"]):
                incident, risk_tier = "Suspected Heatstroke / HRI Case", "H - High Risk"
            elif any(w in text_lower for w in ["alert", "warning", "heatwave", "heat wave", "surge", "ors", "water shortage", "power cut"]):
                incident, risk_tier = "Meteorological / Systems Alert", "I - Increased Risk"
            else:
                continue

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

            dist_weather = weather_map.get(matched_district, {})
            raw_events.append({
                "id": hashlib.md5(link.encode()).hexdigest()[:10],
                "timestamp": published,
                "source_lang": lang.upper(),
                "original_headline": orig_title,
                "english_normalized": en_text,
                "district": matched_district,
                "incident_category": incident,
                "count": count,
                "vulnerable_cohort": cohort,
                "who_risk_tier": risk_tier,
                "district_tmax_c": dist_weather.get("t_max_c"),
                "district_wbgt": dist_weather.get("wbgt_est"),
                "url": link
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
            deduped.append(primary)
    else:
        for e in raw_events:
            e["corroborating_sources"] = 1
        deduped = raw_events

    with open("data/tn_hri_events.json", "w") as f:
        json.dump(deduped, f, indent=2)

if __name__ == "__main__":
    w_map = fetch_tn_weather()
    classify_and_extract(w_map)
    print("Pipeline run complete.")
