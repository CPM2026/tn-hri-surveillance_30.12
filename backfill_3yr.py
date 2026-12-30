import os
import time
import requests
import pandas as pd
from districts import TN_DISTRICTS

os.makedirs("data", exist_ok=True)
OUT_PATH = "data/tn_weather_2024_2026.parquet"

def build_3yr_baseline(start_date="2024-01-01", end_date="2026-12-27"):
    existing_df = pd.read_parquet(OUT_PATH) if os.path.exists(OUT_PATH) else pd.DataFrame()
    done_districts = set(existing_df["district"].unique()) if not existing_df.empty else set()
    all_rows = existing_df.to_dict("records") if not existing_df.empty else []

    host = ".".join(["archive-api", "open-meteo", "com"])
    base = f"https://{host}/v1/archive"

    for dist, info in TN_DISTRICTS.items():
        if dist in done_districts:
            continue
        params = {
            "latitude": info["lat"],
            "longitude": info["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "daily": "temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean",
            "timezone": "Asia/Kolkata"
        }
        try:
            resp = requests.get(base, params=params, timeout=45)
            resp.raise_for_status()
            daily = resp.json().get("daily", {})
            for d, tx, tn, rh in zip(daily.get("time", []), daily.get("temperature_2m_max", []), daily.get("temperature_2m_min", []), daily.get("relative_humidity_2m_mean", [])):
                if tx is None or tn is None:
                    continue
                rh_val = rh if rh is not None else 60.0
                vp = (rh_val / 100.0) * 6.105 * (2.71828 ** ((17.27 * tx) / (tx + 237.7)))
                wbgt = round(0.567 * tx + 0.393 * vp + 3.94, 1)
                all_rows.append({
                    "date": d, "year": int(d[:4]), "month": int(d[5:7]),
                    "doy": pd.to_datetime(d).day_of_year,
                    "district": dist, "zone": info["zone"], "threshold_c": info["threshold"],
                    "t_max_c": tx, "t_min_c": tn, "rh_mean": rh_val, "wbgt_est": wbgt,
                    "threshold_breach": int(tx >= info["threshold"] or wbgt >= 30.0),
                    "warm_night": int(tn >= 28.0)
                })
            print(f"Fetched missing district: {dist}")
            time.sleep(1.5)
        except Exception as e:
            print(f"Retry needed for {dist}: {e}")

    df = pd.DataFrame(all_rows)
    df.to_parquet(OUT_PATH, index=False)
    print(f"Total districts in Parquet: {df['district'].nunique()} / 38 ({len(df)} rows)")

if __name__ == "__main__":
    build_3yr_baseline()
