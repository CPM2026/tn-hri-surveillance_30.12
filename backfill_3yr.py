import os
import time
import requests
import pandas as pd
from districts import TN_DISTRICTS

os.makedirs("data", exist_ok=True)

def build_3yr_baseline(start_date="2024-01-01", end_date="2026-12-28"):
    all_rows = []
    for dist, info in TN_DISTRICTS.items():
        url = (
            f"https://open-meteo.com{info['lat']}&longitude={info['lon']}"
            f"&start_date={start_date}&end_date={end_date}"
            "&daily=temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean"
            "&timezone=Asia%2FKolkata"
        )

        try:
            r = requests.get(url, timeout=20).json()
            daily = r.get("daily", {})
            dates = daily.get("time", [])
            tmaxs = daily.get("temperature_2m_max", [])
            tmins = daily.get("temperature_2m_min", [])
            rhs = daily.get("relative_humidity_2m_mean", [])

            for d, tx, tn, rh in zip(dates, tmaxs, tmins, rhs):
                if tx is None or tn is None:
                    continue
                rh_val = rh if rh is not None else 60.0
                vp = (rh_val / 100.0) * 6.105 * (2.71828 ** ((17.27 * tx) / (tx + 237.7)))
                wbgt = round(0.567 * tx + 0.393 * vp + 3.94, 1)
                breach = int(tx >= info["threshold"] or wbgt >= 30.0)
                warm_night = int(tn >= 28.0)
                all_rows.append({
                    "date": d,
                    "year": int(d[:4]),
                    "month": int(d[5:7]),
                    "doy": pd.to_datetime(d).dayofyear,
                    "district": dist,
                    "zone": info["zone"],
                    "threshold_c": info["threshold"],
                    "t_max_c": tx,
                    "t_min_c": tn,
                    "rh_mean": rh_val,
                    "wbgt_est": wbgt,
                    "threshold_breach": breach,
                    "warm_night": warm_night
                })
            time.sleep(0.25)  # Respect Open-Meteo polite rate limit
        except Exception as e:
            print(f"Skipped {dist}: {e}")

    df = pd.DataFrame(all_rows)
    df.to_parquet("data/tn_weather_2024_2026.parquet", index=False)
    print(f"Saved {len(df)} district-day rows (2024–2026) to data/tn_weather_2024_2026.parquet")

if __name__ == "__main__":
    build_3yr_baseline()
