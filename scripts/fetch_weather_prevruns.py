"""Istoric de vreme "asa cum era prognozat cu o zi inainte" (Open-Meteo Previous Runs API), pentru testul din
`scripts/prevruns_experiment.py`. Pe aceleasi 23 de puncte ca modelul (`pzu.weather.POINTS`).

Spre deosebire de "historical forecast" (cea mai buna prognoza a zilei, folosita acum la antrenare), aici fiecare ora
are valoarea din rularea modelului meteo de cu 1 zi (`_previous_day1`) sau 2 zile (`_previous_day2`) inainte - ca
prognoza pe care o avem dimineata. In plus, pentru prima varianta (day1), trei modele separate (ECMWF, ICON, GFS),
ca sa vedem cat de mult nu se inteleg intre ele.
Rulat in GitHub Actions (sesiunea de dezvoltare nu are acces la acest domeniu).

  python scripts/fetch_weather_prevruns.py --start 2024-10-01      # scrie weather_prevruns.csv
"""
import argparse
import time

import httpx
import pandas as pd

from pzu.weather import POINTS

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARS = {"temperature_2m": "temp_c", "wind_speed_100m": "wind_ms", "shortwave_radiation": "rad_wm2", "cloud_cover": "cloud_pct"}
MODELS = ["ecmwf_ifs025", "icon_seamless", "gfs_seamless"]


def get(client, params, tries=8):
    for k in range(tries):
        try:
            r = client.get(URL, params=params)
        except httpx.TransportError:
            time.sleep(10 * (k + 1)); continue
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                time.sleep(15 * (k + 1)); continue
        print("HTTP", r.status_code, r.text[:160], flush=True)
        if r.status_code == 400:
            return None
        time.sleep(min(20 * 2 ** k, 600))
    raise RuntimeError(f"esec {params}")


def frame(h, suffix_map):
    """suffix_map: sufix coloana -> eticheta (lead/model)."""
    t = pd.to_datetime(h["time"])
    rows = []
    for suf, lab in suffix_map.items():
        cols = {VARS[v]: h.get(f"{v}{suf}") for v in VARS}
        if all(c is None for c in cols.values()):
            continue
        df = pd.DataFrame({k: (v if v is not None else [None] * len(t)) for k, v in cols.items()}, index=t)
        df["src"] = lab
        rows.append(df)
    return pd.concat(rows) if rows else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-10-01")
    a = ap.parse_args()
    end = pd.Timestamp.now().normalize() - pd.Timedelta(days=1)
    out = []
    with httpx.Client(timeout=90) as client:
        for name, (lat, lon) in POINTS.items():
            parts = []
            for s in pd.date_range(a.start, end, freq="60D"):
                e = min(s + pd.Timedelta(days=59), end)
                base = {"latitude": lat, "longitude": lon, "start_date": s.date().isoformat(),
                        "end_date": e.date().isoformat(), "timezone": "UTC", "wind_speed_unit": "ms"}
                hv = [f"{v}_previous_day{d}" for v in VARS for d in (1, 2)]
                j = get(client, {**base, "hourly": ",".join(hv)})
                if j:
                    parts.append(frame(j["hourly"], {"_previous_day1": "day1", "_previous_day2": "day2"}))
                j = get(client, {**base, "hourly": ",".join(f"{v}_previous_day1" for v in VARS), "models": ",".join(MODELS)})
                if j:
                    parts.append(frame(j["hourly"], {f"_previous_day1_{m}": m for m in MODELS}))
                time.sleep(0.5)
            df = pd.concat(parts)
            df.insert(0, "point", name)
            out.append(df)
            ok = df.groupby("src").temp_c.apply(lambda x: x.notna().mean()).round(2).to_dict()
            first = df.dropna(subset=["temp_c"]).groupby("src").apply(lambda x: x.index.min().date()).to_dict()
            print(name, len(df), "acoperire", ok, "de la", first, flush=True)
    res = pd.concat(out).rename_axis("ts_utc")
    res.to_csv("weather_prevruns.csv.gz", compression="gzip")
    print("total", len(res))


if __name__ == "__main__":
    main()
