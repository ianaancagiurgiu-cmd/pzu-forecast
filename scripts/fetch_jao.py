"""Date flow-based Core (JAO Publication Tool, public, fara cont) -> jao_maxnetpos.csv.
Pozitiile nete maxime (cat poate exporta/importa fiecare zona) pe fiecare ora sau sfert de ora, din calculul final D-1.
Rulat in GitHub Actions (sesiunea de dezvoltare nu are acces la publicationtool.jao.eu).
  python scripts/fetch_jao.py probe          -> arata structura si daca ziua de maine e deja publicata
  python scripts/fetch_jao.py history [zile] -> istoric
"""
import sys, json, time
import pandas as pd
import requests

BASE = "https://publicationtool.jao.eu/core/api/data/"
H = {"User-Agent": "pzu-forecast research (github actions)", "Accept": "application/json"}


def get(ep, day):
    a = pd.Timestamp(day).tz_localize("Europe/Brussels").tz_convert("UTC")
    b = a + pd.Timedelta(days=1)
    f = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    for k in range(4):
        try:
            r = requests.get(BASE + ep, params={"FromUtc": f(a), "ToUtc": f(b)}, headers=H, timeout=60)
            if r.status_code == 200:
                j = r.json()
                return j.get("data", j) if isinstance(j, dict) else j
            print(ep, day, "HTTP", r.status_code, r.text[:200], flush=True)
        except Exception as e:
            print(ep, day, "eroare", e, flush=True)
        time.sleep(3 * (k + 1))
    return None


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "probe"
    now = pd.Timestamp.now(tz="Europe/Bucharest")
    if mode == "probe":
        print("acum (RO):", now)
        tom = (now + pd.Timedelta(days=1)).date(); yest = (now - pd.Timedelta(days=1)).date()
        for ep in ["maxNetPos", "maxExchanges", "shadowAuctionAtc"]:
            for d in [yest, tom]:
                rows = get(ep, d)
                n = len(rows) if isinstance(rows, list) else None
                print(f"== {ep} {d}: {n} randuri")
                if rows:
                    print(json.dumps(rows[0])[:1500])
        sys.exit(0)
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    out = []
    for i in range(days, -2, -1):
        d = (now - pd.Timedelta(days=i)).date()
        rows = get("maxNetPos", d)
        if rows:
            out.extend(rows)
        if i % 50 == 0:
            print(d, len(out), flush=True)
    df = pd.DataFrame(out)
    df.to_csv("jao_maxnetpos.csv", index=False)
    print(df.shape, list(df.columns)[:40])
    sys.exit(0 if len(df) > 1000 else 1)
