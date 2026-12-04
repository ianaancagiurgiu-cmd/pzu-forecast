"""Test (dec 2026, dupa saltul de pe 3 dec la 524 EUR/MWh): poate modelul invata mai bine zilele reci si scumpe?

Variante, fiecare walk-forward pe ultimele N zile (fereastra 365 de zile, reantrenare saptamanala, ca in productie):
  V0  modelul actual (v3)
  V1  + indicator "frig si fara vant" (grade de incalzire in Europa x lipsa vantului din nord-vest)
  V2  + pretul gazului TTF (ultima inchidere cunoscuta dimineata: ziua D-2) si schimbarea lui pe 7 zile
  V3  model "relativ": prezice raportul pret / media ultimelor 7 zile (poate depasi nivelurile vazute in trecut)
  V4  media V0 + V3
  V5  media (V0 + frig + gaz) si (V3 + frig + gaz)
  python scripts/cold_spike_experiment.py <dir cu pzu.db [si gas_ttf.csv]> [zile]
"""
import os, sys, time, pickle
import numpy as np, pandas as pd
from pzu import db, features as F, pipeline, model as M, value as V
from pzu.config import TZ

D = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
eng = db.get_engine(f"sqlite:///{D}/pzu.db")
X, y = F.build_training_set(db.read_df(eng, db.forecasts_input), db.read_prices(eng),
                            nload=db.read_neighbor_load(eng), weather=db.read_weather(eng))
base = pipeline._main_cols(X, slice(None))
dates = pd.Series(X.index.tz_convert(TZ).date, index=X.index)

# --- frig si fara vant
hdd = (15 - X["wx_t_eu_zi"]).clip(lower=0)
X["wx_hdd_eu"] = hdd
X["wx_dunkel"] = hdd * (8 - X["wx_wind_nw_zi"]).clip(lower=0)
X["wx_dunkel_h"] = (15 - X["wx_t_eu"]).clip(lower=0) * (8 - X["wx_wind_nw"]).clip(lower=0)
COLD = ["wx_hdd_eu", "wx_dunkel", "wx_dunkel_h"]

# --- gaz: inchiderea din D-2 (dimineata lui D-1 ultima cunoscuta e cea din D-2)
GAS = []
gp = f"{D}/gas_ttf.csv"
if os.path.exists(gp):
    g = pd.read_csv(gp); g.columns = ["date", "ttf"]
    g["date"] = pd.to_datetime(g["date"]).dt.date
    g = g.dropna().set_index("date")["ttf"].sort_index()
    print("gaz TTF:", g.index.min(), "->", g.index.max(), "| ultimele:", g.tail(5).round(1).to_dict(), flush=True)
    cal = pd.Series(g.values, index=pd.to_datetime(list(g.index)))
    full = cal.reindex(pd.date_range(cal.index.min(), pd.Timestamp(max(dates)) + pd.Timedelta(days=1))).ffill()
    known = full.shift(2)                              # ziua D foloseste valoarea din D-2
    dts = pd.to_datetime(dates.values)
    X["gas_ttf"] = known.reindex(dts).to_numpy()
    X["gas_chg7"] = (known - known.shift(7)).reindex(dts).to_numpy()
    GAS = ["gas_ttf", "gas_chg7"]
    print("acoperire gaz:", round(X["gas_ttf"].notna().mean(), 3), flush=True)

L = X["price_rolling_mean_7d"].clip(lower=30)

class Ratio:
    def __init__(self, Xtr, ytr, cols):
        ok = (Xtr["price_rolling_mean_7d"].notna() & ytr.notna()).to_numpy()
        lv = Xtr["price_rolling_mean_7d"].clip(lower=30)
        self.m = M.fit(Xtr[ok], (ytr / lv)[ok], cols); self.cols = cols
    def predict(self, Xte):
        return self.m.predict(Xte[self.cols]) * Xte["price_rolling_mean_7d"].clip(lower=30).to_numpy()

def walk(kind, cols, refit=7):
    days = sorted(dates.unique()); test = days[-N:]; out, m, last = [], None, -99
    for k, day in enumerate(test):
        tr_days = [d for d in days if d < day][-M.WINDOW_DAYS:]
        tr = dates.isin(tr_days).to_numpy(); te = (dates == day).to_numpy()
        if m is None or k - last >= refit:
            m = M.fit_pair(X[tr], y[tr], cols) if kind == "pair" else Ratio(X[tr], y[tr], cols); last = k
        p = m.predict(X.loc[te, cols]) if kind == "pair" else m.predict(X.loc[te])
        out.append(pd.Series(p, index=X.index[te]))
    return pd.concat(out)

preds, t0 = {}, time.time()
def run(name, kind, cols):
    t = time.time(); preds[name] = walk(kind, cols); print(f"  {name} gata ({time.time()-t:.0f}s)", flush=True)
run("V0 model actual (v3)", "pair", base)
run("V1 + frig si fara vant", "pair", base + COLD)
if GAS: run("V2 + gaz", "pair", base + GAS)
run("V3 model relativ", "ratio", base)
preds["V4 media v3 + relativ"] = (preds["V0 model actual (v3)"] + preds["V3 model relativ"]) / 2
ext = base + COLD + GAS
run("_pe+", "pair", ext); run("_re+", "ratio", ext)
preds["V5 media (v3 + relativ), cu frig + gaz"] = (preds.pop("_pe+") + preds.pop("_re+")) / 2
pickle.dump(preds, open(f"{D}/cold_preds.pkl", "wb"))

P = pd.DataFrame(preds); P["y"] = y.reindex(P.index); P = P.dropna()
P["date"] = dates.reindex(P.index).values
cnt = P.groupby("date").size(); P = P[P.date.isin(cnt[cnt >= 92].index)]
names = [c for c in P.columns if c not in ("y", "date")]
mae = pd.DataFrame({n: (P[n] - P.y).abs().groupby(P.date).mean() for n in names})
yd = P.groupby("date").y.mean()
b = V.Battery()
def bat(n, sel):
    r = p = 0
    for d, g in P[P.date.isin(sel)].groupby("date"):
        a = g.y.to_numpy(); c1, d1 = V.dispatch(g[n].to_numpy(), b); c2, d2 = V.dispatch(a, b)
        r += V.battery_revenue(c1, d1, a, b); p += V.battery_revenue(c2, d2, a, b)
    return 100 * r / p
cold = mae.index[[pd.Timestamp(d).month in (11, 12, 1, 2) for d in mae.index]]
high = yd.index[yd > yd.quantile(0.9)]
print(f"\nzile testate: {len(mae)} ({mae.index.min()} -> {mae.index.max()}); iarna: {len(cold)}; cele mai scumpe 10%: {len(high)} (> {yd.quantile(0.9):.0f} EUR/MWh)")
print(f"{'':44s} {'MAE':>6s} {'iarna':>6s} {'scumpe':>6s} {'ult30':>6s} {'3 dec':>6s} {'4 dec':>6s} {'ok20%':>6s} {'bat%':>6s}")
for n in names:
    ok20 = ((P[n] - P.y).abs() <= np.maximum(0.2 * P.y.abs(), 20)).mean()
    g = lambda d: mae[n].get(pd.Timestamp(d).date(), np.nan)
    print(f"{n:44s} {mae[n].mean():6.2f} {mae[n][cold].mean():6.2f} {mae[n][high].mean():6.2f} {mae[n].tail(30).mean():6.2f} "
          f"{g('2026-12-03'):6.1f} {g('2026-12-04'):6.1f} {100*ok20:6.1f} {bat(n, mae.index):6.1f}", flush=True)
ref = names[0]
print()
for n in names[1:]:
    diff = mae[ref] - mae[n]; se = diff.std() / np.sqrt(len(diff)); h = len(diff) // 2
    dc = diff[cold]
    print(f"{n:44s} castig {diff.mean():+5.2f} ± {1.96*se:.2f} | zile mai bune {int((diff>0).sum())}/{len(diff)} | "
          f"jumatati {diff.iloc[:h].mean():+.2f}/{diff.iloc[h:].mean():+.2f} | iarna {dc.mean():+.2f} ± {1.96*dc.std()/np.sqrt(len(dc)):.2f}")
print(f"DONE ({time.time()-t0:.0f}s)")
