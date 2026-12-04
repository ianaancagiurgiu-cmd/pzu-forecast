"""Test: antrenare pe vremea "asa cum era prognozata cu o zi inainte" (Open-Meteo Previous Runs) in loc de
"historical forecast" (cea mai buna prognoza a zilei), si nesiguranta vremii (cat nu se inteleg 3 modele meteo).

Dimineata, la prognoza, avem doar prognoza de vreme de atunci. De aceea, in toate variantele "cinstite" ziua testata
foloseste vremea day1 (rularea de cu o zi inainte); difera doar pe ce vreme a invatat modelul.
  A0  antrenat pe historical, testat pe historical   (testul de pana acum, optimist)
  A   antrenat pe historical, testat pe day1          (~ productia de azi)
  B   antrenat pe day1, testat pe day1
  C   antrenat pe day2, testat pe day1
  D   B + nesiguranta vremii (abaterea standard intre ECMWF, ICON, GFS pe grupele importante)
  python scripts/prevruns_experiment.py <dir cu pzu.db si weather_prevruns.csv.gz> [zile]
"""
import sys, time, pickle
import numpy as np, pandas as pd
from pzu import db, features as F, pipeline, model as M, value as V, weather as W
from pzu.config import TZ

D = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
eng = db.get_engine(f"sqlite:///{D}/pzu.db")
inp, pr, nl = db.read_df(eng, db.forecasts_input), db.read_prices(eng), db.read_neighbor_load(eng)
wx_hist = db.read_weather(eng)
pv = pd.read_csv(f"{D}/weather_prevruns.csv.gz", parse_dates=["ts_utc"])
pv["timestamp"] = pv["ts_utc"].dt.tz_localize("UTC")
print("previous runs:", pv.groupby("src").apply(lambda x: (x.dropna(subset=["temp_c"]).timestamp.min().date(), round(x.temp_c.notna().mean(), 3))).to_dict(), flush=True)

def groups(src):
    return W.group_means(pv[pv.src == src].dropna(subset=["temp_c", "wind_ms"]))

def build(wx):
    return F.build_training_set(inp, pr, nload=nl, weather=wx)

Xh, y = build(wx_hist); X1, y1 = build(groups("day1")); X2, _ = build(groups("day2"))
wxc = [c for c in W.FEATURE_NAMES]
# nesiguranta: abaterea standard intre modele a mediei pe grupa, pe ora si media zilei
gm = {m: groups(m) for m in ("ecmwf_ifs025", "icon_seamless", "gfs_seamless")}
spread = pd.concat(gm, axis=1)
S = pd.DataFrame({f"wx_{g}_spread": spread.xs(g, axis=1, level=1).std(axis=1) for g in ("wind_nw", "wind_s", "rad_c", "t_eu")})
S15 = S.reindex(X1.index.floor("h")).set_axis(X1.index)
day = pd.Series(X1.index.tz_convert(TZ).date, index=X1.index)
for c in list(S15.columns):
    X1[c] = S15[c]; X1[c + "_zi"] = S15[c].groupby(day).transform("mean")
SPREAD = [c for c in X1.columns if c.endswith("_spread") or c.endswith("_spread_zi")]

# zile comune, cu vreme day1 completa
ok = X1[wxc].notna().all(axis=1) & X2.reindex(X1.index)[wxc].notna().all(axis=1) & Xh.reindex(X1.index)[wxc].notna().all(axis=1)
idx = X1.index[ok]
Xh, X1, X2, y = Xh.reindex(idx), X1.reindex(idx), X2.reindex(idx), y1.reindex(idx)
dates = pd.Series(idx.tz_convert(TZ).date, index=idx)
base = pipeline._main_cols(Xh, slice(None))
print("zile cu toate variantele:", dates.nunique(), dates.min(), "->", dates.max(), "| variabile", len(base), flush=True)

def walk(Xtr_all, Xte_all, cols, refit=7):
    days = sorted(dates.unique()); test = days[-N:]; out, m, last = [], None, -99
    for k, d in enumerate(test):
        trd = [x for x in days if x < d][-M.WINDOW_DAYS:]
        if len(trd) < 60: continue
        tr = dates.isin(trd).to_numpy(); te = (dates == d).to_numpy()
        if m is None or k - last >= refit:
            m = M.fit_pair(Xtr_all[tr], y[tr], cols); last = k
        out.append(pd.Series(m.predict(Xte_all.loc[te, cols]), index=idx[te]))
    return pd.concat(out)

P, t0 = {}, time.time()
for name, a, b, cols in [("A0 antrenat+testat pe historical (optimist)", Xh, Xh, base),
                         ("A  antrenat historical, testat day1 (~azi)", Xh, X1, base),
                         ("B  antrenat day1, testat day1", X1, X1, base),
                         ("C  antrenat day2, testat day1", X2, X1, base),
                         ("D  B + nesiguranta vremii", X1, X1, base + SPREAD)]:
    t = time.time(); P[name] = walk(a, b, cols); print(f"  {name} ({time.time()-t:.0f}s)", flush=True)
pickle.dump(P, open(f"{D}/prevruns_preds.pkl", "wb"))

R = pd.DataFrame(P); R["y"] = y.reindex(R.index); R = R.dropna(); R["date"] = dates.reindex(R.index).values
cnt = R.groupby("date").size(); R = R[R.date.isin(cnt[cnt >= 92].index)]
names = list(P)
mae = pd.DataFrame({n: (R[n] - R.y).abs().groupby(R.date).mean() for n in names})
b = V.Battery()
def bat(n):
    r = p = 0
    for d, g in R.groupby("date"):
        a = g.y.to_numpy(); c1, d1 = V.dispatch(g[n].to_numpy(), b); c2, d2 = V.dispatch(a, b)
        r += V.battery_revenue(c1, d1, a, b); p += V.battery_revenue(c2, d2, a, b)
    return 100 * r / p
win = mae.index[[pd.Timestamp(d).month in (11, 12, 1, 2) for d in mae.index]]
print(f"\nzile testate: {len(mae)} ({mae.index.min()} -> {mae.index.max()})")
print(f"{'':46s} {'MAE':>6s} {'iarna':>6s} {'ult30':>6s} {'ok20%':>6s} {'bat%':>6s}")
for n in names:
    ok20 = ((R[n] - R.y).abs() <= np.maximum(0.2 * R.y.abs(), 20)).mean()
    print(f"{n:46s} {mae[n].mean():6.2f} {mae[n][win].mean():6.2f} {mae[n].tail(30).mean():6.2f} {100*ok20:6.1f} {bat(n):6.1f}", flush=True)
ref = names[1]
print(f"\nfata de {ref.strip()}:")
for n in names[2:]:
    diff = mae[ref] - mae[n]; se = diff.std() / np.sqrt(len(diff)); h = len(diff) // 2
    print(f"{n:46s} castig {diff.mean():+5.2f} ± {1.96*se:.2f} | zile mai bune {int((diff>0).sum())}/{len(diff)} | jumatati {diff.iloc[:h].mean():+.2f}/{diff.iloc[h:].mean():+.2f}")
print(f"DONE ({time.time()-t0:.0f}s)")
