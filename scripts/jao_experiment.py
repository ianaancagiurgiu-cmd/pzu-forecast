"""Test (dec 2026): capacitatea interconexiunilor (JAO, flow-based Core) ajuta prognoza?
Intrari noi, pe ora, din calculul final D-1 publicat inainte de inchiderea pietei (maxNetPos):
  cat poate importa / exporta Romania (minRO, maxRO), Ungaria, Slovacia, Croatia, Austria, plus granita RO-BG din Core
  (RO_BG_VH), si schimbarea capacitatii de import a Romaniei fata de ziua precedenta.
Walk-forward ca in productie (fereastra 365 de zile, reantrenare saptamanala).
  python scripts/jao_experiment.py <dir cu pzu.db si jao_maxnetpos.csv.gz> [zile]
"""
import sys, time, warnings
import numpy as np, pandas as pd
from pzu import db, features as F, pipeline, model as M, value as V
from pzu.config import TZ

warnings.filterwarnings("ignore")
D = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
eng = db.get_engine(f"sqlite:///{D}/pzu.db")
prices = db.read_prices(eng)
X, y = F.build_training_set(db.read_df(eng, db.forecasts_input), prices,
                            nload=db.read_neighbor_load(eng), weather=db.read_weather(eng))
base = pipeline._main_cols(X, slice(None))
loc = X.index.tz_convert(TZ)
dates = pd.Series(loc.date, index=X.index)

J = pd.read_csv(f"{D}/jao_maxnetpos.csv.gz")
J["t"] = pd.to_datetime(J.dateTimeUtc, utc=True)
J = J.drop_duplicates("t").set_index("t").sort_index()
Z = ["RO", "HU", "SK", "HR", "AT", "RO_BG_VH"]
cols = {}
for z in Z:
    cols[f"jao_imp_{z}"] = -J[f"min{z}"]; cols[f"jao_exp_{z}"] = J[f"max{z}"]
JF = pd.DataFrame(cols)
JF["jao_imp_SE"] = JF[["jao_imp_RO", "jao_imp_HU", "jao_imp_HR"]].sum(axis=1)
# media zilei (zi locala) si schimbarea fata de ziua precedenta pentru importul Romaniei
jd = pd.Series(JF.index.tz_convert(TZ).date, index=JF.index)
dm = JF.jao_imp_RO.groupby(jd.values).mean()
JF["jao_imp_RO_day"] = dm.reindex(jd.values).to_numpy()
JF["jao_imp_RO_chg"] = JF.jao_imp_RO_day - dm.shift(1).reindex(jd.values).to_numpy()
# pe sferturi de ora: aceeasi valoare pe toata ora
hourly = X.index.floor("h")
JX = JF.reindex(hourly); JX.index = X.index
for c in JX.columns:
    X[c] = JX[c].to_numpy()
EXTRA = list(JF.columns)
cov = X[EXTRA[0]].notna().groupby(dates.values).mean()
print("acoperire JAO:", f"{(cov > 0.9).sum()} zile din {len(cov)}; prima zi {cov[cov > 0.9].index.min()}", flush=True)

def walk(cols, window=M.WINDOW_DAYS, refit=7):
    days = sorted(dates.unique()); test = days[-N:]; out, m, last = [], None, -99
    for k, day in enumerate(test):
        tr_days = [d for d in days if d < day][-window:]
        tr = dates.isin(tr_days).to_numpy(); te = (dates == day).to_numpy()
        if m is None or k - last >= refit:
            m = M.fit_pair(X[tr], y[tr], cols); last = k
        out.append(pd.Series(m.predict(X.loc[te, cols]), index=X.index[te]))
    return pd.concat(out)

preds = {}
def run(name, cols):
    t = time.time(); preds[name] = walk(cols); print(f"  {name} gata ({time.time()-t:.0f}s)", flush=True)
run("v3 (productie)", base)
run("+ JAO Romania", base + ["jao_imp_RO", "jao_exp_RO", "jao_imp_RO_day", "jao_imp_RO_chg", "jao_imp_RO_BG_VH", "jao_exp_RO_BG_VH"])
run("+ JAO RO + regiune", base + EXTRA)

P = pd.DataFrame(preds); P["y"] = y.reindex(P.index); P = P.dropna()
P["date"] = dates.reindex(P.index).values
cnt = P.groupby("date").size(); P = P[P.date.isin(cnt[cnt >= 92].index)]
names = [c for c in P.columns if c not in ("y", "date")]
mae = pd.DataFrame({n: (P[n] - P.y).abs().groupby(P.date).mean() for n in names})
yd = P.groupby("date").y.mean(); prev = yd.shift(1)
jump = yd.index[(yd / prev - 1).abs() > 0.15]
b = V.Battery()
def bat(n):
    r = p = 0
    for d, g in P.groupby("date"):
        a = g.y.to_numpy(); c1, d1 = V.dispatch(g[n].to_numpy(), b); c2, d2 = V.dispatch(a, b)
        r += V.battery_revenue(c1, d1, a, b); p += V.battery_revenue(c2, d2, a, b)
    return 100 * r / p
print(f"\nzile testate: {len(mae)} ({mae.index.min()} -> {mae.index.max()}); cu salt >15%: {len(jump)}")
print(f"{'':24s} {'MAE':>6s} {'ult30':>6s} {'salt':>6s} {'10dec':>6s} {'18dec':>6s} {'ok20%':>6s} {'bat%':>6s}")
for n in names:
    ok20 = ((P[n] - P.y).abs() <= np.maximum(0.2 * P.y.abs(), 20)).mean()
    g = lambda d: mae[n].get(pd.Timestamp(d).date(), np.nan)
    print(f"{n:24s} {mae[n].mean():6.2f} {mae[n].tail(30).mean():6.2f} {mae[n][jump].mean():6.2f} {g('2026-12-10'):6.1f} "
          f"{g('2026-12-18'):6.1f} {100*ok20:6.1f} {bat(n):6.1f}", flush=True)
ref = names[0]
print()
for n in names[1:]:
    diff = mae[ref] - mae[n]; se = diff.std() / np.sqrt(len(diff)); h = len(diff) // 2; dj = diff[jump]
    print(f"{n:24s} castig {diff.mean():+5.2f} ± {1.96*se:.2f} | zile mai bune {int((diff>0).sum())}/{len(diff)} | "
          f"jumatati {diff.iloc[:h].mean():+.2f}/{diff.iloc[h:].mean():+.2f} | zile cu salt {dj.mean():+.2f} ± {1.96*dj.std()/np.sqrt(len(dj)):.2f}")
