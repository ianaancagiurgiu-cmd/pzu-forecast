"""Audit (dec 2026): doua idei noi, walk-forward ca in productie (fereastra 365 de zile, reantrenare saptamanala).
  A  forma zilei mai "intinsa": modelul are variatia din zi cu ~20% mai mica decat realitatea (live: abaterea
     standard in zi 45,6 fata de 57,2), deci p' = media zilei + k * (p - media zilei), k = 1,1 / 1,2 / 1,3
     (post-procesare, fara reantrenare)
  B  sarbatorile din regiune: modelul stie doar sarbatorile din Romania; adaugam sarbatorile legale din DE, AT, HU,
     BG, CZ, PL, numarul lor si perioada Craciun - Anul Nou (24 dec - 1 ian), toate cunoscute dinainte
  python scripts/audit_experiment.py <dir cu pzu.db> [zile]
"""
import sys, time, pickle, warnings
import numpy as np, pandas as pd, holidays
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

years = sorted(set(loc.year))
HOL = ["DE", "AT", "HU", "BG", "CZ", "PL"]
for z in HOL:
    cal = holidays.country_holidays(z, years=years)
    X[f"hol_{z}"] = np.array([d in cal for d in loc.date], dtype=int)
X["hol_region_n"] = X[[f"hol_{z}" for z in HOL]].sum(axis=1)
md = loc.month * 100 + loc.day
X["xmas_period"] = ((md >= 1224) | (md <= 101)).astype(int)
EXTRA = [f"hol_{z}" for z in HOL] + ["hol_region_n", "xmas_period"]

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
run("V0 model actual", base)
run("B + sarbatori regiune", base + EXTRA)
v0 = preds["V0 model actual"]; dd = dates.reindex(v0.index).values
lvl = v0.groupby(dd).transform("mean")
for k in (1.1, 1.2, 1.3):
    preds[f"A forma x{k}"] = lvl + k * (v0 - lvl)
pickle.dump(preds, open(f"{D}/audit_preds.pkl", "wb"))

P = pd.DataFrame(preds); P["y"] = y.reindex(P.index); P = P.dropna()
P["date"] = dates.reindex(P.index).values
cnt = P.groupby("date").size(); P = P[P.date.isin(cnt[cnt >= 92].index)]
names = [c for c in P.columns if c not in ("y", "date")]
mae = pd.DataFrame({n: (P[n] - P.y).abs().groupby(P.date).mean() for n in names})
dev = pd.DataFrame({n: (P[n].groupby(P.date).mean() / P.y.groupby(P.date).mean() - 1).abs() * 100 for n in names})
md_ = pd.Series([d.month * 100 + d.day for d in mae.index], index=mae.index)
xm = mae.index[(md_ >= 1220) | (md_ <= 106)]
hol_any = set(dates[(X[[f"hol_{z}" for z in HOL]].sum(axis=1) > 0) | (F.is_holiday(X.index).to_numpy())].values)
hd = [d for d in mae.index if d in hol_any]
b = V.Battery()
def bat(n):
    r = p = 0
    for d, g in P.groupby("date"):
        a = g.y.to_numpy(); c1, d1 = V.dispatch(g[n].to_numpy(), b); c2, d2 = V.dispatch(a, b)
        r += V.battery_revenue(c1, d1, a, b); p += V.battery_revenue(c2, d2, a, b)
    return 100 * r / p
sd_real = P.groupby("date").y.std().mean()
print(f"\nzile testate: {len(mae)} ({mae.index.min()} -> {mae.index.max()}); Craciun-Boboteaza: {len(xm)}; "
      f"zile cu sarbatoare in RO/regiune: {len(hd)}; abaterea standard reala in zi: {sd_real:.1f}")
print(f"{'':26s} {'MAE':>6s} {'ult30':>6s} {'xmas':>6s} {'sarb':>6s} {'dev zi%':>7s} {'ok20%':>6s} {'sd zi':>6s} {'bat%':>6s}")
for n in names:
    ok20 = ((P[n] - P.y).abs() <= np.maximum(0.2 * P.y.abs(), 20)).mean()
    print(f"{n:26s} {mae[n].mean():6.2f} {mae[n].tail(30).mean():6.2f} {mae[n][xm].mean():6.2f} {mae[n][hd].mean():6.2f} "
          f"{dev[n].mean():7.2f} {100*ok20:6.1f} {P.groupby('date')[n].std().mean():6.1f} {bat(n):6.1f}", flush=True)
ref = names[0]
print()
for n in names[1:]:
    diff = mae[ref] - mae[n]; se = diff.std() / np.sqrt(len(diff)); h = len(diff) // 2
    dx = diff[xm]
    print(f"{n:26s} castig {diff.mean():+5.2f} ± {1.96*se:.2f} | zile mai bune {int((diff>0).sum())}/{len(diff)} | "
          f"jumatati {diff.iloc[:h].mean():+.2f}/{diff.iloc[h:].mean():+.2f} | Craciun {dx.mean():+.2f} ± {1.96*dx.std()/np.sqrt(len(dx)):.2f}")
print("\nCraciun-Boboteaza, pe zile (MAE V0 / B, abaterea mediei zilei V0 %):")
for d in xm:
    yv = P.y[P.date == d].mean(); pv = P[ref][P.date == d].mean()
    print(f"  {d}  real {yv:6.1f}  V0 {pv:6.1f} ({100*(pv/yv-1):+5.1f}%)  MAE {mae[ref][d]:5.1f} / {mae['B + sarbatori regiune'][d]:5.1f}")
