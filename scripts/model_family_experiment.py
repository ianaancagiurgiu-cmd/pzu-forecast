"""Test (dec 2026, dupa ratarile din 7 si 10 dec): alt tip de model ar merge mai bine?

Variante, walk-forward pe ultimele N zile (fereastra 365 de zile, reantrenare saptamanala, la fel pentru toate):
  V0  modelul actual (LightGBM pereche nivel + schimbare)
  V1  LEAR: model liniar cu Lasso, cate unul pe fiecare ora, preturi transformate asinh (standardul din literatura,
      Lago et al. 2021); intrari: profilul orar RO din zilele D-1, D-2, D-3, D-7, profilul HU din D-1, plus aceleasi
      intrari exogene ca modelul actual (consum, vreme, vecini) si ziua saptamanii
  V2  media V0 + V1
  V3  V0 cu nivelul zilei tras 30% spre media ultimelor 3 zile (forma zilei ramane cea din model)
  (info) V1 cu fereastra scurta de 84 de zile (se adapteaza mai repede la un regim nou)
Ponderile (50/50, 30%) si ferestrele sunt fixate dinainte, nu alese dupa rezultate. LEAR are o protectie (intrari
taiate la +-6 abateri standard, iesirea la intervalul vazut la antrenare +-1 in scara asinh), altfel explodeaza.
  python scripts/model_family_experiment.py <dir cu pzu.db> [zile]
"""
import sys, time, pickle, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LassoLarsIC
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
hours = pd.Series(loc.hour, index=X.index)

# --- profile orare zilnice (RO, HU) din preturile cunoscute
def daily_profile(s):
    l = s.index.tz_convert(TZ)
    t = pd.Series(s.to_numpy(dtype=float)).groupby([np.asarray(l.date), np.asarray(l.hour)]).mean().unstack()
    return t.reindex(columns=range(24)).ffill(axis=1).bfill(axis=1)
ro_d, hu_d = daily_profile(prices["RO"].dropna()), daily_profile(prices["HU"].dropna())
all_days = pd.Index(sorted(set(ro_d.index) | set(dates.unique())))
ro_d, hu_d = ro_d.reindex(all_days), hu_d.reindex(all_days)

def lagged(tab, k, name):
    t = tab.copy(); t.index = [d + pd.Timedelta(days=k) for d in t.index]
    t.columns = [f"{name}_d{k}_h{h}" for h in range(24)]
    return t
LAGS = pd.concat([lagged(ro_d, 1, "ro"), lagged(ro_d, 2, "ro"), lagged(ro_d, 3, "ro"),
                  lagged(ro_d, 7, "ro"), lagged(hu_d, 1, "hu")], axis=1)
PRICE_COLS = list(LAGS.columns)
EXO = [c for c in base if c not in ("hour", "quarter", "day_of_week")]
XL = X[EXO].copy()
XL = XL.join(pd.DataFrame(LAGS.reindex(dates.values).to_numpy(), index=X.index, columns=PRICE_COLS))
for k in range(7):
    XL[f"dow{k}"] = (X["day_of_week"] == k).astype(float)
for q in range(1, 4):
    XL[f"q{q}"] = (X["quarter"] == q).astype(float) if "quarter" in X else 0.0
LCOLS = list(XL.columns)
mean3 = pd.Series({d: ro_d.loc[[d - pd.Timedelta(days=k) for k in (1, 2, 3)]].to_numpy().mean()
                   if all((d - pd.Timedelta(days=k)) in ro_d.index for k in (1, 2, 3)) else np.nan for d in all_days})

class LEAR:
    """Lasso pe fiecare ora; preturile (tinta si intrari) standardizate robust (mediana/MAD) si trecute prin asinh."""
    def __init__(self, Xtr, ytr, htr):
        p = ytr.to_numpy()
        self.med = np.nanmedian(p); self.mad = np.nanmedian(np.abs(p - self.med)) * 1.4826 or 1.0
        Z = self._tx(Xtr)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1).fillna(1)
        Z = ((Z - self.mu) / self.sd).fillna(0)
        t = np.arcsinh((p - self.med) / self.mad)
        self.lo, self.hi = np.nanmin(t) - 1, np.nanmax(t) + 1   # protectie: sinh exploda la extrapolari mari
        self.m = {}
        for h in range(24):
            sel = (htr == h).to_numpy() & ~np.isnan(t)
            if sel.sum() > 50:
                self.m[h] = LassoLarsIC(criterion="aic", max_iter=500).fit(Z[sel].to_numpy(), t[sel])
    def _tx(self, Xa):
        Z = Xa[LCOLS].copy()
        Z[PRICE_COLS] = np.arcsinh((Z[PRICE_COLS] - self.med) / self.mad)
        return Z
    def predict(self, Xte, hte):
        Z = ((self._tx(Xte) - self.mu) / self.sd).fillna(0).clip(-6, 6).to_numpy()
        out = np.full(len(Xte), np.nan)
        for h, m in self.m.items():
            sel = (hte == h).to_numpy()
            if sel.any():
                out[sel] = np.sinh(np.clip(m.predict(Z[sel]), self.lo, self.hi)) * self.mad + self.med
        return out

def walk(kind, window=M.WINDOW_DAYS, refit=7):
    days = sorted(dates.unique()); test = days[-N:]; out, m, last = [], None, -99
    for k, day in enumerate(test):
        tr_days = [d for d in days if d < day][-window:]
        tr = dates.isin(tr_days).to_numpy(); te = (dates == day).to_numpy()
        if m is None or k - last >= refit:
            m = M.fit_pair(X[tr], y[tr], base) if kind == "pair" else LEAR(XL[tr], y[tr], hours[tr]); last = k
        p = m.predict(X.loc[te, base]) if kind == "pair" else m.predict(XL[te], hours[te])
        out.append(pd.Series(p, index=X.index[te]))
    return pd.concat(out)

preds, t0 = {}, time.time()
def run(name, *a, **kw):
    t = time.time(); preds[name] = walk(*a, **kw); print(f"  {name} gata ({time.time()-t:.0f}s)", flush=True)
run("V0 model actual", "pair")
run("V1 LEAR (liniar)", "lear")
preds["V2 media V0 + LEAR"] = (preds["V0 model actual"] + preds["V1 LEAR (liniar)"]) / 2
v0 = preds["V0 model actual"]; dd = dates.reindex(v0.index)
lvl = v0.groupby(dd.values).transform("mean")
preds["V3 nivel 30% spre media 3 zile"] = v0 + 0.3 * (pd.Series(mean3.reindex(dd.values).to_numpy(), index=v0.index) - lvl).fillna(0)
run("(info) LEAR fereastra 84 zile", "lear", window=84)
pickle.dump(preds, open(f"{D}/family_preds.pkl", "wb"))

P = pd.DataFrame(preds); P["y"] = y.reindex(P.index); P = P.dropna()
P["date"] = dates.reindex(P.index).values
cnt = P.groupby("date").size(); P = P[P.date.isin(cnt[cnt >= 92].index)]
names = [c for c in P.columns if c not in ("y", "date")]
mae = pd.DataFrame({n: (P[n] - P.y).abs().groupby(P.date).mean() for n in names})
yd = P.groupby("date").y.mean()
prev = pd.Series(ro_d.mean(axis=1).reindex([d - pd.Timedelta(days=1) for d in yd.index]).to_numpy(), index=yd.index)
jump = yd.index[(yd / prev - 1).abs() > 0.2]; stable = yd.index[(yd / prev - 1).abs() <= 0.2]
high = yd.index[yd > yd.quantile(0.9)]
b = V.Battery()
def bat(n):
    r = p = 0
    for d, g in P.groupby("date"):
        a = g.y.to_numpy(); c1, d1 = V.dispatch(g[n].to_numpy(), b); c2, d2 = V.dispatch(a, b)
        r += V.battery_revenue(c1, d1, a, b); p += V.battery_revenue(c2, d2, a, b)
    return 100 * r / p
print(f"\nzile testate: {len(mae)} ({mae.index.min()} -> {mae.index.max()}); salt >20% fata de ieri: {len(jump)}; "
      f"stabile: {len(stable)}; cele mai scumpe 10%: {len(high)}")
print(f"{'':34s} {'MAE':>6s} {'salt':>6s} {'stabil':>6s} {'scumpe':>6s} {'ult30':>6s} {'7 dec':>6s} {'10dec':>6s} {'ok20%':>6s} {'bat%':>6s}")
for n in names:
    ok20 = ((P[n] - P.y).abs() <= np.maximum(0.2 * P.y.abs(), 20)).mean()
    g = lambda d: mae[n].get(pd.Timestamp(d).date(), np.nan)
    print(f"{n:34s} {mae[n].mean():6.2f} {mae[n][jump].mean():6.2f} {mae[n][stable].mean():6.2f} {mae[n][high].mean():6.2f} "
          f"{mae[n].tail(30).mean():6.2f} {g('2026-12-07'):6.1f} {g('2026-12-10'):6.1f} {100*ok20:6.1f} {bat(n):6.1f}", flush=True)
ref = names[0]
print()
for n in names[1:]:
    diff = mae[ref] - mae[n]; se = diff.std() / np.sqrt(len(diff)); h = len(diff) // 2
    dj = diff[jump]
    print(f"{n:34s} castig {diff.mean():+5.2f} ± {1.96*se:.2f} | zile mai bune {int((diff>0).sum())}/{len(diff)} | "
          f"jumatati {diff.iloc[:h].mean():+.2f}/{diff.iloc[h:].mean():+.2f} | zile cu salt {dj.mean():+.2f} ± {1.96*dj.std()/np.sqrt(len(dj)):.2f}")
print(f"DONE ({time.time()-t0:.0f}s)")
