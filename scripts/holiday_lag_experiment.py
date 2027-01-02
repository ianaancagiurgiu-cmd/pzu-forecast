"""Test (ian 2027, dupa 1 si 2 ian): cum tratam ziua de dupa o sarbatoare?
  V0  modelul actual
  B   + indicatori: ieri a fost sarbatoare / weekend, acum 7 zile a fost sarbatoare
  C   cand ieri a fost sarbatoare, preturile "de ieri" sunt inlocuite cu cele de alaltaieri (la antrenare si la prognoza)
  D   media V0 + C (doar in zilele de dupa sarbatoare; altfel V0)
Walk-forward ca in productie (fereastra 365 de zile, reantrenare saptamanala).
  python scripts/holiday_lag_experiment.py <dir cu pzu.db> [zile]
"""
import sys, time, warnings
import numpy as np, pandas as pd
from pzu import db, features as F, pipeline, model as M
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
day = pd.DatetimeIndex(loc.date)
def hol(k):
    ix = (day - pd.Timedelta(days=k)).tz_localize(TZ) + pd.Timedelta(hours=12)
    return F.is_holiday(ix).to_numpy()
h0, h1, h7 = hol(0), hol(1), hol(7)
XB = X.copy()
XB["hol_lag1"] = h1.astype(int); XB["hol_lag7"] = h7.astype(int)
XB["weekend_lag1"] = ((day - pd.Timedelta(days=1)).dayofweek >= 5).astype(int)
lag1 = [c for c in base if c.endswith("lag_24h") or c.endswith("lag24h")]
XC = X.copy()
prev = X[lag1].reindex(X.index - pd.Timedelta(hours=24)); prev.index = X.index
sel = h1 & prev.notna().any(axis=1).to_numpy()
XC.loc[sel, lag1] = prev.loc[sel, lag1]
print("coloane inlocuite:", len(lag1), "| zile dupa sarbatoare:", dates[h1].nunique(), flush=True)

def walk(XX, cols, window=M.WINDOW_DAYS, refit=7):
    days = sorted(dates.unique()); test = days[-N:]; out, m, last = [], None, -99
    for k, d in enumerate(test):
        tr = dates.isin([t for t in days if t < d][-window:]).to_numpy(); te = (dates == d).to_numpy()
        if m is None or k - last >= refit:
            m = M.fit_pair(XX[tr], y[tr], cols); last = k
        out.append(pd.Series(m.predict(XX.loc[te, cols]), index=X.index[te]))
    return pd.concat(out)

preds = {}
def run(name, XX, cols):
    t = time.time(); preds[name] = walk(XX, cols); print(f"  {name} gata ({time.time()-t:.0f}s)", flush=True)
run("V0 model actual", X, base)
run("B indicatori", XB, base + ["hol_lag1", "hol_lag7", "weekend_lag1"])
run("C alaltaieri", XC, base)
after = pd.Series(h1, index=X.index).reindex(preds["V0 model actual"].index)
preds["D media V0 + C"] = preds["V0 model actual"].where(~after, (preds["V0 model actual"] + preds["C alaltaieri"]) / 2)

P = pd.DataFrame(preds); P["y"] = y.reindex(P.index); P = P.dropna()
P["date"] = dates.reindex(P.index).values
cnt = P.groupby("date").size(); P = P[P.date.isin(cnt[cnt >= 92].index)]
names = list(preds)
mae = pd.DataFrame({n: (P[n] - P.y).abs().groupby(P.date).mean() for n in names})
d_after = [d for d in mae.index if d in set(dates[h1])]
d_hol = [d for d in mae.index if d in set(dates[h0])]
print(f"\nzile testate: {len(mae)} ({mae.index.min()} -> {mae.index.max()}); sarbatori: {len(d_hol)}; dupa sarbatoare: {len(d_after)}")
print(f"{'':20s} {'MAE':>6s} {'sarb':>6s} {'dupa':>6s} {'1ian':>6s} {'2ian':>6s}")
for n in names:
    g = lambda d: mae[n].get(pd.Timestamp(d).date(), np.nan)
    print(f"{n:20s} {mae[n].mean():6.2f} {mae[n][d_hol].mean():6.2f} {mae[n][d_after].mean():6.2f} {g('2027-01-01'):6.1f} {g('2027-01-02'):6.1f}")
for n in names[1:]:
    for lbl, ix in (("toate", mae.index), ("dupa sarbatoare", d_after)):
        diff = (mae[names[0]] - mae[n])[ix]
        print(f"{n:20s} {lbl:16s} castig {diff.mean():+5.2f} ± {1.96*diff.std()/np.sqrt(len(diff)):.2f} | mai bun in {int((diff>0).sum())}/{len(diff)}")
