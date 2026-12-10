"""Test (dec 2026, dupa 10 dec: sud-estul s-a scumpit, vestul s-a ieftinit): ajuta vantul din SUD-ESTUL Europei?

Eroarea modelului corela -0,19 cu schimbarea vantului prognozat in BG/RS/Dobrogea si -0,22 cu schimbarea prognozei
de productie eoliana a Romaniei (ENTSO-E), pe 399 de zile. Modelul are `wx_wind_s`, dar acela amesteca IT_sud si ES.
  S0  modelul actual (v3)
  S1  + vantul din sud-est (BG, RS, RO_dobrogea; Open-Meteo, cunoscut dimineata): media zilei si schimbarea fata de ieri
  S2  + prognoza ENTSO-E de productie eoliana RO si schimbarea ei (limita superioara: NU e publicata dimineata)
  python scripts/se_wind_experiment.py <dir cu pzu.db> [zile]
"""
import sys, time, sqlite3
import numpy as np, pandas as pd
from pzu import db, features as F, pipeline, model as M
from pzu.config import TZ

D = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
eng = db.get_engine(f"sqlite:///{D}/pzu.db")
inputs = db.read_df(eng, db.forecasts_input)
X, y = F.build_training_set(inputs, db.read_prices(eng), nload=db.read_neighbor_load(eng), weather=db.read_weather(eng))
base = pipeline._main_cols(X, slice(None))
dates = pd.Series(X.index.tz_convert(TZ).date, index=X.index)

w = pd.read_sql("select * from weather_fc", sqlite3.connect(f"{D}/pzu.db"))
w["d"] = pd.to_datetime(w.timestamp, utc=True).dt.tz_convert(TZ).dt.date
se = w[w.point.isin(["BG", "RS", "RO_dobrogea"])].groupby("d").wind_ms.mean()
X["wx_wind_se_zi"] = se.reindex(dates.values).to_numpy()
X["wx_wind_se_chg"] = (se - se.shift(1)).reindex(dates.values).to_numpy()
tso = inputs["wind_forecast_mw"].reindex(X.index)
tso_d = tso.groupby(dates.values).mean()
X["ro_wind_tso"] = tso.to_numpy()
X["ro_wind_tso_chg"] = (tso_d - tso_d.shift(1)).reindex(dates.values).to_numpy()
S1 = ["wx_wind_se_zi", "wx_wind_se_chg"]; S2 = ["ro_wind_tso", "ro_wind_tso_chg"]

def walk(cols, refit=7):
    days = sorted(dates.unique()); test = days[-N:]; out, m, last = [], None, -99
    for k, day in enumerate(test):
        tr = dates.isin([d for d in days if d < day][-M.WINDOW_DAYS:]).to_numpy(); te = (dates == day).to_numpy()
        if m is None or k - last >= refit:
            m = M.fit_pair(X[tr], y[tr], cols); last = k
        out.append(pd.Series(m.predict(X.loc[te, cols]), index=X.index[te]))
    return pd.concat(out)

t0 = time.time(); preds = {}
for name, cols in [("S0 model actual", base), ("S1 + vant sud-est (dimineata)", base + S1),
                   ("S2 + eolian RO ENTSO-E (limita)", base + S2)]:
    t = time.time(); preds[name] = walk(cols); print(f"  {name} gata ({time.time()-t:.0f}s)", flush=True)
P = pd.DataFrame(preds); P["y"] = y.reindex(P.index); P = P.dropna(); P["date"] = dates.reindex(P.index).values
cnt = P.groupby("date").size(); P = P[P.date.isin(cnt[cnt >= 92].index)]
names = list(preds)
mae = pd.DataFrame({n: (P[n] - P.y).abs().groupby(P.date).mean() for n in names})
print(f"\nzile testate: {len(mae)} ({mae.index.min()} -> {mae.index.max()})")
for n in names:
    g = lambda d: mae[n].get(pd.Timestamp(d).date(), np.nan)
    print(f"{n:36s} MAE {mae[n].mean():6.2f} | ult30 {mae[n].tail(30).mean():6.2f} | 7 dec {g('2026-12-07'):6.1f} | 10 dec {g('2026-12-10'):6.1f}")
for n in names[1:]:
    diff = mae[names[0]] - mae[n]; se_ = diff.std() / np.sqrt(len(diff)); h = len(diff) // 2
    print(f"{n:36s} castig {diff.mean():+5.2f} ± {1.96*se_:.2f} | zile mai bune {int((diff>0).sum())}/{len(diff)} | "
          f"jumatati {diff.iloc[:h].mean():+.2f}/{diff.iloc[h:].mean():+.2f}")
print(f"DONE ({time.time()-t0:.0f}s)")
