# Conventional machine-learning baselines (SVR, random forest, XGBoost) and component baselines (best validation
# member, mean of all members) for all 93 series, on the same splits, origins and MASE scale as the main pipeline.
# Usage: python -I ml_baselines.py
import os, io, sys, json, contextlib, time
import numpy as np, pandas as pd
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.environ.setdefault("RAWE_DATA", os.path.join(ROOT, "data", "cache"))
ns = {"__name__": "rawe"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(os.path.join(HERE, "pipeline_core.py")).read(), "pipeline_core.py", "exec"), ns)
DATA = os.path.join(ROOT, "data"); CACHE = os.environ["RAWE_DATA"]
ns["LOADERS"]["openmeteo"] = lambda cfg: pd.read_csv(os.path.join(DATA, "rainfall_weekly_raw.csv"), index_col=0, parse_dates=True).iloc[:, 0].astype(float)
ns["LOADERS"]["etth1"] = lambda cfg: pd.read_csv(os.path.join(DATA, "etth1", "ETTh1.csv"), parse_dates=["date"]).set_index("date")["OT"].astype(float)

def datasets():
    kom = sorted(pd.read_csv(os.path.join(DATA, "banjarmasin", "pihps_weekly_p21_r59.csv")).komoditas.unique())
    ds = ns["pihps_banjarmasin_datasets"](kom)
    ds += [dict(name="ETTh1_OT", loader="etth1", H=24, m=24, L=96, W_options=[24, 48, 96]),
           dict(name="Banjarmasin_hujan_mingguan", loader="openmeteo", var="precipitation_sum", lat=-3.32, lon=114.59,
                start="2010-01-01", end="2026-10-31", resample="W", agg="sum", H=4, m=52, L=104,
                W_options=[8, 13, 26], origin_step=1, split=(0.6, 0.2, 0.2))]
    kota = pd.read_csv(os.path.join(DATA, "daftar_kota_pihps.csv"))
    pick = kota[(kota.province_id == 21) & (kota.regency_id != 59)]
    for key in ["Pontianak", "Palangka", "Samarinda", "Balikpapan"]:
        pick = pd.concat([pick, kota[kota.kota.str.contains(key, case=False)]])
    for _, r in pick.drop_duplicates().iterrows():
        for k in ["Beras", "Bawang Merah", "Bawang Putih", "Cabai Merah", "Cabai Rawit", "Daging Ayam", "Daging Sapi",
                  "Telur Ayam", "Gula Pasir", "Minyak Goreng"]:
            slug = ns["_re"].sub(r"[^A-Za-z0-9]+", "_", f"{r.kota}_{k}").strip("_")
            ds.append(dict(name=f"PIHPS_{slug}", loader="pihps_api", freq="weekly", province_id=int(r.province_id),
                           regency_id=int(r.regency_id), commodity=k, start="2018-01-01", end="2026-10-31",
                           resample="W", agg="mean", H=4, m=52, L=52, W_options=[8, 13, 26], origin_step=1,
                           split=(0.6, 0.2, 0.2), kota=r.kota))
    return ds

def prep(c):
    s = ns["prepare_series"](c); y = s.values.astype(float); n = len(y)
    H, m, L = c["H"], c["m"], c["L"]
    a, b = ns["make_splits"](n, c.get("split", ns["CONFIG"]["split"]))
    min_t = max(L, max(c["W_options"]), m); step = c.get("origin_step", H)
    tv, tt = ns["origins"](a, b, H, min_t, step), ns["origins"](b, n, H, min_t, step)
    return dict(y=y, H=H, L=L, a=a, tv=tv, tt=tt, scale=ns["mase_scale"](y[:a], m))

GRIDS = {"SVR": [dict(C=c, epsilon=e) for c in (0.3, 1.0, 3.0) for e in (0.05, 0.1)],
         "Random Forest": [dict(max_depth=d, min_samples_leaf=l) for d in (None, 8) for l in (1, 5)],
         "XGBoost": [dict(max_depth=d, learning_rate=r) for d in (3, 6) for r in (0.05, 0.1)]}
def make(name, hp):
    if name == "SVR": return MultiOutputRegressor(SVR(kernel="rbf", gamma="scale", **hp))
    if name == "Random Forest": return RandomForestRegressor(n_estimators=300, max_features=0.5, random_state=0, n_jobs=2, **hp)
    return MultiOutputRegressor(XGBRegressor(n_estimators=300, subsample=0.8, colsample_bytree=0.8, random_state=0,
                                             n_jobs=2, tree_method="hist", **hp))

OUT = os.path.join(ROOT, "out", "ml"); os.makedirs(OUT, exist_ok=True)
rows, tune = [], []
for c in datasets():
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        d = prep(c)
    y, H, L, a = d["y"], d["H"], d["L"], d["a"]
    W = lambda ts: np.stack([y[t - L:t] for t in ts])
    ttr = np.arange(L, a - H + 1)
    if len(ttr) > 3000: ttr = ttr[np.linspace(0, len(ttr) - 1, 3000).astype(int)]
    sd = np.std(np.diff(y[:a])) or 1.0
    norm = lambda X: ((X - X[:, -1:]) / sd, X[:, -1:])
    (Xtr, ltr), (Xv, lv), (Xt, lt) = norm(W(ttr)), norm(W(d["tv"])), norm(W(d["tt"]))
    Ytr = (np.stack([y[t:t + H] for t in ttr]) - ltr) / sd
    Yv = np.stack([y[t:t + H] for t in d["tv"]]); Yt = np.stack([y[t:t + H] for t in d["tt"]])
    for mname, grid in GRIDS.items():
        best = None
        for hp in grid:
            mdl = make(mname, hp).fit(Xtr, Ytr)
            mae = np.mean(np.abs(mdl.predict(Xv) * sd + lv - Yv))
            if best is None or mae < best[0]: best = (mae, hp, mdl)
        rows.append(dict(dataset=c["name"], method=mname, MASE=np.mean(np.abs(best[2].predict(Xt) * sd + lt - Yt)) / d["scale"]))
        tune.append(dict(dataset=c["name"], method=mname, hp=json.dumps(best[1]), val_MAE=best[0]))
    # components from the cached member forecasts, with the random walk added as in the main pipeline
    z = np.load(os.path.join(CACHE, c["name"], "cache_preds.npz"), allow_pickle=True)
    Pv, Pt, names = list(z["P_val"]), list(z["P_test"]), [str(x) for x in z["names"]]
    if "Random walk" not in names:
        Pv.append(np.stack([np.repeat(y[t - 1], H) for t in d["tv"]])); Pt.append(np.stack([np.repeat(y[t - 1], H) for t in d["tt"]]))
        names.append("Random walk")
    kb = int(np.argmin([np.mean(np.abs(p - Yv)) for p in Pv]))
    rows.append(dict(dataset=c["name"], method="Best member (validation)", MASE=np.mean(np.abs(Pt[kb] - Yt)) / d["scale"], member=names[kb]))
    rows.append(dict(dataset=c["name"], method="Mean of all members (recomputed)", MASE=np.mean(np.abs(np.mean(Pt, 0) - Yt)) / d["scale"]))
    print(f"{c['name']}: {time.time() - t0:.0f}s", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "ml_and_components.csv"), index=False)
pd.DataFrame(tune).to_csv(os.path.join(OUT, "ml_tuning.csv"), index=False)
print("done")
