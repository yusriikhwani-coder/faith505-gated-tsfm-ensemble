# Re-run the evaluation of the Banjarmasin series, rainfall and ETTh1 on CPU from the cached member forecasts
# (cache_preds.npz written by the Kaggle notebook), with the random walk as sixth member, as in the manuscript.
# Only the GA optimiser is run here (the optimiser comparison of the manuscript is not repeated).
# Usage: python -I run_offline.py [dataset-name ...]       (no names = all 33 datasets)
import os, io, sys, json, contextlib, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.environ.setdefault("RAWE_DATA", os.path.join(ROOT, "data", "cache"))
ns = {"__name__": "rawe"}
nb = json.load(open(os.path.join(HERE, "FAITH_Revisi_MultiKota.ipynb")))
cells = ["".join(c["source"]) for c in nb["cells"]]
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(os.path.join(HERE, "pipeline_core.py")).read(), "pipeline_core.py", "exec"), ns)
    exec(compile(cells[12] + "\n" + cells[13], "notebook_cells_9_10", "exec"), ns)

DATA = os.path.join(ROOT, "data")
def load_rain(cfg):                       # daily Open-Meteo precipitation saved by the Kaggle notebook
    d = pd.read_csv(os.path.join(DATA, "rainfall_weekly_raw.csv"), index_col=0, parse_dates=True)
    return d.iloc[:, 0].astype(float)
def load_etth1(cfg):                      # ETDataset ETTh1.csv (oil temperature)
    d = pd.read_csv(os.path.join(DATA, "etth1", "ETTh1.csv"), parse_dates=["date"]).set_index("date")
    return d["OT"].astype(float)
ns["LOADERS"]["openmeteo"] = load_rain; ns["LOADERS"]["etth1"] = load_etth1

CFG = dict(ns["CONFIG"]); CFG["optimizers"] = ["GA"]
kom = sorted(pd.read_csv(os.path.join(DATA, "banjarmasin", "pihps_weekly_p21_r59.csv")).komoditas.unique())
DS = ns["pihps_banjarmasin_datasets"](kom) + [d for d in ns["DATASETS"]] + [
    dict(name="ETTh1_OT", loader="etth1", H=24, m=24, L=96, W_options=[24, 48, 96]),
    dict(name="Banjarmasin_hujan_mingguan", loader="openmeteo", var="precipitation_sum", lat=-3.32, lon=114.59,
         start="2010-01-01", end="2026-10-31", resample="W", agg="sum", H=4, m=52, L=104, W_options=[8, 13, 26],
         origin_step=1, split=(0.6, 0.2, 0.2))]
seen = set(); DS = [d for d in DS if not (d["name"] in seen or seen.add(d["name"]))]
want = set(sys.argv[1:])
OUT = os.path.join(ROOT, "out", "offline"); os.makedirs(OUT, exist_ok=True)
for cfg_ds in DS:
    if want and cfg_ds["name"] not in want: continue
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        df, _ = ns["run_dataset"](cfg_ds, CFG)
    df.to_csv(os.path.join(OUT, f"{cfg_ds['name']}.csv"), index=False)
    u = df[df.method == "RAWE-GA (usulan)"]
    print(f"{cfg_ds['name']}: proposed MASE {u.MASE.mean():.4f}, level {sorted(u.tingkat.unique())}, "
          f"members {u.model_dipakai.iloc[0]} ({time.time()-t0:.0f}s)", flush=True)
