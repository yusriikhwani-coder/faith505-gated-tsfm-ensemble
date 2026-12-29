# Revision 1 (FAITH #505): controlled simulation of WHEN the gate accepts GA weights (Level 2) and
# regime weights (Level 3). Uses the pipeline's own hierarchical_gated(), Problem and GA unchanged.
import os, io, contextlib, time, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("REPRO_OUT", os.path.join(HERE, "..", "out", "simulation")); os.makedirs(RES, exist_ok=True)
ns = {"__name__": "rawe"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(os.path.join(HERE, "pipeline_core.py")).read(), "pipeline_core.py", "exec"), ns)
CFG = dict(ns["CONFIG"]); W_OPTS = [8]

def make_case(scen, n_val, n_test, H, rng, p_reg=0.3):
    n = n_val + n_test
    reg = (rng.random(n) < p_reg).astype(int)                 # known-in-advance regime label (like a calendar event)
    Y = np.cumsum(rng.normal(0, 1, (n, H)), 1) + 100
    if scen == "S1 equal members":
        sig = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]); rho = 0.0
    elif scen == "S2 complementary members":
        sig = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]); rho = 0.9   # members 0 and 1 share most of their error
    else:  # "S3 regime-dependent members"
        sig = np.array([[0.5, 2.0], [1.2, 0.5], [1.0, 1.0]]); rho = 0.0
    z0 = rng.normal(size=(n, H)); z1 = rho * z0 + np.sqrt(1 - rho ** 2) * rng.normal(size=(n, H)); z2 = rng.normal(size=(n, H))
    E = np.stack([z0, z1, z2]) * sig[:, reg][:, :, None]
    P = Y[None] + E
    return P[:, :n_val], Y[:n_val], P[:, n_val:], Y[n_val:], reg[:n_val], reg[n_val:]

rows = []
SCEN = ["S1 equal members", "S2 complementary members", "S3 regime-dependent members"]
for scen in SCEN:
    for n_val in (90, 400):
        for rep in range(20):
            rng = np.random.default_rng(1000 * rep + n_val)
            Pv, Yv, Pt, Yt, rv, rt = make_case(scen, n_val, 400, 4, rng)
            labels = {}
            for R in range(1, CFG["r_max"] + 1):
                labels[(8, R, 0)] = (np.zeros(n_val, int), np.zeros(len(Yt), int))   # no data regimes
                labels[(8, R, 1)] = (rv, rt)                                          # "calendar" regimes
            with contextlib.redirect_stdout(io.StringIO()):
                pred, lvl, kept, _, _ = ns["hierarchical_gated"](Pv, Yv, Pt, Yt, labels, W_OPTS, 1.0, CFG, rep, 1,
                                                                 ["A", "B", "C"])
            mae = lambda p: float(np.mean(np.abs(p - Yt)))
            vbest = int(np.argmin(np.abs(Pv - Yv[None]).mean((1, 2))))
            keep_idx = [["A", "B", "C"].index(k) for k in kept]
            rows.append(dict(scenario=scen, n_val=n_val, rep=rep, level=lvl, kept="+".join(kept),
                             MAE_gated=mae(pred), MAE_level1=mae(Pt[keep_idx].mean(0)),
                             MAE_mean_all=mae(Pt.mean(0)), MAE_best_individual=mae(Pt[vbest])))
        print(scen, n_val, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "synthetic_gate.csv"), index=False)
summ = df.groupby(["scenario", "n_val"]).agg(
    level1=("level", lambda s: (s == 1).mean()), level2=("level", lambda s: (s == 2).mean()),
    level3=("level", lambda s: (s == 3).mean()), MAE_gated=("MAE_gated", "mean"), MAE_level1=("MAE_level1", "mean"),
    MAE_mean_all=("MAE_mean_all", "mean"), MAE_best_individual=("MAE_best_individual", "mean")).round(4)
summ.to_csv(os.path.join(RES, "synthetic_gate_summary.csv")); print(summ.to_string())
