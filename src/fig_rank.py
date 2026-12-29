# Average-rank figure with Nemenyi critical-difference band (food-price series), for the manuscript.
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
T = os.path.join(ROOT, "out", "tables")
def draw(group="food91_20methods", out="en_res_rank91.png", helpers=None):
    s = json.load(open(os.path.join(T, "summary.json")))[group]
    tab = pd.read_csv(os.path.join(T, f"pairwise_{group}.csv"))
    r = pd.concat([pd.DataFrame([dict(method="Proposed", rank=s["rank_proposed"])]), tab[["method", "rank"]]]).sort_values("rank")
    fig, ax = plt.subplots(figsize=(3.5, 4.2))
    y = np.arange(len(r))[::-1]
    lo, hi = s["rank_proposed"], s["rank_proposed"] + s["cd"]
    ax.axvspan(lo, hi, color="#d9e6f2", zorder=0, lw=0)
    ml = {"SVR", "Random forest", "XGBoost"}
    cols = ["#c0392b" if m == "Proposed" else ("#e67e22" if m in ml else "#4d6a8a") for m in r.method]
    ax.scatter(r["rank"], y, c=cols, s=16, zorder=3)
    ax.hlines(y, 1, r["rank"], color="#c9d3df", lw=1, zorder=2)
    ax.set_yticks(y); ax.set_yticklabels(r.method)
    ax.set_xlabel("Average rank (1 = lowest MASE)")
    ax.set_xlim(1, max(r["rank"]) + 0.8)
    ax.text(hi + 0.15, y[0] - 0.1, f"CD = {s['cd']:.2f}", fontsize=7, va="top", color="#2c3e50")
    ax.margins(y=0.02)
    fig.tight_layout()
    fig.savefig(out, dpi=400)
    return fig
if __name__ == "__main__":
    draw(*(sys.argv[1:3] if len(sys.argv) > 2 else []))
