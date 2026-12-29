# Pool the per-series results and compute the statistics reported in the manuscript:
# average ranks, Friedman test, Nemenyi critical difference, pairwise Wilcoxon signed-rank tests, component analysis,
# and the city table. Groups: food-price series (91), South Kalimantan (51), other Kalimantan cities (40), all 93.
# Usage: python -I evaluate.py
import os, glob, json
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(ROOT, "out", "tables"); os.makedirs(OUT, exist_ok=True)

MAP = {"RAWE-GA (usulan)": "Proposed", "Ablasi: statis R=1": "Static GA w/o gate", "RAWE-GA tanpa gerbang": "RAWE-GA w/o gate",
       "Median": "Median", "Random walk": "Random walk", "Inverse-error": "Inverse-error",
       "Dinamis-error (ADE-sederhana)": "ADE-style dynamic", "CRIM (EAAI 2023)": "CRIM", "Rata-rata": "Mean",
       "Chronos-2": "Chronos-2", "Stacking (ridge+)": "Stacking", "Chronos-Bolt": "Chronos-Bolt", "Mamba": "Mamba",
       "KAN": "KAN", "Seasonal naive": "Seasonal naive", "Chronos-2+Kalender": "Chronos-2+Cal.",
       "SVR": "SVR", "Random Forest": "Random forest", "XGBoost": "XGBoost", "Best member (validation)": "Best validation member"}

TIE_DECIMALS = 12

def load():
    parts = [pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "out", "offline", "*.csv"))]
    parts.append(pd.read_csv(os.path.join(ROOT, "data", "kaggle_multicity", "hasil_gabungan.csv")))
    h = pd.concat(parts, ignore_index=True)
    ml = pd.read_csv(os.path.join(ROOT, "out", "ml", "ml_and_components.csv"))
    h = pd.concat([h[["dataset", "method", "MASE", "tingkat", "model_dipakai"]], ml[["dataset", "method", "MASE"]]], ignore_index=True)
    h = h[h.method.isin(MAP)].assign(method=lambda d: d.method.map(MAP))
    t = h.groupby(["dataset", "method"]).MASE.mean().unstack()
    # forecasts that are identical up to floating-point error (about 1e-16) count as ties: round before ranking/testing
    return h, t.round(TIE_DECIMALS)

def region(d):
    if d.startswith("ETTh1") or "hujan" in d: return "cross-domain"
    if d.startswith("Banjarmasin_") or "Kotabaru" in d or "Tanjung" in d: return "South Kalimantan"
    return "Other Kalimantan"

def compare(t, methods):
    x = t[methods].dropna()
    ranks = x.rank(axis=1, method="average").mean()
    fr = stats.friedmanchisquare(*[x[m].values for m in methods])
    k, n = len(methods), len(x)
    cd = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    rows = []
    for m in methods:
        if m == "Proposed": continue
        a, b = x["Proposed"].values, x[m].values
        w, l = int((a < b).sum()), int((a > b).sum()); ti = len(a) - w - l
        p = stats.wilcoxon(a, b).pvalue if w + l > 0 else 1.0
        rows.append(dict(method=m, rank=ranks[m], W=w, L=l, T=ti, median_change=np.median((a / b - 1) * 100), p=p,
                         mean_MASE=b.mean()))
    res = pd.DataFrame(rows)
    # Holm step-down adjustment over the k - 1 comparisons with the proposed method
    o = np.argsort(res.p.values); m_ = len(o); adj = np.empty(m_); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m_ - i) * res.p.values[j])); adj[j] = run
    res["p_holm"] = adj
    res = res.sort_values("rank")
    return dict(n=n, k=k, friedman_p=fr.pvalue, cd=cd, rank_proposed=ranks["Proposed"],
                mean_proposed=x["Proposed"].mean(), table=res)

if __name__ == "__main__":
    h, t = load()
    t["region"] = [region(d) for d in t.index]
    t.to_csv(os.path.join(OUT, "per_series_mase.csv"))
    print("series:", len(t), t.region.value_counts().to_dict())
    m19 = [c for c in MAP.values() if c != "Chronos-2+Cal."]
    m20 = list(MAP.values())
    summary = {}
    for name, sub, meth in [("all93_19methods", t, m19), ("food91_20methods", t[t.region != "cross-domain"], m20),
                            ("southkal51_20methods", t[t.region == "South Kalimantan"], m20),
                            ("otherkal40_20methods", t[t.region == "Other Kalimantan"], m20)]:
        r = compare(sub, meth)
        r["table"].to_csv(os.path.join(OUT, f"pairwise_{name}.csv"), index=False)
        summary[name] = {k: v for k, v in r.items() if k != "table"}
        print(f"\n== {name}: n={r['n']} k={r['k']} Friedman p={r['friedman_p']:.3g} CD={r['cd']:.3f} "
              f"rank(proposed)={r['rank_proposed']:.2f} mean MASE(proposed)={r['mean_proposed']:.4f}")
        print(r["table"].round(4).to_string(index=False))
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    # gate levels and retained members
    u = h[h.method == "Proposed"]
    print("\nlevels selected:", u.tingkat.value_counts().to_dict(), "runs:", len(u))
    first = u.groupby("dataset").model_dipakai.agg(lambda s: s.iloc[0])
    print("RW-only series:", int((first == "Random walk").sum()), "of", len(first))
    # city table: mean test MASE and wins/losses/ties against the random walk
    city = lambda d: ("Banjarmasin" if d.startswith("Banjarmasin_") else d.split("_")[2] if d.startswith("PIHPS_") else None)
    f = t[t.region != "cross-domain"].copy(); f["city"] = [city(d) for d in f.index]
    cols = ["Proposed", "Best validation member", "Random walk", "Median", "Chronos-2", "SVR"]
    ct = f.groupby("city")[cols].mean().round(4)
    ct["n"] = f.groupby("city").size()
    ct["WLT_vs_RW"] = f.groupby("city").apply(lambda g: f"{int((g.Proposed < g['Random walk']).sum())}/"
                                              f"{int((g.Proposed > g['Random walk']).sum())}/"
                                              f"{int((g.Proposed == g['Random walk']).sum())}")
    ct.to_csv(os.path.join(OUT, "city_table.csv")); print(ct.to_string())
