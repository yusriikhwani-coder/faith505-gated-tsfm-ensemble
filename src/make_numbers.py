# Turn the reproduced tables into the numbers and table rows used in the manuscript and the response letter.
import os, json, math
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
T = os.path.join(ROOT, "out", "tables")
S = json.load(open(os.path.join(T, "summary.json")))
P = {g: pd.read_csv(os.path.join(T, f"pairwise_{g}.csv")).set_index("method") for g in S}

def fp(p):
    """p-value as printed in the manuscript."""
    if p >= 0.0995: return f"{p:.2f}" if p < 0.995 else "1.00"
    if p >= 0.001: return f"{p:.3f}".rstrip("0") if p >= 0.01 else f"{p:.4f}"
    e = int(math.floor(math.log10(p))); m = p / 10 ** e
    return f"{m:.1f} × 10^{{−{-e}}}"
def fp3(p):
    if p >= 0.01: return f"{p:.3f}"
    if p >= 0.001: return f"{p:.4f}"
    e = int(math.floor(math.log10(p))); m = p / 10 ** e
    if round(m, 1) >= 10: m, e = m / 10, e + 1
    return f"{m:.1f} × 10^{{−{-e}}}"
def mc(x): return ("−" if x < -0.05 else "") + f"{abs(x):.1f}" if abs(x) >= 0.05 else "0.0"

f91, sk, ok, a93 = P["food91_20methods"], P["southkal51_20methods"], P["otherkal40_20methods"], P["all93_19methods"]
order = list(f91.sort_values("rank").index)
rows = [["**Proposed**", f"**{S['food91_20methods']['rank_proposed']:.2f}**", "—", "—", "—", "—", "—", "—"]]
for m in order:
    r = f91.loc[m]
    rows.append([("CRIM [@yuan2023]" if m == "CRIM" else m), f"{r['rank']:.2f}", f"{int(r["W"])}/{int(r["L"])}/{int(r["T"])}",
                 mc(r.median_change), fp3(r.p), fp3(sk.loc[m, "p"]), fp3(ok.loc[m, "p"]),
                 fp3(a93.loc[m, "p"]) if m in a93.index else "—"])
mean_prop = S["food91_20methods"]["mean_proposed"]
comp = [["**Proposed (DM selection + equal weights)**", "Level 0 and Level 1; Levels 2–3 tested but never accepted", f"**{mean_prop:.4f}**", "—", "—"]]
for m, what in [("Mean", "No selection"), ("Best validation member", "Selection of one member, no averaging"),
                ("Static GA w/o gate", "GA weights always used"), ("RAWE-GA w/o gate", "GA regime weights always used")]:
    r = f91.loc[m]
    comp.append([("Mean of all members" if m == "Mean" else m), what, f"{r.mean_MASE:.4f}", f"{int(r["W"])}/{int(r["L"])}/{int(r["T"])}", fp3(r.p)])
N = dict(TABLE6_ROWS=rows, TABLE9_ROWS=comp,
         F91_BEST_P=fp3(f91.loc["Best validation member", "p"]), F91_STATIC_P=fp3(f91.loc["Static GA w/o gate", "p"]),
         F91_CD=f"{S['food91_20methods']['cd']:.2f}")
json.dump(dict(N=N, S=S, F91=f91.reset_index().to_dict("records"), A93=a93.reset_index().to_dict("records"),
               SK=sk.reset_index().to_dict("records"), OK=ok.reset_index().to_dict("records")),
          open(os.path.join(T, "numbers_raw.json"), "w"), indent=1, default=float)
for r in N["TABLE6_ROWS"]: print(" | ".join(r))
for r in N["TABLE9_ROWS"]: print(" | ".join(r))
print({k: v for k, v in N.items() if not k.startswith("TABLE")})
