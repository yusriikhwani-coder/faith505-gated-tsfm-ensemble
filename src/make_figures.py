# Regenerates the data figures of the manuscript (Figs. 2 and 4-10) from the files in this repository.
#   python -I make_figures.py [output_dir]
# Inputs: data/ (PIHPS series, cached member forecasts), out/offline (CPU re-run), out/did (difference-in-differences),
# out/tables/per_series_mase.csv, and out/kaggle (outputs of the Kaggle runs: optimisers and calendar backtest).
import os, sys, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "legend.frameon": False, "pdf.fonttype": 42})
BLUE, ORANGE, GREY, RED = "#1f5fa8", "#dd8530", "#8a8a8a", "#c0392b"

EN = {"bawang_merah": "Shallot", "bawang_merah_ukuran_sedang": "Shallot, medium size", "bawang_putih": "Garlic",
      "bawang_putih_ukuran_sedang": "Garlic, medium size", "beras": "Rice", "beras_kualitas_bawah_i": "Rice, low grade I",
      "beras_kualitas_bawah_ii": "Rice, low grade II", "beras_kualitas_medium_i": "Rice, medium grade I",
      "beras_kualitas_medium_ii": "Rice, medium grade II", "beras_kualitas_super_i": "Rice, super grade I",
      "beras_kualitas_super_ii": "Rice, super grade II", "cabai_merah": "Red chili", "cabai_merah_besar": "Red chili, large",
      "cabai_merah_keriting": "Red chili, curly", "cabai_rawit": "Bird's-eye chili", "cabai_rawit_hijau": "Bird's-eye chili, green",
      "cabai_rawit_merah": "Bird's-eye chili, red", "daging_ayam": "Chicken meat", "daging_ayam_ras_segar": "Chicken meat, broiler, fresh",
      "daging_sapi": "Beef", "daging_sapi_kualitas_1": "Beef, grade 1", "daging_sapi_kualitas_2": "Beef, grade 2",
      "gula_pasir": "Sugar", "gula_pasir_kualitas_premium": "Sugar, premium", "gula_pasir_lokal": "Sugar, local",
      "minyak_goreng": "Cooking oil", "minyak_goreng_curah": "Cooking oil, bulk", "minyak_goreng_kemasan_bermerk_1": "Cooking oil, branded 1",
      "minyak_goreng_kemasan_bermerk_2": "Cooking oil, branded 2", "telur_ayam": "Chicken egg", "telur_ayam_ras_segar": "Chicken egg, broiler, fresh",
      "hujan_mingguan": "Rainfall"}
def label(ds):
    if ds == "ETTh1_OT": return "ETTh1"
    return EN.get(ds.replace("Banjarmasin_", ""), ds)
def kom_en(k):
    return EN.get(k.lower().replace(" ", "_"), k)
METH = {"RAWE-GA (usulan)": "Proposed", "RAWE-GA tanpa gerbang": "RAWE-GA w/o gate", "Median": "Median", "CRIM (EAAI 2023)": "CRIM",
        "Inverse-error": "Inverse-error", "Dinamis-error (ADE-sederhana)": "ADE", "Chronos-Bolt": "Chronos-Bolt", "Chronos-2": "Chronos-2",
        "Chronos-2+Kalender": "Chronos-2+Cal.", "Rata-rata": "Mean", "Stacking (ridge+)": "Stacking"}
MEMBER_EN = {"Chronos-2+Kalender": "Chronos-2+Cal."}

def panel(ax, letter): ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=11, ha="right", va="bottom")

def offline():
    h = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "out", "offline", "*.csv"))])
    return h, h.groupby(["dataset", "method"]).MASE.mean().unstack()

def banjarmasin_series(kom):
    d = pd.read_csv(os.path.join(ROOT, "data", "banjarmasin", "pihps_weekly_p21_r59.csv"), parse_dates=["date"])
    return d[d.komoditas == kom].set_index("date").harga.astype(float).sort_index().resample("W").mean().interpolate(limit_direction="both")

# ---------------------------------------------------------------- Fig. 2: four series with event weeks and splits
def fig2():
    from hijridate import Gregorian
    koms = [("Cabai Rawit", "(a) Bird's-eye chili"), ("Bawang Merah", "(b) Shallot"), ("Beras", "(c) Rice"), ("Minyak Goreng", "(d) Cooking oil")]
    fig, axs = plt.subplots(4, 1, figsize=(7.2, 6.6), sharex=True)
    for ax, (k, title) in zip(axs, koms):
        s = banjarmasin_series(k); n = len(s); a, b = int(n * 0.6), int(n * 0.8)
        for d in s.index:
            hj = Gregorian(d.year, d.month, d.day).to_hijri()
            if hj.month == 7 and hj.day <= 10: ax.axvspan(d - pd.Timedelta(days=6), d, color=ORANGE, alpha=0.45, lw=0)
            if hj.month == 3: ax.axvspan(d - pd.Timedelta(days=6), d, color="#9cc3a5", alpha=0.35, lw=0)
        ax.plot(s.index, s.values / 1000, color="#222222", lw=0.9)
        for i in (a, b): ax.axvline(s.index[i], color=GREY, ls="--", lw=0.8)
        ax.set_title(title, loc="left", fontsize=9); ax.set_ylabel("Thousand IDR")
        if k == "Cabai Rawit":
            for x0, x1, t in ((0, a, "train"), (a, b, "validation"), (b, n - 1, "test")):
                ax.text(s.index[(x0 + x1) // 2], 0.97, t, transform=ax.get_xaxis_transform(), ha="center", va="top", color=GREY)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=ORANGE, alpha=0.45), Patch(color="#9cc3a5", alpha=0.35)],
               ["Haul Guru Sekumpul weeks (1–10 Rajab)", "Maulid month (Rabi al-Awwal)"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(OUT, "en_fig2_series.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4: heatmap relative to the random walk
def fig4():
    h, t = offline()
    cols = list(METH)
    rel = 100 * (t[cols].div(t["Random walk"], axis=0) - 1)
    rel = rel.sort_values("RAWE-GA (usulan)", kind="mergesort")
    order = [d for d in ["ETTh1_OT", "Banjarmasin_hujan_mingguan"] if d in rel.index] + [d for d in rel.index if d not in ("ETTh1_OT", "Banjarmasin_hujan_mingguan")]
    rel = rel.loc[order]
    fig, ax = plt.subplots(figsize=(7.2, 8.6))
    im = ax.imshow(rel.values.clip(-40, 40), cmap="RdBu_r", norm=TwoSlopeNorm(0, -40, 40), aspect="auto")
    for i in range(rel.shape[0]):
        for j in range(rel.shape[1]):
            v = rel.values[i, j]
            if np.isfinite(v): ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 25 else "black")
    ax.set_yticks(range(len(rel))); ax.set_yticklabels([label(d) for d in rel.index], fontsize=7)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([METH[c] for c in cols], rotation=35, ha="right", fontsize=7)
    for s in ax.spines.values(): s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("MASE difference vs. random walk (%)")
    fig.savefig(os.path.join(OUT, "en_res_heatmap.png")); plt.close(fig)
    return rel

# ---------------------------------------------------------------- Fig. 5: gate behaviour
def fig5():
    h, t = offline()
    u = h[h.method == "RAWE-GA (usulan)"].groupby("dataset").model_dipakai.first()
    members = ["Random walk", "Chronos-Bolt", "Chronos-2", "Chronos-2+Kalender", "Mamba", "KAN"]
    cnt = {m: int(sum(m in s.split("+") if m != "Chronos-2+Kalender" else "Chronos-2+Kalender" in s for s in u)) for m in members}
    # "Chronos-2" must not count Chronos-2+Kalender
    cnt["Chronos-2"] = int(sum("Chronos-2" in s.replace("Chronos-2+Kalender", "") for s in u))
    nret = u.map(lambda s: len(s.replace("Chronos-2+Kalender", "C2CAL").split("+")))
    ps = pd.read_csv(os.path.join(ROOT, "out", "tables", "per_series_mase.csv"), index_col=0)
    bj = [d for d in ps.index if d.startswith("Banjarmasin_") and "hujan" not in d]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    ax = axs[0]; y = np.arange(len(members))[::-1]
    ax.barh(y, [cnt[m] for m in members], color=[BLUE] + ["#bcc8d9"] * 5)
    for yi, m in zip(y, members): ax.text(cnt[m] + 0.5, yi, str(cnt[m]), va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([MEMBER_EN.get(m, m) for m in members]); ax.set_xlabel("Series retaining the member"); ax.set_xlim(0, 36); panel(ax, "a")
    ax = axs[1]; vc = nret.value_counts().sort_index()
    rw1 = int(sum(s == "Random walk" for s in u))
    ax.bar(vc.index, vc.values, color="#bcc8d9", width=0.6); ax.bar([1], [rw1], color=BLUE, width=0.6)
    for x, v in vc.items(): ax.text(x, v + 0.3, str(v), ha="center", fontsize=8)
    ax.text(1.35, rw1 - 1, f"{rw1}: random\nwalk only", color=BLUE, fontsize=8, va="top")
    ax.set_xticks(vc.index); ax.set_xlabel("Members retained"); ax.set_ylabel("Number of series"); panel(ax, "b")
    ax = axs[2]; x, yv = ps.loc[bj, "Chronos-2"], ps.loc[bj, "Chronos-2+Cal."]
    ax.scatter(x, yv, s=10, color=ORANGE); lim = max(x.max(), yv.max()) * 1.08
    ax.plot([0, lim], [0, lim], ls="--", color=GREY, lw=0.8); ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("MASE Chronos-2"); ax.set_ylabel("MASE with calendar covariates"); panel(ax, "c")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "en_res_gerbang.png")); plt.close(fig)
    return cnt, vc.to_dict(), rw1

# ---------------------------------------------------------------- Fig. 6: bird's-eye chili forecasts
def fig6():
    s = banjarmasin_series("Cabai Rawit"); y = s.values; n = len(y); b = int(n * 0.8); H = 4
    tt = np.arange(b, n - H + 1)
    z = np.load(os.path.join(ROOT, "data", "cache", "Banjarmasin_cabai_rawit", "cache_preds.npz"), allow_pickle=True)
    names = [str(x) for x in z["names"]]; P = z["P_test"]
    rw = np.stack([np.repeat(y[t - 1], H) for t in tt])
    keep = ["Chronos-Bolt", "Chronos-2", "Mamba", "Chronos-2+Kalender"]          # retained with the random walk (Section 4.6)
    prop = (sum(P[names.index(k)] for k in keep) + rw) / (len(keep) + 1)
    cb = P[names.index("Chronos-Bolt")]
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
    for ax, h, ttl, L in zip(axs, (0, 3), ("One week ahead", "Four weeks ahead"), "ab"):
        dates = s.index[tt + h]
        ax.plot(dates, y[tt + h] / 1000, color="#222222", lw=1.6, label="Actual")
        ax.plot(dates, rw[:, h] / 1000, color=GREY, ls="--", lw=1, label="Random walk")
        ax.plot(dates, cb[:, h] / 1000, color="#4e9a62", ls=":", lw=1.1, label="Chronos-Bolt")
        ax.plot(dates, prop[:, h] / 1000, color=BLUE, lw=1.3, label="Proposed")
        ax.set_title(ttl, loc="left", fontsize=9); ax.set_ylabel("Thousand IDR/kg"); panel(ax, L)
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "en_res_prediksi.png")); plt.close(fig)
    scale = np.mean(np.abs(y[52:int(n * 0.6)] - y[:int(n * 0.6) - 52]))
    Yt = np.stack([y[t:t + H] for t in tt])
    return float(np.mean(np.abs(prop - Yt)) / scale)

# ---------------------------------------------------------------- Fig. 7: optimisers (Kaggle run)
OPT = {"BOGP": "BO-GP", "Random": "Random", "GA": "GA", "DE": "DE", "TPE": "TPE", "PSO": "PSO", "CMAES": "CMA-ES"}
OCOL = {"BO-GP": "#dd8530", "Random": "#8a8a8a", "GA": BLUE, "DE": "#8e6bbf", "TPE": "#c0506e", "PSO": "#b8a000", "CMA-ES": "#3a9e9a"}
def fig7():
    K = os.path.join(ROOT, "out", "kaggle", "Banjarmasin_cabai_rawit")
    conv = pd.read_csv(os.path.join(K, "konvergensi.csv"))
    hs = pd.read_csv(os.path.join(K, "hasil_semua.csv"))
    m2o = {"RAWE-BOGP": "BO-GP", "RAWE-Random": "Random", "RAWE-GA tanpa gerbang": "GA", "RAWE-DE": "DE", "RAWE-TPE": "TPE", "RAWE-PSO": "PSO", "RAWE-CMAES": "CMA-ES"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axs[0]
    for o, lab in OPT.items():
        c = conv[conv.optimizer == o]
        if c.empty: continue
        m = c.groupby("eval").best.mean()
        ax.plot(m.index, m.values, color=OCOL[lab], lw=1.6 if lab == "GA" else 1.0, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("Objective-function evaluations"); ax.set_ylabel("Validation fitness (MASE)")
    ax.legend(ncol=2, fontsize=7.5); panel(ax, "a")
    ax = axs[1]
    q = hs[hs.method.isin(m2o)].assign(o=lambda d: d.method.map(m2o)).groupby("o").MASE.agg(["mean", "std"]).sort_values("mean")
    yy = np.arange(len(q))[::-1]
    ax.errorbar(q["mean"], yy, xerr=q["std"], fmt="none", ecolor=GREY, capsize=3, lw=1)
    ax.scatter(q["mean"], yy, color=[OCOL[o] for o in q.index], zorder=3, s=22)
    ax.set_yticks(yy); ax.set_yticklabels(q.index); ax.set_xlabel("Test MASE (mean ± SD)"); panel(ax, "b")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "en_res_optimizer.png")); plt.close(fig)
    final = conv[conv["eval"] == conv["eval"].max()].groupby("optimizer").best.mean().rename(index=OPT)
    return final.round(4).to_dict(), q.round(4).to_dict()

# ---------------------------------------------------------------- Fig. 8: ablations on bird's-eye chili
ABL = {"RAWE-GA (usulan)": "Proposed (hierarchical)", "Ablasi: tanpa Mamba": "without Mamba", "Ablasi: regime NON-kausal (bocor)": "non-causal regimes",
       "Ablasi: tanpa KAN": "without KAN", "Ablasi: tanpa pemulusan (α=0)": "no smoothing (α = 0)", "Ablasi: hibrida kalender+data (tetap)": "hybrid calendar+data",
       "Ablasi: hanya regime kalender": "calendar regimes only", "Ablasi: tanpa Random walk": "without Random walk",
       "Ablasi: hanya gerbang heterogenitas": "heterogeneity gate only", "Ablasi: statis R=1": "static weights (R = 1)", "RAWE-GA tanpa gerbang": "RAWE-GA w/o gate",
       "Ablasi: R=4 tetap (data)": "R=4 fixed (data)", "Ablasi: tanpa Chronos-2": "without Chronos-2", "Ablasi: tanpa Chronos-Bolt": "without Chronos-Bolt",
       "Ablasi: tanpa shrinkage (s=1)": "no shrinkage (s = 1)", "Ablasi: tanpa Chronos-2+Kalender": "without Chronos-2+Cal.",
       "Ablasi: hanya regime data": "data regimes only", "Ablasi: R=3 tetap (data)": "R=3 fixed (data)", "Ablasi: R=2 tetap (data)": "R=2 fixed (data)"}
def fig8():
    h, t = offline()
    c = h[(h.dataset == "Banjarmasin_cabai_rawit") & h.method.isin(ABL)].groupby("method").MASE.agg(["mean", "std"])
    c = c.loc[["RAWE-GA (usulan)"] + [m for m in c.sort_values("mean").index if m != "RAWE-GA (usulan)"]]
    fig, ax = plt.subplots(figsize=(3.5, 4.6)); yy = np.arange(len(c))[::-1]
    cols = [BLUE if m == "RAWE-GA (usulan)" else ORANGE if (m.startswith("Ablasi: tanpa") and "shrinkage" not in m and "pemulusan" not in m) else "#222222" for m in c.index]
    ax.errorbar(c["mean"], yy, xerr=c["std"].fillna(0), fmt="none", ecolor=GREY, capsize=3, lw=1)
    ax.scatter(c["mean"], yy, color=cols, zorder=3, s=20)
    ax.axvline(c.loc["RAWE-GA (usulan)", "mean"], color=BLUE, ls="--", lw=1)
    ax.set_yticks(yy); ax.set_yticklabels([ABL[m] for m in c.index], fontsize=7.5); ax.set_xlabel("Test MASE (10 seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "en_res_ablasi.png")); plt.close(fig)
    return c.round(4)

# ---------------------------------------------------------------- Fig. 9: difference-in-differences
KOM_EN = {"Bawang Merah": "Shallot", "Bawang Putih": "Garlic", "Beras": "Rice", "Cabai Merah": "Red chili", "Cabai Rawit": "Bird's-eye chili",
          "Daging Ayam": "Chicken meat", "Daging Sapi": "Beef", "Gula Pasir": "Sugar", "Minyak Goreng": "Cooking oil", "Telur Ayam": "Chicken egg"}
def fig9():
    D = os.path.join(ROOT, "out", "did")
    eff = pd.read_csv(os.path.join(D, "did_calendar_effects.csv")); pl = pd.read_csv(os.path.join(D, "did_placebo_provinces.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, ev, ttl, L in ((axs[0], "haul", "Haul weeks (1–10 Rajab)", "a"), (axs[1], "maulid", "Maulid month (Rabi al-Awwal)", "b")):
        r = eff[(eff.event == ev) & (eff.scope == "all level-1 commodities")].iloc[0]
        v = np.sort(np.append(pl[pl.event == ev].beta_pp_per_week.values, r.beta_pp_per_week))
        cols = [RED if np.isclose(x, r.beta_pp_per_week) else "#a3acb9" for x in v]
        ax.scatter(v, np.arange(len(v)), color=cols, s=12, zorder=3); ax.axvline(0, color="#444444", lw=0.8)
        ax.set_yticks([]); ax.set_ylabel("Provinces (sorted)"); ax.set_xlabel("Extra weekly change (pp)")
        ax.text(0.97, 0.06, f"South Kalimantan\n{r.beta_pp_per_week:+.2f} pp, p = {r.p_randomisation:.2f}", color=RED, transform=ax.transAxes, ha="right", fontsize=7.5)
        ax.set_title(ttl, loc="left", fontsize=8.5); panel(ax, L)
    ax = axs[2]
    k = eff[(eff.event == "haul") & eff.scope.isin(KOM_EN)].sort_values("beta_pp_per_week")
    yy = np.arange(len(k))
    ax.hlines(yy, 0, k.beta_pp_per_week, color="#c9d3e0", lw=3); ax.scatter(k.beta_pp_per_week, yy, color=RED, zorder=3, s=18)
    for yi, (b, p) in enumerate(zip(k.beta_pp_per_week, k.p_randomisation)):
        ax.text(max(b, 0) + 0.35, yi, f"p={p:.2f}", va="center", fontsize=7)
    ax.axvline(0, color="#444444", lw=0.8); ax.set_yticks(yy); ax.set_yticklabels([KOM_EN[s] for s in k.scope], fontsize=7.5)
    ax.set_xlabel("Haul effect, South Kalimantan (pp)"); ax.set_xlim(min(-2, k.beta_pp_per_week.min() - 0.5), k.beta_pp_per_week.max() + 2.2); panel(ax, "c")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "en_fig_did.png")); plt.close(fig)
    return pl.groupby("event").size().to_dict()

# ---------------------------------------------------------------- Fig. 10: calendar backtest (Kaggle run)
EV = [("all", "All weeks"), ("normal", "Normal"), ("Haul Guru Sekumpul", "Haul"), ("Maulid (Rabiul Awal)", "Maulid"), ("Iduladha", "Eid al-Adha"),
      ("Ramadan", "Ramadan"), ("Lebaran", "Eid al-Fitr"), ("Natal-Tahun Baru", "Christmas–NY")]
def fig10():
    from scipy import stats
    bt = pd.read_csv(os.path.join(ROOT, "out", "kaggle", "backtest", "backtest_per_origin.csv"))
    bt = bt[(bt["Chronos-2"] > 0) & (bt["Chronos-2+Kalender"] > 0)].copy()
    bt["lr"] = np.log(bt["Chronos-2+Kalender"] / bt["Chronos-2"])
    vol = {k for k in bt.komoditas.unique() if any(s in k for s in ("Cabai", "Bawang Merah", "Daging Ayam"))}
    g = 100 * (np.exp(bt.groupby("komoditas").lr.mean()) - 1)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axs[0]; gs = g.sort_values(); yy = np.arange(len(gs))[::-1]
    ax.barh(yy, gs.values, color=[ORANGE if k in vol else "#9aa9bf" for k in gs.index])
    ax.set_yticks(yy); ax.set_yticklabels([kom_en(k) for k in gs.index], fontsize=7); ax.axvline(0, color="#222222", lw=0.8)
    ax.set_xlabel("Error change (%)"); panel(ax, "a")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=ORANGE), Patch(color="#9aa9bf")], ["Volatile", "Stable"], loc="center right")
    ax = axs[1]; xs = np.arange(len(EV)); res = {}
    for j, (ev, lab) in enumerate(EV):
        sub = bt if ev == "all" else bt[bt.peristiwa == ev]
        for off, grp, col in ((-0.18, True, ORANGE), (0.18, False, "#9aa9bf")):
            gg = 100 * (np.exp(sub[sub.komoditas.isin(vol) == grp].groupby("komoditas").lr.mean()) - 1)
            med = gg.median(); p = stats.wilcoxon(gg).pvalue
            ax.bar(j + off, med, width=0.36, color=col)
            if p < 0.05: ax.text(j + off, med + (0.8 if med >= 0 else -2.2), "*", ha="center", fontsize=9)
            res[(lab, "volatile" if grp else "stable")] = (round(med, 2), round(p, 4))
    ax.axhline(0, color="#222222", lw=0.8); ax.set_xticks(xs); ax.set_xticklabels([l for _, l in EV], rotation=35, ha="right")
    ax.set_ylabel("Median error change (%)"); panel(ax, "b")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "en_res_backtest.png")); plt.close(fig)
    return res

if __name__ == "__main__":
    fig2(); rel = fig4(); print("Fig. 5 counts:", fig5()); print("Fig. 6 proposed MASE (mean of 5 retained):", round(fig6(), 4))
    print("Fig. 7:", fig7()); print("Fig. 8:\n", fig8()); print("Fig. 9 placebo counts:", fig9()); print("Fig. 10:", fig10())
    print("figures in", OUT)
