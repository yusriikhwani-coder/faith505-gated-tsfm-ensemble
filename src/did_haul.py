# Revision 1 (FAITH #505): does Haul Guru Sekumpul (and Maulid) move food prices in South Kalimantan more
# than elsewhere in Indonesia in the same weeks?  Difference-in-differences on PIHPS weekly prices of all cities,
# with commodity-by-week fixed effects (absorb national shocks and national holidays) and city-by-commodity
# fixed effects; inference by randomisation over provinces (placebo "treated" provinces) and placebo timing.
import os, sys, numpy as np, pandas as pd
from hijridate import Gregorian

def run(csv_path, out_dir, treated_prov=21, commodities=None, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path, parse_dates=["date"])
    if commodities: df = df[df.komoditas.isin(commodities)]
    df = df.dropna(subset=["harga"])
    # weekly series per city and commodity, short gaps (<=2 weeks) interpolated
    w = (df.groupby(["province_id", "regency_id", "komoditas", pd.Grouper(key="date", freq="W")]).harga.mean()
           .groupby(level=[0, 1, 2]).apply(lambda s: s.droplevel([0, 1, 2]).interpolate(limit=2))).reset_index()
    w = w.sort_values(["province_id", "regency_id", "komoditas", "date"])
    w["dlog"] = 100 * w.groupby(["province_id", "regency_id", "komoditas"]).harga.transform(lambda s: np.log(s).diff())
    w = w.dropna(subset=["dlog"])
    # winsorise extreme weekly changes (data errors) at the 0.5/99.5 percentiles per commodity
    lo = w.groupby("komoditas").dlog.transform(lambda s: s.quantile(0.005))
    hi = w.groupby("komoditas").dlog.transform(lambda s: s.quantile(0.995))
    w["dlog"] = w.dlog.clip(lo, hi)
    # Hijri calendar of each week-ending date
    dates = pd.Series(sorted(w.date.unique()))
    hij = {d: Gregorian(d.year, d.month, d.day).to_hijri() for d in dates}
    w["haul"] = w.date.map(lambda d: int(hij[d].month == 7 and hij[d].day <= 10))
    w["maulid"] = w.date.map(lambda d: int(hij[d].month == 3))
    w["treated"] = (w.province_id == treated_prov).astype(int)
    # two-way demeaning: remove commodity-week means (national shocks), then city-commodity means
    w["y1"] = w.dlog - w.groupby(["komoditas", "date"]).dlog.transform("mean")
    w["y2"] = w.y1 - w.groupby(["province_id", "regency_id", "komoditas"]).y1.transform("mean")

    def beta(frame, event, treat_col="treated"):
        x = frame[treat_col] * frame[event]
        # FWL: residualise the regressor on the same fixed effects
        tmp = frame[["komoditas", "date", "province_id", "regency_id"]].copy(); tmp["x"] = x.values
        tmp["x1"] = tmp.x - tmp.groupby(["komoditas", "date"]).x.transform("mean")
        tmp["x2"] = tmp.x1 - tmp.groupby(["province_id", "regency_id", "komoditas"]).x1.transform("mean")
        return float((tmp.x2 * frame.y2.values).sum() / (tmp.x2 ** 2).sum())

    rows, plac_rows = [], []
    rng = np.random.default_rng(seed)
    provs = sorted(w.province_id.unique())
    for event in ("haul", "maulid"):
        b = beta(w, event)
        # randomisation inference over provinces: each other province pretends to be "treated"
        placebo = []
        for p in provs:
            if p == treated_prov: continue
            ww = w.assign(tp=(w.province_id == p).astype(int))
            placebo.append(beta(ww, event, "tp"))
            plac_rows.append(dict(event=event, scope="all level-1 commodities", province_id=p, beta_pp_per_week=placebo[-1]))
        placebo = np.array(placebo)
        p_ri = float((np.abs(placebo) >= abs(b)).mean())
        rank = int((placebo >= b).sum()) + 1
        rows.append(dict(event=event, scope="all level-1 commodities", beta_pp_per_week=b, placebo_provinces=len(placebo),
                         p_randomisation=p_ri, rank_among_provinces=f"{rank}/{len(placebo)+1}",
                         n_obs=len(w), n_cities=w.groupby(["province_id", "regency_id"]).ngroups))
        for kom in sorted(w.komoditas.unique()):
            wk = w[w.komoditas == kom]
            bk = beta(wk, event)
            pk = np.array([beta(wk.assign(tp=(wk.province_id == p).astype(int)), event, "tp") for p in provs if p != treated_prov])
            rows.append(dict(event=event, scope=kom, beta_pp_per_week=bk, placebo_provinces=len(pk),
                             p_randomisation=float((np.abs(pk) >= abs(bk)).mean())))
        # per treated city (distance gradient from Martapura)
        for (pid, rid), wc in w[w.treated == 1].groupby(["province_id", "regency_id"]):
            ww = w[(w.treated == 0) | ((w.province_id == pid) & (w.regency_id == rid))]
            rows.append(dict(event=event, scope=f"city {rid}", beta_pp_per_week=beta(ww, event)))
    # placebo timing: the same 10-day window in every other Hijri month (Haul) for Kalsel vs others
    for hm in range(1, 13):
        if hm == 7: continue
        ev = w.date.map(lambda d: int(hij[d].month == hm and hij[d].day <= 10))
        rows.append(dict(event="placebo_haul_window", scope=f"hijri month {hm}", beta_pp_per_week=beta(w.assign(pl=ev), "pl")))
    res = pd.DataFrame(rows); res.to_csv(os.path.join(out_dir, "did_calendar_effects.csv"), index=False)
    pd.DataFrame(plac_rows).to_csv(os.path.join(out_dir, "did_placebo_provinces.csv"), index=False)
    w.to_csv(os.path.join(out_dir, "did_panel.csv.gz"), index=False, compression="gzip")
    return res, w

if __name__ == "__main__":
    print(run(sys.argv[1], sys.argv[2])[0].to_string())

