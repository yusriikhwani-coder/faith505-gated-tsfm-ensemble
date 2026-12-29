# Table 5: share of weeks without a price change and volatility of weekly log-price changes (percentage points),
# averaged over the ten level-1 commodities, for all 110 PIHPS cities, computed from the panel of Section 4.9
# (out/did/did_panel.csv.gz, written by did_haul.py).   python -I table5_dynamics.py
import os, pandas as pd, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
p = pd.read_csv(os.path.join(ROOT, "out", "did", "did_panel.csv.gz"))
g = p.groupby(["province_id", "regency_id", "komoditas"]).dlog
cc = pd.DataFrame(dict(zero=g.apply(lambda s: np.mean(s.values == 0)), vol=g.std())).groupby(level=[0, 1]).mean()
cc["rank_zero"] = cc.zero.rank(ascending=False, method="min").astype(int)
cc["rank_vol"] = cc.vol.rank(ascending=False, method="min").astype(int)
names = pd.read_csv(os.path.join(ROOT, "data", "daftar_kota_pihps.csv")).set_index(["province_id", "regency_id"]).kota
cc["city"] = [names.get(i, "") for i in cc.index]
sel = [(21, 59), (21, 60), (21, 782), (20, 57), (22, 61), (23, 63), (23, 64)]
os.makedirs(os.path.join(ROOT, "out", "tables"), exist_ok=True)
cc.round(4).to_csv(os.path.join(ROOT, "out", "tables", "table5_price_dynamics_110_cities.csv"))
print(cc.loc[sel, ["city", "zero", "rank_zero", "vol", "rank_vol"]].round(3).to_string())
print("median of", len(cc), "cities:", round(cc.zero.median(), 3), round(cc.vol.median(), 2))
