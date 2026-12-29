# %% [markdown]
# # Backtest kalender kearifan lokal Banjar — Chronos-2 vs Chronos-2+Kalender (2019–2026)
# Pertanyaan: apakah kovariat kalender (Haul Guru Sekumpul, Maulid, Ramadan, Lebaran, Iduladha, Natal–Tahun Baru)
# membuat prediksi harga pangan Kota Banjarmasin lebih akurat?
#
# Semua model zero-shot (tanpa training), jadi seluruh periode 2019–2026 bisa diuji:
# ±7 kejadian Haul dan ±30 minggu Maulid, jauh lebih banyak daripada periode uji eksperimen utama.
#
# **Cara pakai di Kaggle**
# 1. Settings: GPU (T4 x2 atau P100), Internet On.
# 2. (Disarankan) Add Input → notebook RAWE-GA, supaya data PIHPS tidak diunduh ulang.
# 3. Save Version → Save & Run All (Commit). Hasil ada di /kaggle/working/backtest/.

# %% 0. Instalasi
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chronos-forecasting", "hijridate"], check=False)

# %% 1. Konfigurasi
import os, glob, time, math, warnings
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
warnings.filterwarnings("ignore")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working/backtest" if os.path.isdir("/kaggle/working") else "./backtest"
os.makedirs(OUT, exist_ok=True)

CFG = dict(
    province_id=21, regency_id=59,          # Kalimantan Selatan, Kota Banjarmasin
    start="2018-01-01", end="2026-10-31",
    first_origin="2019-01-01",              # origin pertama: butuh ±1 tahun riwayat
    H=4,                                    # horizon 4 minggu
    ctx=2048, batch=64,
    models=[("Chronos-Bolt", "amazon/chronos-bolt-small", False),
            ("Chronos-2", "amazon/chronos-2", False),
            ("Chronos-2+Kalender", "amazon/chronos-2", True)],
    komoditas="semua",                      # "semua" atau daftar nama
    uji_cepat=False,                        # True = 3 komoditas saja (cek alur)
)

# %% 2. Kalender (sama persis dengan notebook RAWE-GA)
CAL_NAMES = ["normal", "pra-Ramadan", "Ramadan", "Lebaran", "Iduladha", "Natal-Tahun Baru",
             "Maulid (Rabiul Awal)", "Haul Guru Sekumpul"]
N_CAL = len(CAL_NAMES)

def _to_hijri(d):
    try:
        from hijridate import Gregorian
    except ImportError:
        from hijri_converter import Gregorian
    h = Gregorian(d.year, d.month, d.day).to_hijri()
    return h.month, h.day

def calendar_labels(dates, local=True):
    """1 pra-Ramadan | 2 Ramadan | 3 Lebaran (1–15 Syawal) | 4 Iduladha (1–15 Zulhijah) | 5 Natal–Tahun Baru
    6 Maulid (Rabiul Awal) | 7 Haul Guru Sekumpul (1–10 Rajab) | 0 normal. Diketahui di muka (kausal)."""
    out = []
    for d in pd.to_datetime(dates):
        hm, hd = _to_hijri(d)
        if hm == 10 and hd <= 15: lab = 3
        elif hm == 9: lab = 2
        elif hm == 8: lab = 1
        elif hm == 12 and hd <= 15: lab = 4
        elif local and hm == 7 and hd <= 10: lab = 7
        elif local and hm == 3: lab = 6
        elif (d.month == 12 and d.day >= 15) or (d.month == 1 and d.day <= 7): lab = 5
        else: lab = 0
        out.append(lab)
    return np.array(out, int)

def calendar_covariates(lab):
    return {f"kal_{CAL_NAMES[e].split(' ')[0].lower().replace('-', '_')}": (lab == e).astype(np.float32)
            for e in range(1, N_CAL)}

# %% 3. Data PIHPS (pakai file dari run RAWE-GA bila ada; jika tidak, unduh laporan mingguan)
PIHPS_BASE = "https://www.bi.go.id/hargapangan/WebSite/TabelHarga"
HEADERS = {"User-Agent": "Mozilla/5.0 (riset akademik UNISKA MAB)", "X-Requested-With": "XMLHttpRequest",
           "Referer": "https://www.bi.go.id/hargapangan/TabelHarga/PasarTradisionalDaerah"}
_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}

def _key_to_date(k):
    import re
    dt = pd.to_datetime(k, format="%d/%m/%Y", errors="coerce")
    if pd.notna(dt): return dt
    mt = re.match(r"^([A-Za-z]{3}) (\d{4}) \(([IV]+)\)$", str(k).strip())
    if mt:
        m0 = pd.to_datetime(f"01 {mt.group(1)} {mt.group(2)}", format="%d %b %Y", errors="coerce")
        if pd.notna(m0): return m0 + pd.Timedelta(days=7 * (_ROMAN.get(mt.group(3), 1) - 1))
    return pd.NaT

def fetch_pihps_weekly(pid, rid, start, end):
    import requests
    rows = []
    for yr in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        s0 = max(pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(start)); s1 = min(pd.Timestamp(f"{yr}-12-31"), pd.Timestamp(end))
        prm = dict(price_type_id=1, comcat_id="", province_id=pid, regency_id=rid, market_id="", tipe_laporan=2,
                   start_date=f"{s0:%Y-%m-%d}", end_date=f"{s1:%Y-%m-%d}")
        for attempt in range(4):
            try:
                r = requests.get(f"{PIHPS_BASE}/GetGridDataDaerah", params=prm, headers=HEADERS, timeout=120)
                r.raise_for_status(); js = r.json(); break
            except Exception:
                time.sleep(5 * (attempt + 1))
        for it in js.get("data", []):
            for k, v in it.items():
                if k in ("no", "name", "level"): continue
                dt = _key_to_date(k)
                if pd.isna(dt): continue
                v = str(v).replace(",", "").strip()
                rows.append((dt, it["name"].strip(), int(it["level"]), float(v) if v.isdigit() else np.nan))
        time.sleep(1.5)
    return pd.DataFrame(rows, columns=["date", "komoditas", "level", "harga"]).drop_duplicates(["date", "komoditas"])

def load_pihps():
    name = f"pihps_weekly_p{CFG['province_id']}_r{CFG['regency_id']}.csv"
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) + glob.glob(f"./**/{name}", recursive=True)
    if hits:
        print("Data PIHPS dari:", hits[0]); return pd.read_csv(hits[0], parse_dates=["date"])
    print("Mengunduh data PIHPS mingguan..."); df = fetch_pihps_weekly(CFG["province_id"], CFG["regency_id"], CFG["start"], CFG["end"])
    df.to_csv(os.path.join(OUT, name), index=False); return df

DF = load_pihps()
KOM = sorted(DF.komoditas.unique()) if CFG["komoditas"] == "semua" else list(CFG["komoditas"])
if CFG["uji_cepat"]: KOM = KOM[:3]
print(f"{len(KOM)} komoditas")

def series(kom):
    s = DF[DF.komoditas == kom].set_index("date").harga.sort_index()
    s = s[(s.index >= CFG["start"]) & (s.index <= CFG["end"])]
    return s.resample("W").mean().interpolate(limit_direction="both")

# %% 4. Chronos (kompatibel chronos-forecasting 1.x dan 2.x)
_PIPES = {}
def load_pipe(repo):
    if repo not in _PIPES:
        from chronos import BaseChronosPipeline
        last = None
        for kw in (dict(device_map=DEVICE), dict(device_map=DEVICE, dtype=torch.float32),
                   dict(device_map=DEVICE, torch_dtype=torch.float32), {}):
            try:
                _PIPES[repo] = BaseChronosPipeline.from_pretrained(repo, **kw); break
            except TypeError as ex:
                last = ex
        else:
            raise last
    return _PIPES[repo]

def median_forecast(pipe, inputs, H):
    q = pipe.predict(inputs, prediction_length=H)
    if isinstance(q, (list, tuple)):
        q = torch.stack([torch.as_tensor(x).float().reshape(-1, torch.as_tensor(x).shape[-1]) for x in q])
    q = torch.as_tensor(q).float().cpu()
    if q.dim() == 4: q = q[:, 0]
    if q.dim() == 2: return q.numpy()
    qs = list(getattr(pipe, "quantiles", []) or [])
    j = int(np.argmin(np.abs(np.array(qs, float) - 0.5))) if len(qs) == q.shape[1] else q.shape[1] // 2
    return q[:, j, :].numpy()

def forecast(repo, use_cov, y, ts, H, cov):
    pipe = load_pipe(repo); out = []
    for i in range(0, len(ts), CFG["batch"]):
        inp = []
        for t in ts[i:i + CFG["batch"]]:
            lo = max(0, t - CFG["ctx"])
            if use_cov:
                inp.append(dict(target=y[lo:t].astype(np.float32),
                                past_covariates={k: v[lo:t] for k, v in cov.items()},
                                future_covariates={k: v[t:t + H] for k, v in cov.items()}))
            else:
                inp.append(torch.tensor(y[lo:t], dtype=torch.float32))
        out.append(median_forecast(pipe, inp, H))
    P = np.concatenate(out); assert P.shape == (len(ts), H); return P

# %% 5. Backtest: origin setiap minggu 2019–2026
H = CFG["H"]; rows = []; t_start = time.time()
for ki, kom in enumerate(KOM):
    s = series(kom); y = s.values.astype(float); dates = s.index
    if s.isna().any() or np.nanstd(y) == 0:
        print(f"  {kom}: dilewati (kosong/konstan)"); continue
    lab = calendar_labels(dates); cov = calendar_covariates(lab)
    t0 = int(np.searchsorted(dates, pd.Timestamp(CFG["first_origin"])))
    ts = np.arange(t0, len(y) - H + 1)
    Y = np.stack([y[t:t + H] for t in ts])
    scale = np.abs(np.diff(y[:t0])).mean() + 1e-8      # skala MASE dari riwayat sebelum origin pertama
    preds = {nm: forecast(repo, cv, y, ts, H, cov) for nm, repo, cv in CFG["models"]}
    preds["Naive"] = np.repeat(y[ts - 1][:, None], H, 1)
    hlab = np.stack([lab[t:t + H] for t in ts])
    for i, t in enumerate(ts):
        ev = hlab[i][hlab[i] > 0]
        dom = CAL_NAMES[np.bincount(ev).argmax()] if len(ev) else "normal"
        r = dict(komoditas=kom, origin=dates[t], tahun=dates[t].year, peristiwa=dom)
        for nm, P in preds.items(): r[nm] = np.abs(P[i] - Y[i]).mean() / scale
        rows.append(r)
    el = time.time() - t_start
    print(f"  [{ki+1}/{len(KOM)}] {kom}: {len(ts)} origin | {el/60:.1f} menit berjalan")
BT = pd.DataFrame(rows); BT.to_csv(os.path.join(OUT, "backtest_per_origin.csv"), index=False)

# %% 6. Analisis
MODELS = [m[0] for m in CFG["models"]] + ["Naive"]
A, B = "Chronos-2", "Chronos-2+Kalender"
BT["d"] = BT[B] - BT[A]                      # < 0 berarti kalender membantu
BT["rel"] = BT["d"] / BT[A].clip(lower=1e-8)

def dm_hac(d, h):
    d = np.asarray(d); n = len(d)
    if n < 5: return np.nan, np.nan
    dc = d - d.mean(); g = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    v = (g[0] + 2 * sum(g[1:])) / n
    if v <= 0: return np.nan, np.nan
    st = d.mean() / np.sqrt(v); return st, 2 * stats.t.sf(abs(st), n - 1)

# 6a. Ringkasan MASE keseluruhan
tab = BT.groupby("komoditas")[MODELS].mean()
print("\nMASE rata-rata per model (lintas komoditas):"); print(tab.mean().round(4).to_string())
tab.round(4).to_csv(os.path.join(OUT, "mase_per_komoditas.csv"))

# 6b. Per peristiwa: tiga cara menguji
res = []
for ev in CAL_NAMES:
    sub = BT[BT.peristiwa == ev]
    if len(sub) == 0: continue
    per_kom = sub.groupby("komoditas")[[A, B]].mean()             # unit = komoditas
    w = stats.wilcoxon(per_kom[B], per_kom[A]).pvalue if len(per_kom) >= 6 else np.nan
    if ev != "normal":                                            # unit = kejadian (peristiwa × tahun)
        inst = sub.groupby("tahun")[["d"]].mean().d
        better = int((inst < 0).sum()); n_inst = len(inst)
        sign_p = stats.binomtest(better, n_inst, 0.5).pvalue if n_inst > 0 else np.nan
    else:
        better, n_inst, sign_p = np.nan, np.nan, np.nan
    res.append(dict(peristiwa=ev, origin=len(sub), komoditas=per_kom.shape[0],
                    MASE_C2=per_kom[A].mean(), MASE_C2_Kal=per_kom[B].mean(),
                    selisih_pct=(per_kom[B].mean() / per_kom[A].mean() - 1) * 100,
                    kom_membaik=int((per_kom[B] < per_kom[A] * 0.995).sum()),
                    kom_memburuk=int((per_kom[B] > per_kom[A] * 1.005).sum()),
                    wilcoxon_p_komoditas=w, kejadian=n_inst, kejadian_membaik=better, sign_test_p_kejadian=sign_p))
R = pd.DataFrame(res).round(4); R.to_csv(os.path.join(OUT, "hasil_per_peristiwa.csv"), index=False)
print("\nPer peristiwa (C2+Kalender vs C2; selisih negatif = kalender membantu):"); print(R.to_string(index=False))

# 6c. Per komoditas: uji DM (HAC lag H) keseluruhan dan pada minggu peristiwa
dm_rows = []
for kom, g in BT.groupby("komoditas"):
    st, p = dm_hac(g.d.values, H); ge = g[g.peristiwa != "normal"]; st2, p2 = dm_hac(ge.d.values, H)
    gh = g[g.peristiwa == "Haul Guru Sekumpul"]
    dm_rows.append(dict(komoditas=kom, selisih_pct_semua=(g[B].mean() / g[A].mean() - 1) * 100, DM_semua=st, p_semua=p,
                        selisih_pct_peristiwa=(ge[B].mean() / ge[A].mean() - 1) * 100, DM_peristiwa=st2, p_peristiwa=p2,
                        selisih_pct_haul=(gh[B].mean() / gh[A].mean() - 1) * 100 if len(gh) else np.nan))
DMT = pd.DataFrame(dm_rows).round(4); DMT.to_csv(os.path.join(OUT, "uji_dm_per_komoditas.csv"), index=False)
print("\nKomoditas dengan kalender signifikan MEMBANTU (DM<0, p<0.05):", (DMT.DM_semua < 0).mul(DMT.p_semua < 0.05).sum(),
      "| MERUGIKAN:", (DMT.DM_semua > 0).mul(DMT.p_semua < 0.05).sum(), "dari", len(DMT))

# 6d. Haul per tahun (kejadian)
haul = BT[BT.peristiwa == "Haul Guru Sekumpul"].groupby("tahun")[[A, B]].mean()
haul["selisih_pct"] = (haul[B] / haul[A] - 1) * 100
haul.round(4).to_csv(os.path.join(OUT, "haul_per_tahun.csv")); print("\nHaul per tahun:"); print(haul.round(4).to_string())

# 6e. Gambar: selisih % per peristiwa, interval bootstrap 95% atas komoditas
fig, ax = plt.subplots(figsize=(8, 4.5)); rng = np.random.default_rng(0); lbl, mid, lo, hi = [], [], [], []
for ev in CAL_NAMES:
    pk = BT[BT.peristiwa == ev].groupby("komoditas")[[A, B]].mean()
    if len(pk) < 5: continue
    bs = [(pk.iloc[i][B].mean() / pk.iloc[i][A].mean() - 1) * 100 for i in
          [rng.integers(0, len(pk), len(pk)) for _ in range(2000)]]
    lbl.append(ev); mid.append((pk[B].mean() / pk[A].mean() - 1) * 100); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
yy = np.arange(len(lbl))
ax.errorbar(mid, yy, xerr=[np.array(mid) - lo, np.array(hi) - mid], fmt="o", color="black", capsize=3)
ax.axvline(0, color="grey", ls="--"); ax.set_yticks(yy); ax.set_yticklabels(lbl); ax.invert_yaxis()
ax.set_xlabel("Selisih MASE Chronos-2+Kalender vs Chronos-2 (%)  — negatif = kalender membantu")
ax.set_title("Backtest 2019–2026, 31 komoditas PIHPS Kota Banjarmasin"); fig.tight_layout()
fig.savefig(os.path.join(OUT, "gbr_selisih_per_peristiwa.png"), dpi=200)
print(f"\nSelesai dalam {(time.time()-t_start)/60:.1f} menit. Hasil di {OUT}")
