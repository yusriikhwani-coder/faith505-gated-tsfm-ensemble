# Core pipeline functions extracted from the Kaggle notebook FAITH_Revisi_MultiKota.ipynb (cells 1-8b, without the PyTorch
# model definitions of cell 4), so that the gate, GA and baselines can run on CPU from cached member forecasts.
# %% 1. Konfigurasi
import os, json, time, math, warnings, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None
from scipy import stats
from scipy.signal import lfilter
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
DEVICE = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
OUT_ROOT = os.environ.get("RAWE_DATA", "./data")
os.makedirs(OUT_ROOT, exist_ok=True)

def salin_cache_sebelumnya(root_input="/kaggle/input"):
    """Salin cache_preds.npz dan data PIHPS dari OUTPUT versi notebook sebelumnya (tambahkan lewat Add Input →
    Your Work / Notebook Output). Prediksi lama dipakai ulang; hanya anggota ensemble baru yang dihitung."""
    import glob, shutil
    n = 0
    for f in glob.glob(f"{root_input}/**/results/*/cache_preds.npz", recursive=True):
        dst = os.path.join(OUT_ROOT, os.path.basename(os.path.dirname(f)), "cache_preds.npz")
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(f, dst); n += 1
    for f in glob.glob(f"{root_input}/**/results/pihps_*.csv", recursive=True):
        dst = os.path.join(OUT_ROOT, os.path.basename(f))
        if not os.path.exists(dst): shutil.copy(f, dst)
    print(f"Cache dari run sebelumnya disalin: {n} dataset")
salin_cache_sebelumnya()

CONFIG = dict(
    split=(0.7, 0.1, 0.2),        # train / val / test, kronologis
    r_max=6,                      # jumlah regime maksimum yang boleh dipilih GA
    lambda_r=0.005,               # penalti kompleksitas per regime tambahan (dikali kekuatan shrinkage s)
    gate_alpha=0.05,              # gerbang heterogenitas: bobot per regime dipakai hanya bila uji di validasi p < 0.05
    mcs_alpha=0.10,               # tingkat 0: model dibuang bila signifikan lebih buruk dari model terbaik (uji DM, p < 0.10)
    dm_alpha=0.05,                # tingkat 2/3: kompleksitas ditambah hanya bila signifikan lebih baik di validasi (uji DM)
    n_val_folds=3,                # blok rolling-origin di validasi
    budget=1000,                  # jumlah evaluasi fitness, SAMA untuk semua optimizer
    bogp_seeds=3,                 # BO-GP lambat (GP kubik thd jumlah evaluasi): dijalankan pada 3 seed pertama
    bogp_datasets=["Banjarmasin_cabai_rawit"],   # BO-GP hanya di dataset ini, agar run selesai < 12 jam Kaggle
    seeds=list(range(10)),        # 10 seed untuk metode stokastik
    optimizers=["GA", "DE", "PSO", "CMAES", "TPE", "BOGP", "Random"],
    ga_pop=40,
    epochs=40, batch=256, lr=1e-3, patience=6,
    chronos_model="amazon/chronos-bolt-small",
    chronos_ctx=512,
    random_walk=True,          # random walk (harga minggu lalu) sebagai anggota ensemble dan pembanding
    # Foundation model (zero-shot) yang menjadi anggota ensemble: (nama, repo HuggingFace, panjang konteks).
    # Elemen ke-4 "kalender": Chronos-2 diberi kovariat kalender (nasional + kearifan lokal Banjar) yang
    # diketahui di muka, lewat past_covariates & future_covariates. Hanya untuk dataset dengan use_calendar=True.
    tsfm_models=[("Chronos-Bolt", "amazon/chronos-bolt-small", 512),
                 ("Chronos-2", "amazon/chronos-2", 2048),
                 ("Chronos-2+Kalender", "amazon/chronos-2", 2048, "kalender")],
    fast_mode=False,              # True = uji cepat (seed & budget kecil)
    light_seeds=3,                # dataset "light" (multi-kota): hanya GA + baseline, 3 seed, ablasi inti
    # Ide B: jalankan di banyak kab/kota PIHPS. Ambil data mingguan ±9 permintaan/kota (±15 detik/kota).
    multicity=dict(enabled=False, commodity="Cabai Rawit", province_ids=None, max_cities=None),
    # Komoditas PIHPS Kota Banjarmasin yang dipakai saat fast_mode=False: "semua" (31 komoditas) atau daftar nama.
    # Cabai Rawit dianalisis lengkap (semua optimizer & ablasi); komoditas lain mode ringan untuk menghemat kuota GPU.
    komoditas_banjarmasin=[],   # revisi: Banjarmasin sudah selesai, tidak dijalankan ulang
)

PIHPS_KOMODITAS = [  # nama persis dari PIHPS (level 1 = rata-rata kelompok, level 2 = rincian kualitas)
    "Beras", "Bawang Merah", "Bawang Putih", "Cabai Merah", "Cabai Rawit", "Daging Ayam", "Daging Sapi",
    "Telur Ayam", "Gula Pasir", "Minyak Goreng",
    "Beras Kualitas Bawah I", "Beras Kualitas Bawah II", "Beras Kualitas Medium I", "Beras Kualitas Medium II",
    "Beras Kualitas Super I", "Beras Kualitas Super II", "Bawang Merah Ukuran Sedang", "Bawang Putih Ukuran Sedang",
    "Cabai Merah Besar", "Cabai Merah Keriting", "Cabai Rawit Hijau", "Cabai Rawit Merah", "Daging Ayam Ras Segar",
    "Daging Sapi Kualitas 1", "Daging Sapi Kualitas 2", "Telur Ayam Ras Segar", "Gula Pasir Kualitas Premium",
    "Gula Pasir Lokal", "Minyak Goreng Curah", "Minyak Goreng Kemasan Bermerk 1", "Minyak Goreng Kemasan Bermerk 2"]
if os.environ.get("RAWE_TEST"):   # hanya untuk uji lokal
    CONFIG["fast_mode"] = True
if CONFIG["fast_mode"]:
    CONFIG.update(seeds=[0, 1], budget=400, epochs=5, bogp_seeds=1)
print("Notebook REVISI 2026-12-15 (multi-kota) | random walk aktif:", CONFIG["random_walk"], "| BO-GP hanya di:", CONFIG["bogp_datasets"])

# Isi MAP_KEY FIRMS di Kaggle: Add-ons → Secrets → nama "FIRMS_MAP_KEY"
def get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name, "")

# Daftar dataset yang dijalankan. Hapus/aktifkan sesuai kebutuhan.
# H = horizon, m = periode musiman, L = panjang input model, W_options = panjang jendela fitur regime.
DATASETS = [
    dict(name="ETTh1_OT", loader="etth1", H=24, m=24, L=96, W_options=[24, 48, 96]),
    dict(name="Banjarmasin_hujan_mingguan", loader="openmeteo", var="precipitation_sum",
         lat=-3.32, lon=114.59, start="2010-01-01", end="2026-10-31", resample="W", agg="sum",
         H=4, m=52, L=104, W_options=[8, 13, 26], origin_step=1, split=(0.6, 0.2, 0.2)),
    # Aktifkan setelah punya MAP_KEY:
    # dict(name="Kalsel_hotspot_mingguan", loader="firms", bbox=(114.3, -4.2, 116.6, -1.3),
    #      start="2013-01-01", end="2026-10-31", sp_end="2025-06-30", resample="W", agg="sum",
    #      H=4, m=52, L=104, W_options=[8, 13, 26]),
    # PIHPS Bank Indonesia, diambil otomatis (tanpa key). Kota Banjarmasin, harga mingguan rata-rata.
    # Nama komoditas level 1: Beras, Daging Ayam, Daging Sapi, Telur Ayam, Bawang Merah, Bawang Putih,
    # Cabai Merah, Cabai Rawit, Minyak Goreng, Gula Pasir. Level 2 lebih rinci, mis. "Cabai Rawit Merah".
    # (Dataset PIHPS Kota Banjarmasin dibangkitkan otomatis di bawah: semua komoditas saat fast_mode=False.)
    # Alternatif: Excel PIHPS yang diunduh manual dan di-upload sebagai Kaggle Dataset:
    # dict(name="Banjarmasin_cabai_rawit", loader="pihps",
    #      path="/kaggle/input/pihps-banjarmasin/*.xlsx", commodity="Cabai Rawit Hijau",
    #      resample="W", agg="mean", H=4, m=52, L=104, W_options=[8, 13, 26]),
]

import re as _re
def pihps_banjarmasin_datasets(komoditas, full_for=("Cabai Rawit",)):
    """Satu dataset per komoditas PIHPS Kota Banjarmasin (prov 21, kota 59), dengan kalender kearifan lokal Banjar."""
    out = []
    for kom in komoditas:
        slug = _re.sub(r"[^A-Za-z0-9]+", "_", kom).strip("_").lower()
        out.append(dict(name=f"Banjarmasin_{slug}", loader="pihps_api", freq="weekly", province_id=21, regency_id=59,
                        commodity=kom, start="2018-01-01", end="2026-10-31", resample="W", agg="mean",
                        H=4, m=52, L=52, W_options=[8, 13, 26], use_calendar=True, kalender_lokal=True,
                        donor=True, origin_step=1, split=(0.6, 0.2, 0.2), max_missing=0.3,
                        light=kom not in full_for))
    return out

_kom = [] if True else (
    PIHPS_KOMODITAS if CONFIG["komoditas_banjarmasin"] == "semua" else list(CONFIG["komoditas_banjarmasin"]))
DATASETS = []   # revisi: hanya dataset multi-kota (dibangun di bagian 10b)



# %% 2. Pemuat data
def load_etth1(cfg):
    url = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
    df = pd.read_csv(url, parse_dates=["date"]).set_index("date")
    return df["OT"].astype(float)

def load_openmeteo(cfg):
    import requests
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = dict(latitude=cfg["lat"], longitude=cfg["lon"], start_date=cfg["start"],
                  end_date=cfg["end"], daily=cfg["var"], timezone="Asia/Jakarta")
    r = requests.get(url, params=params, timeout=120); r.raise_for_status()
    d = r.json()["daily"]
    return pd.Series(d[cfg["var"]], index=pd.to_datetime(d["time"]), dtype=float)

def load_firms(cfg):
    """Jumlah titik panas harian di bbox (west, south, east, north). Cache ke CSV."""
    import requests
    key = get_secret("FIRMS_MAP_KEY")
    assert key, "MAP_KEY FIRMS kosong. Minta gratis di https://firms.modaps.eosdis.nasa.gov/api/map_key/"
    cache = os.path.join(OUT_ROOT, f"firms_{cfg['name']}.csv")
    if os.path.exists(cache):
        s = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
        return s
    w, s_, e, n = cfg["bbox"]; area = f"{w},{s_},{e},{n}"
    days = pd.date_range(cfg["start"], cfg["end"], freq="10D")
    counts = {}
    for i, d0 in enumerate(days):
        src = "VIIRS_SNPP_SP" if d0 <= pd.Timestamp(cfg["sp_end"]) else "VIIRS_SNPP_NRT"
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{area}/10/{d0:%Y-%m-%d}"
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=120); r.raise_for_status(); break
            except Exception:
                time.sleep(10)
        df = pd.read_csv(io.StringIO(r.text)) if r.text.strip() else pd.DataFrame()
        if "acq_date" in df.columns:
            for k, v in df.groupby("acq_date").size().items():
                counts[pd.Timestamp(k)] = counts.get(pd.Timestamp(k), 0) + int(v)
        time.sleep(0.3)
        if (i + 1) % 450 == 0:   # batas 5000 transaksi / 10 menit (1 hari = 1 transaksi)
            print("Jeda 10 menit untuk batas transaksi FIRMS..."); time.sleep(610)
    idx = pd.date_range(cfg["start"], cfg["end"], freq="D")
    s = pd.Series(counts, dtype=float).reindex(idx, fill_value=0.0)
    s.to_csv(cache)
    return s

PIHPS_BASE = "https://www.bi.go.id/hargapangan/WebSite/TabelHarga"
PIHPS_HEADERS = {"User-Agent": "Mozilla/5.0 (riset akademik UNISKA MAB)", "X-Requested-With": "XMLHttpRequest",
                 "Referer": "https://www.bi.go.id/hargapangan/TabelHarga/PasarTradisionalDaerah"}

def pihps_ref(kind="province", province_id=None, price_type_id=1):
    """Daftar ID. kind='province' → semua provinsi; kind='regency' → kab/kota dalam provinsi."""
    import requests
    if kind == "province":
        url, prm = f"{PIHPS_BASE}/GetRefProvince", {}
    else:
        url, prm = f"{PIHPS_BASE}/GetRefRegency", dict(price_type_id=price_type_id, ref_prov_id=province_id)
    r = requests.get(url, params=prm, headers=PIHPS_HEADERS, timeout=60); r.raise_for_status()
    return pd.DataFrame(r.json()["data"])

_ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}

def _pihps_key_to_date(k):
    """'02/01/2018' (harian) atau 'Jan 2025 (III)' (mingguan: minggu ke-3 bulan itu → tgl 1 + 14 hari)."""
    import re
    dt = pd.to_datetime(k, format="%d/%m/%Y", errors="coerce")
    if pd.notna(dt): return dt
    mt = re.match(r"^([A-Za-z]{3}) (\d{4}) \(([IV]+)\)$", str(k).strip())
    if mt:
        m0 = pd.to_datetime(f"01 {mt.group(1)} {mt.group(2)}", format="%d %b %Y", errors="coerce")
        if pd.notna(m0): return m0 + pd.Timedelta(days=7 * (_ROMAN.get(mt.group(3), 1) - 1))
    return pd.NaT

def pihps_parse(js):
    """JSON {'data':[{'no','name','level', <kunci periode>: '46,150', ...}]} → tabel panjang."""
    rows = []
    for it in js.get("data", []):
        for k, v in it.items():
            if k in ("no", "name", "level"): continue
            dt = _pihps_key_to_date(k)
            if pd.isna(dt): continue
            v = str(v).replace(",", "").strip()
            rows.append((dt, it["name"].strip(), int(it["level"]), float(v) if v.isdigit() else np.nan))
    return pd.DataFrame(rows, columns=["date", "komoditas", "level", "harga"])

def fetch_pihps(province_id=21, regency_id=59, start="2018-01-01", end="2026-10-31",
                price_type_id=1, market_id="", sleep=1.5, cache=None):
    """Ambil harga harian PIHPS per bulan (permintaan 1 tahun sekaligus ditolak server).
    price_type_id=1: Pasar Tradisional. province 21 = Kalimantan Selatan; regency 59 = Kota Banjarmasin
    (Kalsel lain: 782 Kab. Kotabaru, 60 Kota Tanjung). Disimpan ke CSV agar tidak mengambil ulang."""
    import requests
    if cache and os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["date"])
    parts = []
    months = pd.date_range(pd.Timestamp(start).replace(day=1), end, freq="MS")
    for i, m0 in enumerate(months):
        m1 = min(m0 + pd.offsets.MonthEnd(0), pd.Timestamp(end))
        prm = dict(price_type_id=price_type_id, comcat_id="", province_id=province_id, regency_id=regency_id,
                   market_id=market_id, tipe_laporan=1, start_date=f"{max(m0, pd.Timestamp(start)):%Y-%m-%d}",
                   end_date=f"{m1:%Y-%m-%d}")
        for attempt in range(4):
            try:
                r = requests.get(f"{PIHPS_BASE}/GetGridDataDaerah", params=prm, headers=PIHPS_HEADERS, timeout=90)
                r.raise_for_status(); parts.append(pihps_parse(r.json())); break
            except Exception as ex:
                print(f"  {m0:%Y-%m} gagal ({type(ex).__name__}), coba lagi..."); time.sleep(5 * (attempt + 1))
        if (i + 1) % 12 == 0: print(f"  PIHPS: {m0:%Y} selesai")
        time.sleep(sleep)   # jeda sopan antar-permintaan
    df = pd.concat(parts).drop_duplicates(["date", "komoditas"]).sort_values(["komoditas", "date"])
    if cache: df.to_csv(cache, index=False)
    return df

def fetch_pihps_weekly(province_id=21, regency_id=59, start="2018-01-01", end="2026-10-31",
                       price_type_id=1, sleep=1.5, cache=None):
    """Laporan MINGGUAN PIHPS (tipe_laporan=2): satu permintaan per tahun (±53 minggu), jauh lebih cepat
    daripada harian per bulan. Kunci periode 'Bln YYYY (I..V)' = minggu ke-n dalam bulan."""
    import requests
    if cache and os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["date"])
    parts = []
    for yr in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        s0 = max(pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(start)); s1 = min(pd.Timestamp(f"{yr}-12-31"), pd.Timestamp(end))
        prm = dict(price_type_id=price_type_id, comcat_id="", province_id=province_id, regency_id=regency_id,
                   market_id="", tipe_laporan=2, start_date=f"{s0:%Y-%m-%d}", end_date=f"{s1:%Y-%m-%d}")
        for attempt in range(4):
            try:
                r = requests.get(f"{PIHPS_BASE}/GetGridDataDaerah", params=prm, headers=PIHPS_HEADERS, timeout=120)
                r.raise_for_status(); parts.append(pihps_parse(r.json())); break
            except Exception as ex:
                print(f"  {yr} gagal ({type(ex).__name__}), coba lagi..."); time.sleep(5 * (attempt + 1))
        time.sleep(sleep)
    df = pd.concat(parts).drop_duplicates(["date", "komoditas"]).sort_values(["komoditas", "date"])
    df = df[(df.date >= pd.Timestamp(start)) & (df.date <= pd.Timestamp(end))]
    if cache: df.to_csv(cache, index=False)
    return df

def pihps_multicity(commodity="Cabai Rawit", province_ids=None, max_cities=None, start="2018-01-01",
                    end="2026-10-31", exclude=((21, 59),), **extra):
    """Bangun daftar dataset untuk banyak kab/kota PIHPS (ide B). province_ids=None → semua 34 provinsi."""
    import re
    provs = pihps_ref("province")
    if province_ids: provs = provs[provs.id.isin(province_ids)]
    out = []
    for _, pr in provs.sort_values("id").iterrows():
        try:
            regs = pihps_ref("regency", province_id=int(pr.id))
        except Exception as ex:
            print(f"  daftar kota {pr['name']} gagal: {ex}"); continue
        for _, rg in regs.iterrows():
            if (int(pr.id), int(rg.id)) in exclude: continue
            slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{pr['name']}_{rg['name']}").strip("_")
            out.append(dict(name=f"PIHPS_{slug}", loader="pihps_api", freq="weekly", province_id=int(pr.id),
                            regency_id=int(rg.id), kota=rg["name"], provinsi=pr["name"], commodity=commodity,
                            start=start, end=end, resample="W", agg="mean", H=4, m=52, L=52,
                            W_options=[8, 13, 26], use_calendar=True, kalender_lokal=int(pr.id) == 21,
                            light=True, max_missing=0.3,
                            origin_step=1, split=(0.6, 0.2, 0.2), **extra))
        time.sleep(0.5)
        if max_cities and len(out) >= max_cities: break
    print(f"PIHPS multi-kota: {len(out)} kab/kota")
    return out[:max_cities] if max_cities else out

def load_pihps_api(cfg):
    freq = cfg.get("freq", "weekly")
    cache = os.path.join(OUT_ROOT, f"pihps_{freq}_p{cfg.get('province_id',21)}_r{cfg.get('regency_id',59)}.csv")
    fetch = fetch_pihps_weekly if freq == "weekly" else fetch_pihps
    df = fetch(cfg.get("province_id", 21), cfg.get("regency_id", 59), cfg.get("start", "2018-01-01"),
               cfg.get("end", "2026-10-31"), cache=cache)
    sub = df[df.komoditas.str.lower() == cfg["commodity"].lower()]
    assert len(sub), f"Komoditas tidak ditemukan. Pilihan: {sorted(df.komoditas.unique())}"
    return sub.set_index("date")["harga"].sort_index()

def load_pihps(cfg):
    """Excel unduhan PIHPS: baris = komoditas, kolom = tanggal. Beberapa file digabung."""
    import glob
    parts = []
    for f in sorted(glob.glob(cfg["path"])):
        raw = pd.read_excel(f, header=None)
        hdr = raw.index[raw.apply(lambda r: r.astype(str).str.contains("Komoditas", case=False).any(), axis=1)][0]
        df = pd.read_excel(f, header=hdr)
        name_col = [c for c in df.columns if "komoditas" in str(c).lower()][0]
        row = df[df[name_col].astype(str).str.strip().str.lower() == cfg["commodity"].lower()]
        if row.empty:
            row = df[df[name_col].astype(str).str.lower().str.contains(cfg["commodity"].lower())]
        row = row.iloc[0]
        vals = {}
        for c in df.columns:
            dt = pd.to_datetime(str(c).replace(" ", ""), dayfirst=True, errors="coerce")
            if pd.notna(dt):
                v = str(row[c]).replace(",", "").replace(".", "").strip()
                vals[dt] = float(v) if v.replace("-", "").isdigit() and v != "-" else np.nan
        parts.append(pd.Series(vals))
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()]

def load_csv(cfg):
    df = pd.read_csv(cfg["path"], parse_dates=[cfg["date_col"]])
    return df.set_index(cfg["date_col"])[cfg["value_col"]].astype(float)

def load_synthetic(cfg):   # hanya untuk uji lokal: musiman + pergantian regime volatilitas
    rng = np.random.default_rng(cfg.get("seed", 0)); n = cfg.get("n", 1500); t = np.arange(n)
    vol = np.where((t // 200) % 2 == 0, 0.3, 1.5)
    y = 10 + 2 * np.sin(2 * np.pi * t / cfg["m"]) + np.cumsum(rng.normal(0, 0.05, n)) + rng.normal(0, 1, n) * vol
    return pd.Series(y, index=pd.date_range("2015-01-01", periods=n, freq="D"))

LOADERS = dict(synthetic=load_synthetic, pihps_api=load_pihps_api, etth1=load_etth1, openmeteo=load_openmeteo, firms=load_firms, pihps=load_pihps, csv=load_csv)

class SkipDataset(Exception): pass

def prepare_series(cfg):
    s = LOADERS[cfg["loader"]](cfg).sort_index()
    if cfg.get("resample"):
        s = getattr(s.resample(cfg["resample"]), cfg.get("agg", "mean"))()
    miss = s.isna().mean()
    if miss > cfg.get("max_missing", 1.0) or s.notna().sum() < 2 * cfg.get("L", 0) + 30:
        raise SkipDataset(f"{cfg['name']}: data kosong {miss:.0%} atau terlalu pendek")
    s = s.interpolate(limit_direction="both")
    print(f"[{cfg['name']}] n={len(s)}, {s.index[0].date()} s/d {s.index[-1].date()}, missing={miss:.1%}")
    return s



# %% 3. Utilitas: split, origin, metrik
def make_splits(n, split):
    a = int(n * split[0]); b = int(n * (split[0] + split[1]))
    return a, b   # train = [0,a), val = [a,b), test = [b,n)

def origins(start, end, H, min_t, step=None):
    """Origin t = indeks langkah pertama yang diprediksi. Default langkah = H (blok tidak tumpang tindih).
    Untuk deret pendek (mis. PIHPS mingguan) pakai step=1 agar origin validasi cukup banyak."""
    return np.array([t for t in range(max(start, min_t), end - H + 1, step or H)])

def known_lag(H, step):
    """Berapa origin ke belakang yang targetnya sudah PASTI diketahui saat origin kini (agar tetap kausal)."""
    return int(math.ceil(H / step))

def mase_scale(y_train, m):
    d = np.abs(y_train[m:] - y_train[:-m]) if len(y_train) > m else np.abs(np.diff(y_train))
    return max(d.mean(), 1e-8)

def metrics(pred, true, scale):
    e = pred - true
    return dict(MASE=np.mean(np.abs(e)) / scale,
                sMAPE=100 * np.mean(2 * np.abs(e) / (np.abs(pred) + np.abs(true) + 1e-8)),
                MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)))

def dm_test(e1, e2, h=1):
    """Diebold-Mariano dengan koreksi HLN pada loss absolut per origin. h = lag tumpang tindih
    (h=1 untuk origin tidak tumpang tindih; h=H bila origin bergeser 1 langkah). p<0.05 → beda signifikan."""
    d = np.abs(e1).mean(1) - np.abs(e2).mean(1)
    n = len(d); dbar = d.mean(); dc = d - dbar
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0: return 0.0, 1.0
    stat = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)



# %% 4. Model dasar (functions only; the PyTorch classes RevIN, KAN and Mamba stay in the notebook)
def windows(y, L, H, ts):
    X = np.stack([y[t - L:t] for t in ts]); Y = np.stack([y[t:t + H] for t in ts]); return X, Y

def train_model(model, y, a, L, H, cfg, seed=0):
    """Latih hanya di bagian train [0, a). 10% jendela terakhir train untuk early stopping."""
    torch.manual_seed(seed); np.random.seed(seed)
    ts = np.arange(L, a - H + 1)
    cut = int(len(ts) * 0.9)
    Xtr, Ytr = windows(y, L, H, ts[:cut]); Xes, Yes = windows(y, L, H, ts[cut:])
    T = lambda z: torch.tensor(z, dtype=torch.float32, device=DEVICE)
    Xtr, Ytr, Xes, Yes = map(T, (Xtr, Ytr, Xes, Yes))
    model = model.to(DEVICE); opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    best, best_state, bad = 1e18, None, 0
    for ep in range(cfg["epochs"]):
        model.train(); perm = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(Xtr), cfg["batch"]):
            idx = perm[i:i + cfg["batch"]]
            loss = F.l1_loss(model(Xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            es = F.l1_loss(model(Xes), Yes).item()
        if es < best: best, bad, best_state = es, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]: break
    model.load_state_dict(best_state); model.eval()
    return model

def predict_model(model, y, L, ts, bs=512):
    out = []
    with torch.no_grad():
        for i in range(0, len(ts), bs):
            X = torch.tensor(np.stack([y[t - L:t] for t in ts[i:i + bs]]), dtype=torch.float32, device=DEVICE)
            out.append(model(X).cpu().numpy())
    return np.concatenate(out)

_PIPES = {}

def _load_chronos(repo):
    from chronos import BaseChronosPipeline
    last = None
    for kw in (dict(device_map=DEVICE), dict(device_map=DEVICE, dtype=torch.float32),
               dict(device_map=DEVICE, torch_dtype=torch.float32), {}):
        try:
            return BaseChronosPipeline.from_pretrained(repo, **kw)
        except TypeError as ex:
            last = ex
    raise last

def _chronos_median(pipe, ctx, H):
    """Kompatibel Chronos-Bolt (tensor [n, kuantil, H]) dan Chronos-2 (list tensor [1, kuantil, H] per deret).
    Argumen dikirim posisional agar cocok untuk chronos-forecasting 1.x ('context') maupun 2.x ('inputs')."""
    q = pipe.predict(ctx, prediction_length=H)
    if isinstance(q, (list, tuple)):
        q = torch.stack([torch.as_tensor(x).float().reshape(-1, torch.as_tensor(x).shape[-1]) for x in q])
    q = torch.as_tensor(q).float().cpu()
    if q.dim() == 4: q = q[:, 0]                  # [n, 1, kuantil, H] → [n, kuantil, H]
    if q.dim() == 2: return q.numpy()             # sudah [n, H]
    qs = list(getattr(pipe, "quantiles", []) or [])
    j = int(np.argmin(np.abs(np.array(qs, float) - 0.5))) if len(qs) == q.shape[1] else q.shape[1] // 2
    return q[:, j, :].numpy()

def calendar_covariates(dates, local):
    """Kovariat 0/1 per peristiwa kalender untuk SELURUH deret (dihitung sekali). Diketahui di muka → aman dipakai
    sebagai future_covariates. Peristiwa lokal (Maulid, Haul) hanya bila local=True."""
    lab = calendar_labels(dates, local)
    evs = range(1, N_CAL) if local else range(1, 6)
    return {f"kal_{CAL_NAMES[e].split(' ')[0].lower().replace('-', '_')}": (lab == e).astype(np.float32) for e in evs}

def _tsfm_inputs(y, ts, H, ctx_len, cov):
    """Masukan Chronos: tensor per deret, atau (dengan kovariat) dict target/past_covariates/future_covariates."""
    out = []
    for t in ts:
        lo = max(0, t - ctx_len)
        if cov is None:
            out.append(torch.tensor(y[lo:t], dtype=torch.float32))
        else:
            out.append(dict(target=np.asarray(y[lo:t], np.float32),
                            past_covariates={k: v[lo:t] for k, v in cov.items()},
                            future_covariates={k: v[t:t + H] for k, v in cov.items()}))
    return out

def predict_tsfm(label, repo, ctx_len, y, ts, H, cov=None):
    """Prediksi zero-shot satu foundation model. Gagal → None (anggota dilewati) + traceback lengkap."""
    try:
        if repo not in _PIPES:
            _PIPES[repo] = _load_chronos(repo)
            import importlib.metadata as im
            print(f"  {label} termuat (chronos-forecasting {im.version('chronos-forecasting')}) di {DEVICE}")
        out = []
        for i in range(0, len(ts), 64):
            out.append(_chronos_median(_PIPES[repo], _tsfm_inputs(y, ts[i:i + 64], H, ctx_len, cov), H))
        P = np.concatenate(out)
        assert P.shape == (len(ts), H), f"bentuk keluaran {label} tak terduga: {P.shape}"
        return P
    except Exception as ex:
        import traceback; traceback.print_exc()
        print(f"!! {label} gagal ({type(ex).__name__}: {ex}).")
        return None

def seasonal_naive(y, ts, H, m):
    return np.stack([np.array([y[t - m + (h % m)] if m <= t else y[t - 1] for h in range(H)]) for t in ts])

# %% 5. Fitur regime (kausal & non-kausal)
def regime_features(y, ts, W, m, mu, sd, causal=True):
    F_ = []
    n = len(y)
    for t in ts:
        if causal:
            w = y[t - W:t]
        else:  # SENGAJA bocor: jendela di tengah t, memakai data masa depan (untuk ablasi)
            lo = max(0, t - W // 2); w = y[lo:min(n, lo + W)]
        lag = m if len(w) > m + 2 else 1
        acf = np.corrcoef(w[lag:], w[:-lag])[0, 1] if np.std(w) > 0 else 0.0
        slope = np.polyfit(np.arange(len(w)), w, 1)[0] * len(w) / sd
        F_.append([np.std(np.diff(w)) / sd, slope, (w.mean() - mu) / sd, np.nan_to_num(acf)])
    return np.array(F_)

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

def calendar_labels(dates, local=False):
    """Regime kalender untuk tanggal langkah prediksi pertama. Diketahui di muka (kausal).
    Kalender Hijriah Umm al-Qura; penetapan resmi Indonesia bisa berbeda ±1 hari (tidak berarti untuk data mingguan).
    Nasional: 1 pra-Ramadan (Syakban) | 2 Ramadan | 3 Lebaran (1–15 Syawal) | 4 Iduladha (1–15 Zulhijah)
              5 Natal–Tahun Baru (15 Des – 7 Jan)
    Kearifan lokal Banjar (local=True, untuk kab/kota Kalimantan Selatan):
              6 Maulid: seluruh bulan Rabiul Awal (bamaulid, Baayun Maulid, musim pernikahan)
              7 Haul Guru Sekumpul: 1–10 Rajab (puncak 5 Rajab, Martapura; jutaan jemaah;
                jendela dilebarkan karena penetapan tanggal di Indonesia bisa beda beberapa hari dari Umm al-Qura)
    0 normal."""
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

def build_regimes(y, a, ts_val, ts_test, cfg_ds, r_max, causal=True, dates=None):
    """labels[(W, R, src)] = (label_val, label_test).
    src 0 = regime dari fitur data (KMeans dilatih HANYA pada periode train),
    src 1 = regime kalender, src 2 = hibrida (kalender bila bukan 'normal', selain itu regime data).
    Indeks baris tabel bobot: kalender 0..5, regime data pada sumber hibrida digeser N_CAL."""
    m = cfg_ds["m"]; mu, sd = y[:a].mean(), y[:a].std() + 1e-8
    use_cal = cfg_ds.get("use_calendar", False) and dates is not None
    if use_cal:
        loc = cfg_ds.get("kalender_lokal", False)
        cal_v, cal_t = calendar_labels(dates[ts_val], loc), calendar_labels(dates[ts_test], loc)
    out = {}
    for W in cfg_ds["W_options"]:
        step = max(1, cfg_ds["H"] // 2)
        ts_tr = np.arange(W, a - 1, step)
        f_tr = regime_features(y, ts_tr, W, m, mu, sd, True)
        sc = StandardScaler().fit(f_tr)
        f_val = sc.transform(regime_features(y, ts_val, W, m, mu, sd, causal))
        f_te = sc.transform(regime_features(y, ts_test, W, m, mu, sd, causal))
        for R in range(1, r_max + 1):
            if R == 1:
                dv, dt = np.zeros(len(ts_val), int), np.zeros(len(ts_test), int)
            else:
                if causal:
                    km = KMeans(R, n_init=10, random_state=0).fit(sc.transform(f_tr))
                else:  # versi bocor: KMeans juga melihat fitur val+test
                    km = KMeans(R, n_init=10, random_state=0).fit(np.vstack([sc.transform(f_tr), f_val, f_te]))
                dv, dt = km.predict(f_val), km.predict(f_te)
            out[(W, R, 0)] = (dv, dt)
            if use_cal:
                out[(W, R, 1)] = (cal_v, cal_t)
                out[(W, R, 2)] = (np.where(cal_v > 0, cal_v, N_CAL + dv), np.where(cal_t > 0, cal_t, N_CAL + dt))
    return out



# %% 6. Ensemble per-regime: dekode kromosom, bobot, fitness
class Problem:
    """Kromosom ∈ [0,1]^D: [R, W, sumber regime, s, θ_global (K), Δ ((r_max+N_CAL)×K), τ, α].
    Bobot regime r: θ_r = θ_global + s·Δ_r (shrinkage ke bobot statis; s=0 → statis).
    Sumber regime: 0 data, 1 kalender, 2 hibrida (hanya bila dataset memakai kalender)."""
    def __init__(self, P_val, Y_val, P_test, Y_test, labels, W_opts, scale, cfg, fixed=None, mask=None):
        self.Pv, self.Yv, self.Pt, self.Yt = P_val, Y_val, P_test, Y_test
        self.labels, self.W_opts, self.scale, self.cfg = labels, W_opts, scale, cfg
        self.K = P_val.shape[0]; self.rmax = cfg["r_max"]; self.rows = self.rmax + N_CAL
        self.src_opts = sorted({k[2] for k in labels})
        self.D = 4 + self.K + self.rows * self.K + 2
        self.fixed = fixed or {}; self.mask = np.ones(self.K, bool) if mask is None else mask
        self.folds = np.array_split(np.arange(Y_val.shape[0]), cfg["n_val_folds"])
        self.neff = {k: len(np.unique(v[0])) for k, v in labels.items()}   # jumlah regime efektif
        # Baris θ untuk regime yang TIDAK pernah muncul di validasi tidak pernah dioptimasi (nilainya acak).
        # Di data uji, regime seperti itu dialihkan ke regime validasi yang paling sering (fallback aman).
        self.seen = {k: np.unique(v[0]) for k, v in labels.items()}
        self.mode = {k: np.bincount(v[0]).argmax() for k, v in labels.items()}

    def decode(self, g):
        g = np.clip(g, 0, 1)
        R = int(min(self.rmax, 1 + np.floor(g[0] * self.rmax)))
        W = self.W_opts[int(min(len(self.W_opts) - 1, np.floor(g[1] * len(self.W_opts))))]
        src = self.src_opts[int(min(len(self.src_opts) - 1, np.floor(g[2] * len(self.src_opts))))]
        shrink = g[3]
        th_g = -3 + 6 * g[4:4 + self.K]
        delta = (-3 + 6 * g[4 + self.K:4 + self.K + self.rows * self.K]).reshape(self.rows, self.K)
        tau = 0.1 + 4.9 * g[-2]; alpha = 0.95 * g[-1]
        p = dict(R=R, W=W, src=src, shrink=shrink, tau=tau, alpha=alpha); p.update(self.fixed)
        p["theta"] = th_g[None, :] + p["shrink"] * delta
        return p

    def key(self, p): return (p["W"], p["R"], p.get("src", 0))

    def weights(self, p, split="val"):
        k = self.key(p); lab = self.labels[k][0 if split == "val" else 1]
        if split != "val":
            lab = np.where(np.isin(lab, self.seen[k]), lab, self.mode[k])
        logits = p["theta"][lab] / p["tau"]
        logits = np.where(self.mask[None, :], logits, -1e9)
        w = np.exp(logits - logits.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        a = p["alpha"]
        if a > 0:  # w_s[t] = α w_s[t-1] + (1-α) w[t], dimulai dari w[0]
            w = lfilter([1 - a], [1, -a], w, axis=0, zi=(a * w[:1]))[0]
        return w, lab

    def predict(self, p, split="val"):
        w, lab = self.weights(p, split)
        P = self.Pv if split == "val" else self.Pt
        return np.einsum("nk,knh->nh", w, P), w, lab

    def fitness(self, g):
        p = self.decode(g); pred, _, _ = self.predict(p, "val")
        err = np.abs(pred - self.Yv).mean(1) / self.scale
        pen = self.cfg["lambda_r"] * (self.neff[self.key(p)] - 1) * p["shrink"]
        return float(np.mean([err[f].mean() for f in self.folds]) + pen)

def regime_names(lab_values, src):
    out = []
    for i in lab_values:
        if src == "hb": out.append("hari besar" if i else "normal")
        elif src == 0: out.append(f"Regime data {i}")
        elif i < N_CAL: out.append(CAL_NAMES[i])
        else: out.append(f"Regime data {i - N_CAL}")
    return out

def het_min_p(P, Y, lab, lag=1):
    """p-value terkecil Kruskal-Wallis (loss relatif per model antar regime) pada origin tidak tumpang tindih."""
    P, Y, lab = P[:, ::lag], Y[::lag], lab[::lag]
    loss = np.abs(P - Y[None]).mean(2); rel = loss - loss.mean(0, keepdims=True)
    groups = [g for g in np.unique(lab) if (lab == g).sum() >= 2]
    if len(groups) < 2: return 1.0
    ps = []
    for k in range(P.shape[0]):
        try: ps.append(stats.kruskal(*[rel[k, lab == g] for g in groups]).pvalue)
        except ValueError: ps.append(1.0)   # semua nilai identik (mis. harga konstan) → tidak ada bukti beda
    return float(min(ps))



# %% 6b. Uji heterogenitas regime (ide F): apakah keunggulan model memang berbeda antar regime?
def regime_heterogeneity(P, Y, lab, names, src, split, lag=1):
    """Untuk tiap model: Kruskal-Wallis pada loss relatif (loss model − rata-rata loss semua model) antar regime.
    Ditambah uji chi-kuadrat: apakah identitas model terbaik per origin bergantung pada regime.
    p < 0.05 → peringkat model berbeda antar regime → bobot per regime beralasan."""
    P, Y, lab = P[:, ::lag], Y[::lag], lab[::lag]           # origin tidak tumpang tindih → uji valid
    loss = np.abs(P - Y[None]).mean(2)                      # [K, n]
    rel = loss - loss.mean(0, keepdims=True)
    groups = [g for g in np.unique(lab) if (lab == g).sum() >= 2]
    rows = []
    if len(groups) < 2:
        return pd.DataFrame([dict(split=split, uji="(kurang dari 2 regime dengan ≥2 origin tidak tumpang tindih)")])
    for k, nm in enumerate(names):
        try: H_, p_ = stats.kruskal(*[rel[k, lab == g] for g in groups])
        except ValueError: H_, p_ = 0.0, 1.0   # semua nilai identik
        rows.append(dict(split=split, uji=f"Kruskal-Wallis loss relatif {nm}", statistik=H_, p=p_))
    best = loss.argmin(0)
    tab = pd.crosstab(pd.Series(lab, name="regime"), pd.Series(best, name="terbaik"))
    tab = tab.loc[[g for g in tab.index if g in groups]]
    if tab.shape[1] > 1:
        try: chi2, p_, dof, _ = stats.chi2_contingency(tab)
        except ValueError: chi2, p_ = 0.0, 1.0
        rows.append(dict(split=split, uji="Chi-kuadrat model terbaik × regime", statistik=chi2, p=p_))
    df = pd.DataFrame(rows); df["regime"] = ", ".join(regime_names(groups, src))
    return df



# %% 7. Optimizer dengan anggaran evaluasi yang sama
class Budget(Exception): pass

class Counter:
    def __init__(self, f, budget):
        self.f, self.budget, self.n, self.best, self.best_x, self.hist = f, budget, 0, np.inf, None, []
    def __call__(self, x):
        if self.n >= self.budget: raise Budget()
        v = self.f(np.asarray(x, float)); self.n += 1
        if v < self.best: self.best, self.best_x = v, np.array(x, float)
        self.hist.append(self.best); return v

def opt_ga(fc, D, rng, pop=40, eta_c=15, eta_m=20, pc=0.9, elite=2):
    X = rng.random((pop, D)); f = np.array([fc(x) for x in X])
    while True:
        order = np.argsort(f); newX = [X[i].copy() for i in order[:elite]]
        def tour():
            i = rng.integers(0, pop, 3); return X[i[np.argmin(f[i])]]
        while len(newX) < pop:
            p1, p2 = tour().copy(), tour().copy()
            if rng.random() < pc:  # SBX
                u = rng.random(D); beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
                c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2); c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
            else: c1, c2 = p1, p2
            for c in (c1, c2):  # mutasi polinomial
                mm = rng.random(D) < 1.0 / D; u = rng.random(D)
                dq = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
                c[mm] += dq[mm]; newX.append(np.clip(c, 0, 1))
        X = np.array(newX[:pop]); f = np.array([fc(x) for x in X])

def opt_de(fc, D, rng, pop=40, Fw=0.5, CR=0.9):
    X = rng.random((pop, D)); f = np.array([fc(x) for x in X])
    while True:
        for i in range(pop):
            a, b, c = X[rng.choice([j for j in range(pop) if j != i], 3, replace=False)]
            mutant = np.clip(a + Fw * (b - c), 0, 1)
            cross = rng.random(D) < CR; cross[rng.integers(D)] = True
            trial = np.where(cross, mutant, X[i]); ft = fc(trial)
            if ft <= f[i]: X[i], f[i] = trial, ft

def opt_pso(fc, D, rng, pop=40, w=0.72, c1=1.49, c2=1.49):
    X = rng.random((pop, D)); V = np.zeros((pop, D)); f = np.array([fc(x) for x in X])
    Pb, Pf = X.copy(), f.copy(); g = Pb[np.argmin(Pf)].copy()
    while True:
        r1, r2 = rng.random((pop, D)), rng.random((pop, D))
        V = w * V + c1 * r1 * (Pb - X) + c2 * r2 * (g - X); X = np.clip(X + V, 0, 1)
        for i in range(pop):
            fi = fc(X[i])
            if fi < Pf[i]: Pb[i], Pf[i] = X[i].copy(), fi
        g = Pb[np.argmin(Pf)].copy()

def opt_random(fc, D, rng):
    while True: fc(rng.random(D))

def opt_cmaes(fc, D, rng):
    import cma
    es = cma.CMAEvolutionStrategy(0.5 * np.ones(D), 0.3, {"bounds": [0, 1], "seed": int(rng.integers(1, 1e6)), "verbose": -9})
    while True:
        xs = es.ask(); es.tell(xs, [fc(x) for x in xs])

def opt_tpe(fc, D, rng):
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=int(rng.integers(1, 1e6))))
    while True:   # ask/tell: Budget dilempar keluar loop dengan bersih
        tr = st.ask(); v = fc(np.array([tr.suggest_float(f"g{i}", 0, 1) for i in range(D)])); st.tell(tr, v)

def opt_bogp(fc, D, rng):
    """Bayesian optimization dengan Gaussian process (pembanding langsung Lv dkk., Ocean Eng. 2026).
    Catatan: GP lambat untuk ribuan evaluasi; bila perlu turunkan CONFIG['budget'] untuk semua optimizer."""
    import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(sampler=optuna.samplers.GPSampler(seed=int(rng.integers(1, 1e6))))
    while True:
        tr = st.ask(); v = fc(np.array([tr.suggest_float(f"g{i}", 0, 1) for i in range(D)])); st.tell(tr, v)

OPTIMIZERS = dict(GA=opt_ga, DE=opt_de, PSO=opt_pso, Random=opt_random, CMAES=opt_cmaes, TPE=opt_tpe, BOGP=opt_bogp)

def run_optimizer(name, prob, budget, seed, cfg):
    rng = np.random.default_rng(seed); fc = Counter(prob.fitness, budget); t0 = time.time()
    kw = dict(pop=cfg["ga_pop"]) if name == "GA" else {}
    try: OPTIMIZERS[name](fc, prob.D, rng, **kw)
    except Budget: pass
    return fc.best_x, fc.best, fc.hist, time.time() - t0



# %% 8. Pembanding (baseline) ensemble
def baselines(P_val, Y_val, P_test, Y_test, names, scale, lag=1):
    out = {}
    for k, nm in enumerate(names): out[nm] = P_test[k]
    out["Rata-rata"] = P_test.mean(0); out["Median"] = np.median(P_test, 0)
    mv = np.array([np.abs(P_val[k] - Y_val).mean() for k in range(len(names))])
    w = (1 / mv) / (1 / mv).sum(); out["Inverse-error"] = np.einsum("k,knh->nh", w, P_test)
    K, n, H = P_val.shape
    rg = Ridge(alpha=1.0, positive=True, fit_intercept=False).fit(P_val.reshape(K, -1).T, Y_val.ravel())
    out["Stacking (ridge+)"] = (P_test.reshape(K, -1).T @ rg.coef_).reshape(P_test.shape[1], H)
    # Bobot dinamis dari error origin sebelumnya (versi sederhana gaya ADE). Suhu T dipilih di validasi.
    def dyn(P, Y, T):
        e = np.abs(P - Y[None]).mean(2)                       # [K, n]
        prev = np.concatenate([np.full((K, lag), e.mean()), e[:, :-lag]], 1)   # hanya error yang sudah diketahui
        w = np.exp(-prev / T); w /= w.sum(0, keepdims=True)
        return np.einsum("kn,knh->nh", w, P)
    Ts = [0.1, 0.3, 1, 3, 10]; s = Y_val.std() + 1e-8
    bestT = min(Ts, key=lambda T: np.abs(dyn(P_val, Y_val, T * s) - Y_val).mean())
    out["Dinamis-error (ADE-sederhana)"] = dyn(P_test, Y_test, bestT * s)
    return out


def crim_baseline(y, a, ts_val, ts_test, P_val, P_test, Y_val, Y_test, cfg_ds, win=26, min_hist=8, lag=1):
    """Pembanding CRIM (Yuan, Li & Hao, EAAI 2023), diadaptasi ke protokol origin kita.
    Pada tiap origin: k-means pada fitur jendela geser (riwayat origin terakhir + origin kini),
    ambil cluster tempat origin kini berada, urutkan model menurut MAE di cluster itu,
    pertahankan k = floor(M/2) model terbaik (minimal 1), bobot (2j-1)/k^2 dengan bobot terbesar
    untuk model terbaik. Hanya memakai error origin sebelumnya (kausal, karena langkah origin = H).
    Jumlah cluster K (2..9) dipilih dengan grid search di validasi, seperti di paper aslinya."""
    m = cfg_ds["m"]; W = cfg_ds["W_options"][len(cfg_ds["W_options"]) // 2]
    mu, sd = y[:a].mean(), y[:a].std() + 1e-8
    T = np.concatenate([ts_val, ts_test]); P = np.concatenate([P_val, P_test], 1); Y = np.concatenate([Y_val, Y_test])
    Fe = regime_features(y, T, W, m, mu, sd, True)
    E = np.abs(P - Y[None]).mean(2)                           # [M, n] MAE per origin
    M = P.shape[0]; k = max(1, M // 2); wk = np.array([(2 * j - 1) / k ** 2 for j in range(1, k + 1)])[::-1]
    def run(idx_from, idx_to, K):
        out = []
        for i in range(idx_from, idx_to):
            hist = np.arange(max(0, i - lag + 1 - win), i - lag + 1)   # origin yang targetnya sudah diketahui
            if len(hist) < max(min_hist, K + 1):
                out.append(P[:, i].mean(0)); continue
            X = StandardScaler().fit_transform(Fe[np.append(hist, i)])
            lab = KMeans(K, n_init=5, random_state=0).fit_predict(X)
            same = hist[lab[:-1] == lab[-1]]
            if len(same) == 0: same = hist
            order = np.argsort(E[:, same].mean(1))[:k]           # model terbaik dulu
            w = np.zeros(M); w[order] = wk
            out.append(np.einsum("k,kh->h", w, P[:, i]))
        return np.array(out)
    nv = len(ts_val)
    bestK = min(range(2, 10), key=lambda K: np.abs(run(0, nv, K) - Y_val).mean())
    return run(nv, len(T), bestK), bestK




# %% 8b. Metode usulan: ensemble bertingkat yang digerbang uji statistik
def hierarchical_gated(P_val, Y_val, P_test, Y_test, labels, W_opts, scale, cfg, seed, lag, names):
    """Tingkat 0: buang model yang signifikan lebih buruk dari model terbaik di validasi (mirip model confidence set).
    Tingkat 1: rata-rata sederhana model yang tersisa (tahan terhadap 'forecast combination puzzle').
    Tingkat 2: bobot GA statis, HANYA bila signifikan lebih baik dari tingkat 1 di validasi (uji DM, HAC).
    Tingkat 3: bobot GA per regime (shrinkage), HANYA bila lolos gerbang heterogenitas DAN signifikan lebih baik
               dari tingkat sebelumnya. Kompleksitas ditambah hanya bila didukung bukti statistik."""
    dm = lambda A, B: dm_test(A - Y_val, B - Y_val, h=lag)          # stat < 0 → A lebih baik
    lv = np.abs(P_val - Y_val[None]).mean((1, 2)); b = int(np.argmin(lv))
    keep = [i for i in range(len(names)) if i == b or dm(P_val[b], P_val[i])[1] >= cfg["mcs_alpha"]]
    Pv, Pt = P_val[keep], P_test[keep]
    best_v, best_t, level, lab_t = Pv.mean(0), Pt.mean(0), 1, np.zeros(len(Y_test), int)
    if len(keep) > 1:
        ps_prob = Problem(Pv, Y_val, Pt, Y_test, labels, W_opts, scale, cfg, fixed=dict(R=1, src=0, shrink=0.0))
        x, _, _, _ = run_optimizer("GA", ps_prob, cfg["budget"], seed, cfg); ps = ps_prob.decode(x)
        sv, st_ = ps_prob.predict(ps, "val")[0], ps_prob.predict(ps, "test")[0]
        stat, p = dm(sv, best_v)
        if stat < 0 and p < cfg["dm_alpha"]:
            best_v, best_t, level = sv, st_, 2
        pr = Problem(Pv, Y_val, Pt, Y_test, labels, W_opts, scale, cfg)
        x, _, _, _ = run_optimizer("GA", pr, cfg["budget"], seed, cfg); pp = pr.decode(x)
        rv, (rt, _, lt) = pr.predict(pp, "val")[0], pr.predict(pp, "test")
        pmin = het_min_p(Pv, Y_val, pr.labels[pr.key(pp)][0], lag)
        stat, p = dm(rv, best_v)
        if pr.neff[pr.key(pp)] > 1 and pp["shrink"] > 0 and pmin < cfg["gate_alpha"] and stat < 0 and p < cfg["dm_alpha"]:
            best_v, best_t, level, lab_t = rv, rt, 3, lt
    val_mase = np.abs(best_v - Y_val).mean() / scale
    return best_t, level, [names[i] for i in keep], val_mase, lab_t

