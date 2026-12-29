# Statistically gated hierarchical ensembles of time-series foundation models for weekly food-price forecasting

Code, processed data and cached forecasts for the manuscript

> Y. Ikhwani, M. Rasyidan, and M. Hasbi, "Statistically Gated Hierarchical Ensembles of Time-Series Foundation Models
> for Food-Price Forecasting under Market Variability: Diebold–Mariano Pruning with an Auditable Fallback,"
> *Journal of Future Artificial Intelligence and Technologies* (under review, submission 505).

## What is where

| Path | Content |
|---|---|
| `notebooks/FAITH_Revisi_MultiKota.ipynb` | Kaggle notebook (GPU) that downloads PIHPS data and produces the member forecasts (Chronos-Bolt, Chronos-2, Chronos-2 with calendar covariates, KAN, Mamba), runs the gate, the baselines and the ablations. Final version, used for the multi-city runs; the optimiser comparison (Table 11) comes from an earlier run in which BO-GP used five seeds on three series (see the note in the notebook's first cell). |
| `src/pipeline_core.py` | The notebook's functions without the PyTorch model classes, so that the gate, the GA and the baselines run on CPU from cached forecasts. |
| `src/run_offline.py` | Re-runs the Banjarmasin series, rainfall and ETTh1 from `data/cache/*/cache_preds.npz`, with the random walk as sixth member (GA optimiser only). |
| `src/ml_baselines.py` | SVR, random forest and XGBoost baselines and the component baselines (best validation member, mean of all members) for all 93 series. |
| `src/evaluate.py` | Pools all per-series results and computes average ranks, Friedman and Nemenyi tests, Wilcoxon signed-rank tests with Holm's adjustment, and the city table, for the 91 food-price series, South Kalimantan (51), the other Kalimantan cities (40) and all 93 series. MASE values are rounded to 12 decimal places first, so that forecasts identical up to floating-point error count as ties. |
| `src/make_numbers.py` | Formats the rows of Tables 6 and 9 of the manuscript from `out/tables/`. |
| `src/fig_rank.py` | Average-rank figure with the Nemenyi critical-difference band (Fig. 3). |
| `src/make_figures.py` | Regenerates the other data figures (Figs. 2 and 4–10) from the files in this repository. |
| `src/table5_dynamics.py` | Table 5 (share of weeks without a price change and volatility, 110 cities) from the panel of `did_haul.py`. |
| `src/did_haul.py` | Difference-in-differences analysis of Haul Guru Sekumpul and Maulid on the 110-city PIHPS panel. |
| `src/synthetic_gate.py` | Controlled simulation of when the gate adopts GA (Level 2) and regime (Level 3) weights. |
| `src/backtest_kalender.py` | Kaggle script of the rolling 2019–2026 backtest of the calendar covariates (needs a GPU and chronos-forecasting). |
| `data/pihps_multikota_weekly.csv` | Weekly PIHPS prices of ten level-1 commodities, 110 cities, 2018–2026 (retrieved 15 Dec 2026). |
| `data/banjarmasin/pihps_weekly_p21_r59.csv` | Weekly PIHPS prices of 31 commodities, Banjarmasin (retrieved 27 Nov 2026). |
| `data/pihps_weekly_p*_r*.csv` | Weekly PIHPS prices per city as downloaded by the notebook. |
| `data/rainfall_weekly_raw.csv` | Daily precipitation, Banjarmasin (3.32° S, 114.59° E), Open-Meteo historical weather API. |
| `data/cache/<series>/cache_preds.npz` | Cached member forecasts (validation and test origins) for all 93 series. |
| `data/kaggle_multicity/hasil_gabungan.csv` | Kaggle results of the six additional cities (60 series). |
| `out/` | Outputs of the CPU scripts as produced for the revised manuscript (re-created when the scripts run): `offline/` per-run results of the 33 Banjarmasin, rainfall and ETTh1 series, `ml/` conventional regressors and component baselines, `tables/` pooled statistics, `did/` difference-in-differences (with the placebo estimate of every province), `simulation/` controlled simulation, `figures/` regenerated figures. `out/kaggle/` holds the outputs of the Kaggle runs that were not re-run on CPU because they need the GPU stage or measure run times: the seven-optimiser comparison on bird's-eye chili, rainfall and ETTh1 (`hasil_semua.csv`, `konvergensi.csv`; Table 11 and Fig. 7) and the rolling calendar backtest (`backtest/`; Section 4.10 and Fig. 10). |

PIHPS prices are published by Bank Indonesia (https://www.bi.go.id/hargapangan); the download functions in the
notebook retrieve the same data. ETTh1 is not redistributed here: download `ETTh1.csv` from https://github.com/zhouhaoyi/ETDataset (folder `ETT-small`)
into `data/etth1/`.

## Reproducing the results on CPU

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cd src
python -I run_offline.py        # about 30 min on two cores
python -I ml_baselines.py       # about 40 min on two cores
python -I evaluate.py           # tables in out/tables/ (and the log printed to the console)
python -I make_numbers.py       # rows of Tables 6 and 9
python -I did_haul.py ../data/pihps_multikota_weekly.csv ../out/did   # or call did_haul.run(...)
python -I synthetic_gate.py
python -I table5_dynamics.py    # after did_haul.py
python -I fig_rank.py
python -I make_figures.py       # figures in out/figures/
```

Member forecasts are read from the cache, so a GPU is needed only to regenerate them with the Kaggle notebook.
`run_offline.py` also writes the notebook's per-series figures and tables next to each `cache_preds.npz`; the cached
member forecasts themselves are not changed by the re-run.
Model checkpoints used in the Kaggle runs: `amazon/chronos-bolt-small` at commit
`772f3d25d38aec6d914c8949dab4462e2d46f5d8` and `amazon/chronos-2` at commit `29ec3766d36d6f73f0696f85560a422f50e8498c`.

## Settings

Splits 60/20/20 (PIHPS, rainfall) and 70/10/20 (ETTh1); horizon 4 weeks (24 h for ETTh1); origins every week (every
24 h for ETTh1); input window 52 weeks (104 for rainfall, 96 h for ETTh1); gate thresholds 0.10 (Level 0) and 0.05
(Levels 2 and 3); GA population 40, 1000 evaluations, seeds 0–9 for the three fully analysed series and 0–2 for the
other series; KAN and Mamba seed 0; k-means and the conventional regressors `random_state=0`. See Table 3 of the
manuscript for the complete list.
