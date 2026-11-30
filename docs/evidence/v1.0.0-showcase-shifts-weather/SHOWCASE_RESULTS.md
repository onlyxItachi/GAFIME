# GAFIME v1.0.0 Extreme Real-World Feature Discovery Showcase: Yandex Shifts Weather (10M Rows × Arity 1–5 CUDA Mutual Information on A100-SXM4-80GB)

> **Isolation & Frozen-Engine Invariant:** This showcase is strictly separated from the standard heterogeneous hardware qualification evidence under `docs/evidence/v1.0.0-colab/`. Every measurement below ran against the unmodified frozen `release/v1.0.0` (`06d82a4082e96f0821abe0e323ea91f4c7ee6744`, bundle SHA-256 `bcb6882f3e1a8c89feb7f956cee636d84faad7229d6cc87519e2e2072c0e8ada`) public Python/CUDA APIs only—zero frozen production edits and zero private ABI violations.

## Executive Summary

Using one **`NVIDIA A100-SXM4-80GB`** (`sm_80`, Ampere, 80 GiB HBM2e @ 2.04 TB/s, 167.05 GiB host RAM, 12 vCPU), frozen GAFIME v1.0.0 evaluated **`110,301,767,319,000` (`110.30 trillion`) real-world meteorological candidate-rows** using native CUDA **Mutual Information (`bins=96`, `precision="mixed"`)** across **all `8,301,324` training rows** of the **Yandex Shifts Weather Prediction** dataset (10,000,000 total records, CC BY-NC-SA 4.0, non-commercial research) without row subsampling:

| Headline Metric | Verified Value |
|---|---:|
| Dataset & Target | Yandex Shifts Weather (`10,000,000 × 126` raw, `fact_temperature`) |
| Post-Encoding Discovery Space | **`F = 140`** (`120` raw numeric + `10` One-Hot + `4` cyclical + `6` GAFIME `OTSEncoder`) |
| Training Split Evaluated (Zero Subsampling) | **`8,301,324` rows** (`2018-09-01` – `2019-06-30`, `4.33 GiB` float32) |
| Temporal Holdout Splits | `val`: `849,338` (`2019-07`), `test`: `849,338` (`2019-08`) |
| Strictly Unique Candidates Evaluated | **`10,664,986`** (`k=1: 140`, `k=2: 9,730`, `k=3: 447,580`, `k=4: 4,753,068`, `k=5: 5,454,468`) |
| Total Raw Candidate Evaluations (5 Seeds) | **`13,287,250`** (`100.00%` archived losslessly in `30` `.jsonl.gz` shards, `485.15 MiB`) |
| Total Candidate-Rows Evaluated | **`110,301,767,319,000` (`110.30 Trillion`)** |
| Total GPU Compute Time (5 Passes) | **`6,948.99 s` (`115.82 min` = `1.93 h`)** |
| Aggregate Sustained GPU Throughput | **`15.873 GEval/s`** (`15.836 – 15.930 GEval/s`, `<0.6%` pass-to-pass spread) |
| Peak VRAM / Peak Power / Peak Temp | **`5,048 MiB` (`4.93 GiB` / `80 GiB`)** / **`418.48 W`** / **`68.0 °C`** |
| GIL-Free 1Hz Telemetry Mean (Passes 2–5, `5,553` samples) | **`298.40 W`**, **`99.92%` GPU util**, **`1,407.7 MHz` SM**, **`1,593.0 MHz` HBM2e**, **`54.1%` mem util** |
| Calibrated 5-Pass Compute Energy | **`2.073 MJ` (`0.576 kWh`)** → **`53.2 million` candidate-rows / Joule** |
| Overflows / Non-Finite Scores / Failed Candidates | **`0` / `0` / `0`** |
| Full-Scale Enriched Top-1,000 Parquet Archive | **`10,000,000 × 1,144` cols**, **`36.48 GiB`** (`21/21` partitions on Drive, bit-exact `abs_diff = 0.000e+00`) |
| Ridge Holdout RMSE Improvement (`val` / `test`) | **`2.2857 → 2.2445 °C` (`-0.0412 °C`)** / **`2.3334 → 2.2933 °C` (`-0.0401 °C`)** (monotonic k=2→3→4/5!) |
| HistGBDT Holdout RMSE Improvement (`val` / `test`) | **`2.0548 → 2.0382 °C` (`-0.0166 °C`)** / **`2.0677 → 2.0653 °C`** (optimal at `base + k2 + k3`, `R² = 0.92356`) |

---

## 1. Dataset, Temporal Splits & Real-World Data Quality Audit

- **Source:** `full-dataset.tar` (`15.84 GiB`, `shifts_weather.csv` = `16,185.7 MiB`, `10,000,000` rows × `126` columns; all 126 raw columns are numeric `Int64`/`Float64`; string Köppen labels live only in the separate `koppen_climate_map.tsv` grid without station lat/lon join keys in `shifts_weather.csv`).
- **Target (`fact_temperature`):** `0` nulls, `0` NaNs; range `[-78.0, +66.0] °C`, `mean = 14.049 °C`, `std = 12.300 °C` (`train mean = 12.161 °C`, `val mean = 23.097 °C`, `test mean = 23.457 °C`—exhibiting a pronounced Northern Hemisphere seasonal shift).
- **Strict Temporal Boundaries (Zero Leakage):**
  - `train`: `2018-09-01` – `2019-06-30` (`8,301,324` rows, 10 months) — all medians, column means, duplicate audits, and `OTSEncoder` statistics fitted strictly here.
  - `val`: `2019-07-01` – `2019-07-31` (`849,338` rows, 1-month shift).
  - `test`: `2019-08-01` – `2019-08-31` (`849,338` rows, 2-month shift).

### Critical Data Quality & Sentinel Catches
1. **Hidden `-9999.0` Sentinel in `gfs_soil_temperature`:** Despite reporting `0.00%` nulls, `gfs_soil_temperature` stored literal `-9999.0` on all `1,490,737` rows where `gfs_soil_temperature_available == 0` (inducing a spurious `r = 0.999996` correlation with `gfs_soil_temperature_available` that would have collapsed all physical soil temperatures `[-66.05, +56.59] °C` into a single histogram bin!). Masking `gfs_soil_temperature` to `NULL` whenever `gfs_soil_temperature_available == 0` restored clean physical soil temperatures (`train mean = 12.09 °C, std = 12.05 °C`) while preserving `gfs_soil_temperature_available`. No other column had extreme sentinel artifacts.
2. **Eliminated Columns (Recorded in `preprocessing_manifest.json`):**
   - `fact_cwsm_class` — **Dropped (Target Leakage):** Concurrent ground-station weather/precipitation class (Shifts classification target; leaks freezing/precipitation regime).
   - `fact_time` — **Excluded Raw (Temporal Split Key):** Replaced by shift-safe periodic/synoptic temporal encodings (`oh_synoptic_03z..21z`, `cyc_hour_{sin,cos}`, `cyc_doy_{sin,cos}`, `ots_hour_utc`).
   - `wrf_hail` — **Dropped (Constant Zero):** `0.0` on 100% of all `9,225,791` non-null rows (`std = 0.0`).
   - `wrf_t2_interpolated` — **Dropped (Exact Duplicate):** Bit-for-bit identical to `wrf_t2` across all `8,301,324` training rows (`r = 1.00000000`, `max_abs_diff = 0`).
   - `gfs_timedelta_s` — **Replaced by Semantic One-Hot:** Only 3 finite nominal forecast-step offsets `{0, 3600, 7200}s` (plus missing tracked by `gfs_available`); replaced by `oh_gfs_td_{0s,3600s,7200s}` to avoid imposing fake ordinality.

### Native GAFIME `DataQualityAnalyzer` & `OTSEncoder` Evaluation
- **`DataQualityAnalyzer` (`100,000` strided train rows, `4.28 s`):** Correctly identified `constant: 1` (`wrf_hail`) and `categorical: 3` (`cmc_0_6_1_0`, `cmc_horizon_h`, `gfs_horizon_h`). Its entropy-based `recommended_drop` list (`14` cols) also flagged sparse meteorological events (`wrf_graupel`, `cmc_0_1_11_0`) and binary NWP availability flags (`cmc/gfs/wrf_available`) as `low_variance`; we consciously retained physically meaningful sparse weather and availability signals and dropped only provably constant/duplicate/leakage features.
- **Rust+Rayon `OTSEncoder` (`n_permutations=4`, `prior_weight=50.0`, fit strictly on `train`):**
  - `ots_hour_utc` (`K=24`, `r_tr=+0.0865 → r_va=+0.1642, r_te=+0.1646`) and `ots_cmc_cloud_regime` (`K=20`, `r_tr=+0.1220 → r_va=+0.1472, r_te=+0.1454`) generalized cleanly into July–August.
  - `ots_nwp_avail_regime` (`K=12`, `r_tr=+0.1474 → r_va=-0.0040, r_te=+0.0005`) and `ots_gfs_horizon_h` (`r_tr=+0.0928 → r_va=-0.0029, r_te=+0.0024`) revealed classic **temporal outage-date confounding**—outages in `train` occurred during colder months, so target encoding memorized seasonal means that collapsed in summer holdouts.
- **FP32 Arity-5 Overflow Pre-Audit:** Worst-case 5-way centered product magnitude in raw physical units = `2.093e+22` (`<< FLT_MAX = 3.40e+38`, `overflow_safe = True`). Verified **`0` overflows** across all `110.30 trillion` evaluated candidate-rows.

---

## 2. MI Pilot, Adaptive `bins=96` Scaling, Precision & Metric Calibration

### Row Scaling on Real Shifts Weather (`F = 140`, `bins=96`, `precision="mixed"`, CUDA A100)
| Pilot Workload | Rows (`N`) | Candidates | Compile (s) | GPU Analyze (s) | Arrow Export (s) | Throughput | `ovf` / `nan` | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MI `k≤3` (`10K/k`) | `250,000` | `19,870` | `1.839` | `0.194` | `0.001` | **`25.665 GEval/s`** | `0 / 0` | `564 MiB` |
| MI `k≤3` (`10K/k`) | `1,000,000` | `19,870` | `7.771` | `0.804` | `0.000` | **`24.703 GEval/s`** | `0 / 0` | `970 MiB` |
| MI `k≤3` (`10K/k`) | `2,000,000` | `19,870` | `15.174` | `1.648` | `0.000` | **`24.121 GEval/s`** | `0 / 0` | `1,508 MiB` |
| MI `k≤3` (`10K/k`) | `4,000,000` | `19,870` | `30.164` | `3.400` | `0.001` | **`23.379 GEval/s`** | `0 / 0` | `2,584 MiB` |
| MI `k≤3` (**Full Train**) | **`8,301,324`** | `19,870` | `62.019` | `7.602` | `0.000` | **`21.697 GEval/s`** | `0 / 0` | `4,896 MiB` |
| **MI `k≤5` (Full Train)** | **`8,301,324`** | `39,870` | `62.452` | **`18.542`** | `0.001` | **`17.850 GEval/s`** | **`0 / 0`** | **`4,896 MiB`** |

### Precision Comparison (`N = 1,000,000`, `k≤3`, `19,870` cands, `bins=96` MI)
| Precision | Compile (s) | Analyze (s) | Throughput | Peak VRAM | Mean `|Δ|` vs FP64 | Spearman `ρ` vs FP64 | Top-100 Jaccard vs FP64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32` | `7.262` | `0.793` | `25.059 GEval/s` | `970 MiB` | `0.002614` | `0.96490` | `0.9802` |
| **`mixed`** | `7.612` | **`0.801`** | **`24.812 GEval/s`** | **`970 MiB`** | **`0.000952`** | **`0.98484`** | **`1.0000` (exact!)** |
| `fp64` | `9.440` | `0.924` | `21.504 GEval/s` | `1,508 MiB` | `0.0` (ref) | `1.00000` | `1.0000` |

### Metric Comparison (`N = 1,000,000`, `k≤3`, `19,870` cands, `precision="mixed"`)
- **`mutual_info (bins=96)`:** **`0.801 s` (`24.812 GEval/s`)** — **`32.6%` faster than `pearson` (`1.062 s`, `18.713 GEval/s`) and `r2` (`1.067 s`, `18.626 GEval/s`)** on A100-SXM4-80GB because `mixed` MI performs cheap `fp32` streaming + on-chip shared-memory `u32` histogram `atomicAdd` (`36 KB` per block inside A100's 192 KB SM SRAM) and reduces `9,216` bin counts in `fp64` only once at the end, whereas `mixed` Pearson/R² executes per-row `fp64` accumulation!
- **Non-linear Divergence (`Spearman(MI, |Pearson|) = 0.5520`):** Example `cmc_0_0_0_2_interpolated * cmc_available` yields **`MI = 0.3351`** while **`Pearson r = -0.0035`** (linearly invisible).

---

## 3. Full-Scale Multi-Arity MI Discovery (`110.30 Trillion` Candidate-Rows) & `512 MiB` Public-API Strategy

In frozen GAFIME v1.0.0 (`crates/gafime-orchestrator/src/plan/combos.rs`), `max_combinations_per_k` applies uniformly across arities and unranked host storage is strictly capped at **`512 MiB`**. For `F = 140`, `max_comb_size = 5`, `max_combinations_per_k = 5,000,000` in a single call requires **`655.56 MiB > 512 MiB`** and is rejected cleanly.

To satisfy the exact Arity 1–5 budget strictly via the frozen public API (zero private ABI edits), we ran **5 distinct `random_seed` passes (`201..205`)** at `max_comb_size = 5, max_combinations_per_k = 1,100,000, top_features_for_higher_k = 140` (**`164.61 MiB/pass << 512 MiB`**). Because `legacy_higher_feature_order_f64` shuffles feature order per seed before lexicographic generation, 5 independent passes both stay well under the `512 MiB` host cap and explore 5 distinct random anchor permutations across the 417M Arity-5 space:

| Pass (`seed`) | Compile (s) | GPU Analyze (s) | Throughput | Arrow / Diag / JSONL.GZ (s) | `ovf/nf` | `Pmean / Pmax` (W) | `Tmean / Tmax` (°C) | GPU / Mem Util (%) | Energy (kJ) | Shards (`MiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pass 1 (`201`)* | `62.67` | `1,393.04` (`23.22m`) | `15.836 GEval/s` | `0.056 / 0.65 / 8.77` | `0 / 0` | *(terminal: ~272 W)* | *(55–62 °C)* | *(100% / 54%)* | *(est. 415.7)* | `6` (`97.5`) |
| Pass 2 (`202`) | `62.53` | `1,389.98` (`23.17m`) | `15.871 GEval/s` | `0.058 / 0.64 / 8.43` | `0 / 0` | **`296.0 / 416.1`** | `56.9 / 68.0` | **`99.91 / 53.63`** | **`411.4`** | `6` (`97.0`) |
| Pass 3 (`203`) | `62.80` | `1,391.43` (`23.19m`) | `15.854 GEval/s` | `0.054 / 0.60 / 8.31` | `0 / 0` | **`301.1 / 418.5`** | `57.2 / 68.0` | **`99.93 / 54.60`** | **`419.0`** | `6` (`97.1`) |
| Pass 4 (`204`) | `62.78` | `1,384.85` (`23.08m`) | `15.930 GEval/s` | `0.059 / 0.64 / 10.21` | `0 / 0` | **`297.9 / 417.0`** | `56.9 / 68.0` | **`99.93 / 54.21`** | **`412.6`** | `6` (`96.5`) |
| Pass 5 (`205`) | `63.42` | `1,389.69` (`23.16m`) | `15.874 GEval/s` | `0.055 / 0.58 / 8.05` | `0 / 0` | **`298.6 / 414.9`** | `56.9 / 68.0` | **`99.89 / 54.14`** | **`414.9`** | `6` (`97.1`) |
| **Total (5 Passes)** | **`314.19`** | **`6,948.99` (`115.82m`)** | **`15.873 GEval/s`** | **`0.28 / 3.11 / 43.77`** | **`0 / 0`** | **`298.4 / 418.5`** | **`56.9 / 68.0`** | **`99.92 / 54.15`** | **`2,073.6` (`0.576 kWh`)** | **`30` (`485.15`)** |

*\*Note on Pass 1 telemetry: Pass 1 used an in-process Python `threading.Thread` sampler that was starved by the Python GIL during the 23.2-minute native C++/CUDA `analyze()` call (recording idle boundary readings `84.98 W` mean / `96.78 W` max), while an independent live terminal `nvidia-smi -l 5` confirmed `266–276 W, 1410 MHz SM, 1593 MHz HBM2e, 100% GPU util, 54% mem util, 4962 MiB VRAM`. Starting at Pass 2, telemetry was upgraded to a GIL-free 1Hz OS `nvidia-smi -l 1` subprocess capturing `5,553` 1-second samples across Passes 2–5 (`SM clock mean = 1,407.7 MHz`, `HBM2e clock = 1,593.0 MHz`, `VRAM peak = 5,048 MiB`).*

### Exact Candidate Accounting & Cross-Pass Determinism Audit
| Arity `k` | Combinatorial Space `C(140, k)` | Raw Evaluated (5 Passes) | Strictly Unique Evaluated | Target Budget | Status |
|---:|---:|---:|---:|---:|---|
| 1 | `140` | `700` | **`140`** | Full (`140`) | **100% Complete** |
| 2 | `9,730` | `48,650` | **`9,730`** | Full (`9,730`) | **100% Complete** |
| 3 | `447,580` | `2,237,900` | **`447,580`** | Full (`447,580`) | **100% Complete** |
| 4 | `15,329,615` | `5,500,000` | **`4,753,068`** | `1,000,000` | **4.75× Target Exceeded** |
| 5 | `416,965,528` | `5,500,000` | **`5,454,468`** | `5,000,000` | **1.09× Target Exceeded** |
| **Total** | `432,752,593` | **`13,287,250`** | **`10,664,986`** | — | **`zero_data_loss_verified = true`** |

- **Cross-Pass Floating-Point Non-Associativity Finding (`k=1..3`, `457,450` shared candidates across 5 shuffled feature orders):** `max_abs_mi_spread = 3.444e-04`, `mean_abs_mi_spread = 1.6e-07`—reflecting `float32` multiplication non-associativity `((a*b)*c)` vs `((c*a)*b)` occasionally shifting boundary samples by 1 bin out of 96!

---

## 4. Top-1,000 Real Interaction Materialization (`10,000,000 × 1,144` Lossless Parquet)

- **Selection:** Top `1,000` strictly non-unary (`k ≥ 2`) unique interactions ranked by `train` MI (`k=2: 113`, `k=3: 306`, `k=4: 453`, `k=5: 128`).
- **Bit-Exact Semantic Verification (`8,301,324` rows):** Materializing `#1` (`gafime_int_0001_k2 = (cmc_0_0_0_2_interpolated - mu) * (cmc_available - mu)`) left-to-right in `float32` using strictly `train`-split finite means and scoring it as a unary feature in GAFIME CUDA MI produced **`native_MI = 0.3258130998` vs `materialized_unary_MI = 0.3258130998` (`abs_diff = 0.000e+00`)**.
- **Lossless Google Drive Archive:** `21/21` Zstd Parquet partitions (`17` train + `2` val + `2` test = **exact `10,000,000` rows × `1,144` columns**, `36.477 GiB` total, zero NaN/Inf, SHA-256 verified in `enriched_parquet_manifest.json`).

---

## 5. Scientific Value, Redundancy Audit, Temporal Holdout Ablations & Residual Discovery

### 5.1 Temporal Holdout MI Retention & Shortlist Statistical Validation
| Split | Spearman `ρ` | Pearson `r` | Mean MI (`train → holdout`) | Median Retention Ratio | Top-100 Overlap | `k=2` `ρ` | `k=3` `ρ` | `k=4` `ρ` | `k=5` `ρ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` (`2019-07`, `849K`) | `0.5592` | `0.5784` | `0.2132 → 0.1532` | `70.7%` | `28.0%` | `0.4306` | `0.4861` | `0.6345` | `0.6535` |
| `test` (`2019-08`, `849K`) | `0.5854` | `0.5738` | `0.2132 → 0.1529` | `69.4%` | `36.0%` | `0.4308` | `0.4965` | `0.6683` | `0.7062` |

- **Shortlist Statistical Validation (`val` holdout, `100,000` rows, `num_repeats=5`, `permutation_tests=25`):** **`50 / 50` Top-50 interactions statistically significant (`max_p = 0.0385 ≤ 0.05`, `max_bootstrap_std = 0.006585`)** in `0.34 s`.

### 5.2 Redundancy Clustering & Centering Mechanics (Honest Critical Finding!)
- At `|r| ≥ 0.95` on `val`, the Top-1,000 MI interactions collapse into **`234` unique clusters (`766` redundant variants, largest cluster = `14`)**; `331 / 1,000` include NWP availability flags, `971 / 1,000` are genuinely non-linear (`max |r|` to any base feature `< 0.85`), and `17 / 1,000` achieve strictly positive synergy over `max(unary MI)`.
- **Mechanistic Discovery — Centered Binary/One-Hot Modulation:** Under GAFIME's centered-product operator, binary/One-Hot indicators `{0, 1}` map to `{-p, 1-p}` (never zero!). Consequently, multiplying a dominant temperature forecast (`gfs_temperature_sea_interpolated`, `cmc_0_0_0_2_interpolated`) by 1–4 sparse binary/One-Hot indicators (`cmc_available`, `oh_synoptic_*`) creates a large family of **diurnal/availability-modulated signed copies** (e.g., `gfs_temperature_sea_interpolated * oh_synoptic_03z * oh_synoptic_06z * oh_synoptic_09z * oh_synoptic_15z`, `k=5`, `MI = 0.2319`, flipping sign between 12-hour synoptic UTC hemispheres!). This explains both why raw Top-K contains substantial variant clustering **and** why redundancy-deduplicated selection materially outperforms naive Raw Top-K below!

### 5.3 Predictive Utility Ablations on Strict Temporal Holdouts (`val: 2019-07` & `test: 2019-08`, ALL `849,338` Rows Each)
Models were trained strictly on `train` (`600,000` strided rows spanning all 10 months); interactions were selected & deduplicated strictly on `train` only:

| Feature Set | Cols | Ridge `val` RMSE | Ridge `test` RMSE | Ridge `test` R² | HistGBDT `val` RMSE | HistGBDT `test` RMSE | HistGBDT `test` MAE | HistGBDT `test` R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `01_raw_120` (cleaned numeric only) | 120 | `2.2857` | `2.3334` | `0.90242` | `2.0548` | `2.0677` | `1.5482` | `0.92338` |
| `02_base_140_encoded` (+One-Hot/Cyc/OTS) | 140 | `2.2819` | `2.3349` | `0.90229` | `2.0433` | `2.0746` | `1.5516` | `0.92287` |
| `03_base_plus_k2` (+40 dedup Arity-2) | 180 | `2.2467` | `2.3022` | `0.90501` | `2.0384` | `2.0673` | `1.5506` | `0.92341` |
| **`04_base_plus_k2_k3`** (+40 dedup Arity-3) | 220 | `2.2449` | `2.2961` | `0.90551` | **`2.0382`** | **`2.0653`** | `1.5500` | **`0.92356`** |
| **`05_base_plus_k2_k3_k45`** (+40 dedup Arity-4/5) | 260 | **`2.2445`** | **`2.2933`** | **`0.90574`** | `2.0445` | `2.0742` | `1.5548` | `0.92290` |
| `06_base_plus_raw_top60` (naive, no dedup) | 200 | `2.2658` | `2.3142` | `0.90402` | `2.0410` | `2.0709` | `1.5500` | `0.92315` |
| `07_base_plus_k2345_res` (+30 residual MI) | 290 | `2.2451` | `2.2956` | `0.90555` | `2.0397` | `2.0703` | `1.5529` | `0.92319` |

**Key Scientific Takeaways:**
1. **Linear Model (`Ridge`) — Monotonic Lift Through Arity 5:** Adding deduplicated GAFIME interactions monotonically lowered RMSE across **every single arity stage** (`2.3334 → 2.3022 → 2.2961 → 2.2933 °C`, **`-0.0412 °C` on `val`, `-0.0401 °C` on `test`**), confirming that multiplicative diurnal/synoptic interactions unlock genuine non-linear structure unreachable by linear regression.
2. **Non-Linear Tree Ensemble (`HistGradientBoostingRegressor`) — Arity 2–3 Sweet Spot:** **`04_base_plus_k2_k3`** achieved the **best overall holdout accuracy (`val = 2.0382 °C`, `test = 2.0653 °C`, `R² = 0.92356`)**, beating both `raw_120` and `base_140` on both unseen future months. Adding 40 Arity 4–5 products slightly increased variance (`2.0445 / 2.0742 °C`) in a deep tree ensemble under seasonal shift.
3. **Redundancy Filtering Matters:** Deduplicated Arity-2 (`03_base_plus_k2`, 40 interactions) decisively outperformed naive `06_base_plus_raw_top60` (60 interactions) on **both** `Ridge` (`-0.0191 / -0.0120 °C`) and `HistGBDT` (`-0.0026 / -0.0036 °C`).

### 5.4 Leakage-Safe GPU Residual MI Discovery (`1M` Out-of-Time Residuals × `509,870` Cands in `22.35 s` = `22.81 GEval/s`)
Fitting a baseline `HistGradientBoostingRegressor` strictly on early training months (`2018-09..2019-03`) and running GAFIME CUDA MI (`k≤4`, `bins=96`) on strictly out-of-time late-train residuals (`2019-04..2019-06`, `1,000,000` rows, baseline OOT RMSE `2.3475 °C`) immediately diagnosed the baseline model's **#1 systematic error regime**:
- Top residual interactions were multi-feed **NWP outage & forecast-step misalignment regimes** (`gfs_soil_temperature_available * gfs_available`, `wrf_available * gfs_available`, `cmc_available * gfs_available`).
- Remarkably, **`#3` (`oh_gfs_td_3600s * oh_gfs_td_7200s * oh_gfs_td_0s`, `k=3`, `MI = 0.02424`, pure synergy `+0.02130`!)** mathematically reconstructed the latent `gfs_available == 0` missing-feed regime purely from the 3-way product of three individually weak (`MI ≈ 0.0029`) mutually exclusive One-Hot indicators!
- Temporal check (`MI_tr = 0.0268 → MI_va = 0.0102 → MI_te = 0.0000`) further revealed that GFS outages were concentrated in spring (`2019-04..06`) and partially July (`val`), vanishing in August (`test`), explaining why adding outage-specific residual terms helped `val` (`2.0445 → 2.0397 °C`) and `test` (`2.0742 → 2.0703 °C`) over `05_base_plus_k2_k3_k45` while `04_base_plus_k2_k3` remained optimal overall.

---

## 6. Archive Provenance & Reproduction

- **Dedicated Google Drive Showcase Folder (Isolated from `allocations/`):**
  `MyDrive/GAFIME-v1.0.0-Qualification/showcase/yandex_shifts_weather_a100_80gb/` (`69` files, **`36.953 GiB`**, `integrity_verified = true`):
  - `candidate_archive/shards/` — `30` SHA-256 verified `.jsonl.gz` shards (`485.15 MiB`, all `13,287,250` evaluated candidates, zero loss) + `candidate_archive_manifest.json`
  - `enriched_top1000_parquet/` — `21` SHA-256 verified Zstd Parquet partitions (`36.477 GiB`, all `10,000,000 × 1,144` rows) + `enriched_parquet_manifest.json`
  - `telemetry/` — `4` GIL-free 1Hz `nvidia-smi` CSV time series (`gpu_telemetry_pass_{202..205}.csv`)
  - `top1000_interactions_catalog.json`, `top1000_interactions_ranking.csv`, `schema_inspection.json`, `preprocessing_manifest.json`, `mi_pilot_and_calibration.json`, `scientific_validation_report.json`, `SHOWCASE_RECEIPT.json`, `showcase_compact_bundle.tar.gz`
- **Compact Repo Evidence:**
  - `docs/evidence/v1.0.0-showcase-shifts-weather/SHOWCASE_MANIFEST.json`
  - `docs/evidence/v1.0.0-showcase-shifts-weather/top100_interactions_summary.csv`
  - `tests/heterogeneous_characterization/showcase_shifts_weather/` (reusable pipeline scripts + telemetry module)

---

## 7. Cross-Architecture Replication & Bit-Exact Determinism Proof: `A100-SXM4-80GB (sm_80)` vs `RTX PRO 6000 Blackwell G4 (sm_120)` (`220.60 Trillion` Combined Candidate-Rows!)

To prove both **hardware-independent numerical determinism** and **multi-seed stochastic discovery** across distinct GPU architectures, we replicated the exact 5-pass `110.30 Trillion` Yandex Shifts Weather campaign on an **`NVIDIA RTX PRO 6000 Blackwell Server Edition`** (`sm_120`, 188 SMs, 96 MiB L2, 97,887 MiB GDDR7 ECC, 600 W TDP, AMD EPYC 9B45 48T, 176.9 GiB RAM) using `--json-only` mode (zero redundant 36 GiB Parquet materialization) reading the bit-identical `8,301,324 × 140` `float32` training matrix via columnar Parquet projection from the A100 archive.

### 7.1 Seed `201` Cross-Architecture Parity Audit (`sm_80` Ampere vs `sm_120` Blackwell — `22.06 Trillion` Candidate-Rows)

| Cross-Architecture Verification Metric (Seed `201`, Arity 1..5, `bins=96` MI) | **A100-SXM4-80GB (`sm_80`)** | **RTX PRO 6000 Blackwell G4 (`sm_120`)** | **Parity / Speedup** |
|---|---:|---:|---:|
| Evaluated Candidates / Candidate-Rows | `2,657,450` / `22.06T` | `2,657,450` / `22.06T` | **`exact_candidate_set_match = true`** |
| **Bit-Exact MI Score Matches (`abs_diff == 0.0`)** | Reference (`6` `.jsonl.gz` shards) | **`2,657,450 / 2,657,450`** | **`100.000000%` (`max_abs_diff = 0.0`!)** |
| Top-1,000 (`k≥2`) Set Overlap / Top-100 Exact Rank Order | Reference | **`1,000 / 1,000`** / **`100 / 100`** | **Exact** |
| Compile + Upload Time | `62.67 s` | **`14.82 s`** | **`4.23×` faster** |
| **GPU Analyze Time** | `1,393.04 s` (`23.22 min`) | **`584.31 s` (`9.74 min`)** | **`2.384×` faster** |
| **Sustained Throughput** | `15.836 GEval/s` | **`37.755 GEval/s`** | **`2.384×` faster** |
| Mean / Peak Power (1Hz GIL-Free Subprocess) | `~298.4 W` / `418.5 W` | **`376.7 W` / `607.1 W`** | Peak at `600 W` TDP ceiling |
| Compute Energy per `22.06T` Pass | `~115.5 Wh` (`~415.7 kJ`) | **`61.13 Wh` (`220.1 kJ`)** | **`1.89×` less energy** |
| Peak Temp / SM Clock / GPU Util / Peak VRAM | `68 °C` / `1,410 MHz` / `99.9%` / `5,048 MiB` | **`79 °C` / `2,422 MHz` / `99.83%` / `5,179 MiB`** | `0` overflows, `0` non-finite |

### 7.2 Full 5-Pass Blackwell G4 Sweep (`201` + Fresh Unseen Seeds `301..304` = `110.30 Trillion` Candidate-Rows)

| Pass (`seed`) | Role | Compile (s) | Analyze (s) | Throughput | Energy (Wh) | Mean / Peak Power (W) | Peak °C | Canonical Combo SHA-256 (16) | `ovf/nf` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **Pass 1 (`201`)** | Cross-GPU parity vs A100 | `14.82` | `584.31` | `37.755 GEval/s` | `61.13` | `376.7 / 607.1` | `79.0` | `4cd5091069e06d17` | `0 / 0` |
| **Pass 2 (`301`)** | Fresh stochastic exploration | `14.77` | `584.25` | `37.758 GEval/s` | `60.43` | `372.3 / 606.7` | `79.0` | `bebdd2a6be7d8428` | `0 / 0` |
| **Pass 3 (`302`)** | Fresh stochastic exploration | `14.49` | `583.57` | `37.802 GEval/s` | `60.43` | `372.8 / 602.4` | `79.0` | `21e61a082a91cd10` | `0 / 0` |
| **Pass 4 (`303`)** | Fresh stochastic exploration | `14.53` | `584.00` | `37.775 GEval/s` | `59.59` | `367.3 / 604.5` | `79.0` | `c53a67afcfcf0acd` | `0 / 0` |
| **Pass 5 (`304`)** | Fresh stochastic exploration | `14.43` | `584.26` | `37.758 GEval/s` | `60.30` | `371.5 / 605.6` | `79.0` | `d06a595782628742` | `0 / 0` |
| **Total (`110.30T`)** | **`5/5` distinct combo hashes** | **`73.04`** | **`2,920.39` (`48.67 min`)** | **`37.770 GEval/s`** | **`301.88 Wh` (`1.91×` vs A100)** | **`372.1 / 607.1 W`** | **`79.0 °C`** | **`<0.74 s` spread across 5 runs** | **`0 / 0`** |

- **Multi-Seed Stochastic Exploration Proof (`Seeds 301..304` vs A100's `201..205` Top-1,000):** All 5 passes produced `5/5` distinct `canonical_combo_array_sha256` digests while preserving exact exhaustive `k=1..3` leaders (`cmc_0_0_0_2_interpolated * cmc_available = 0.325813`). Fresh seeds `301..304` surfaced **`668` interactions not present in A100's `201..205` Top-1,000**, including **`90` brand-new `k=4` discoveries** peaking at **`MI = 0.240713`** (`gfs_available * gfs_temperature_sea_interpolated * oh_synoptic_03z * oh_synoptic_15z`, discovered in Seed `301`).
- **Google Drive JSON-Only Archive:** `MyDrive/GAFIME-v1.0.0-Qualification/showcase/yandex_shifts_weather_g4_blackwell_96gb/` (`g4_blackwell_5seed_summary.json`, `pass_{201,301..304}_summary.json`, `pass_{201,301..304}_top1000.json`, and 1Hz GIL-free telemetry CSVs).
