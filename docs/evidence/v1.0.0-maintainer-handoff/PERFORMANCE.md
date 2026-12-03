# GAFIME v1.0.0 — Performance Atlas

The frozen v1.0.0 engine turns one-time compilation and data residency into reusable execution. This atlas measures what that changes at several boundaries, from an individual replay to five sustained passes over 8.3 million weather observations. The benchmark campaign spans four physical CUDA architectures. Separate installed-wheel measurements cover Radeon 890M ROCm and hosted Apple Silicon Metal.

Measurements use the official distributions from run `45857407051`, built from `06d82a4082e96f0821abe0e323ea91f4c7ee6744`. The charts use compact extracts of selectively retrieved original Drive timing records, environment receipts, profiler exports and research outputs. Numerical extracts and input SHA-256 ledgers accompany the charts. The qualification report and manifest describe the wider campaign. [Official build](https://github.com/onlyxItachi/GAFIME/actions/runs/45857407051) · [Characterization report](https://github.com/onlyxItachi/GAFIME/blob/8e2aac9375f5577548f9bfbfb9726f0a26627708/docs/evidence/v1.0.0-colab/BENCHMARK_RESULTS.md) · [Evidence manifest](https://github.com/onlyxItachi/GAFIME/blob/8e2aac9375f5577548f9bfbfb9726f0a26627708/docs/evidence/v1.0.0-colab/EVIDENCE_MANIFEST.json)

## v0.4.7 eager and v1.0.0 compiled execution

![Ratios of v0.4.7 eager to v1 compiled runtime on three matched datasets and four devices at two timing boundaries](atlas/figures/cuda-version.svg)

Each comparison holds the dataset, candidate selection and timing boundary constant. Both v1 replay timers start after residency and compilation. The v0.4.7 eager call retains its per-call work. Report-return measures time until the report is available. Report plus materialization also includes conversion of the result to a frame. The ratio divides the baseline median by the candidate median. [A/B samples](atlas/data/cuda-ab-samples.csv) · [Workload identities and ratios](atlas/data/cuda-ab-cells.csv) · [A/B harness timer boundaries](https://github.com/onlyxItachi/GAFIME/blob/06d82a4082e96f0821abe0e323ea91f4c7ee6744/tests/release_measure/perf_08_v047_distribution_ab.py#L973-L992)

| Physical CUDA allocation | Architecture | Report-return | Report plus materialization |
| --- | --- | ---: | ---: |
| Tesla T4 | Turing · sm_75 | 11.64× | 2.62× |
| NVIDIA L4 | Ada Lovelace · sm_89 | 30.68× | 2.71× |
| A100-SXM4-80GB | Ampere · sm_80 | 50.59× | 2.78× |
| RTX PRO 6000 Blackwell Server Edition | Blackwell · sm_120 | 27.74× | 2.57× |

The table shows OpenML `cpu_act` (8,192 × 21, 1,561 candidates), which produced the highest report-return ratio on each device among the three matched fixtures. Materialization narrows that advantage. The figure also shows OpenML `house_16H` and synthetic Friedman #1 so readers can see how much the ratio varies with workload. [Device and host environments](atlas/data/lifecycle-environments.csv)

![CPU Activity timing distributions for earlier eager calls and frozen compiled replay on each GPU](atlas/figures/cuda-ab-timings.svg)

## Precision, scaling and resident cost

![Four-device CUDA throughput as rows, feature count and arity increase in recorded mixed-precision cases](atlas/figures/cuda-scaling.svg)

![Compiled replay median and interquartile range by row count for FP32, mixed and FP64](atlas/figures/cuda-precision.svg)

The continuous cases measure compiled replay on the observed candidate count. Varying the rows increases work per candidate. Varying the feature count or arity can also change the number of candidates. Per-arity caps remain in force. A row, arity or feature sweep therefore applies to its recorded shape and budget. GEval/s counts candidate rows divided by measured seconds, in billions. [Case dimensions, budgets and median intervals](atlas/data/cuda-scaling-cells.csv) · [Individual replay and target-update samples](atlas/data/cuda-scaling-samples.csv)

![Cold compile, resident replay and target-update plus replay on the matched CUDA continuous workload](atlas/figures/cuda-lifecycle.svg)

The continuous lifecycle comparison uses 262,144 rows, 32 features, 528 candidates and mixed precision. It separates one cold compile call from 15 resident replays and 10 target-update-plus-replay samples on each GPU.

![Cold CUDA lifecycle phase medians and interquartile ranges for four GPUs and all three precision profiles](atlas/figures/lifecycle-cuda.svg)

The cold lifecycle isolates six boundaries on a small Pearson fixture. The compact sample table also retains first device allocation and target update. Each device/profile combination reports 30 observations in a fresh-process exercise. These are separate ABI probes. The compiled lifecycle chart above measures reuse after setup. [Lifecycle samples](atlas/data/lifecycle-samples.csv) · [Original input checksums](atlas/data/lifecycle-sources.csv)

![Host peak RSS change and GPU memory snapshots for large resident workloads on L4, A100 and Blackwell](atlas/figures/cuda-memory.svg)

![Core compiled replay latency by worker count on each Colab host, with per-host sample variability](atlas/figures/cuda-core-threads.svg)

Peak host RSS change and sampled device VRAM describe different resource boundaries. Some large cases were deferred, skipped or restricted to specific allocations by the recorded preflight and scoped measurement policy. Core thread scaling is measured within each associated Colab host on a common Core fixture. Those timings are characterization evidence. The separate dedicated Core throughput gate and full `perf_13` campaign have their own dispositions. [Stable gate status](READINESS.md) · [Characterization scope](EVIDENCE.md)

## Kernel activity, cache and native validation

![Nsight Compute launch distributions for CUDA kernel time, L2 hit rate, SM throughput and DRAM throughput](atlas/figures/profile-ncu.svg)

![Nsight Systems event-duration sums by precision across L4, A100 and Blackwell](atlas/figures/profile-nsys.svg)

![Static registers per thread and shared memory for four compiled CUDA targets](atlas/figures/profile-static.svg)

The Nsight Compute panels use matching captured launches on L4, A100 and Blackwell. The profiler's percent-of-peak fields use the profiler's peak-sustained denominators. Observed values, including a few L2 hit-rate readings above 100%, are retained in the extract. The original Blackwell Nsight Systems GPU metadata reports a different L2 capacity from the consolidated summary. Capacity is omitted from the comparisons. Nsight Systems sums duration per captured event class, where overlap is possible. These diagnostic timings have a different boundary from the unprofiled A/B and replay runs. The SASS extract retains registers, static shared memory, stack and local bytes for compiled variants. Static resource reports alone cannot measure runtime occupancy or cache behavior. The selected exports do not have a matched T4 Nsight capture or a usable v0.4.7 capture. [Kernel counters](atlas/data/profile-ncu.csv) · [Activity totals](atlas/data/profile-nsys.csv) · [Static resource data](atlas/data/profile-static.csv) · [Profiler sources](atlas/data/profile-sources.csv)

![Installed-wheel correctness harness timing by feature family for Radeon 890M ROCm and Apple Silicon Metal](atlas/figures/profile-native.svg)

The Radeon 890M exercise covered FP32, mixed and FP64 on system ROCm 7.2.3 with native graph execution. The hosted Apple Silicon suite covered supported Metal FP32 and verified rejection of unsupported precision requests. The plot shows individual correctness case elapsed times on independent axis scales. Each case can include setup, eager execution, compiled execution, checks and cleanup. [Native case timings](atlas/data/profile-native.csv) · [Official hosted Metal job](https://github.com/onlyxItachi/GAFIME/actions/runs/45857406975/job/140039289065)

## Sustained MI discovery on Shifts Weather

![A100 and RTX PRO 6000 Blackwell sustained candidate-row throughput and analyze time for equal five-pass work budgets](atlas/figures/showcase-mi.svg)

Each device scored 13,287,250 candidates over all 8,301,324 discovery rows with mixed precision, 96-bin mutual information, arities 1–5 and 140 encoded features. That is **110,301,767,319,000 candidate-row evaluations per device**. Summed analyze times were **6,948.99 s** on A100 and **2,920.39 s** on Blackwell, for **15.873** and **37.770 GEval/s** respectively. Compilation, export and materialization have separate boundaries. A100 materialized 1,000 selected interactions over the full 10 million rows. Blackwell produced candidate JSON records without a second enriched dataset. [Campaign aggregates](atlas/data/showcase-campaigns.csv) · [Per-pass measurements](atlas/data/showcase-passes.csv) · [Showcase report](https://github.com/onlyxItachi/GAFIME/blob/8e2aac9375f5577548f9bfbfb9726f0a26627708/docs/evidence/v1.0.0-showcase-shifts-weather/SHOWCASE_RESULTS.md)

All five passes on each device have equal row counts and candidate budgets. Seed 201 used the same candidate tuples and yielded 2,657,450 bit-for-bit matching scores. The other four seeds per device differ and may cover different candidate identities. This shared-seed result applies to the recorded projection, order and options. [Shared-seed record](atlas/data/showcase-seed-parity.csv)

![Compilation, analyze time and sampling-integrated GPU energy for individual Shifts Weather passes](atlas/figures/showcase-passes.svg)

![Recorded power, temperature, utilization, SM and memory clocks, and VRAM during representative weather passes](atlas/figures/showcase-telemetry.svg)

The time series show ten-second sample means for A100 seed 202 and Blackwell seed 301. The tables retain elapsed sample timestamps, clocks and instantaneous values. A100's seed 201 sampler was starved by the Python GIL, leaving just three readings. Trapezoidal integration of reliable analyze intervals gives **460.53 Wh** across four A100 passes and **301.88 Wh** across five Blackwell passes. The published **approximately 576 Wh** figure is the separate calibrated all-pass A100 estimate. These values cover GPU energy only. High sampled GPU activity measures how often the device was busy. It does not quantify arithmetic utilization or Tensor Core activity. [Telemetry samples](atlas/data/showcase-telemetry.csv) · [Energy coverage per pass](atlas/data/showcase-passes.csv)

## Scientific utility and redundancy

![Ridge and HistGradientBoosting holdout RMSE across Shifts Weather feature-selection ablations](atlas/figures/showcase-utility.svg)

![Arity composition, redundancy clusters and measured retention outcomes for the A100 research showcase](atlas/figures/showcase-redundancy.svg)

On the recorded temporal test set, Ridge test RMSE was **2.3334 °C** for the raw baseline and **2.2933 °C** with the selected features through arity 5. HistGradientBoosting reached its best measured test RMSE of **2.0653 °C** with the selected arity-2 and arity-3 features. Adding the selected arity-4/5 features increased that error. The A100 top 1,000 contained 234 correlation clusters and 766 redundant variants at `|r| ≥ 0.95`. Availability indicators contributed heavily to the high-MI feature set. These are measured results for this single, noncommercial showcase. The model runs cover Ridge and HistGradientBoosting. [Ablation data](atlas/data/showcase-utility.csv) · [Redundancy counts](atlas/data/showcase-redundancy.csv) · [Retention ablation](atlas/data/showcase-retention.csv) · [Yandex Shifts dataset and CC BY-NC-SA 4.0 terms](https://shifts.ai/dataset)

## Reproduce and extend

Render the committed charts from compact numerical tables using the pinned Python plotting environment. The extractors can rebuild those tables from authenticated, SHA-256-identified originals in a private cache. Source tables retain the identities of the inputs and link to the public evidence indexes. The checkout contains no dataset rows or large candidate archives. H100 remained unexecuted in the original campaign. Profiling, correctness qualification and benchmark coverage each retain their original scopes. [Reproduction commands and source inventory](atlas/README.md) · [Release qualification evidence](EVIDENCE.md)
