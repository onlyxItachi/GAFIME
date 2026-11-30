# Yandex Shifts Weather Extreme Feature Discovery Showcase

Reusable infrastructure for the GAFIME v1.0.0 real-world CUDA Mutual Information (`bins=96`, `precision="mixed"`) showcase on **Yandex Shifts Weather Prediction** (`10,000,000` records × `126` raw columns, target `fact_temperature`).

## License & Attribution

- **Dataset:** Yandex Shifts Weather Prediction (`https://storage.yandexcloud.net/yandex-research/shifts/weather/full-dataset.tar`), licensed under **CC BY-NC-SA 4.0** (used strictly for non-commercial research).
- **Documentation:** `https://github.com/Shifts-Project/shifts`, `https://shifts.ai/dataset`.

## Isolation from Qualification Evidence

- Standard heterogeneous GPU qualification results live under `docs/evidence/v1.0.0-colab/`.
- Compact showcase results, manifests, and Top-100 summaries live separately under `docs/evidence/v1.0.0-showcase-shifts-weather/`.
- Full candidate `.jsonl.gz` archives (`485.15 MiB`, `30` shards, `13,287,250` candidates) and full materialized Top-1,000 Parquet partitions (`36.48 GiB`, `21` partitions, `10M × 1,144` columns) are archived externally on Google Drive and are **never** committed to Git.

## Frozen Engine Invariant

This showcase executes strictly against unmodified frozen `release/v1.0.0` public APIs (`gafime.compile`, `CompileFlags(export=True)`, `OTSEncoder`, `DataQualityAnalyzer`) and respects the native `512 MiB` unranked candidate host storage budget via multi-seed passes (`max_combinations_per_k=1_100_000`, `164.61 MiB/pass`).

## Usage

```bash
# 1. Leakage-safe preprocessing, -9999 sentinel cleanup, One-Hot + GAFIME OTSEncoder + DataQualityAnalyzer
python -m tests.heterogeneous_characterization.showcase_shifts_weather.run_showcase_pipeline \
  --stage preprocess \
  --csv-path /path/to/full-dataset/shifts_weather.csv \
  --work-dir /path/to/work_dir \
  --archive-dir /path/to/archive_dir

# 2. Full-scale Arity 1..5 CUDA MI discovery (5 seeds x 1.1M/k -> 110.30T cand-rows, >=5M distinct k=5)
python -m tests.heterogeneous_characterization.showcase_shifts_weather.run_showcase_pipeline \
  --stage discover \
  --work-dir /path/to/work_dir \
  --archive-dir /path/to/archive_dir \
  --seeds 201 202 203 204 205 \
  --max-per-k 1100000
```
