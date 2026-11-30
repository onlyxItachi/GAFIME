"""Reusable CLI pipeline for the GAFIME v1.0.0 Yandex Shifts Weather Showcase.

Runs strictly against frozen GAFIME v1.0.0 public APIs (``gafime.compile``,
``CompileFlags(export=True)``, ``OTSEncoder``, ``DataQualityAnalyzer``) with zero
modifications to production code and zero private ABI calls.

Dataset license: Yandex Shifts Weather Prediction is distributed under
CC BY-NC-SA 4.0 (non-commercial research use).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import shutil
import subprocess
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

import gafime
from gafime import CompileFlags, ComputeBudget, EngineConfig
from gafime.subfunctions import DataQualityAnalyzer, OTSEncoder

from .telemetry_utils import GpuTelemetrySampler

VAL_START_EPOCH = 1561939200   # 2019-07-01T00:00:00Z
TEST_START_EPOCH = 1564617600  # 2019-08-01T00:00:00Z
EARLY_END_EPOCH = 1554076800   # 2019-04-01T00:00:00Z
U32_MAX = 4294967295
AVAIL_FLAGS = {
    "cmc_available",
    "gfs_available",
    "gfs_soil_temperature_available",
    "wrf_available",
}


def unranked_host_storage_bytes(
    n_features: int,
    max_arity: int,
    max_per_k: int,
    metric_count: int = 1,
    precision: str = "mixed",
) -> int:
    """Exact mirror of ``unranked_candidate_storage_bytes`` in ``combos.rs``."""
    metric_bytes = 4 if precision == "fp32" else 8
    row_bytes = 4 * max_arity + metric_count * metric_bytes + 20
    total_rows = 0
    desc_words = 0
    for k in range(1, max_arity + 1):
        cnt = min(math.comb(n_features, k) if k <= n_features else 0, max_per_k)
        total_rows += cnt
        desc_words += cnt * k
    return desc_words * 4 + total_rows * row_bytes


def stage_preprocess(csv_path: Path, work_dir: Path, archive_dir: Path | None) -> Dict[str, Any]:
    """Temporal-split, sentinel-clean, audit, and encode Shifts Weather (10M rows)."""
    t0 = time.monotonic()
    prep_dir = work_dir / "preprocessed"
    prep_dir.mkdir(parents=True, exist_ok=True)

    df = pl.read_csv(csv_path, infer_schema_length=50_000)
    n_total = df.height
    df = df.with_row_index("_row_id").with_columns(
        pl.when(pl.col("fact_time") < VAL_START_EPOCH)
        .then(pl.lit(0, dtype=pl.UInt8))
        .when(pl.col("fact_time") < TEST_START_EPOCH)
        .then(pl.lit(1, dtype=pl.UInt8))
        .otherwise(pl.lit(2, dtype=pl.UInt8))
        .alias("_split")
    )

    raw_cols = [c for c in df.columns if c not in ("_row_id", "_split")]
    target_col = "fact_temperature"
    raw_met_cols = [c for c in raw_cols if c not in (target_col, "fact_cwsm_class", "fact_time")]

    # Mask -9999 sentinel in gfs_soil_temperature whenever gfs_soil_temperature_available == 0
    df = df.with_columns(
        pl.when(pl.col("gfs_soil_temperature_available") == 1)
        .then(pl.col("gfs_soil_temperature"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("gfs_soil_temperature")
    )

    train_df = df.filter(pl.col("_split") == 0)
    n_train = train_df.height

    # Bounded GAFIME DataQualityAnalyzer audit on 100K strided train rows
    stride = max(1, n_train // 100_000)
    dqa_sample = train_df.select(raw_met_cols).gather_every(stride).head(100_000)
    dqa_cols_f32 = [
        dqa_sample[c].cast(pl.Float32).fill_null(float("nan")).to_numpy().tolist()
        for c in raw_met_cols
    ]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        dqa = DataQualityAnalyzer()
        dqa_drop = [raw_met_cols[i] for i in dqa.get_features_to_drop(dqa_cols_f32)]
        dqa_cat = [raw_met_cols[i] for i in dqa.get_categorical_features(dqa_cols_f32)]
    del dqa_cols_f32, dqa_sample
    gc.collect()

    # Exact train-split stats, constants & duplicates
    train_stats: Dict[str, Dict[str, Any]] = {}
    constant_cols: List[str] = []
    for c in raw_met_cols:
        s = train_df[c].cast(pl.Float64)
        n_null = int(s.null_count())
        n_non = n_train - n_null
        std = float(s.std()) if n_non > 1 else 0.0
        mn = float(s.min()) if n_non > 0 else float("nan")
        mx = float(s.max()) if n_non > 0 else float("nan")
        med = float(s.median()) if n_non > 0 else 0.0
        train_stats[c] = {"nulls_train": n_null, "min": mn, "max": mx, "median": med, "std": std}
        if n_non == 0 or not math.isfinite(std) or std == 0.0 or mn == mx:
            constant_cols.append(c)

    non_const = [c for c in raw_met_cols if c not in constant_cols]
    corr_stride = max(1, n_train // 500_000)
    M = (
        train_df.select(
            [pl.col(c).cast(pl.Float64).fill_null(train_stats[c]["median"]).alias(c) for c in non_const]
        )
        .gather_every(corr_stride)
        .head(500_000)
        .to_numpy()
    )
    Mc = M - M.mean(axis=0, keepdims=True)
    norms = np.where(np.linalg.norm(Mc, axis=0, keepdims=True) == 0, 1.0, np.linalg.norm(Mc, axis=0, keepdims=True))
    cmat = (Mc.T @ Mc) / (norms.T @ norms)
    redundant_drops: Dict[str, str] = {}
    for i in range(len(non_const)):
        for j in range(i + 1, len(non_const)):
            if abs(float(cmat[i, j])) >= 0.99995 and non_const[i] not in redundant_drops and non_const[j] not in redundant_drops:
                redundant_drops[non_const[j]] = non_const[i]
    del M, Mc, cmat
    gc.collect()

    replaced_by_onehot = ["gfs_timedelta_s"]
    kept_raw_numeric = [
        c for c in raw_met_cols
        if c not in constant_cols and c not in redundant_drops and c not in replaced_by_onehot
    ]

    # Semantic One-Hot + cyclical temporal + GAFIME OTSEncoder (fit strictly on train!)
    dt_expr = pl.from_epoch(pl.col("fact_time"), time_unit="s")
    df = df.with_columns(
        [
            dt_expr.dt.hour().cast(pl.UInt32).alias("_hour_utc"),
            (dt_expr.dt.hour() // 3).cast(pl.UInt32).alias("_synoptic_3h"),
            dt_expr.dt.ordinal_day().cast(pl.Float64).alias("_doy"),
            (
                pl.col("cmc_available").cast(pl.UInt32) * 8
                + pl.col("gfs_available").cast(pl.UInt32) * 4
                + pl.col("gfs_soil_temperature_available").cast(pl.UInt32) * 2
                + pl.col("wrf_available").cast(pl.UInt32)
            ).alias("_nwp_avail_regime"),
        ]
    )
    onehot_exprs = [
        (pl.col("gfs_timedelta_s") == 0.0).fill_null(False).cast(pl.Float32).alias("oh_gfs_td_0s"),
        (pl.col("gfs_timedelta_s") == 3600.0).fill_null(False).cast(pl.Float32).alias("oh_gfs_td_3600s"),
        (pl.col("gfs_timedelta_s") == 7200.0).fill_null(False).cast(pl.Float32).alias("oh_gfs_td_7200s"),
    ] + [
        (pl.col("_synoptic_3h") == blk).cast(pl.Float32).alias(f"oh_synoptic_{blk * 3:02d}z")
        for blk in range(1, 8)
    ]
    onehot_cols = [
        "oh_gfs_td_0s", "oh_gfs_td_3600s", "oh_gfs_td_7200s",
        "oh_synoptic_03z", "oh_synoptic_06z", "oh_synoptic_09z",
        "oh_synoptic_12z", "oh_synoptic_15z", "oh_synoptic_18z", "oh_synoptic_21z",
    ]
    two_pi = 2.0 * math.pi
    cyc_exprs = [
        (pl.col("_hour_utc").cast(pl.Float64) * (two_pi / 24.0)).sin().cast(pl.Float32).alias("cyc_hour_sin"),
        (pl.col("_hour_utc").cast(pl.Float64) * (two_pi / 24.0)).cos().cast(pl.Float32).alias("cyc_hour_cos"),
        (pl.col("_doy") * (two_pi / 365.25)).sin().cast(pl.Float32).alias("cyc_doy_sin"),
        (pl.col("_doy") * (two_pi / 365.25)).cos().cast(pl.Float32).alias("cyc_doy_cos"),
    ]
    cyc_cols = ["cyc_hour_sin", "cyc_hour_cos", "cyc_doy_sin", "cyc_doy_cos"]
    df = df.with_columns(onehot_exprs + cyc_exprs)

    train_mask = (df["_split"] == 0).to_numpy()
    val_mask = (df["_split"] == 1).to_numpy()
    test_mask = (df["_split"] == 2).to_numpy()
    y_all = df[target_col].cast(pl.Float32).to_numpy()
    y_train_f32 = y_all[train_mask]
    train_y_mean = float(np.mean(y_train_f32, dtype=np.float64))
    y_train_list = y_train_f32.tolist()

    ots_specs = [
        ("ots_hour_utc", "_hour_utc"),
        ("ots_cmc_horizon_h", "cmc_horizon_h"),
        ("ots_gfs_horizon_h", "gfs_horizon_h"),
        ("ots_cmc_timedelta_s", "cmc_timedelta_s"),
        ("ots_nwp_avail_regime", "_nwp_avail_regime"),
        ("ots_cmc_cloud_regime", "cmc_0_6_1_0"),
    ]
    ots_cols: List[str] = []
    ots_series = []
    for idx_s, (out_name, src_col) in enumerate(ots_specs):
        src_s = df[src_col]
        vocab = {v: i + 1 for i, v in enumerate(src_s.filter(pl.Series(train_mask)).drop_nulls().unique().sort().to_list())}
        src_np = src_s.to_numpy()
        codes = np.zeros(n_total, dtype=np.uint32)
        for val, code in vocab.items():
            codes[src_np == val] = code
        enc = OTSEncoder(prior=train_y_mean, prior_weight=50.0, seed=42 + idx_s, n_permutations=4)
        full_enc = np.empty(n_total, dtype=np.float32)
        full_enc[train_mask] = np.asarray(enc.fit_transform(codes[train_mask].tolist(), y_train_list), dtype=np.float32)
        full_enc[val_mask] = np.asarray(enc.transform(codes[val_mask].tolist()), dtype=np.float32)
        full_enc[test_mask] = np.asarray(enc.transform(codes[test_mask].tolist()), dtype=np.float32)
        ots_cols.append(out_name)
        ots_series.append(pl.Series(name=out_name, values=full_enc))
    del y_train_list
    df = df.with_columns(ots_series)

    final_feature_names = kept_raw_numeric + onehot_cols + cyc_cols + ots_cols
    df = df.with_columns(
        [pl.col(c).cast(pl.Float32).fill_null(float(train_stats[c]["median"])).alias(c) for c in kept_raw_numeric]
    )

    for split_name, split_id in (("train", 0), ("val", 1), ("test", 2)):
        sub = df.filter(pl.col("_split") == split_id)
        X = np.empty((sub.height, len(final_feature_names)), dtype=np.float32, order="C")
        for j, c in enumerate(final_feature_names):
            X[:, j] = sub[c].cast(pl.Float32).to_numpy()
        assert np.isfinite(X).all(), f"Non-finite values in {split_name}"
        np.save(prep_dir / f"X_{split_name}_f32.npy", X)
        np.save(prep_dir / f"y_{split_name}_f32.npy", sub[target_col].cast(pl.Float32).to_numpy().copy())
        np.save(prep_dir / f"row_ids_{split_name}.npy", sub["_row_id"].to_numpy().copy())
        np.save(prep_dir / f"fact_time_{split_name}.npy", sub["fact_time"].to_numpy().copy())
        if split_name == "train":
            np.save(prep_dir / "train_means_f64.npy", X.mean(axis=0, dtype=np.float64))
            np.save(prep_dir / "train_stds_f64.npy", X.std(axis=0, dtype=np.float64))

    manifest = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "final_feature_names": final_feature_names,
        "final_feature_count": len(final_feature_names),
        "constant_dropped": constant_cols,
        "exact_duplicates_dropped": redundant_drops,
        "dqa_recommended_drop": dqa_drop,
        "dqa_detected_categorical": dqa_cat,
        "feature_groups": {
            "raw_numeric_kept": kept_raw_numeric,
            "onehot_nominal": onehot_cols,
            "cyclical_temporal": cyc_cols,
            "gafime_ots_encoded": ots_cols,
        },
    }
    mpath = work_dir / "preprocessing_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mpath, archive_dir / mpath.name)
    return manifest


def _write_jsonl_gz_shard(args: tuple) -> Dict[str, Any]:
    (
        shard_path_str,
        cand_ids,
        ranks,
        combos_2d,
        mi_scores,
        ovf_counts,
        src_nf,
        feature_names,
        pass_seed,
        n_rows,
        precision,
        backend,
        mi_bins,
    ) = args
    shard_path = Path(shard_path_str)
    n = len(cand_ids)
    dumps = json.dumps
    with gzip.open(shard_path, "wt", encoding="utf-8", compresslevel=3) as gz:
        buf: List[str] = []
        for i in range(n):
            idx = [int(x) for x in combos_2d[i] if int(x) != U32_MAX]
            k = len(idx)
            names = [feature_names[j] for j in idx]
            sc = float(mi_scores[i])
            rec = {
                "candidate_id": int(cand_ids[i]),
                "arity": k,
                "feature_indices": idx,
                "feature_names": names,
                "expression": names[0] if k == 1 else " * ".join(f"({nm} - mu)" for nm in names),
                "transformation": "identity_unary" if k == 1 else "centered_product_f32_left_to_right",
                "metrics": {"mutual_info": sc if math.isfinite(sc) else None},
                "diagnostics": {
                    "overflow_row_count": int(ovf_counts[i]),
                    "source_nonfinite": bool(src_nf[i]),
                },
                "pass_rank": int(ranks[i]),
                "provenance": {
                    "pass_seed": pass_seed,
                    "precision": precision,
                    "backend": backend,
                    "mi_bins": mi_bins,
                    "n_rows": n_rows,
                },
            }
            buf.append(dumps(rec, separators=(",", ":")))
            if len(buf) >= 20_000:
                gz.write("\n".join(buf) + "\n")
                buf.clear()
        if buf:
            gz.write("\n".join(buf) + "\n")

    h = hashlib.sha256()
    with open(shard_path, "rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return {
        "filename": shard_path.name,
        "rows": int(n),
        "bytes_gz": int(shard_path.stat().st_size),
        "sha256": h.hexdigest(),
    }


def _probe_gpu_identity() -> Dict[str, Any]:
    """Capture live GPU name, driver, VRAM, and compute capability via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "gpu_name": parts[0] if len(parts) > 0 else "unknown",
            "driver_version": parts[1] if len(parts) > 1 else "unknown",
            "vram_total_mib": int(float(parts[2])) if len(parts) > 2 else None,
            "compute_capability": parts[3] if len(parts) > 3 else "unknown",
            "power_limit_w": float(parts[4]) if len(parts) > 4 else None,
        }
    except Exception as exc:
        return {"gpu_name": "unknown", "probe_error": str(exc)}


def _compare_pass_against_reference_archive(
    *,
    seed: int,
    canon: np.ndarray,
    mi_scores: np.ndarray,
    ref_archive_dir: Path,
) -> Dict[str, Any]:
    """Compare ALL evaluated candidates for a seed against archived reference (e.g., A100) shards."""
    shards_dir = ref_archive_dir / "candidate_archive" / "shards"
    ref_shards = sorted(shards_dir.glob(f"pass_{seed}_shard_*.jsonl.gz"))
    ref_summary_path = ref_archive_dir / "candidate_archive" / f"pass_{seed}_summary.json"
    ref_summary = (
        json.loads(ref_summary_path.read_text(encoding="utf-8"))
        if ref_summary_path.is_file()
        else None
    )

    if not ref_shards:
        return {
            "status": "reference_shards_missing",
            "reference_dir": str(ref_archive_dir),
            "pass_seed": seed,
        }

    # Build fast lookup from current GPU canonical combo tuple -> MI score
    cur_map: Dict[Tuple[int, ...], float] = {}
    for i in range(len(mi_scores)):
        row = canon[i]
        key = tuple(int(x) for x in row if int(x) != U32_MAX)
        cur_map[key] = float(mi_scores[i])

    ref_count = 0
    matched = 0
    missing_in_cur = 0
    bit_exact = 0
    within_1e12 = 0
    within_1e9 = 0
    within_1e6 = 0
    max_abs_diff = 0.0
    max_diff_combo: Tuple[int, ...] | None = None
    diffs: List[float] = []
    ref_top_heap: List[Tuple[float, Tuple[int, ...]]] = []

    for sp in ref_shards:
        with gzip.open(sp, "rt", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                ref_count += 1
                key = tuple(sorted(int(x) for x in rec["feature_indices"]))
                ref_mi = float(rec["metrics"]["mutual_info"])
                if len(key) >= 2:
                    ref_top_heap.append((ref_mi, key))
                cur_mi = cur_map.get(key)
                if cur_mi is None:
                    missing_in_cur += 1
                    continue
                matched += 1
                d = abs(cur_mi - ref_mi)
                diffs.append(d)
                if d == 0.0:
                    bit_exact += 1
                if d <= 1e-12:
                    within_1e12 += 1
                if d <= 1e-9:
                    within_1e9 += 1
                if d <= 1e-6:
                    within_1e6 += 1
                if d > max_abs_diff:
                    max_abs_diff = d
                    max_diff_combo = key

    diffs_arr = np.asarray(diffs, dtype=np.float64) if diffs else np.zeros(1, dtype=np.float64)
    # Top-1000 & Top-100 interaction (k >= 2) set overlap and order match
    ref_top_heap.sort(key=lambda x: (-x[0], x[1]))
    cur_k2 = sorted(
        [(sc, k) for k, sc in cur_map.items() if len(k) >= 2],
        key=lambda x: (-x[0], x[1]),
    )
    ref_top1000_keys = [k for _, k in ref_top_heap[:1000]]
    cur_top1000_keys = [k for _, k in cur_k2[:1000]]
    ref_top100_keys = ref_top1000_keys[:100]
    cur_top100_keys = cur_top1000_keys[:100]

    return {
        "status": "verified",
        "pass_seed": seed,
        "reference_dir": str(ref_archive_dir),
        "reference_candidates": ref_count,
        "current_candidates": len(cur_map),
        "exact_candidate_set_match": (
            ref_count == len(cur_map) and matched == ref_count and missing_in_cur == 0
        ),
        "matched_candidates": matched,
        "missing_in_current": missing_in_cur,
        "bit_exact_mi_count": bit_exact,
        "bit_exact_mi_ratio": round(bit_exact / max(1, matched), 8),
        "within_1e12_count": within_1e12,
        "within_1e9_count": within_1e9,
        "within_1e6_count": within_1e6,
        "max_abs_diff": float(max_abs_diff),
        "mean_abs_diff": float(np.mean(diffs_arr)),
        "p99_abs_diff": float(np.percentile(diffs_arr, 99.0)),
        "max_diff_combo": list(max_diff_combo) if max_diff_combo is not None else None,
        "top1000_k2_set_overlap": len(set(ref_top1000_keys) & set(cur_top1000_keys)),
        "top100_k2_set_overlap": len(set(ref_top100_keys) & set(cur_top100_keys)),
        "top100_k2_exact_rank_matches": sum(
            1 for a, b in zip(ref_top100_keys, cur_top100_keys) if a == b
        ),
        "reference_analyze_s": ref_summary.get("analyze_s") if ref_summary else None,
        "reference_gevals_per_s": ref_summary.get("gevals_per_s") if ref_summary else None,
    }


def stage_discover(
    work_dir: Path,
    archive_dir: Path | None,
    seeds: Sequence[int],
    max_per_k: int,
    shard_rows: int = 500_000,
    *,
    json_only: bool = False,
    reference_archive_dir: Path | None = None,
) -> Dict[str, Any]:
    """Run multi-seed Arity 1..5 CUDA MI discovery under the 512 MiB unranked host cap."""
    prep_dir = work_dir / "preprocessed"
    manifest = json.loads((work_dir / "preprocessing_manifest.json").read_text(encoding="utf-8"))
    feature_names: List[str] = manifest["final_feature_names"]
    n_features = len(feature_names)
    gpu_info = _probe_gpu_identity()

    est_bytes = unranked_host_storage_bytes(n_features, 5, max_per_k, metric_count=1, precision="mixed")
    if est_bytes > 512 * 1024 * 1024:
        raise ValueError(f"Per-pass unranked storage {est_bytes / (1024**2):.2f} MiB exceeds 512 MiB cap.")

    X_train = np.ascontiguousarray(np.load(prep_dir / "X_train_f32.npy"), dtype=np.float32)
    y_train = np.ascontiguousarray(np.load(prep_dir / "y_train_f32.npy"), dtype=np.float32)
    n_rows = int(X_train.shape[0])

    pq_dir = work_dir / "pass_parquets"
    shard_dir = work_dir / "candidate_archive_shards"
    if not json_only:
        pq_dir.mkdir(parents=True, exist_ok=True)
        shard_dir.mkdir(parents=True, exist_ok=True)

    pass_summaries = []
    parity_reports = []
    for seed in seeds:
        cfg = EngineConfig(
            budget=ComputeBudget(
                max_comb_size=5,
                max_combinations_per_k=max_per_k,
                top_features_for_higher_k=n_features,
                keep_in_vram=True,
                vram_budget_mb=65536,
            ),
            metric_names=("mutual_info",),
            num_repeats=1,
            permutation_tests=0,
            random_seed=seed,
            mi_bins=96,
            backend="cuda",
            device_id=0,
            precision="mixed",
        )
        tel_comp_csv = work_dir / f"gpu_telemetry_compile_pass_{seed}.csv"
        with GpuTelemetrySampler(interval_s=1.0, csv_path=tel_comp_csv) as tel_comp:
            t_c0 = time.perf_counter()
            compiled = gafime.compile(
                X_train, y_train, feature_names=feature_names, config=cfg, flags=CompileFlags(export=True)
            )
            compile_s = time.perf_counter() - t_c0
        try:
            tel_csv = work_dir / f"gpu_telemetry_pass_{seed}.csv"
            with GpuTelemetrySampler(interval_s=1.0, csv_path=tel_csv) as tel:
                t0 = time.perf_counter()
                report = compiled.analyze()
                analyze_s = time.perf_counter() - t0
            t_exp0 = time.perf_counter()
            arrow_df = pl.Series(compiled).struct.unnest()
            arrow_export_s = time.perf_counter() - t_exp0
            native = report.interactions.native_handle
            n_cands = len(report.interactions)
            ovf = np.zeros(n_cands, dtype=np.uint64)
            nf = np.zeros(n_cands, dtype=np.bool_)
            t_diag0 = time.perf_counter()
            if getattr(native, "interaction_diagnostics_available", False):
                for start in range(0, n_cands, 250_000):
                    batch = native.interaction_diagnostics_batch(start, 250_000)
                    if batch:
                        end = start + len(batch)
                        ovf[start:end] = [b[0] for b in batch]
                        nf[start:end] = [b[1] for b in batch]
            diag_export_s = time.perf_counter() - t_diag0
        finally:
            compiled.close()

        cand_ids = arrow_df["candidate_id"].to_numpy()
        ranks = arrow_df["rank"].to_numpy()
        mi_scores = arrow_df["metrics"].arr.get(0).to_numpy()
        raw_c = arrow_df["combo"].to_numpy()
        combos_2d = np.ascontiguousarray(raw_c, dtype=np.uint32) if raw_c.ndim == 2 else np.asarray(arrow_df["combo"].to_list(), dtype=np.uint32)
        arities = np.sum(combos_2d != U32_MAX, axis=1).astype(np.uint8)
        canon = np.sort(combos_2d, axis=1)

        arity_counts = {str(k): int(np.sum(arities == k)) for k in range(1, 6)}
        n_nonfinite = int(np.sum(~np.isfinite(mi_scores)))
        n_ovf = int(np.sum(ovf > 0))
        n_src_nf = int(np.sum(nf))
        order_desc = np.argsort(-np.where(np.isfinite(mi_scores), mi_scores, -1.0))
        top1000_k2: List[Dict[str, Any]] = []
        for idx_row in order_desc:
            if int(arities[idx_row]) < 2:
                continue
            cidx = [int(x) for x in canon[idx_row] if int(x) != U32_MAX]
            top1000_k2.append(
                {
                    "arity": len(cidx),
                    "combo": cidx,
                    "features": [feature_names[j] for j in cidx],
                    "mutual_info": float(mi_scores[idx_row]),
                    "pass_rank": int(ranks[idx_row]),
                }
            )
            if len(top1000_k2) >= 1000:
                break

        # Deterministic SHA-256 of canonical combo set & quantized MI vector for cross-GPU verification
        combo_hash = hashlib.sha256(np.ascontiguousarray(canon).tobytes()).hexdigest()
        score_hash = hashlib.sha256(np.ascontiguousarray(mi_scores, dtype=np.float64).tobytes()).hexdigest()

        shards: List[Dict[str, Any]] = []
        if not json_only:
            pl.DataFrame(
                {
                    "pass_seed": np.full(n_cands, seed, dtype=np.int32),
                    "candidate_id": cand_ids,
                    "pass_rank": ranks,
                    "arity": arities,
                    "f0": canon[:, 0],
                    "f1": canon[:, 1],
                    "f2": canon[:, 2],
                    "f3": canon[:, 3],
                    "f4": canon[:, 4],
                    "mutual_info": mi_scores,
                    "overflow_row_count": ovf,
                    "source_nonfinite": nf,
                }
            ).write_parquet(pq_dir / f"pass_{seed}_compact.parquet", compression="zstd", compression_level=3)

            tasks = []
            for idx_sh, start in enumerate(range(0, n_cands, shard_rows)):
                end = min(n_cands, start + shard_rows)
                sp = shard_dir / f"pass_{seed}_shard_{idx_sh:03d}.jsonl.gz"
                tasks.append(
                    (
                        str(sp),
                        cand_ids[start:end].copy(),
                        ranks[start:end].copy(),
                        combos_2d[start:end].copy(),
                        mi_scores[start:end].copy(),
                        ovf[start:end].copy(),
                        nf[start:end].copy(),
                        feature_names,
                        seed,
                        n_rows,
                        "mixed",
                        "cuda",
                        96,
                    )
                )
            with ProcessPoolExecutor(max_workers=min(6, len(tasks))) as pool:
                shards = list(pool.map(_write_jsonl_gz_shard, tasks))

        parity = None
        if reference_archive_dir is not None:
            parity = _compare_pass_against_reference_archive(
                seed=seed,
                canon=canon,
                mi_scores=mi_scores,
                ref_archive_dir=reference_archive_dir,
            )
            if parity.get("reference_gevals_per_s"):
                cur_ge = (n_rows * n_cands) / max(1e-9, analyze_s) / 1e9
                parity["speedup_vs_reference"] = round(cur_ge / float(parity["reference_gevals_per_s"]), 4)
            parity_reports.append(parity)

        gevals_per_s = (n_rows * n_cands) / max(1e-9, analyze_s) / 1e9
        pass_rec = {
            "gpu_identity": gpu_info,
            "gafime_version": getattr(gafime, "__version__", None),
            "json_only_mode": bool(json_only),
            "pass_seed": seed,
            "n_rows": n_rows,
            "n_features": n_features,
            "max_comb_size": 5,
            "max_combinations_per_k": max_per_k,
            "metric_names": ["mutual_info"],
            "precision": "mixed",
            "backend": "cuda",
            "mi_bins": 96,
            "n_candidates_evaluated": int(n_cands),
            "n_candidates_nonfinite_score": n_nonfinite,
            "n_candidates_overflow": n_ovf,
            "n_candidates_source_nonfinite": n_src_nf,
            "arity_counts": arity_counts,
            "candidate_rows": int(n_rows * n_cands),
            "compile_s": round(compile_s, 4),
            "analyze_s": round(analyze_s, 4),
            "arrow_export_s": round(arrow_export_s, 4),
            "diag_export_s": round(diag_export_s, 4),
            "gevals_per_s": round(gevals_per_s, 4),
            "cands_per_s": round(n_cands / max(1e-9, analyze_s), 2),
            "canonical_combo_array_sha256": combo_hash,
            "mi_score_array_sha256": score_hash,
            "telemetry_compile": tel_comp.summary(),
            "telemetry_analyze": tel.summary(),
            "top25_interactions": top1000_k2[:25],
            "cross_gpu_parity": parity,
            "shards": shards,
        }
        pass_summaries.append(pass_rec)

        summary_path = work_dir / f"pass_{seed}_summary.json"
        summary_path.write_text(json.dumps(pass_rec, indent=2) + "\n", encoding="utf-8")
        top1k_path = work_dir / f"pass_{seed}_top1000.json"
        top1k_path.write_text(json.dumps(top1000_k2, indent=2) + "\n", encoding="utf-8")

        if archive_dir is not None:
            (archive_dir / "candidate_archive").mkdir(parents=True, exist_ok=True)
            (archive_dir / "telemetry").mkdir(parents=True, exist_ok=True)
            shutil.copy2(summary_path, archive_dir / "candidate_archive" / summary_path.name)
            shutil.copy2(top1k_path, archive_dir / "candidate_archive" / top1k_path.name)
            if not json_only and shards:
                (archive_dir / "candidate_archive" / "shards").mkdir(parents=True, exist_ok=True)
                for sr in shards:
                    shutil.copy2(shard_dir / sr["filename"], archive_dir / "candidate_archive" / "shards" / sr["filename"])
            if tel_csv.exists():
                shutil.copy2(tel_csv, archive_dir / "telemetry" / tel_csv.name)
            if tel_comp_csv.exists():
                shutil.copy2(tel_comp_csv, archive_dir / "telemetry" / tel_comp_csv.name)

    combined = {
        "gpu_identity": gpu_info,
        "gafime_version": getattr(gafime, "__version__", None),
        "json_only_mode": bool(json_only),
        "seeds": list(seeds),
        "total_candidate_rows": sum(p["candidate_rows"] for p in pass_summaries),
        "total_analyze_s": round(sum(p["analyze_s"] for p in pass_summaries), 4),
        "aggregate_gevals_per_s": round(
            sum(p["candidate_rows"] for p in pass_summaries)
            / max(1e-9, sum(p["analyze_s"] for p in pass_summaries))
            / 1e9,
            4,
        ),
        "passes": pass_summaries,
        "cross_gpu_parity_reports": parity_reports,
    }
    comb_path = work_dir / "cross_gpu_showcase_summary.json"
    comb_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    if archive_dir is not None:
        archive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(comb_path, archive_dir / comb_path.name)
    return combined


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GAFIME v1.0.0 Yandex Shifts Weather Showcase CLI")
    parser.add_argument("--stage", choices=("preprocess", "discover"), required=True)
    parser.add_argument("--csv-path", type=Path, help="Path to full-dataset/shifts_weather.csv")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203, 204, 205])
    parser.add_argument("--max-per-k", type=int, default=1_100_000)
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Skip multi-GB Parquet/JSONL.gz shards; archive compact JSON summaries, top-1000, telemetry & parity.",
    )
    parser.add_argument(
        "--reference-archive-dir",
        type=Path,
        default=None,
        help="Optional reference showcase archive (e.g., A100 Drive archive) for exact cross-GPU determinism parity.",
    )
    args = parser.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "preprocess":
        if args.csv_path is None:
            parser.error("--csv-path is required for --stage preprocess")
        out = stage_preprocess(args.csv_path, args.work_dir, args.archive_dir)
    else:
        out = stage_discover(
            args.work_dir,
            args.archive_dir,
            args.seeds,
            args.max_per_k,
            json_only=bool(args.json_only),
            reference_archive_dir=args.reference_archive_dir,
        )
    print(json.dumps({"stage": args.stage, "ok": True, "summary_keys": sorted(out.keys())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
