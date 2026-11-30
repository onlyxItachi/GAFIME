"""Workload catalog, hardware-adaptive tiering, and deterministic dataset preparation.

Design principles:
1. Meaningful, architecture-grounded control groups rather than an arbitrary
   Cartesian explosion.
2. Hardware-adaptive scaling tiers: laptop/T4-class (15-16 GB VRAM) workloads
   stay safely inside memory bounds while RTX PRO 6000 Blackwell (96 GB GDDR7)
   explicitly exercises multi-GB resident matrices (8-24+ GiB VRAM footprints)
   with ``vram_budget_mb=0`` so GPU admission is not artificially capped at the
   default 6144 MiB budget.
3. Spearman row counts are bounded intentionally (``<= 4096`` for the cached
   unary target-rank regime plus a controlled ``6144`` uncached probe) because
   v1.0.0 feature ranking is ``O(candidates * rows^2)``.
4. Datasets are generated deterministically BEFORE measured worker subprocesses
   start, with SHA-256 content hashes retained in receipts.
5. Source-derived memory estimates are explicitly labeled ``source_derived_estimate``
   and kept distinct from live RSS / NVML / allocator measurements.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class WorkloadSpec:
    """Declarative specification for one benchmark or characterization workload."""

    workload_id: str
    track: str
    category: str
    description: str
    rows: int
    features: int
    max_arity: int
    max_combinations_per_k: int
    top_features_for_higher_k: int
    metrics: Tuple[str, ...]
    precisions: Tuple[str, ...] = ("fp32", "mixed", "fp64")
    dataset_kind: str = "synthetic_planted_interactions"
    vram_budget_mb: int = 0
    num_repeats: int = 1
    permutation_tests: int = 0
    min_vram_gb: float = 0.0
    min_host_ram_gb: float = 4.0
    execution_modes: Tuple[str, ...] = ("compiled",)
    requires_gpu: bool = False
    seed: int = 7
    task_type: str = "regression"
    dataset_source: str = "synthetic"
    openml_data_id: int | None = None
    cv_max_rows: int = 50_000
    decision_path_max_depth: int = 2
    decision_path_rounds: int = 2
    decision_path_max_paths: int = 32
    decision_path_max_bins: int = 64
    decision_path_min_leaf: int = 32
    decision_path_learning_rate: float = 0.5
    decision_path_top_k_features: int = 32
    time_series_lags: Tuple[int, ...] = (1, 2, 4, 8, 16)
    time_series_windows: Tuple[int, ...] = (4, 8, 16, 32)
    top_k_features_for_time_series: int = 16
    max_time_series_candidates: int = 512
    notes: str = ""

    def estimated_candidate_count(self) -> int:
        """Exact upper bound of continuous candidates under GAFIME's planner budget."""
        unary = min(self.features, self.max_combinations_per_k)
        higher_feats = min(unary, self.top_features_for_higher_k)
        higher = sum(
            min(math.comb(higher_feats, k), self.max_combinations_per_k)
            for k in range(2, min(higher_feats, self.max_arity) + 1)
        )
        return unary + higher

    def estimated_candidate_rows(self) -> int:
        return self.rows * self.estimated_candidate_count()

    def source_derived_storage_bytes(self, precision: str) -> Dict[str, Any]:
        """Compute exact theoretical native resident matrix bytes (distinct from RSS/NVML)."""
        elem_bytes = 8 if precision == "fp64" else 4
        accum_bytes = 4 if precision == "fp32" else 8
        features_bytes = self.rows * self.features * elem_bytes
        target_bytes = self.rows * elem_bytes
        means_bytes = self.features * elem_bytes
        unary_stats_bytes = self.features * (2 * accum_bytes + 16)
        target_stats_bytes = 2 * accum_bytes + 16
        candidates = self.estimated_candidate_count()
        metric_values_bytes = candidates * len(self.metrics) * accum_bytes
        total_resident = (
            features_bytes
            + target_bytes
            + means_bytes
            + unary_stats_bytes
            + target_stats_bytes
            + metric_values_bytes
        )
        return {
            "label": "source_derived_estimate",
            "precision": precision,
            "storage_element_bytes": elem_bytes,
            "features_bytes": features_bytes,
            "target_bytes": target_bytes,
            "column_means_bytes": means_bytes,
            "cached_stats_bytes": unary_stats_bytes + target_stats_bytes,
            "metric_values_bytes": metric_values_bytes,
            "logical_input_bytes": features_bytes + target_bytes,
            "estimated_native_resident_bytes": total_resident,
            "estimated_native_resident_gib": round(total_resident / (1024**3), 4),
        }

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["estimated_candidate_count"] = self.estimated_candidate_count()
        payload["estimated_candidate_rows"] = self.estimated_candidate_rows()
        payload["storage_estimates"] = {
            p: self.source_derived_storage_bytes(p) for p in self.precisions
        }
        return payload


def build_v1_characterization_workloads() -> List[WorkloadSpec]:
    """Return the complete structured workload catalog for GAFIME v1.0.0 characterization."""
    workloads: List[WorkloadSpec] = [
        # 1. Row-count scaling (Pearson + R2, arity 1..2, fixed 32 features -> 528 candidates)
        WorkloadSpec(
            workload_id="scale_rows_4k_x32",
            track="execution_and_scaling",
            category="row_scaling",
            description="Launch-latency-sensitive small row count (4K x 32, arity 1..2).",
            rows=4_096,
            features=32,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=32,
            metrics=("pearson", "r2"),
            execution_modes=("one_shot_eager", "resident_lru", "compiled"),
        ),
        WorkloadSpec(
            workload_id="scale_rows_32k_x32",
            track="execution_and_scaling",
            category="row_scaling",
            description="Mid-scale row count (32K x 32, arity 1..2) matching Friedman-scale regime.",
            rows=32_768,
            features=32,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=32,
            metrics=("pearson", "r2"),
            execution_modes=("one_shot_eager", "resident_lru", "compiled"),
        ),
        WorkloadSpec(
            workload_id="scale_rows_256k_x32",
            track="execution_and_scaling",
            category="row_scaling",
            description="L2-spill transition regime (256K x 32, 32 MiB fp32 / 64 MiB fp64).",
            rows=262_144,
            features=32,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=32,
            metrics=("pearson", "r2"),
            execution_modes=("one_shot_eager", "compiled"),
            min_host_ram_gb=8.0,
        ),
        WorkloadSpec(
            workload_id="scale_rows_1m_x32",
            track="execution_and_scaling",
            category="row_scaling",
            description="DRAM-resident bandwidth regime (1M x 32, 128 MiB fp32 / 256 MiB fp64).",
            rows=1_048_576,
            features=32,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=32,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
            min_vram_gb=4.0,
            min_host_ram_gb=12.0,
        ),
        WorkloadSpec(
            workload_id="scale_rows_4m_x32",
            track="execution_and_scaling",
            category="row_scaling",
            description="High-row DRAM streaming workload (4M x 32, 512 MiB fp32 / 1 GiB fp64).",
            rows=4_194_304,
            features=32,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=32,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
            min_vram_gb=12.0,
            min_host_ram_gb=16.0,
            requires_gpu=True,
        ),
        # 2. Feature-count scaling (tests 1-block-per-candidate SM saturation on H100 132 SM & Blackwell 188 SM!)
        WorkloadSpec(
            workload_id="scale_features_32k_x16_unary",
            track="execution_and_scaling",
            category="feature_scaling",
            description="Small unary grid (16 blocks) — intentionally tests SM under-saturation on H100/Blackwell.",
            rows=32_768,
            features=16,
            max_arity=1,
            max_combinations_per_k=1_024,
            top_features_for_higher_k=0,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
        ),
        WorkloadSpec(
            workload_id="scale_features_32k_x128_unary",
            track="execution_and_scaling",
            category="feature_scaling",
            description="Medium unary grid (128 blocks) approaching A100/H100 SM wave boundary.",
            rows=32_768,
            features=128,
            max_arity=1,
            max_combinations_per_k=1_024,
            top_features_for_higher_k=0,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
        ),
        WorkloadSpec(
            workload_id="scale_features_32k_x512_unary",
            track="execution_and_scaling",
            category="feature_scaling",
            description="Wide unary grid (512 blocks) saturating multi-wave occupancy on all target GPUs.",
            rows=32_768,
            features=512,
            max_arity=1,
            max_combinations_per_k=1_024,
            top_features_for_higher_k=0,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
            min_host_ram_gb=8.0,
        ),
        # 3. Arity (1..5) and candidate-budget scaling
        WorkloadSpec(
            workload_id="scale_arity_32k_x24_k2",
            track="execution_and_scaling",
            category="arity_and_budget_scaling",
            description="Arity 1..2 continuous sweep (24 features, shortlist 24 -> 300 candidates).",
            rows=32_768,
            features=24,
            max_arity=2,
            max_combinations_per_k=10_000,
            top_features_for_higher_k=24,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
        ),
        WorkloadSpec(
            workload_id="scale_arity_32k_x24_k3",
            track="execution_and_scaling",
            category="arity_and_budget_scaling",
            description="Arity 1..3 continuous sweep (24 features, shortlist 24 -> 2,324 candidates).",
            rows=32_768,
            features=24,
            max_arity=3,
            max_combinations_per_k=10_000,
            top_features_for_higher_k=24,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
        ),
        WorkloadSpec(
            workload_id="scale_arity_32k_x24_k4",
            track="execution_and_scaling",
            category="arity_and_budget_scaling",
            description="Arity 1..4 continuous sweep (24 features, shortlist 20 -> 6,209 candidates).",
            rows=32_768,
            features=24,
            max_arity=4,
            max_combinations_per_k=10_000,
            top_features_for_higher_k=20,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
        ),
        WorkloadSpec(
            workload_id="scale_arity_32k_x24_k5",
            track="execution_and_scaling",
            category="arity_and_budget_scaling",
            description="Arity 1..5 continuous sweep (24 features, shortlist 18 -> 12,618 candidates) exercising max template arity.",
            rows=32_768,
            features=24,
            max_arity=5,
            max_combinations_per_k=10_000,
            top_features_for_higher_k=18,
            metrics=("pearson", "r2"),
            execution_modes=("compiled",),
        ),
        # 4. v1-only native GPU metric specialization & cache regimes
        WorkloadSpec(
            workload_id="v1_only_gpu_mi_64k_x32",
            track="v1_only_capabilities",
            category="gpu_mutual_info",
            description="Native GPU mutual_info_kernel (arity 1..2, 32 features, 64K rows) — CPU-only fallback in v0.4.7.",
            rows=65_536,
            features=32,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=24,
            metrics=("mutual_info",),
            execution_modes=("compiled",),
        ),
        WorkloadSpec(
            workload_id="v1_only_gpu_spearman_cached_4k_x32",
            track="v1_only_capabilities",
            category="gpu_spearman_cache",
            description="Native GPU Spearman inside unary target-rank cache ceiling (rows=4096, 32 unary candidates).",
            rows=4_096,
            features=32,
            max_arity=1,
            max_combinations_per_k=128,
            top_features_for_higher_k=0,
            metrics=("spearman",),
            execution_modes=("compiled",),
            notes="Exercises build_target_ranks_kernel + cached unary Spearman path (rows in 128..4096).",
        ),
        WorkloadSpec(
            workload_id="v1_only_gpu_spearman_uncached_6k_x16",
            track="v1_only_capabilities",
            category="gpu_spearman_cache",
            description="Controlled Spearman boundary probe just above 4096-row target-rank cache ceiling (rows=6144, 16 unary).",
            rows=6_144,
            features=16,
            max_arity=1,
            max_combinations_per_k=128,
            top_features_for_higher_k=0,
            metrics=("spearman",),
            execution_modes=("compiled",),
            notes="Bounded O(C*N^2) probe verifying uncached fallback transition above 4096 rows.",
        ),
        WorkloadSpec(
            workload_id="v1_only_cuda_graph_and_permutations",
            track="v1_only_capabilities",
            category="cuda_graph_replay",
            description="CUDA Graph capture & verified replay with Westfall-Young maxT permutations (16K x 24, 50 perms).",
            rows=16_384,
            features=24,
            max_arity=2,
            max_combinations_per_k=500,
            top_features_for_higher_k=16,
            metrics=("pearson", "r2"),
            permutation_tests=50,
            execution_modes=("compiled_plain", "compiled_graph"),
            requires_gpu=True,
        ),
        # 5. Residency, target-only update, and LRU cache lifecycle (miss/hit/invalidation/eviction)
        WorkloadSpec(
            workload_id="lifecycle_residency_target_update_cache",
            track="memory_architecture",
            category="residency_and_cache_lifecycle",
            description="Measures compile cold vs replay vs update_target vs LRU miss/hit/invalidation/eviction (64K x 32).",
            rows=65_536,
            features=32,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=24,
            metrics=("pearson", "r2"),
            execution_modes=("one_shot_eager", "resident_lru", "compiled", "target_update"),
        ),
        # 6. High-VRAM / Blackwell 96 GB flagship workloads (meaningfully utilizes 96 GB GDDR7!)
        WorkloadSpec(
            workload_id="blackwell_flagship_8m_x64_large_residency",
            track="execution_and_scaling",
            category="high_vram_flagship",
            description="Multi-GB resident matrix (8M rows x 64 features: 2.0 GiB fp32 / 4.0 GiB fp64, 2,080 candidates).",
            rows=8_388_608,
            features=64,
            max_arity=2,
            max_combinations_per_k=5_000,
            top_features_for_higher_k=64,
            metrics=("pearson", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            vram_budget_mb=0,
            min_vram_gb=20.0,
            min_host_ram_gb=24.0,
            execution_modes=("compiled", "target_update"),
            requires_gpu=True,
            notes="Runs on L4 (24 GB), A100 (40/80 GB), H100 (80 GB), and Blackwell G4 (96 GB).",
        ),
        WorkloadSpec(
            workload_id="blackwell_flagship_16m_x128_vram_scale",
            track="execution_and_scaling",
            category="high_vram_flagship",
            description="Datacenter/Blackwell multi-GB VRAM workload (16M rows x 128 features: 8.0 GiB fp32 / 16.0 GiB fp64, arity 1..3).",
            rows=16_777_216,
            features=128,
            max_arity=3,
            max_combinations_per_k=2_048,
            top_features_for_higher_k=32,
            metrics=("pearson", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            vram_budget_mb=0,
            min_vram_gb=36.0,
            min_host_ram_gb=48.0,
            execution_modes=("compiled", "target_update"),
            requires_gpu=True,
            notes="Exceeds laptop/T4/L4 VRAM; targets A100-40/80, H100-80, and RTX PRO 6000 Blackwell 96 GB.",
        ),
        WorkloadSpec(
            workload_id="blackwell_flagship_24m_x128_96gb_stress",
            track="execution_and_scaling",
            category="high_vram_flagship",
            description="High-VRAM stress workload (24M rows x 128 features: 12.0 GiB fp32 / 24.0 GiB fp64, high candidate budget).",
            rows=25_165_824,
            features=128,
            max_arity=3,
            max_combinations_per_k=4_096,
            top_features_for_higher_k=40,
            metrics=("pearson", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            vram_budget_mb=0,
            min_vram_gb=72.0,
            min_host_ram_gb=64.0,
            execution_modes=("compiled", "target_update"),
            requires_gpu=True,
            notes="Explicitly tests large-capacity HBM/GDDR7 residency, target-only updates, and memory amplification on 80-96 GB GPUs.",
        ),
        WorkloadSpec(
            workload_id="blackwell_g4_96gb_exclusive_48m_x128",
            track="execution_and_scaling",
            category="high_vram_flagship",
            description="Blackwell G4 96 GB exclusive residency stress (48M rows x 128 features: 24.0 GiB fp32 / 48.0 GiB fp64).",
            rows=50_331_648,
            features=128,
            max_arity=2,
            max_combinations_per_k=4_096,
            top_features_for_higher_k=48,
            metrics=("pearson", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            vram_budget_mb=0,
            min_vram_gb=88.0,
            min_host_ram_gb=84.0,
            execution_modes=("compiled", "target_update"),
            requires_gpu=True,
            notes="Exceeds 80 GB H100/A100 safe resident fp64+staging envelope; specifically exercises RTX PRO 6000 Blackwell 96 GB GDDR7.",
        ),
        WorkloadSpec(
            workload_id="blackwell_flagship_64k_x512_wide_arity3",
            track="execution_and_scaling",
            category="high_vram_flagship",
            description="Wide high-candidate workload (64K rows x 512 features, 40K+ candidates across arity 1..3) saturating 188 SMs.",
            rows=65_536,
            features=512,
            max_arity=3,
            max_combinations_per_k=20_000,
            top_features_for_higher_k=64,
            metrics=("pearson", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            vram_budget_mb=0,
            min_vram_gb=15.0,
            min_host_ram_gb=16.0,
            execution_modes=("compiled",),
            requires_gpu=True,
            notes="Saturates 132-SM H100 and 188-SM RTX PRO 6000 Blackwell across tens of thousands of candidate blocks.",
        ),
        # 7. Numerical correctness & independent NumPy FP64 oracle suite
        WorkloadSpec(
            workload_id="oracle_adversarial_fp64_vs_fp32_mixed",
            track="execution_and_scaling",
            category="numerical_oracle",
            description="Adversarial high-dynamic-range + near-constant-offset + NaN/Inf + zero-variance oracle check.",
            rows=4_096,
            features=16,
            max_arity=3,
            max_combinations_per_k=500,
            top_features_for_higher_k=10,
            metrics=("pearson", "spearman", "mutual_info", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            dataset_kind="adversarial_numerical_oracle",
            execution_modes=("compiled",),
        ),
        # 8. CPU thread scaling (Core backend)
        WorkloadSpec(
            workload_id="cpu_thread_scaling_64k_x32",
            track="execution_and_scaling",
            category="cpu_thread_scaling",
            description="Rayon thread-scaling sweep (1..N_allowed without oversubscription) on Core backend.",
            rows=65_536,
            features=32,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=24,
            metrics=("pearson", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            execution_modes=("compiled",),
            requires_gpu=False,
        ),
        # 9. Real-world tabular datasets (scikit-learn + OpenML) for manual/sklearn CPU baselines
        #    and leakage-safe downstream interaction discovery validation.
        WorkloadSpec(
            workload_id="real_sklearn_california_housing",
            track="real_world_discovery_and_baselines",
            category="real_world_tabular",
            description="Real sklearn California Housing regression (20,640 x 8): sklearn manual baseline, GafimeSelector boundary, and 5-fold leakage-safe CV.",
            rows=20_640,
            features=8,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=8,
            metrics=("pearson", "r2"),
            precisions=("mixed",),
            dataset_kind="real_sklearn_california_housing",
            dataset_source="sklearn:fetch_california_housing",
            task_type="regression",
            execution_modes=("sklearn_baseline", "real_world_discovery_cv"),
            min_host_ram_gb=4.0,
            cv_max_rows=20_640,
            notes="Includes GafimeSelector estimator boundary check alongside direct GafimeEngine NumPy fast path.",
        ),
        WorkloadSpec(
            workload_id="real_sklearn_covtype_581k_x54",
            track="real_world_discovery_and_baselines",
            category="real_world_tabular",
            description="Real sklearn Forest Covertype (581,012 x 54, binary class-2): large-scale sklearn dense materialization (~6.4 GiB fp64) vs streaming GAFIME + 5-fold CV.",
            rows=581_012,
            features=54,
            max_arity=2,
            max_combinations_per_k=2_000,
            top_features_for_higher_k=54,
            metrics=("pearson", "r2"),
            precisions=("mixed",),
            dataset_kind="real_sklearn_covtype",
            dataset_source="sklearn:fetch_covtype",
            task_type="binary_classification",
            execution_modes=("sklearn_baseline", "real_world_discovery_cv"),
            min_host_ram_gb=8.0,
            cv_max_rows=50_000,
            notes="Exposes dense PolynomialFeatures memory wall vs GAFIME non-materializing fused kernels; CV uses deterministic 50K stratified split.",
        ),
        WorkloadSpec(
            workload_id="real_openml_higgs_23512",
            track="real_world_discovery_and_baselines",
            category="real_world_tabular",
            description="Real OpenML HIGGS particle physics (98,050 x 28, data_id=23512): physical nonlinear kinematic interactions vs manual sklearn + 5-fold CV.",
            rows=98_050,
            features=28,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=28,
            metrics=("pearson", "r2"),
            precisions=("mixed",),
            dataset_kind="real_openml",
            dataset_source="openml:23512",
            openml_data_id=23512,
            task_type="binary_classification",
            execution_modes=("sklearn_baseline", "real_world_discovery_cv"),
            min_host_ram_gb=8.0,
            cv_max_rows=50_000,
            notes="Gracefully records status='skipped' if OpenML network fetch is unavailable.",
        ),
        WorkloadSpec(
            workload_id="real_openml_house_16h_574",
            track="real_world_discovery_and_baselines",
            category="real_world_tabular",
            description="Real OpenML house_16H US Census regression (22,784 x 16, data_id=574): sklearn manual baseline + 5-fold leakage-safe CV.",
            rows=22_784,
            features=16,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=16,
            metrics=("pearson", "r2"),
            precisions=("mixed",),
            dataset_kind="real_openml",
            dataset_source="openml:574",
            openml_data_id=574,
            task_type="regression",
            execution_modes=("sklearn_baseline", "real_world_discovery_cv"),
            min_host_ram_gb=4.0,
            cv_max_rows=22_784,
            notes="Gracefully records status='skipped' if OpenML network fetch is unavailable.",
        ),
        WorkloadSpec(
            workload_id="real_openml_elevators_216",
            track="real_world_discovery_and_baselines",
            category="real_world_tabular",
            description="Real OpenML elevators F16 flight-control regression (16,599 x 18, data_id=216): sklearn manual baseline + 5-fold leakage-safe CV.",
            rows=16_599,
            features=18,
            max_arity=2,
            max_combinations_per_k=1_000,
            top_features_for_higher_k=18,
            metrics=("pearson", "r2"),
            precisions=("mixed",),
            dataset_kind="real_openml",
            dataset_source="openml:216",
            openml_data_id=216,
            task_type="regression",
            execution_modes=("sklearn_baseline", "real_world_discovery_cv"),
            min_host_ram_gb=4.0,
            cv_max_rows=16_599,
            notes="Gracefully records status='skipped' if OpenML network fetch is unavailable.",
        ),
        # 9. Native generated families (Track E): decision_path (GBDT-style conjunctions) & time_series
        #    Universal tier runs on every Colab GPU (T4, L4, A100, H100, G4) and CPU; heavy 2M tiers
        #    are hardware-gated for A100/H100/Blackwell G4 (>=36 GB VRAM, >=48 GB host RAM).
        WorkloadSpec(
            workload_id="dp_synth_64k_x32",
            track="generated_families",
            category="decision_path_benchmark",
            description="Native decision_path (depth=2, rounds=2, max_paths=32) on 65,536 x 32 planted regime-conjunction dataset + HistGBDT/Ridge baseline comparison.",
            rows=65_536,
            features=32,
            max_arity=1,
            max_combinations_per_k=256,
            top_features_for_higher_k=32,
            metrics=("pearson", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            dataset_kind="synthetic_regime_conjunctions",
            execution_modes=("decision_path",),
            min_vram_gb=0.0,
            min_host_ram_gb=6.0,
            decision_path_max_depth=2,
            decision_path_rounds=2,
            decision_path_max_paths=32,
            decision_path_max_bins=64,
            decision_path_min_leaf=64,
            decision_path_learning_rate=0.5,
            decision_path_top_k_features=32,
            notes="Universal tier (T4/L4/A100/H100/G4/CPU): verifies native Rust conjunction discovery + GPU scoring and compares against HistGradientBoostingRegressor.",
        ),
        WorkloadSpec(
            workload_id="dp_synth_256k_x32_mi",
            track="generated_families",
            category="decision_path_benchmark",
            description="Native decision_path (depth=3, rounds=2, max_paths=64) with adaptive bins=96 Mutual Information scoring on 262,144 x 32 planted regimes.",
            rows=262_144,
            features=32,
            max_arity=1,
            max_combinations_per_k=256,
            top_features_for_higher_k=32,
            metrics=("mutual_info",),
            precisions=("mixed", "fp64"),
            dataset_kind="synthetic_regime_conjunctions",
            execution_modes=("decision_path",),
            min_vram_gb=0.0,
            min_host_ram_gb=8.0,
            decision_path_max_depth=3,
            decision_path_rounds=2,
            decision_path_max_paths=64,
            decision_path_max_bins=64,
            decision_path_min_leaf=128,
            decision_path_learning_rate=0.5,
            decision_path_top_k_features=32,
            notes="Universal tier: exercises depth-3 decision paths scored with CUDA bins=96 MI.",
        ),
        WorkloadSpec(
            workload_id="dp_real_covtype_100k",
            track="generated_families",
            category="decision_path_real_gbdt",
            description="Real sklearn covtype (100,000 x 54): native GAFIME decision_path discovery + GPU scoring vs HistGradientBoostingRegressor timing and holdout predictive lift.",
            rows=100_000,
            features=54,
            max_arity=1,
            max_combinations_per_k=256,
            top_features_for_higher_k=54,
            metrics=("pearson", "mutual_info"),
            precisions=("mixed",),
            dataset_kind="real_sklearn_covtype",
            dataset_source="sklearn.datasets.fetch_covtype",
            task_type="regression",
            execution_modes=("decision_path",),
            min_vram_gb=0.0,
            min_host_ram_gb=8.0,
            decision_path_max_depth=2,
            decision_path_rounds=2,
            decision_path_max_paths=32,
            decision_path_max_bins=64,
            decision_path_min_leaf=100,
            decision_path_learning_rate=0.5,
            decision_path_top_k_features=54,
            notes="Universal tier: real-world decision_path discovery + leakage-safe holdout lift on Ridge and HistGBDT.",
        ),
        WorkloadSpec(
            workload_id="ts_synth_64k_x32",
            track="generated_families",
            category="time_series_benchmark",
            description="Native time_series expansion (lags 1..16, windows 4..32; Lag/Delta/Velocity/Acceleration/Rolling) + GPU Pearson/R2 scoring on 65,536 x 32 multivariate series vs manual NumPy CPU baseline.",
            rows=65_536,
            features=32,
            max_arity=2,
            max_combinations_per_k=2_048,
            top_features_for_higher_k=48,
            metrics=("pearson", "r2"),
            precisions=("fp32", "mixed", "fp64"),
            dataset_kind="synthetic_multivariate_timeseries",
            execution_modes=("time_series",),
            min_vram_gb=0.0,
            min_host_ram_gb=6.0,
            time_series_lags=(1, 2, 4, 8, 16),
            time_series_windows=(4, 8, 16, 32),
            top_k_features_for_time_series=16,
            max_time_series_candidates=512,
            notes="Universal tier (T4/L4/A100/H100/G4/CPU): measures Rust temporal expansion + GPU scoring and verifies planted lag/velocity/rolling recovery.",
        ),
        WorkloadSpec(
            workload_id="ts_synth_256k_x32_mi",
            track="generated_families",
            category="time_series_benchmark",
            description="Native time_series expansion + CUDA bins=96 Mutual Information scoring on 262,144 x 32 multivariate series.",
            rows=262_144,
            features=32,
            max_arity=2,
            max_combinations_per_k=2_048,
            top_features_for_higher_k=48,
            metrics=("mutual_info",),
            precisions=("mixed", "fp64"),
            dataset_kind="synthetic_multivariate_timeseries",
            execution_modes=("time_series",),
            min_vram_gb=0.0,
            min_host_ram_gb=8.0,
            time_series_lags=(1, 2, 4, 8, 16),
            time_series_windows=(4, 8, 16, 32),
            top_k_features_for_time_series=16,
            max_time_series_candidates=512,
            notes="Universal tier: exercises time_series expansion scored with bins=96 MI.",
        ),
        WorkloadSpec(
            workload_id="dp_heavy_2m_x64",
            track="generated_families",
            category="decision_path_benchmark",
            description="Heavyweight datacenter GPU tier (A100/H100/G4): native decision_path (depth=3, rounds=3, max_paths=64) on 2,000,000 x 64 rows with Pearson + bins=96 MI.",
            rows=2_000_000,
            features=64,
            max_arity=1,
            max_combinations_per_k=256,
            top_features_for_higher_k=64,
            metrics=("pearson", "mutual_info"),
            precisions=("mixed", "fp64"),
            dataset_kind="synthetic_regime_conjunctions",
            execution_modes=("decision_path",),
            requires_gpu=True,
            min_vram_gb=36.0,
            min_host_ram_gb=48.0,
            decision_path_max_depth=3,
            decision_path_rounds=3,
            decision_path_max_paths=64,
            decision_path_max_bins=64,
            decision_path_min_leaf=256,
            decision_path_learning_rate=0.5,
            decision_path_top_k_features=64,
            notes="Heavyweight tier gated to A100/H100/Blackwell G4 (>=36 GB VRAM, >=48 GB host RAM).",
        ),
        WorkloadSpec(
            workload_id="ts_heavy_2m_x64",
            track="generated_families",
            category="time_series_benchmark",
            description="Heavyweight datacenter GPU tier (A100/H100/G4): native time_series expansion (lags 1..16, windows 4..32) + GPU Pearson & bins=96 MI on 2,000,000 x 64 rows.",
            rows=2_000_000,
            features=64,
            max_arity=2,
            max_combinations_per_k=2_048,
            top_features_for_higher_k=64,
            metrics=("pearson", "mutual_info"),
            precisions=("mixed", "fp64"),
            dataset_kind="synthetic_multivariate_timeseries",
            execution_modes=("time_series",),
            requires_gpu=True,
            min_vram_gb=36.0,
            min_host_ram_gb=48.0,
            time_series_lags=(1, 2, 4, 8, 16),
            time_series_windows=(4, 8, 16, 32),
            top_k_features_for_time_series=24,
            max_time_series_candidates=768,
            notes="Heavyweight tier gated to A100/H100/Blackwell G4 (>=36 GB VRAM, >=48 GB host RAM).",
        ),
    ]
    return workloads


def select_workloads_for_allocation(
    workloads: Sequence[WorkloadSpec],
    *,
    has_gpu: bool,
    vram_gb: float,
    host_ram_gb: float,
    tracks: Sequence[str] | None = None,
) -> Tuple[List[WorkloadSpec], List[Dict[str, Any]]]:
    """Filter workloads safely for actual detected allocation resources.

    Returns ``(eligible, skipped_with_reasons)`` so unsupported workloads are
    always explicitly logged with concrete hardware reasons instead of silently
    omitted or allowed to OOM.
    """
    allowed_tracks = set(tracks) if tracks else None
    eligible: List[WorkloadSpec] = []
    skipped: List[Dict[str, Any]] = []

    for wl in workloads:
        if allowed_tracks is not None and wl.track not in allowed_tracks:
            continue
        if wl.requires_gpu and not has_gpu:
            skipped.append(
                {
                    "workload_id": wl.workload_id,
                    "status": "unsupported",
                    "reason": "requires_gpu_but_allocation_is_cpu_only",
                }
            )
            continue
        if has_gpu and wl.min_vram_gb > 0 and vram_gb < wl.min_vram_gb:
            skipped.append(
                {
                    "workload_id": wl.workload_id,
                    "status": "skipped",
                    "reason": f"detected_vram_gb={vram_gb:.2f} < required_min_vram_gb={wl.min_vram_gb:.2f}",
                }
            )
            continue
        if host_ram_gb > 0 and host_ram_gb < wl.min_host_ram_gb:
            skipped.append(
                {
                    "workload_id": wl.workload_id,
                    "status": "skipped",
                    "reason": f"detected_host_ram_gb={host_ram_gb:.2f} < required_min_host_ram_gb={wl.min_host_ram_gb:.2f}",
                }
            )
            continue
        eligible.append(wl)

    return eligible, skipped


def allowed_cpu_thread_counts(allowed_cpus: int) -> List[int]:
    """Return power-of-two + full-count thread scaling ladder strictly bounded by allowed CPUs."""
    cap = max(1, int(allowed_cpus))
    counts: List[int] = []
    n = 1
    while n <= cap:
        counts.append(n)
        n *= 2
    if counts[-1] != cap:
        counts.append(cap)
    return counts
