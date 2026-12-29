use gafime_types::{
    BackendKind, GafimeArityChunk, GafimePermutationSchedule, GafimeRankSpec, GafimeShapeHint,
    PrecisionProfile, GAFIME_BACKEND_METAL, GAFIME_FAMILY_CONTINUOUS,
};
use std::{borrow::Cow, sync::Arc};

use crate::backend::{OrchestratorError, OrchestratorResult};

use super::{cpython_mt19937::PythonRandom, shapes, CompiledPlan, DEFAULT_DESCRIPTOR_BATCH_WORDS};

pub const MI_TEMPLATE_BIN_LEVELS: &[u32] = &[2, 4, 8, 12, 16, 24, 32, 48, 64, 96];
pub const MI_SAMPLES_PER_JOINT_BIN: u64 = 8;
pub const DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES: u64 = 512 * 1024 * 1024;
// These two arrays stay resident even with streamed descriptors. This
// ceiling fits all arities executable with the native descriptor batch.
const CHUNK_STORAGE_BYTES: usize = 512 * 1024 * 1024;
const MAX_CHUNKS: usize =
    CHUNK_STORAGE_BYTES / (size_of::<GafimeArityChunk>() + size_of::<GafimeShapeHint>());
const _: () = assert!(MAX_CHUNKS >= DEFAULT_DESCRIPTOR_BATCH_WORDS);
const UNRANKED_STORAGE_ERROR: OrchestratorError = OrchestratorError::Unsupported(
    "unranked continuous candidate storage exceeds the host-memory budget",
);
const WORD_OVERFLOW: OrchestratorError =
    OrchestratorError::InvalidPlan("continuous descriptor count overflows");

/// Full feature ranges need only the width. Explicit orders borrow the
/// caller's slices during planning and become shared owners only when lazy.
#[derive(Clone, Debug)]
pub(crate) enum CombinationDescriptorSource<T = Arc<[u32]>> {
    Identity(u32),
    // Canonical unique orders 0..unary and 0..higher. Used only to
    // validate and budget a potential plan before feature selection.
    ScreeningPrefixes { unary: u32, higher: u32 },
    Explicit { unary: T, higher: T },
}

impl CombinationDescriptorSource {
    pub(crate) fn new(unary: &[u32], higher: &[u32]) -> Self {
        let shared = std::ptr::eq(unary, higher) || unary == higher;
        let unary: Arc<[u32]> = unary.into();
        let higher = if shared {
            Arc::clone(&unary)
        } else {
            Arc::from(higher)
        };
        Self::Explicit { unary, higher }
    }

    pub(super) fn retained_word_count(&self) -> usize {
        match self {
            Self::Identity(_) | Self::ScreeningPrefixes { .. } => 0,
            Self::Explicit { unary, higher } if Arc::ptr_eq(unary, higher) => unary.len(),
            Self::Explicit { unary, higher } => unary.len().saturating_add(higher.len()),
        }
    }
}

impl CombinationDescriptorSource<&[u32]> {
    fn into_owned(self) -> CombinationDescriptorSource {
        match self {
            Self::Identity(n) => CombinationDescriptorSource::Identity(n),
            Self::ScreeningPrefixes { unary, higher } => {
                CombinationDescriptorSource::ScreeningPrefixes { unary, higher }
            }
            Self::Explicit { unary, higher } => CombinationDescriptorSource::new(unary, higher),
        }
    }
}

impl<T: AsRef<[u32]>> CombinationDescriptorSource<T> {
    fn order(&self, arity: u32) -> Option<&[u32]> {
        match self {
            Self::Identity(_) | Self::ScreeningPrefixes { .. } => None,
            Self::Explicit { unary, higher } => Some(if arity == 1 {
                unary.as_ref()
            } else {
                higher.as_ref()
            }),
        }
    }

    pub(super) fn feature_count(&self, arity: u32) -> usize {
        match self {
            Self::Identity(n) => *n as usize,
            Self::ScreeningPrefixes { unary, higher } => {
                (if arity == 1 { *unary } else { *higher }) as usize
            }
            Self::Explicit { unary, higher } => {
                if arity == 1 {
                    unary.as_ref().len()
                } else {
                    higher.as_ref().len()
                }
            }
        }
    }

    pub(super) fn validate(&self, n_features: u32) -> OrchestratorResult<()> {
        match self {
            Self::Identity(n) if *n != n_features => {
                return Err(OrchestratorError::InvalidPlan(
                    "identity order width does not match matrix",
                ))
            }
            Self::Identity(_) => {}
            Self::ScreeningPrefixes { unary, higher } => {
                if (*unary).max(*higher) > n_features {
                    return Err(OrchestratorError::InvalidPlan(
                        "screening prefix exceeds matrix width",
                    ));
                }
            }
            Self::Explicit { unary, higher } => {
                let (unary, higher) = (unary.as_ref(), higher.as_ref());
                validate_feature_order(unary, n_features)?;
                if !std::ptr::eq(unary, higher) {
                    validate_feature_order(higher, n_features)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn materialize(&self, chunks: &[GafimeArityChunk]) -> Vec<u32> {
        let descriptor_words = chunks.iter().fold(0u64, |total, chunk| {
            total.saturating_add(chunk.combo_count.saturating_mul(u64::from(chunk.arity)))
        });
        let capacity = usize::try_from(descriptor_words)
            .expect("materialized descriptor buffer exceeds the host address space");
        let mut descriptors = Vec::with_capacity(capacity);
        let mut positions = Vec::new();
        for chunk in chunks {
            positions.clear();
            self.append(
                chunk,
                0,
                chunk.combo_count,
                &mut positions,
                &mut descriptors,
            );
        }
        debug_assert_eq!(descriptors.len(), capacity);
        descriptors
    }

    /// Both full and bounded emission advance the exact same lexicographic
    /// cursor. Only explicit orders translate positions to feature IDs.
    pub(super) fn append(
        &self,
        chunk: &GafimeArityChunk,
        first: u64,
        count: u64,
        positions: &mut Vec<usize>,
        out: &mut Vec<u32>,
    ) {
        let arity = chunk.arity as usize;
        let order = self.order(chunk.arity);
        if arity == 1 {
            let start = first as usize;
            let end = start + count as usize;
            match order {
                Some(ids) => out.extend_from_slice(&ids[start..end]),
                None => out.extend(start as u32..end as u32),
            }
            return;
        }
        let width = self.feature_count(chunk.arity);
        if positions.is_empty() {
            positions.extend(0..arity);
        }
        let more = first + count < chunk.combo_count;
        let n = count as usize;
        match arity {
            2 => return append_runs::<2>(width, order, positions, out, n, more),
            3 => return append_runs::<3>(width, order, positions, out, n, more),
            4 => return append_runs::<4>(width, order, positions, out, n, more),
            5 => return append_runs::<5>(width, order, positions, out, n, more),
            6 => return append_runs::<6>(width, order, positions, out, n, more),
            7 => return append_runs::<7>(width, order, positions, out, n, more),
            8 => return append_runs::<8>(width, order, positions, out, n, more),
            _ => {}
        }
        for row in first..first + count {
            match order {
                Some(ids) => out.extend(positions.iter().map(|&pos| ids[pos])),
                None => out.extend(positions.iter().map(|&pos| pos as u32)),
            }
            if row + 1 < chunk.combo_count {
                let advanced = super::advance_combination_positions(positions, width);
                debug_assert!(advanced);
            }
        }
    }
}

// Consecutive lexicographic rows have a fixed prefix and contiguous
// final positions. Reuse that prefix even when a cap/batch splits a run.
// A fixed-size row lets the optimizer emit short interleaved stores.
fn append_runs<const K: usize>(
    width: usize,
    order: Option<&[u32]>,
    positions: &mut [usize],
    out: &mut Vec<u32>,
    mut remaining: usize,
    more: bool,
) {
    let positions: &mut [usize; K] = positions.try_into().expect("cursor arity");
    while remaining != 0 {
        let start = positions[K - 1];
        let n = remaining.min(width - start);
        let end = start + n;
        let mut row = [0; K];
        match order {
            Some(ids) => {
                for i in 0..K - 1 {
                    row[i] = ids[positions[i]];
                }
                out.extend(ids[start..end].iter().flat_map(|&id| {
                    row[K - 1] = id;
                    row
                }));
            }
            None => {
                for i in 0..K - 1 {
                    row[i] = positions[i] as u32;
                }
                out.extend((start as u32..end as u32).flat_map(|id| {
                    row[K - 1] = id;
                    row
                }));
            }
        }
        remaining -= n;
        positions[K - 1] = end - 1;
        if remaining != 0 || more {
            let advanced = super::advance_combination_positions(positions, width);
            debug_assert!(advanced);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContinuousPlanRequest {
    pub precision: PrecisionProfile,
    pub backend_kind: BackendKind,
    pub n_samples: u64,
    pub n_features: u32,
    pub max_arity: u32,
    pub max_combinations_per_arity: u64,
    pub metric_ids: Vec<u32>,
    pub mi_bins: u32,
    pub rank: GafimeRankSpec,
}

pub fn legacy_unary_feature_order(
    n_features: u32,
    max_combinations_per_arity: u64,
    random_seed_words: &[u32],
) -> Vec<u32> {
    if u64::from(n_features) <= max_combinations_per_arity {
        return (0..n_features).collect();
    }
    capped_unary_order(
        n_features,
        max_combinations_per_arity,
        &mut PythonRandom::from_seed_words(random_seed_words),
    )
}

fn capped_unary_order(n_features: u32, cap: u64, random: &mut PythonRandom) -> Vec<u32> {
    let mut features = (0..n_features).collect::<Vec<_>>();
    if u64::from(n_features) > cap {
        random.shuffle(&mut features);
        features.truncate(cap as usize);
    }
    features
}

/// Target-independent part of one higher-arity screening request. An
/// optional permutation changes the order of *rank positions*, never the
/// feature scores or identities that fill those positions on a fresh draw.
pub struct ScreeningOrder<'a> {
    width: u32,
    cap: u64,
    top: u32,
    seed: &'a [u32],
    positions: Vec<u32>,
    unary: Option<Box<[u32]>>,
}

impl<'a> ScreeningOrder<'a> {
    pub fn new(width: u32, cap: u64, top: u32, seed: &'a [u32]) -> Self {
        Self {
            width,
            cap,
            top,
            seed,
            positions: Vec::new(),
            unary: None,
        }
    }

    fn after_unary(&self) -> PythonRandom {
        let mut random = PythonRandom::from_seed_words(self.seed);
        if u64::from(self.width) > self.cap {
            random.advance_shuffle(self.width);
        }
        random
    }

    // At most 64 KiB of optional schedule words per call, including any
    // retained unary IDs. Larger requests still use direct scheduling.
    fn prepare_positions(&mut self, pool_len: usize, extra_words: usize) -> bool {
        const MAX_WORDS: usize = 64 * 1024 / size_of::<u32>();
        self.unary = None;
        self.positions = Vec::new();
        let retained = pool_len.min(self.top as usize);
        if retained < 2
            || retained.saturating_add(extra_words) > MAX_WORDS
            || self.positions.try_reserve_exact(retained).is_err()
        {
            return false;
        }
        self.positions.extend(0..retained as u32);
        true
    }

    /// A caller supplying its own unary pool may use fewer features than
    /// its cap. The planning stream still depends on the original width.
    pub fn for_replay(mut self, pool_len: usize) -> Self {
        if self.prepare_positions(pool_len, 0) {
            self.after_unary().shuffle(&mut self.positions);
        }
        self
    }

    /// When planning both stages, generate the unary pool and rank order
    /// from the same stream. Keep only the capped prefix between draws.
    pub fn for_generated_replay(mut self) -> Self {
        let count = u64::from(self.width).min(self.cap) as usize;
        if self.prepare_positions(count, count) {
            let mut random = PythonRandom::from_seed_words(self.seed);
            let unary = capped_unary_order(self.width, self.cap, &mut random);
            self.unary = Some(unary.into_boxed_slice());
            random.shuffle(&mut self.positions);
        }
        self
    }

    pub fn unary_features(&self) -> Cow<'_, [u32]> {
        match &self.unary {
            Some(unary) => Cow::Borrowed(unary),
            None => Cow::Owned(legacy_unary_feature_order(self.width, self.cap, self.seed)),
        }
    }

    /// Rank every supplied strength in its original precision. Equal
    /// strengths keep the caller's order. A changed shortlist length must
    /// generate its own shuffle instead of truncating a longer permutation.
    pub fn select<T: PartialOrd>(&self, strengths: &mut [(u32, T)]) -> Vec<u32> {
        strengths.sort_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let retained = strengths.len().min(self.top as usize);
        if self.positions.len() == retained {
            return self
                .positions
                .iter()
                .map(|&i| strengths[i as usize].0)
                .collect();
        }
        let mut selected = strengths[..retained]
            .iter()
            .map(|row| row.0)
            .collect::<Vec<_>>();
        if retained > 1 {
            self.after_unary().shuffle(&mut selected);
        }
        selected
    }
}

pub fn legacy_higher_feature_order(
    n_features: u32,
    max_combinations_per_arity: u64,
    top_features_for_higher_arity: u32,
    random_seed_words: &[u32],
    unary_strengths: &[(u32, f32)],
) -> Vec<u32> {
    ScreeningOrder::new(
        n_features,
        max_combinations_per_arity,
        top_features_for_higher_arity,
        random_seed_words,
    )
    .select(&mut unary_strengths.to_vec())
}

/// Precision-aware form of [`legacy_higher_feature_order`] for mixed/fp64
/// visible ranking scores. Structural feature identities and randomized
/// scheduling remain unchanged; only the score lane is binary64.
pub fn legacy_higher_feature_order_f64(
    n_features: u32,
    max_combinations_per_arity: u64,
    top_features_for_higher_arity: u32,
    random_seed_words: &[u32],
    unary_strengths: &[(u32, f64)],
) -> Vec<u32> {
    ScreeningOrder::new(
        n_features,
        max_combinations_per_arity,
        top_features_for_higher_arity,
        random_seed_words,
    )
    .select(&mut unary_strengths.to_vec())
}

/// Resolve the configured adaptive MI ceiling to a supported template capacity.
pub fn sanitize_mi_bins_for_backend(backend_kind: BackendKind, bins: u32) -> u32 {
    let backend_ceiling = if backend_kind == GAFIME_BACKEND_METAL {
        48
    } else {
        96
    };
    let requested_ceiling = bins.clamp(2, backend_ceiling);
    MI_TEMPLATE_BIN_LEVELS
        .iter()
        .copied()
        .take_while(|&level| level <= requested_ceiling)
        .last()
        .unwrap_or(2)
}

/// Select the largest fixed histogram shape whose expected joint-cell density
/// satisfies the v0.4.1 finite-sample guard. `mi_bins` remains a maximum.
pub fn select_adaptive_mi_bins_for_backend(
    backend_kind: BackendKind,
    n_samples: u64,
    max_bins: u32,
) -> u32 {
    let template_ceiling = sanitize_mi_bins_for_backend(backend_kind, max_bins);
    let mut selected = 2;
    for &level in MI_TEMPLATE_BIN_LEVELS {
        if level > template_ceiling {
            break;
        }
        let required = MI_SAMPLES_PER_JOINT_BIN.saturating_mul(u64::from(level).pow(2));
        if n_samples < required {
            break;
        }
        selected = level;
    }
    selected
}

pub fn build_continuous_plan(request: ContinuousPlanRequest) -> OrchestratorResult<CompiledPlan> {
    let orders = CombinationDescriptorSource::Identity(request.n_features);
    build_ordered_plan(request, orders, true)
}

pub fn build_continuous_plan_for_feature_orders(
    request: ContinuousPlanRequest,
    unary_features: &[u32],
    higher_features: &[u32],
    include_unary: bool,
) -> OrchestratorResult<CompiledPlan> {
    let orders = CombinationDescriptorSource::Explicit {
        unary: unary_features,
        higher: higher_features,
    };
    build_ordered_plan(request, orders, include_unary)
}

/// For admission only. A rank-zero generated plan has no executable
/// protocol and cannot be used as a prepared execution.
pub(crate) fn screening_prefix_plan(
    request: ContinuousPlanRequest,
    unary: u32,
    higher: u32,
) -> OrchestratorResult<CompiledPlan> {
    if request.rank.top_k != 0 {
        return Err(OrchestratorError::InvalidPlan(
            "screening preflight requires an unranked request",
        ));
    }
    let orders = CombinationDescriptorSource::ScreeningPrefixes { unary, higher };
    build_ordered_plan(request, orders, unary > 0)
}

fn triangle(n: u64) -> u128 {
    u128::from(n) * (u128::from(n) + 1) / 2
}

// C(68,34) exceeds u64::MAX. For 34 <= k <= width-34, C(width,k)
// is at least that large by monotonicity in k and width-k independently.
// Sum the capped interior at once. Even at full cap the total is at most
// triangle(u32::MAX) * u64::MAX < 2^127.
fn higher_descriptor_words(width: u64, last: u64, cap: u64) -> u128 {
    debug_assert!(last <= width && width <= u64::from(u32::MAX));
    let term = |k| u128::from(k) * binomial_saturating_u128(width, k).min(u128::from(cap));
    if width < 68 || last < 34 {
        return (2..=last).map(term).sum();
    }
    let end = last.min(width - 34);
    (2..=33).map(term).sum::<u128>()
        + (triangle(end) - triangle(33)) * u128::from(cap)
        + ((end + 1)..=last).map(term).sum::<u128>()
}

fn preflight_chunk_count(
    request: &ContinuousPlanRequest,
    orders: &CombinationDescriptorSource<&[u32]>,
    include_unary: bool,
) -> OrchestratorResult<usize> {
    let cap = request.max_combinations_per_arity;
    let unary = if include_unary {
        cap.min(orders.feature_count(1) as u64)
    } else {
        0
    };
    let width = orders.feature_count(2) as u64;
    let last = width.min(u64::from(request.max_arity));
    let chunks = last.saturating_sub(1) as usize + usize::from(unary != 0);
    if cap == 0 || chunks == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "continuous plan generated no chunks",
        ));
    }
    // Even one row per higher arity needs sum(2..=last) descriptor
    // words. Keep the ordinary precision-specific budget test as well.
    let minimum = triangle(last).saturating_sub(1);
    // Check potential overflow before reserving either array. Rows cannot
    // overflow first: each needs at least one word, checked before row sums.
    let upper = u128::from(unary) + minimum * u128::from(cap);
    if upper > u128::from(u64::MAX)
        && u128::from(unary) + higher_descriptor_words(width, last, cap) > u128::from(u64::MAX)
    {
        return Err(WORD_OVERFLOW);
    }
    if request.rank.top_k == 0
        && minimum * 4 > u128::from(DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES)
    {
        return Err(UNRANKED_STORAGE_ERROR);
    }
    if chunks > MAX_CHUNKS {
        return Err(OrchestratorError::Unsupported(
            "continuous arity metadata exceeds the host-memory budget",
        ));
    }
    Ok(chunks)
}

fn build_ordered_plan(
    request: ContinuousPlanRequest,
    orders: CombinationDescriptorSource<&[u32]>,
    include_unary: bool,
) -> OrchestratorResult<CompiledPlan> {
    if request.n_samples == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "continuous plan requires samples",
        ));
    }
    if request.n_features == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "continuous plan requires features",
        ));
    }
    if request.max_arity == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "continuous plan requires non-zero max arity",
        ));
    }
    if request.metric_ids.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "continuous plan requires metrics",
        ));
    }
    orders.validate(request.n_features)?;

    let chunk_count = preflight_chunk_count(&request, &orders, include_unary)?;
    let requested_max_arity = request.max_arity.min(request.n_features);
    let mut chunks = Vec::new();
    let mut total_rows = 0u64;
    let mut total_descriptor_words = 0u64;
    let mut shape_hints = Vec::new();
    let reserve_error =
        |_| OrchestratorError::Unsupported("insufficient memory for continuous arity metadata");
    chunks
        .try_reserve_exact(chunk_count)
        .map_err(reserve_error)?;
    shape_hints
        .try_reserve_exact(chunk_count)
        .map_err(reserve_error)?;

    for arity in 1..=requested_max_arity {
        // Unary and higher orders may differ. No larger arity can draw
        // without replacement once the screened pool is exhausted.
        if arity > 1 && arity as usize > orders.feature_count(arity) {
            break;
        }
        if arity == 1 && !include_unary {
            continue;
        }
        let planned_count =
            binomial_saturating_u128(orders.feature_count(arity) as u64, arity as u64);
        let limit = saturating_u64_offset(planned_count).min(request.max_combinations_per_arity);
        if limit == 0 {
            continue;
        }
        let descriptor_offset = total_descriptor_words;
        let descriptor_words = limit.checked_mul(u64::from(arity)).ok_or(WORD_OVERFLOW)?;
        total_descriptor_words = total_descriptor_words
            .checked_add(descriptor_words)
            .ok_or(WORD_OVERFLOW)?;
        let shape_hint_index = shape_hints.len() as u32;
        let mut shape_hint = shapes::default_shape_hint(request.backend_kind, arity);
        // The sample-size-selected MI template travels in vendor_hint.
        shape_hint.vendor_hint = select_adaptive_mi_bins_for_backend(
            request.backend_kind,
            request.n_samples,
            request.mi_bins,
        );
        shape_hints.push(shape_hint);
        chunks.push(GafimeArityChunk {
            arity,
            family: GAFIME_FAMILY_CONTINUOUS,
            metric_mask: 0,
            shape_hint_index,
            combo_row_offset: total_rows,
            combo_count: limit,
            local_chunk_id: chunks.len() as u32,
            flags: 0,
            descriptor_offset,
            descriptor_count: limit,
        });
        total_rows = total_rows
            .checked_add(limit)
            .ok_or(OrchestratorError::InvalidPlan(
                "continuous candidate count overflows",
            ))?;
    }

    debug_assert_eq!(chunks.len(), chunk_count);

    let max_arity = chunks.iter().map(|chunk| chunk.arity).max().unwrap_or(1);

    let bounded_rank = request.rank.top_k > 0;
    if !bounded_rank
        && unranked_candidate_storage_bytes(
            total_rows,
            total_descriptor_words,
            max_arity,
            request.metric_ids.len() as u32,
            request.precision,
        ) > DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES
    {
        return Err(UNRANKED_STORAGE_ERROR);
    }
    if !matches!(
        orders,
        CombinationDescriptorSource::ScreeningPrefixes { .. }
    ) && (!bounded_rank || total_descriptor_words <= DEFAULT_DESCRIPTOR_BATCH_WORDS as u64)
    {
        // Eager descriptors own the selected IDs. Borrow the input orders
        // while assembling them, even for a much larger original pool.
        let combo_indices = orders.materialize(&chunks);
        Ok(CompiledPlan::from_parts(
            request.backend_kind,
            request.n_samples,
            request.n_features,
            max_arity,
            combo_indices,
            request.metric_ids,
            chunks,
            shape_hints,
            request.rank,
            GafimePermutationSchedule::default(),
        ))
    } else {
        Ok(CompiledPlan::from_combination_parts(
            request.backend_kind,
            request.n_samples,
            request.n_features,
            max_arity,
            orders.into_owned(),
            request.metric_ids,
            chunks,
            shape_hints,
            request.rank,
            GafimePermutationSchedule::default(),
        ))
    }
}

pub fn unranked_candidate_storage_bytes(
    rows: u64,
    descriptor_words: u64,
    max_arity: u32,
    metric_count: u32,
    precision: PrecisionProfile,
) -> u64 {
    const U32_BYTES: u64 = 4;
    const U64_BYTES: u64 = 8;
    let metric_bytes = match precision {
        PrecisionProfile::Fp32 => U32_BYTES,
        PrecisionProfile::Mixed | PrecisionProfile::Fp64 => U64_BYTES,
    };
    let row_bytes = u64::from(max_arity)
        .saturating_mul(U32_BYTES)
        .saturating_add(u64::from(metric_count).saturating_mul(metric_bytes))
        .saturating_add(U32_BYTES) // rank
        .saturating_add(U32_BYTES) // family
        .saturating_add(U64_BYTES) // candidate id
        .saturating_add(U32_BYTES); // row flags
    descriptor_words
        .saturating_mul(U32_BYTES)
        .saturating_add(rows.saturating_mul(row_bytes))
}

fn validate_feature_order(features: &[u32], n_features: u32) -> OrchestratorResult<()> {
    // Keep out-of-range diagnostics ahead of duplicates even if the first
    // duplicate is earlier in the stream.
    if features.iter().any(|&feature| feature >= n_features) {
        return Err(OrchestratorError::InvalidPlan(
            "continuous feature order references an unknown feature",
        ));
    }
    // The standard all-column order requires no duplicate scratch.
    if features.windows(2).all(|p| p[0] < p[1]) {
        return Ok(());
    }
    let words = (n_features as usize).div_ceil(u32::BITS as usize);
    // Bound temporary storage by the order's byte length, including for
    // a sparse shortlist over a very wide matrix. Never reorder the caller's
    // sequence: its positions are part of candidate identity.
    let mut scratch = Vec::<u32>::new();
    scratch
        .try_reserve_exact(words.min(features.len()))
        .map_err(|_| {
            OrchestratorError::Unsupported(
                "insufficient memory to validate continuous feature order",
            )
        })?;
    let duplicate = if words <= features.len() {
        scratch.resize(words, 0);
        features.iter().any(|&feature| {
            let word = &mut scratch[(feature / u32::BITS) as usize];
            let mask = 1u32 << (feature % u32::BITS);
            let seen = *word & mask != 0;
            *word |= mask;
            seen
        })
    } else {
        scratch.extend_from_slice(features);
        scratch.sort_unstable();
        scratch.windows(2).any(|pair| pair[0] == pair[1])
    };
    if duplicate {
        return Err(OrchestratorError::InvalidPlan(
            "continuous feature order contains a duplicate feature",
        ));
    }
    Ok(())
}

/// Return min(C(n, k), u128::MAX), or zero when k > n.
pub fn binomial_saturating_u128(n: u64, k: u64) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut result = 1u128;
    for i in 1..=k {
        let numerator = u128::from(n - k + i);
        let divisor = u128::from(i);
        result = if let Some(product) = result.checked_mul(numerator) {
            product / divisor
        } else {
            // The quotient can still fit when the intermediate product
            // overflows. Both remainder and numerator fit in u64.
            let tail = (result % divisor) * numerator / divisor;
            (result / divisor)
                .saturating_mul(numerator)
                .saturating_add(tail)
        };
        // After symmetry n-k >= k >= i, so each exact step at least
        // doubles the previous count. At most 128 iterations are needed.
        if result == u128::MAX {
            break;
        }
    }
    result
}

pub fn saturating_u64_offset(value: u128) -> u64 {
    value.min(u64::MAX as u128) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use gafime_types::{
        GAFIME_BACKEND_CPU, GAFIME_BACKEND_CUDA, GAFIME_BACKEND_ROCM, GAFIME_METRIC_PEARSON,
    };

    #[test]
    fn counts_without_materializing() {
        assert_eq!(binomial_saturating_u128(5, 2), 10);
        assert_eq!(binomial_saturating_u128(1_000_000, 0), 1);
        assert_eq!(saturating_u64_offset(u128::MAX), u64::MAX);
    }

    #[test]
    fn count_saturates_only_after_division_and_matches_pascal_addition() {
        // C(126,63) fits even though the last numerator product does not.
        assert_eq!(
            binomial_saturating_u128(126, 63),
            6_034_934_435_761_406_706_427_864_636_568_328_000
        );
        let mut row = [0u128; 173];
        row[0] = 1;
        for n in 0..=171 {
            for (k, expected) in row.iter().enumerate().take(n + 2) {
                assert_eq!(
                    binomial_saturating_u128(n as u64, k as u64),
                    *expected,
                    "{n} choose {k}"
                );
            }
            for k in (1..=n + 1).rev() {
                row[k] = row[k].saturating_add(row[k - 1]);
            }
        }
        let n = u64::MAX;
        assert_eq!(
            binomial_saturating_u128(n, n - 2),
            u128::from(n) * u128::from(n / 2)
        );
        assert_eq!(binomial_saturating_u128(n, 3), u128::MAX);
        assert_eq!(binomial_saturating_u128(n, n / 2), u128::MAX);
    }

    #[test]
    fn feature_order_checks_preserve_ids_and_error_priority() {
        for n in [1u32, 31, 32, 33, 63, 64, 65, 1025] {
            let mut features = (0..n).collect::<Vec<_>>();
            validate_feature_order(&features, n).unwrap();
            features.reverse();
            validate_feature_order(&features, n).unwrap();
            features.push(n - 1);
            assert!(matches!(
                validate_feature_order(&features, n),
                Err(OrchestratorError::InvalidPlan(
                    "continuous feature order contains a duplicate feature"
                ))
            ));
            features.push(n);
            assert!(matches!(
                validate_feature_order(&features, n),
                Err(OrchestratorError::InvalidPlan(
                    "continuous feature order references an unknown feature"
                ))
            ));
        }
        // A pair straddling a bitmap word and an extremely sparse order.
        for width in [64, 65, u32::MAX] {
            validate_feature_order(&[32, 31], width).unwrap();
            assert!(validate_feature_order(&[32, 31, 32], width).is_err());
        }
        for width in [127, 128, 129, u32::MAX] {
            let order = [width - 1, 0, 32, 31];
            validate_feature_order(&order, width).unwrap();
            assert!(validate_feature_order(&[width - 1, 0, 32, width - 1], width).is_err());
        }
    }

    #[test]
    fn wide_matrix_does_not_extend_the_screened_descriptor_family() {
        let build = |include_unary, higher: &[u32], cap| {
            build_continuous_plan_for_feature_orders(
                ContinuousPlanRequest {
                    precision: PrecisionProfile::Fp32,
                    backend_kind: GAFIME_BACKEND_CPU,
                    n_samples: 32,
                    n_features: u32::MAX,
                    max_arity: u32::MAX,
                    max_combinations_per_arity: cap,
                    metric_ids: vec![GAFIME_METRIC_PEARSON],
                    mi_bins: 96,
                    rank: GafimeRankSpec::default(),
                },
                &[9, 1],
                higher,
                include_unary,
            )
        };
        let features = [7, 0, u32::MAX - 1];
        let plan = build(false, &features, 2).unwrap();
        assert_eq!(plan.max_arity(), 3);
        assert_eq!(plan.planned_row_count(), 3);
        assert_eq!(
            plan.combo_indices(),
            &[7, 0, 7, u32::MAX - 1, 7, 0, u32::MAX - 1]
        );
        let unary = build(true, &[], 3).unwrap();
        assert_eq!(unary.combo_indices(), &[9, 1]);
        assert!(matches!(
            build(false, &[7], 3),
            Err(OrchestratorError::InvalidPlan(
                "continuous plan generated no chunks"
            ))
        ));
        assert!(matches!(
            build(true, &features, 0),
            Err(OrchestratorError::InvalidPlan(
                "continuous plan generated no chunks"
            ))
        ));
        assert!(matches!(
            build(true, &[9, 9], 0),
            Err(OrchestratorError::InvalidPlan(
                "continuous feature order contains a duplicate feature"
            ))
        ));
    }

    #[test]
    fn wide_arity_preflight_preserves_capped_word_counts_and_overflow_order() {
        for width in [1, 32, 33, 34, 67, 68, 69, 96, 131, 255] {
            for cap in [0, 1, 65_537, u64::MAX] {
                let mut expected = 0;
                for last in 0..=width {
                    if last > 1 {
                        expected += u128::from(last)
                            * binomial_saturating_u128(width, last).min(u128::from(cap));
                    }
                    assert_eq!(higher_descriptor_words(width, last, cap), expected);
                }
            }
        }

        let request = |max_arity, cap, top_k| ContinuousPlanRequest {
            precision: PrecisionProfile::Mixed,
            backend_kind: GAFIME_BACKEND_CPU,
            n_samples: 64,
            n_features: u32::MAX,
            max_arity,
            max_combinations_per_arity: cap,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            mi_bins: 96,
            rank: GafimeRankSpec {
                top_k,
                primary_metric: GAFIME_METRIC_PEARSON,
                descending: 1,
                ..Default::default()
            },
        };
        let identity = CombinationDescriptorSource::Identity(u32::MAX);
        assert_eq!(
            preflight_chunk_count(&request(MAX_CHUNKS as u32, u64::MAX, 1), &identity, true),
            Err(WORD_OVERFLOW)
        );
        assert_eq!(
            preflight_chunk_count(&request(MAX_CHUNKS as u32, 1, 1), &identity, true),
            Ok(MAX_CHUNKS)
        );
        assert_eq!(
            preflight_chunk_count(&request(MAX_CHUNKS as u32 + 1, 1, 1), &identity, false),
            Ok(MAX_CHUNKS)
        );
        for cap in [1, 2] {
            assert_eq!(
                build_continuous_plan(request(u32::MAX, cap, 0)).err(),
                Some(UNRANKED_STORAGE_ERROR)
            );
            assert!(matches!(
                build_continuous_plan(request(u32::MAX, cap, 1)),
                Err(OrchestratorError::Unsupported(
                    "continuous arity metadata exceeds the host-memory budget"
                ))
            ));
        }
        for top_k in [0, 1] {
            assert_eq!(
                build_continuous_plan(request(u32::MAX, 3, top_k)).err(),
                Some(WORD_OVERFLOW)
            );
        }
    }

    #[test]
    fn fixed_and_dynamic_descriptor_runs_match_independent_subset_order() {
        const WIDTH: u32 = 12;
        let ids = (0..WIDTH).map(|i| (5 * i + 3) % WIDTH).collect::<Vec<_>>();
        for k in 2..=WIDTH {
            let mut subsets = (0..1u32 << WIDTH)
                .filter(|mask| mask.count_ones() == k)
                .map(|mask| {
                    (0..WIDTH)
                        .filter(|&i| mask & (1 << i) != 0)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            subsets.sort();
            for source in [
                CombinationDescriptorSource::Identity(WIDTH),
                CombinationDescriptorSource::new(&[], &ids),
            ] {
                let expected: Vec<_> = subsets
                    .iter()
                    .flatten()
                    .map(|&i| source.order(k).map_or(i, |order| order[i as usize]))
                    .collect();
                for limit in [1, subsets.len().div_ceil(2), subsets.len()] {
                    let chunk = GafimeArityChunk {
                        arity: k,
                        combo_count: limit as u64,
                        ..Default::default()
                    };
                    for step in [1, 3, 11, limit] {
                        let mut cursor = Vec::new();
                        let mut out = Vec::new();
                        for i in (0..limit).step_by(step) {
                            source.append(
                                &chunk,
                                i as u64,
                                (limit - i).min(step) as u64,
                                &mut cursor,
                                &mut out,
                            );
                        }
                        assert_eq!(out, expected[..limit * k as usize]);
                    }
                }
            }
        }
    }

    #[test]
    fn generated_pairs_and_triples_match_nested_loops_across_batches() {
        for (width, k, cap) in [(1_050u32, 2, 541_027u64), (130, 3, u64::MAX)] {
            let request = ContinuousPlanRequest {
                precision: PrecisionProfile::Mixed,
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: 64,
                n_features: width,
                max_arity: k,
                max_combinations_per_arity: cap,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 96,
                rank: GafimeRankSpec {
                    top_k: 1,
                    primary_metric: GAFIME_METRIC_PEARSON,
                    descending: 1,
                    ..Default::default()
                },
            };
            let ids = (0..width).rev().collect::<Vec<_>>();
            for reversed in [false, true] {
                let plan = if reversed {
                    build_continuous_plan_for_feature_orders(request.clone(), &ids, &ids, true)
                } else {
                    build_continuous_plan(request.clone())
                }
                .unwrap();
                assert!(plan.uses_generated_descriptors());
                let id = |x| if reversed { width - 1 - x } else { x };
                let mut expected: Vec<_> = (0..width).map(id).collect();
                let mut pairs = 0;
                'pairs: for i in 0..width {
                    for j in i + 1..width {
                        if pairs == cap {
                            break 'pairs;
                        }
                        expected.extend([id(i), id(j)]);
                        pairs += 1;
                    }
                }
                if k == 3 {
                    for i in 0..width {
                        for j in i + 1..width {
                            for l in j + 1..width {
                                expected.extend([id(i), id(j), id(l)]);
                            }
                        }
                    }
                }
                // First pair run fits exactly at one boundary. A smaller
                // odd limit cuts through both pair and triple runs.
                for words in [2 * (width as usize - 1), 379] {
                    let mut rest = expected.as_slice();
                    for batch in plan.descriptor_batches(words).unwrap() {
                        rest = rest
                            .strip_prefix(batch.combo_indices())
                            .expect("cursor order");
                    }
                    assert!(rest.is_empty());
                }
                assert_eq!(plan.combo_indices(), expected);
            }
        }
    }

    #[test]
    fn default_identity_uses_the_same_bounded_lexicographic_cursor_as_explicit_orders() {
        let request = |n_features, max_arity, cap| ContinuousPlanRequest {
            precision: PrecisionProfile::Mixed,
            backend_kind: GAFIME_BACKEND_CPU,
            n_samples: 64,
            n_features,
            max_arity,
            max_combinations_per_arity: cap,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            mi_bins: 96,
            rank: GafimeRankSpec {
                top_k: 1,
                primary_metric: GAFIME_METRIC_PEARSON,
                descending: 1,
                ..Default::default()
            },
        };
        for (width, k, cap) in [(6, 6, 20), (6, 4, 2), (1100, 2, 575_000)] {
            let ids = (0..width).collect::<Vec<u32>>();
            let req = request(width, k, cap);
            let implicit = build_continuous_plan(req.clone()).unwrap();
            let explicit = build_continuous_plan_for_feature_orders(req, &ids, &ids, true).unwrap();
            drop(ids);
            implicit.validate().unwrap();
            explicit.validate().unwrap();
            assert_eq!(implicit.retained_descriptor_metadata_words(), 0);
            assert_eq!(implicit.uses_generated_descriptors(), width == 1100);
            assert_eq!(
                implicit.uses_generated_descriptors(),
                explicit.uses_generated_descriptors()
            );
            assert_eq!(implicit.chunks(), explicit.chunks());
            let mut cursor = explicit.descriptor_batches(379).unwrap();
            let mut streamed = Vec::new();
            for batch in implicit.descriptor_batches(379).unwrap() {
                let reference = cursor.next().unwrap();
                assert_eq!(reference.logical_row_offset(), batch.logical_row_offset());
                assert_eq!(reference.combo_indices(), batch.combo_indices());
                streamed.extend_from_slice(batch.combo_indices());
            }
            assert!(cursor.next().is_none());
            if implicit.uses_generated_descriptors() {
                assert_eq!(implicit.materialized_descriptor_words(), 0);
                assert_eq!(
                    explicit.retained_descriptor_metadata_words(),
                    width as usize
                );
            }
            assert_eq!(implicit.combo_indices(), streamed);
            assert_eq!(explicit.combo_indices(), streamed);
        }
        // A real width of u32::MAX cannot be enumerated as a scratch range.
        let eager = build_continuous_plan(request(u32::MAX, 3, 3)).unwrap();
        assert_eq!(
            eager.combo_indices(),
            &[0, 1, 2, 0, 1, 0, 2, 0, 3, 0, 1, 2, 0, 1, 3, 0, 1, 4]
        );
        let lazy = build_continuous_plan(request(u32::MAX, 1, u64::MAX)).unwrap();
        assert_eq!(lazy.planned_row_count(), u64::from(u32::MAX));
        assert_eq!(lazy.retained_descriptor_metadata_words(), 0);
        let mut batches = lazy.descriptor_batches(2).unwrap();
        assert_eq!(batches.next().unwrap().combo_indices(), &[0, 1]);
        assert_eq!(batches.next().unwrap().combo_indices(), &[2, 3]);
        assert_eq!(lazy.materialized_descriptor_words(), 0);
    }

    #[test]
    fn hundred_million_pairs_keep_feature_bounded_descriptor_metadata() {
        let mut higher_features =
            legacy_higher_feature_order(6, 3, 3, &[7], &[(4, 0.5), (0, 0.1), (5, 0.6)]);
        higher_features.extend((0..20_000).filter(|feature| !matches!(feature, 0 | 4 | 5)));
        let plan = build_continuous_plan_for_feature_orders(
            ContinuousPlanRequest {
                precision: PrecisionProfile::Fp32,
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: 32,
                n_features: 20_000,
                max_arity: 2,
                max_combinations_per_arity: 100_000_000,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 96,
                rank: GafimeRankSpec {
                    top_k: 32,
                    primary_metric: GAFIME_METRIC_PEARSON,
                    descending: 1,
                    include_ties: 0,
                    reserved: [0; 4],
                },
            },
            &[],
            &higher_features,
            false,
        )
        .unwrap();

        assert_eq!(plan.planned_row_count(), 100_000_000);
        assert_eq!(plan.logical_descriptor_words(), 200_000_000);
        assert!(plan.uses_generated_descriptors());
        assert_eq!(plan.materialized_descriptor_words(), 0);
        assert_eq!(plan.retained_descriptor_metadata_words(), 20_000);
        assert_eq!(plan.protocol().combo_indices.len, 0);
        plan.validate().unwrap();
        let result_plan = crate::reduce::CompactResultTablePlan::for_plan(&plan).unwrap();
        assert_eq!(result_plan.planned_rows(), 100_000_000);
        assert_eq!(result_plan.capacity(), 32);
        assert!(result_plan.is_rank_compacted());

        let mut batches = plan.descriptor_batches(6).unwrap();
        let first = batches.next().unwrap();
        let second = batches.next().unwrap();
        assert_eq!(first.logical_row_offset(), 0);
        assert_eq!(first.combo_indices(), &[4, 0, 4, 5, 4, 1]);
        assert_eq!(second.logical_row_offset(), 3);
        assert_eq!(second.combo_indices(), &[4, 2, 4, 3, 4, 6]);
        assert_eq!(plan.materialized_descriptor_words(), 0);
    }

    #[test]
    fn unranked_plans_do_not_cliff_at_the_descriptor_batch_threshold() {
        let build = |n_features| {
            build_continuous_plan(ContinuousPlanRequest {
                precision: PrecisionProfile::Fp32,
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: 2,
                n_features,
                max_arity: 1,
                max_combinations_per_arity: u64::MAX,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 96,
                rank: GafimeRankSpec::default(),
            })
            .unwrap()
        };
        let below = build(DEFAULT_DESCRIPTOR_BATCH_WORDS as u32);
        let above = build(DEFAULT_DESCRIPTOR_BATCH_WORDS as u32 + 1);

        assert_eq!(
            below.logical_descriptor_words(),
            DEFAULT_DESCRIPTOR_BATCH_WORDS as u64
        );
        assert_eq!(
            above.logical_descriptor_words(),
            DEFAULT_DESCRIPTOR_BATCH_WORDS as u64 + 1
        );
        assert!(!below.uses_generated_descriptors());
        assert!(!above.uses_generated_descriptors());
        assert_eq!(
            below.materialized_descriptor_words(),
            DEFAULT_DESCRIPTOR_BATCH_WORDS
        );
        assert_eq!(
            above.materialized_descriptor_words(),
            DEFAULT_DESCRIPTOR_BATCH_WORDS + 1
        );
    }

    #[test]
    fn hundred_million_unranked_pairs_fail_before_descriptor_materialization() {
        let higher_features = (0..20_000).collect::<Vec<_>>();
        let error = build_continuous_plan_for_feature_orders(
            ContinuousPlanRequest {
                precision: PrecisionProfile::Fp32,
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: 2,
                n_features: 20_000,
                max_arity: 2,
                max_combinations_per_arity: 100_000_000,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 96,
                rank: GafimeRankSpec::default(),
            },
            &[],
            &higher_features,
            false,
        )
        .unwrap_err();

        assert_eq!(
            error,
            OrchestratorError::Unsupported(
                "unranked continuous candidate storage exceeds the host-memory budget"
            )
        );
        assert_eq!(
            unranked_candidate_storage_bytes(
                100_000_000,
                200_000_000,
                2,
                1,
                PrecisionProfile::Fp32,
            ),
            4_000_000_000
        );
    }

    #[test]
    fn unranked_host_admission_accounts_for_public_result_width() {
        let fp32_bytes =
            unranked_candidate_storage_bytes(15_000_000, 15_000_000, 1, 1, PrecisionProfile::Fp32);
        let mixed_bytes =
            unranked_candidate_storage_bytes(15_000_000, 15_000_000, 1, 1, PrecisionProfile::Mixed);
        let fp64_bytes =
            unranked_candidate_storage_bytes(15_000_000, 15_000_000, 1, 1, PrecisionProfile::Fp64);

        assert_eq!(fp32_bytes, 480_000_000);
        assert_eq!(mixed_bytes, 540_000_000);
        assert_eq!(fp64_bytes, mixed_bytes);
        assert!(fp32_bytes <= DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES);
        assert!(mixed_bytes > DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES);
    }

    #[test]
    fn continuous_plan_uses_flat_descriptor_offsets_for_mixed_arities() {
        let plan = build_continuous_plan(ContinuousPlanRequest {
            precision: PrecisionProfile::Fp32,
            backend_kind: GAFIME_BACKEND_CPU,
            n_samples: 32,
            n_features: 4,
            max_arity: 2,
            max_combinations_per_arity: 10,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            mi_bins: 96,
            rank: GafimeRankSpec::default(),
        })
        .unwrap();

        assert_eq!(plan.chunks().len(), 2);
        assert_eq!(plan.chunks()[0].arity, 1);
        assert_eq!(plan.chunks()[0].descriptor_offset, 0);
        assert_eq!(plan.chunks()[0].combo_count, 4);
        assert_eq!(plan.chunks()[1].arity, 2);
        assert_eq!(plan.chunks()[1].descriptor_offset, 4);
        assert_eq!(plan.chunks()[1].combo_count, 6);
        plan.validate().unwrap();
    }

    #[test]
    fn legacy_feature_orders_match_v047_seeded_planning() {
        let unary = legacy_unary_feature_order(6, 3, &[7]);
        assert_eq!(unary, vec![4, 0, 5]);
        let higher = legacy_higher_feature_order(6, 3, 3, &[7], &[(4, 0.5), (0, 0.1), (5, 0.6)]);
        assert_eq!(higher, vec![4, 0, 5]);

        let tied =
            legacy_higher_feature_order(4, 10, 3, &[7], &[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]);
        assert_eq!(tied, vec![2, 0, 1]);
    }

    #[test]
    fn screening_order_matches_cpython_across_the_unary_cap() {
        // CPython random.Random((1 << 130) + 5), shuffle range(9) iff
        // capped, then shuffle range(4). Compare positions, not scores.
        let seed = [5, 0, 0, 0, 4];
        let scores = [
            (5, 1.0),
            (1, 1.0 + f64::EPSILON),
            (7, f64::NEG_INFINITY),
            (2, -0.0),
            (4, 0.0),
        ];
        for (cap, positions) in [
            (5, [2, 3, 0, 1]),
            (8, [2, 3, 0, 1]),
            (9, [3, 0, 2, 1]),
            (u64::MAX, [3, 0, 2, 1]),
        ] {
            let new = || ScreeningOrder::new(9, cap, 4, &seed);
            let custom = new().for_replay(scores.len());
            let generated = new().for_generated_replay();
            assert_eq!(custom.positions, positions);
            assert_eq!(generated.positions, positions);
            let unary = generated.unary_features();
            assert_eq!(unary.len(), cap.min(9) as usize);
            assert_eq!(
                &unary[..5],
                if cap < 9 {
                    &[5, 1, 7, 2, 4]
                } else {
                    &[0, 1, 2, 3, 4]
                }
            );
            let narrow = scores.map(|(id, x)| (id, x as f32));
            let expected = |ranked: [u32; 4]| positions.map(|i| ranked[i as usize]);
            let direct = new();
            for order in [&direct, &custom, &generated] {
                let mut wide = scores;
                let mut single = narrow;
                assert_eq!(order.select(&mut wide), expected([1, 5, 2, 4]));
                assert_eq!(order.select(&mut single), expected([5, 1, 2, 4]));
            }
        }
    }

    #[test]
    fn screening_order_bounds_replay_and_redraws_for_changed_pool_lengths() {
        let order = ScreeningOrder::new(9, 5, u32::MAX, &[5, 0, 0, 0, 4]).for_replay(4);
        assert_eq!(order.positions, [2, 3, 0, 1]);
        // A custom three-member pool needs [1,2,0], not a truncated permutation.
        assert_eq!(order.select(&mut [(5, 0), (1, 0), (7, 0)]), [1, 7, 5]);
        assert_eq!(order.select(&mut [(7, 0)]), [7]);
        assert!(order.select::<f32>(&mut []).is_empty());
        let large = |n| ScreeningOrder::new(n, u64::MAX, n, &[]).for_generated_replay();
        assert_eq!(large(8192).positions.len(), 8192);
        let fallback = large(8193);
        assert!(fallback.positions.is_empty() && fallback.unary.is_none());
        let mut tied = (0..8193).map(|i| (i, 0)).collect::<Vec<_>>();
        let mut expected = (0..8193).collect::<Vec<_>>();
        PythonRandom::from_seed_words(&[]).shuffle(&mut expected);
        assert_eq!(fallback.select(&mut tied), expected);
        assert!(large(0).unary_features().is_empty());
        assert!(large(1).positions.is_empty());
    }

    #[test]
    fn f64_screening_order_preserves_scores_that_collapse_in_f32() {
        let lower = 1.0f64;
        let higher = f64::from_bits(lower.to_bits() + 1);
        assert_eq!(lower as f32, higher as f32);

        let selected = legacy_higher_feature_order_f64(2, 2, 1, &[7], &[(0, lower), (1, higher)]);
        assert_eq!(selected, vec![1]);
    }

    #[test]
    fn screened_plan_preserves_seeded_descriptor_order() {
        let plan = build_continuous_plan_for_feature_orders(
            ContinuousPlanRequest {
                precision: PrecisionProfile::Fp32,
                backend_kind: GAFIME_BACKEND_CPU,
                n_samples: 32,
                n_features: 6,
                max_arity: 3,
                max_combinations_per_arity: 3,
                metric_ids: vec![GAFIME_METRIC_PEARSON],
                mi_bins: 96,
                rank: GafimeRankSpec::default(),
            },
            &[4, 0, 5],
            &[4, 0, 5],
            true,
        )
        .unwrap();

        assert_eq!(plan.combo_indices(), &[4, 0, 5, 4, 0, 4, 5, 0, 5, 4, 0, 5]);
        assert_eq!(
            plan.chunks()
                .iter()
                .map(|chunk| (chunk.arity, chunk.combo_count))
                .collect::<Vec<_>>(),
            vec![(1, 3), (2, 3), (3, 1)]
        );
        plan.validate().unwrap();
    }

    #[test]
    fn continuous_plan_carries_sample_size_selected_mi_template() {
        let plan = build_continuous_plan(ContinuousPlanRequest {
            precision: PrecisionProfile::Fp32,
            backend_kind: GAFIME_BACKEND_CUDA,
            n_samples: 2_048,
            n_features: 4,
            max_arity: 2,
            max_combinations_per_arity: 10,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            mi_bins: 96,
            rank: GafimeRankSpec::default(),
        })
        .unwrap();
        assert!(!plan.shape_hints.is_empty());
        assert!(plan.shape_hints.iter().all(|hint| hint.vendor_hint == 16));
    }

    #[test]
    fn adaptive_mi_template_scales_with_samples_and_respects_maximum() {
        let thresholds = [
            (0, 2),
            (31, 2),
            (32, 2),
            (128, 4),
            (512, 8),
            (1_152, 12),
            (2_048, 16),
            (4_608, 24),
            (8_192, 32),
            (18_432, 48),
            (32_768, 64),
            (73_728, 96),
        ];
        for (samples, expected) in thresholds {
            assert_eq!(
                select_adaptive_mi_bins_for_backend(GAFIME_BACKEND_CUDA, samples, 96),
                expected,
                "n_samples={samples}"
            );
            assert_eq!(
                select_adaptive_mi_bins_for_backend(GAFIME_BACKEND_ROCM, samples, 96),
                expected,
                "n_samples={samples}"
            );
        }
        assert_eq!(
            select_adaptive_mi_bins_for_backend(GAFIME_BACKEND_CUDA, 100_000, 20),
            16
        );
        assert_eq!(sanitize_mi_bins_for_backend(GAFIME_BACKEND_CUDA, 20), 16);
        assert_eq!(sanitize_mi_bins_for_backend(GAFIME_BACKEND_ROCM, 24), 24);
    }

    #[test]
    fn cpu_and_metal_use_their_supported_adaptive_ceiling() {
        assert_eq!(sanitize_mi_bins_for_backend(GAFIME_BACKEND_CPU, 24), 24);
        assert_eq!(sanitize_mi_bins_for_backend(GAFIME_BACKEND_CPU, 20), 16);
        assert_eq!(sanitize_mi_bins_for_backend(GAFIME_BACKEND_METAL, 48), 48);
        assert_eq!(sanitize_mi_bins_for_backend(GAFIME_BACKEND_METAL, 96), 48);
        assert_eq!(
            select_adaptive_mi_bins_for_backend(GAFIME_BACKEND_METAL, 100_000, 96),
            48
        );
    }
}
