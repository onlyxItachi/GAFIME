use gafime_types::{
    BackendKind, GafimeArityChunk, GafimePermutationSchedule, GafimeRankSpec, PrecisionProfile,
    GAFIME_BACKEND_METAL, GAFIME_FAMILY_CONTINUOUS,
};
use std::{borrow::Cow, sync::Arc};

use crate::backend::{OrchestratorError, OrchestratorResult};

use super::{cpython_mt19937::PythonRandom, shapes, CompiledPlan, DEFAULT_DESCRIPTOR_BATCH_WORDS};

pub const MI_TEMPLATE_BIN_LEVELS: &[u32] = &[2, 4, 8, 12, 16, 24, 32, 48, 64, 96];
pub const MI_SAMPLES_PER_JOINT_BIN: u64 = 8;
pub const DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES: u64 = 512 * 1024 * 1024;
const DESCRIPTOR_OVERFLOW: OrchestratorError =
    OrchestratorError::InvalidPlan("continuous descriptor count overflows");
const UNRANKED_STORAGE: OrchestratorError = OrchestratorError::Unsupported(
    "unranked continuous candidate storage exceeds the host-memory budget",
);

#[derive(Clone, Debug)]
pub(crate) struct CombinationDescriptorSource(FeatureOrders);

#[derive(Clone, Debug)]
enum FeatureOrders {
    Shared {
        order: Arc<[u32]>,
        unary_len: usize,
        higher_len: usize,
    },
    Distinct {
        unary: Arc<[u32]>,
        higher: Arc<[u32]>,
    },
}

impl CombinationDescriptorSource {
    pub(crate) fn new(unary: &[u32], higher: &[u32]) -> Self {
        let (short, long) = if unary.len() <= higher.len() {
            (unary, higher)
        } else {
            (higher, unary)
        };
        if short.as_ptr() == long.as_ptr() || long.starts_with(short) {
            // Share storage even when one family consumes fewer IDs. Do not
            // expose the longer order as extra members of the shorter family.
            Self(FeatureOrders::Shared {
                order: Arc::from(long),
                unary_len: unary.len(),
                higher_len: higher.len(),
            })
        } else {
            Self(FeatureOrders::Distinct {
                unary: Arc::from(unary),
                higher: Arc::from(higher),
            })
        }
    }

    fn for_chunks(unary: &[u32], higher: &[u32], chunks: &[GafimeArityChunk]) -> Self {
        // The first n-k+1 lexicographic k-tuples fix their first k-1
        // positions and advance only the final position. Thus c>0 rows
        // touch exactly min(n, k-1+c) positions, in a contiguous prefix.
        // Beyond that first run we already need the entire supplied order.
        let mut unary_len = 0;
        let mut higher_len = 0;
        for chunk in chunks {
            debug_assert!(chunk.arity > 0 && chunk.combo_count > 0);
            if chunk.arity == 1 {
                unary_len = chunk.combo_count as usize;
            } else {
                let stop = chunk.combo_count.saturating_add(u64::from(chunk.arity - 1));
                higher_len = higher_len.max(stop.min(higher.len() as u64) as usize);
            }
        }
        Self::new(&unary[..unary_len], &higher[..higher_len])
    }

    fn orders(&self) -> (&[u32], &[u32]) {
        match &self.0 {
            FeatureOrders::Shared {
                order,
                unary_len,
                higher_len,
            } => (&order[..*unary_len], &order[..*higher_len]),
            FeatureOrders::Distinct { unary, higher } => (unary, higher),
        }
    }

    pub(super) fn features_for_arity(&self, arity: u32) -> &[u32] {
        let (unary, higher) = self.orders();
        if arity == 1 {
            unary
        } else {
            higher
        }
    }

    pub(super) fn retained_word_count(&self) -> usize {
        match &self.0 {
            FeatureOrders::Shared { order, .. } => order.len(),
            FeatureOrders::Distinct { unary, higher } => unary.len().saturating_add(higher.len()),
        }
    }

    pub(super) fn validate(&self, n_features: u32) -> OrchestratorResult<()> {
        match &self.0 {
            FeatureOrders::Shared { order, .. } => validate_feature_order(order, n_features),
            FeatureOrders::Distinct { unary, higher } => {
                validate_feature_order(unary, n_features)?;
                validate_feature_order(higher, n_features)
            }
        }
    }

    pub(super) fn materialize(&self, chunks: &[GafimeArityChunk]) -> Vec<u32> {
        let (unary, higher) = self.orders();
        materialize_orders(unary, higher, chunks)
    }
}

fn materialize_orders(
    unary_features: &[u32],
    higher_features: &[u32],
    chunks: &[GafimeArityChunk],
) -> Vec<u32> {
    let descriptor_words = chunks.iter().fold(0u64, |total, chunk| {
        total.saturating_add(chunk.combo_count.saturating_mul(u64::from(chunk.arity)))
    });
    let capacity = usize::try_from(descriptor_words)
        .expect("materialized descriptor buffer exceeds the host address space");
    let mut descriptors = Vec::with_capacity(capacity);
    for chunk in chunks {
        generate_combinations_from_features_limited(
            if chunk.arity == 1 {
                unary_features
            } else {
                higher_features
            },
            chunk.arity as usize,
            chunk.combo_count,
            &mut descriptors,
        );
    }
    debug_assert_eq!(descriptors.len(), capacity);
    descriptors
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

/// One use of the planning stream paired with a generated unary pool.
/// Never retain live generator state in the reusable replay schedule.
pub struct ScreeningSelection<'a> {
    order: &'a ScreeningOrder<'a>,
    after_unary: Option<&'a mut PythonRandom>,
}

impl ScreeningSelection<'_> {
    /// Consume the continuation once, after scoring the associated unary pool.
    pub fn select<T: PartialOrd>(self, strengths: &mut [(u32, T)]) -> Vec<u32> {
        self.order.select_with(strengths, self.after_unary)
    }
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

    // Keep the fallback generator in its own frame. Returning it by
    // value can reserve a second MT state even when a continuation exists.
    #[inline(never)]
    fn shuffle_after_unary(width: u32, cap: u64, seed: &[u32], selected: &mut [u32]) {
        let mut random = PythonRandom::from_seed_words(seed);
        if u64::from(width) > cap {
            random.advance_shuffle(width);
        }
        random.shuffle(selected);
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
            Self::shuffle_after_unary(self.width, self.cap, self.seed, &mut self.positions);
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

    /// A capped, uncached pool already consumed every rejected draw
    /// of the width-sized shuffle. Lend that stream to the selection step
    /// without copying its 624 state words or retaining it between draws.
    pub fn with_generated<R>(&self, score: impl FnOnce(&[u32], ScreeningSelection<'_>) -> R) -> R {
        let mut random;
        let (ids, after_unary) = if self.unary.is_none() && u64::from(self.width) > self.cap {
            random = PythonRandom::from_seed_words(self.seed);
            let ids = capped_unary_order(self.width, self.cap, &mut random);
            (Cow::Owned(ids), Some(&mut random))
        } else {
            (self.unary_features(), None)
        };
        score(
            &ids,
            ScreeningSelection {
                order: self,
                after_unary,
            },
        )
    }

    /// Rank every supplied strength in its original precision. Equal
    /// strengths keep the caller's order. A changed shortlist length must
    /// generate its own shuffle instead of truncating a longer permutation.
    pub fn select<T: PartialOrd>(&self, strengths: &mut [(u32, T)]) -> Vec<u32> {
        self.select_with(strengths, None)
    }

    fn select_with<T: PartialOrd>(
        &self,
        strengths: &mut [(u32, T)],
        after_unary: Option<&mut PythonRandom>,
    ) -> Vec<u32> {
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
            match after_unary {
                Some(random) => random.shuffle(&mut selected),
                None => Self::shuffle_after_unary(self.width, self.cap, self.seed, &mut selected),
            }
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
    let features = (0..request.n_features).collect::<Vec<_>>();
    build_continuous_plan_for_feature_orders(request, &features, &features, true)
}

fn triangle(k: u64) -> u128 {
    u128::from(k) * u128::from(k + 1) / 2
}

/// Rows and descriptor words for arities 2..=last, after capping each
/// independently. The validated, distinct IDs limit width to u32::MAX.
/// Even triangle(u32::MAX) * u64::MAX fits u128.
fn higher_totals(width: u64, last: u64, cap: u64) -> (u128, u128) {
    debug_assert!(last <= width && width <= u64::from(u32::MAX));
    let (mut rows, mut words) = (0, 0);
    let mut k = 2;
    while k <= last {
        let count = capped_binomial(width, k, cap);
        // By symmetry and unimodality all counts from k through width-k
        // hit this same cap. Skip that interval. C(68,34) exceeds u64::MAX,
        // so even an unlimited request visits only the two short tails.
        let end = if count == cap {
            last.min(width - k).max(k)
        } else {
            k
        };
        rows += u128::from(count) * u128::from(end - k + 1);
        words += u128::from(count) * (triangle(end) - triangle(k - 1));
        k = end + 1;
    }
    (rows, words)
}

/// Avoid building two arity-sized vectors just to report an impossible
/// request. Leave ordinary plans to the existing checked construction.
fn preflight_arity_storage(
    request: &ContinuousPlanRequest,
    unary_width: usize,
    higher_width: usize,
) -> OrchestratorResult<()> {
    let cap = request.max_combinations_per_arity;
    let width = higher_width as u64;
    let last = width.min(u64::from(request.max_arity));
    if last < 2 || cap == 0 {
        return Ok(());
    }
    let unary = u128::from(cap.min(unary_width as u64));
    let fits = |rows: u128, words: u128| {
        // Each row needs at least one word. The original loop checks
        // descriptor overflow first, before both rows and the host budget.
        if words > u128::from(u64::MAX) {
            return Err(DESCRIPTOR_OVERFLOW);
        }
        if request.rank.top_k == 0
            && unranked_candidate_storage_bytes(
                rows as u64,
                words as u64,
                last as u32,
                request.metric_ids.len() as u32,
                request.precision,
            ) > DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES
        {
            return Err(UNRANKED_STORAGE);
        }
        Ok(())
    };
    let max_rows = unary + u128::from(cap) * u128::from(last - 1);
    let max_words = unary + u128::from(cap) * (triangle(last) - 1);
    // A failed upper bound proves nothing about the actual family.
    if fits(max_rows, max_words).is_ok() {
        return Ok(());
    }
    let (rows, words) = higher_totals(width, last, cap);
    fits(rows + unary, words + unary)
}

pub fn build_continuous_plan_for_feature_orders(
    request: ContinuousPlanRequest,
    unary_features: &[u32],
    higher_features: &[u32],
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
    validate_feature_order(unary_features, request.n_features)?;
    if !std::ptr::eq(unary_features, higher_features) {
        validate_feature_order(higher_features, request.n_features)?;
    }
    preflight_arity_storage(
        &request,
        if include_unary {
            unary_features.len()
        } else {
            0
        },
        higher_features.len(),
    )?;

    let requested_max_arity = request.max_arity.min(request.n_features);
    let mut chunks = Vec::new();
    let mut total_rows = 0u64;
    let mut total_descriptor_words = 0u64;
    let mut shape_hints = Vec::new();

    for arity in 1..=requested_max_arity {
        // Both input orders have already passed validation. Only the
        // higher orders share a pool, so an empty unary order cannot
        // rule out pairs. A zero cap, however, rules out all chunks.
        if request.max_combinations_per_arity == 0
            || (arity > 1 && arity as usize > higher_features.len())
        {
            break;
        }
        if arity == 1 && !include_unary {
            continue;
        }
        let feature_order = if arity == 1 {
            unary_features
        } else {
            higher_features
        };
        let limit = capped_binomial(
            feature_order.len() as u64,
            u64::from(arity),
            request.max_combinations_per_arity,
        );
        if limit == 0 {
            continue;
        }
        let descriptor_offset = total_descriptor_words;
        let descriptor_words = limit
            .checked_mul(u64::from(arity))
            .ok_or(DESCRIPTOR_OVERFLOW)?;
        total_descriptor_words = total_descriptor_words
            .checked_add(descriptor_words)
            .ok_or(DESCRIPTOR_OVERFLOW)?;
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

    if chunks.is_empty() {
        return Err(OrchestratorError::InvalidPlan(
            "continuous plan generated no chunks",
        ));
    }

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
        return Err(UNRANKED_STORAGE);
    }
    if !bounded_rank || total_descriptor_words <= DEFAULT_DESCRIPTOR_BATCH_WORDS as u64 {
        // Eager descriptors own the selected IDs. Borrow the input orders
        // while assembling them, even for a much larger original pool.
        let combo_indices = materialize_orders(unary_features, higher_features, &chunks);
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
            CombinationDescriptorSource::for_chunks(unary_features, higher_features, &chunks),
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
    let mut bits = Vec::<u32>::new();
    // Only allocate the dense bitmap if it fits in the supplied order's
    // byte length. A tiny shortlist must not allocate for the matrix width.
    let duplicate = if words <= features.len() && bits.try_reserve_exact(words).is_ok() {
        bits.resize(words, 0);
        features.iter().any(|&feature| {
            let word = &mut bits[(feature / u32::BITS) as usize];
            let mask = 1u32 << (feature % u32::BITS);
            let seen = *word & mask != 0;
            *word |= mask;
            seen
        })
    } else {
        let mut seen = std::collections::BTreeSet::new();
        features.iter().any(|feature| !seen.insert(*feature))
    };
    if duplicate {
        return Err(OrchestratorError::InvalidPlan(
            "continuous feature order contains a duplicate feature",
        ));
    }
    Ok(())
}

pub(super) fn capped_binomial(n: u64, k: u64, cap: u64) -> u64 {
    binomial_to_limit(n, k, u128::from(cap)) as u64
}

/// Exact combination count, saturated at the result width.
pub fn binomial_saturating_u128(n: u64, k: u64) -> u128 {
    binomial_to_limit(n, k, u128::MAX)
}

// After symmetry, n - k >= k. At step i the prefix C(n - k + i, i)
// is at least C(2i, i). Even a u64::MAX limit stops within 34 steps,
// and its intermediate products fit u128. Every prefix at least doubles.
fn binomial_to_limit(n: u64, k: u64, cap: u128) -> u128 {
    if k > n {
        return 0;
    }
    if cap <= 1 {
        return cap;
    }
    let k = k.min(n - k);
    let mut count = 1u128;
    for i in 1..=k {
        let numerator = u128::from(n - k + i);
        let divisor = u128::from(i);
        count = if let Some(product) = count.checked_mul(numerator) {
            product / divisor
        } else {
            // For the full-width API, saturating before division can
            // undercount even an exactly representable coefficient.
            // Split count = q*i + r. Both r and numerator fit u64.
            let whole = count / divisor;
            let tail = (count % divisor) * numerator / divisor;
            whole.saturating_mul(numerator).saturating_add(tail)
        };
        if count >= cap {
            return cap;
        }
    }
    count
}

pub fn saturating_u64_offset(value: u128) -> u64 {
    value.min(u64::MAX as u128) as u64
}

fn generate_combinations_from_features_limited(
    features: &[u32],
    arity: usize,
    limit: u64,
    out: &mut Vec<u32>,
) -> u64 {
    if arity == 0 || arity > features.len() || limit == 0 {
        return 0;
    }
    if arity == 1 {
        let count = limit.min(features.len() as u64);
        out.extend_from_slice(&features[..count as usize]);
        return count;
    }
    if limit == 1 || arity == features.len() {
        out.extend_from_slice(&features[..arity]);
        return 1;
    }
    let mut combo: Vec<usize> = (0..arity).collect();
    let mut generated = 0u64;
    loop {
        out.extend(combo.iter().map(|&index| features[index]));
        generated += 1;
        if generated >= limit {
            break;
        }

        let mut pivot = arity;
        while pivot > 0 {
            pivot -= 1;
            if combo[pivot] != pivot + features.len() - arity {
                break;
            }
            if pivot == 0 {
                return generated;
            }
        }
        combo[pivot] += 1;
        for idx in pivot + 1..arity {
            combo[idx] = combo[idx - 1] + 1;
        }
    }
    generated
}

#[cfg(test)]
mod tests {
    use super::*;
    use gafime_types::{
        GAFIME_BACKEND_CPU, GAFIME_BACKEND_CUDA, GAFIME_BACKEND_ROCM, GAFIME_METRIC_PEARSON,
    };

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
    }

    #[test]
    fn counts_without_materializing() {
        assert_eq!(binomial_saturating_u128(5, 2), 10);
        assert_eq!(binomial_saturating_u128(1_000_000, 0), 1);
        assert_eq!(saturating_u64_offset(u128::MAX), u64::MAX);
    }

    #[test]
    fn single_combination_appends_the_ordered_prefix() {
        for (arity, cap, expected) in [
            (0, 1, &[][..]),
            (2, 0, &[]),
            (2, 1, &[5, 1]),
            (2, 2, &[5, 1, 5, 7]),
            (3, 1, &[5, 1, 7]),
            (3, u64::MAX, &[5, 1, 7]),
            (4, 1, &[]),
        ] {
            let mut out = vec![9];
            let n = generate_combinations_from_features_limited(&[5, 1, 7], arity, cap, &mut out);
            assert_eq!(out[0], 9);
            assert_eq!(&out[1..], expected);
            assert_eq!(n as usize * arity, expected.len());
        }
    }

    #[test]
    fn capped_counts_match_pascal_across_both_widths() {
        // Independent addition recurrence, including intermediate
        // product overflow, final saturation and the far edge of each row.
        let mut row = [0u128; 142];
        row[0] = 1;
        for n in 0..=140 {
            for (k, &exact) in row[..=n + 1].iter().enumerate() {
                assert_eq!(binomial_saturating_u128(n as u64, k as u64), exact);
                let boundary = saturating_u64_offset(exact);
                for cap in [
                    0,
                    1,
                    13,
                    boundary.saturating_sub(1),
                    boundary,
                    boundary.saturating_add(1),
                    u64::MAX,
                ] {
                    let count = capped_binomial(n as u64, k as u64, cap);
                    assert_eq!(u128::from(count), exact.min(u128::from(cap)));
                }
            }
            for k in (1..=n + 1).rev() {
                let previous = row[k - 1];
                row[k] = row[k].saturating_add(previous);
            }
        }
        assert_eq!(capped_binomial(u64::MAX, 2, u64::MAX), u64::MAX);
        assert_eq!(capped_binomial(u64::MAX, u64::MAX, u64::MAX), 1);
        assert_eq!(binomial_saturating_u128(u64::MAX, u64::MAX / 2), u128::MAX);
    }

    fn extreme_request(cap: u64) -> ContinuousPlanRequest {
        ContinuousPlanRequest {
            precision: PrecisionProfile::Mixed,
            backend_kind: GAFIME_BACKEND_CPU,
            n_samples: 8,
            n_features: u32::MAX,
            max_arity: u32::MAX,
            max_combinations_per_arity: cap,
            metric_ids: vec![GAFIME_METRIC_PEARSON],
            mi_bins: 4,
            rank: GafimeRankSpec::default(),
        }
    }

    #[test]
    fn compressed_totals_match_pascal_prefixes_and_full_width_edges() {
        let mut row = [0u64; 132];
        row[0] = 1;
        for n in 0..=130usize {
            for cap in [0, 1, 3, 33, 1 << 33, u64::MAX] {
                let (mut rows, mut words) = (0, 0);
                for (k, &value) in row.iter().enumerate().take(n + 1) {
                    if k >= 2 {
                        let count = u128::from(value.min(cap));
                        rows += count;
                        words += count * k as u128;
                    }
                    assert_eq!(
                        higher_totals(n as u64, k as u64, cap),
                        (rows, words),
                        "width={n}, last={k}, cap={cap}"
                    );
                }
            }
            for i in (1..=n + 1).rev() {
                row[i] = row[i].saturating_add(row[i - 1]);
            }
        }
        let n = u128::from(u32::MAX);
        let total = n * (n + 1) / 2;
        // Full width ends with only one tuple, even with a wider cap.
        for cap in [1u128, 2, 3, n] {
            assert_eq!(
                higher_totals(n as u64, n as u64, cap as u64),
                ((n - 2) * cap + 1, (total - n - 1) * cap + n)
            );
        }
    }

    #[test]
    fn unranked_preflight_allows_exactly_the_budget() {
        // Four unary rows at 40 bytes apiece plus capped pairs at 44 bytes.
        // Exercise the inclusive edge without allocating the half-GiB result.
        let mut request = extreme_request(12_201_608);
        request.max_arity = 2;
        assert_eq!(preflight_arity_storage(&request, 4, 5_000), Ok(()));
        assert_eq!(
            preflight_arity_storage(&request, 5, 5_000),
            Err(UNRANKED_STORAGE)
        );
        request.precision = PrecisionProfile::Fp32;
        assert_eq!(preflight_arity_storage(&request, 5, 5_000), Ok(()));
        request.precision = PrecisionProfile::Mixed;
        request.rank.top_k = 1;
        assert_eq!(preflight_arity_storage(&request, 5, 5_000), Ok(()));
    }

    #[test]
    fn arity_preflight_distinguishes_real_overflow_from_a_large_bound() {
        let n = 65_536;
        let order = (0..n).collect::<Vec<_>>();
        let build = |cap, top_k, features: &[u32]| {
            let mut request = extreme_request(cap);
            request.n_features = n;
            request.rank.top_k = top_k;
            request.rank.primary_metric = GAFIME_METRIC_PEARSON;
            build_continuous_plan_for_feature_orders(request, &order, features, true)
        };
        let cap = 1 << 33;
        assert!(triangle(u64::from(n)) * u128::from(cap) > u128::from(u64::MAX));
        assert_eq!(build(cap, 0, &order).unwrap_err(), UNRANKED_STORAGE);
        for rank in [0, 1] {
            assert_eq!(
                build(u64::MAX, rank, &order).unwrap_err(),
                DESCRIPTOR_OVERFLOW
            );
        }
        // A loose upper bound must not refuse small fully enumerable orders.
        let plan = build(u64::MAX, 0, &order[..4]).unwrap();
        assert_eq!(plan.logical_descriptor_words(), u64::from(n) + 28);
        let mut bad = order.clone();
        bad[n as usize - 1] = n;
        assert_eq!(
            build(u64::MAX, 0, &bad).unwrap_err(),
            OrchestratorError::InvalidPlan(
                "continuous feature order references an unknown feature"
            )
        );
        let mut request = extreme_request(u64::from(n));
        let size = n as usize;
        assert_eq!(
            preflight_arity_storage(&request, size, size),
            Err(UNRANKED_STORAGE)
        );
        request.rank.top_k = 1;
        assert_eq!(preflight_arity_storage(&request, size, size), Ok(()));
    }

    #[test]
    fn extreme_arity_keeps_each_feature_order_and_validates_before_stopping() {
        let build = |cap, unary: &[u32], higher: &[u32]| {
            build_continuous_plan_for_feature_orders(extreme_request(cap), unary, higher, true)
        };
        let plan = build(2, &[], &[5, 1, 7]).unwrap();
        plan.validate().unwrap();
        assert_eq!(plan.combo_indices(), &[5, 1, 5, 7, 5, 1, 7]);
        assert_eq!(plan.max_arity(), 3);
        assert_eq!(build(2, &[7], &[]).unwrap().combo_indices(), &[7]);
        assert_eq!(
            build(0, &[7], &[5, 1, 7]).unwrap_err(),
            OrchestratorError::InvalidPlan("continuous plan generated no chunks")
        );
        assert_eq!(
            build(0, &[7], &[5, u32::MAX]).unwrap_err(),
            OrchestratorError::InvalidPlan(
                "continuous feature order references an unknown feature"
            )
        );
    }

    #[test]
    fn retained_prefixes_follow_lexicographic_rows_including_the_first_carry() {
        // Exhaust every legal cap for small families, crossing the point
        // where the varying last position first reaches the end of the pool.
        let ordered = [4, 0, 6, 3, 2, 1, 5];
        for width in 1..=ordered.len() {
            let pool = &ordered[..width];
            for k in 1..=width {
                let mut expected = Vec::new();
                let rows =
                    generate_combinations_from_features_limited(pool, k, u64::MAX, &mut expected);
                for count in 1..=rows {
                    let chunks = [GafimeArityChunk {
                        arity: k as u32,
                        combo_count: count,
                        ..Default::default()
                    }];
                    let source = CombinationDescriptorSource::for_chunks(pool, pool, &chunks);
                    let words = &expected[..count as usize * k];
                    assert_eq!(source.materialize(&chunks), words);
                    assert_eq!(
                        source.retained_word_count(),
                        words
                            .iter()
                            .collect::<std::collections::BTreeSet<_>>()
                            .len()
                    );
                    assert!(source
                        .features_for_arity(if k == 1 { 2 } else { 1 })
                        .is_empty());
                }
            }
        }
    }

    #[test]
    fn shared_orders_keep_their_own_family_bounds() {
        for (unary, higher) in [(&[8, 7, 3][..], &[8, 7][..]), (&[8, 7][..], &[8, 7, 3][..])] {
            let source = CombinationDescriptorSource::new(unary, higher);
            assert_eq!(source.retained_word_count(), 3);
            assert_eq!(source.features_for_arity(1), unary);
            assert_eq!(source.features_for_arity(2), higher);
        }
    }

    #[test]
    fn generated_caps_share_only_matching_ids_and_still_validate_unused_suffixes() {
        let mut request = extreme_request(512);
        request.n_features = 4_096;
        request.max_arity = 64;
        request.rank.top_k = 8;
        request.rank.primary_metric = GAFIME_METRIC_PEARSON;
        let unary: Vec<_> = (0..request.n_features).collect();
        let build = |order: &[u32]| {
            build_continuous_plan_for_feature_orders(request.clone(), &unary, order, true)
        };
        let mut higher = unary.clone();
        // The first 512 selected unary IDs still match, including the last.
        higher.swap(512, 3_999);
        let plan = build(&higher).unwrap();
        assert!(plan.uses_generated_descriptors());
        assert_eq!(plan.retained_descriptor_metadata_words(), 575);
        let detached = plan.descriptor_batch_source().unwrap();
        drop(plan);
        higher.swap(511, 3_998);
        let separate = build(&higher).unwrap();
        assert_eq!(separate.retained_descriptor_metadata_words(), 512 + 575);
        assert_eq!(separate.materialized_descriptor_words(), 0);
        higher[4_095] = higher[0];
        assert_eq!(
            build(&higher).unwrap_err(),
            OrchestratorError::InvalidPlan("continuous feature order contains a duplicate feature")
        );
        higher[4_095] = 4_096;
        assert_eq!(
            build(&higher).unwrap_err(),
            OrchestratorError::InvalidPlan(
                "continuous feature order references an unknown feature"
            )
        );
        drop(higher);
        let mut batches = detached.descriptor_batches(512).unwrap();
        assert_eq!(batches.next().unwrap().combo_indices(), &unary[..512]);
        // The second 256-pair batch ends at higher[512] from the first plan.
        let second = batches.nth(1).unwrap();
        assert_eq!(&second.combo_indices()[510..], &[0, 3_999]);
    }

    #[test]
    fn one_row_per_arity_still_validates_the_last_generated_chunk() {
        let mut request = extreme_request(1);
        request.rank.top_k = 1;
        request.rank.primary_metric = GAFIME_METRIC_PEARSON;
        let order = (0..1_500).collect::<Vec<_>>();
        let mut plan =
            build_continuous_plan_for_feature_orders(request, &order, &order, true).unwrap();
        assert!(plan.uses_generated_descriptors());
        assert_eq!(plan.planned_row_count(), 1_500);
        assert_eq!(plan.logical_descriptor_words(), 1_125_750);
        plan.validate().unwrap();
        let mut batches = plan.descriptor_batches(order.len()).unwrap();
        for arity in 1..=order.len() {
            let batch = batches.next().unwrap();
            assert_eq!(batch.logical_row_offset(), arity as u64 - 1);
            assert_eq!(batch.combo_indices(), &order[..arity]);
        }
        assert!(batches.next().is_none());
        assert_eq!(batches.positions.capacity(), 0);
        let last = plan.chunks.last_mut().unwrap();
        last.combo_count = 2;
        last.descriptor_count = 2;
        assert_eq!(
            plan.validate().unwrap_err(),
            OrchestratorError::InvalidPlan("generated chunk exceeds its combination family")
        );
        assert_eq!(plan.materialized_descriptor_words(), 0);
    }

    #[test]
    fn generated_unaries_use_their_offset_and_single_row_batches_advance() {
        let mut request = extreme_request(1_200_000);
        request.max_arity = 2;
        request.rank.top_k = 1;
        request.rank.primary_metric = GAFIME_METRIC_PEARSON;
        let order = (0..2_000).rev().collect::<Vec<_>>();
        let plan =
            build_continuous_plan_for_feature_orders(request, &[5, 1, 7], &order, true).unwrap();
        assert!(plan.uses_generated_descriptors());
        let mut batches = plan.descriptor_batches(2).unwrap();
        drop(plan);
        for (offset, expected) in [
            (0, &[5, 1][..]),
            (2, &[7]),
            (3, &[1_999, 1_998]),
            (4, &[1_999, 1_997]),
        ] {
            let batch = batches.next().unwrap();
            assert_eq!(batch.logical_row_offset(), offset);
            assert_eq!(batch.combo_indices(), expected);
        }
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
    fn generated_screening_continues_once_after_rejection_draws() {
        // CPython Random(2**130 + 5): cap a 32,768-ID permutation at
        // 32, keep the first eight tied features and shuffle those IDs.
        let seed = [5, 0, 0, 0, 4];
        let order = ScreeningOrder::new(32_768, 32, 8, &seed);
        for _ in 0..2 {
            order.with_generated(|ids, selection| {
                assert!(selection.after_unary.is_some());
                assert_eq!(ids.len(), 32);
                assert_eq!(
                    &ids[..8],
                    &[12433, 10425, 28449, 15628, 22234, 22623, 27975, 27667]
                );
                let mut tied = ids.iter().map(|&id| (id, 0.0_f32)).collect::<Vec<_>>();
                assert_eq!(
                    selection.select(&mut tied),
                    [22623, 10425, 27975, 15628, 12433, 27667, 22234, 28449]
                );
            });
        }
    }

    #[test]
    fn generated_screening_matches_direct_and_cached_selection() {
        let seed = [5, 0, 0, 0, 4];
        for (width, cap, top) in [
            (0, 0, 0),
            (1, 2, 2),
            (9, 0, 8),
            (9, 1, 1),
            (9, 5, 4),
            (9, 9, 4),
            (9, u64::MAX, 4),
            (32_769, 16_380, 4),
            (32_769, 16_380, 5),
        ] {
            let new = || ScreeningOrder::new(width, cap, top, &seed);
            let direct = new();
            let expected = direct.unary_features();
            for order in [new(), new().for_generated_replay(), new().for_replay(3)] {
                for len in [expected.len(), expected.len().min(3)] {
                    order.with_generated(|ids, selection| {
                        assert_eq!(ids, expected.as_ref());
                        if let Some(cached) = &order.unary {
                            assert!(std::ptr::eq(ids, &**cached));
                        }
                        assert_eq!(
                            selection.after_unary.is_some(),
                            order.unary.is_none() && u64::from(width) > cap
                        );
                        let mut strengths = ids[..len]
                            .iter()
                            .map(|&id| {
                                let x = match id % 4 {
                                    0 => f64::NEG_INFINITY,
                                    1 => 1.0 + f64::EPSILON,
                                    _ => 1.0,
                                };
                                (id, x)
                            })
                            .collect::<Vec<_>>();
                        let mut control = strengths.clone();
                        assert_eq!(
                            selection.select(&mut strengths),
                            direct.select(&mut control)
                        );
                        assert_eq!(strengths, control);
                    });
                }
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
    fn screening_order_charges_only_rank_positions_for_a_supplied_pool() {
        // CPython Random((1 << 130) + 5) shuffles 32,769 IDs, then the actual
        // pool of even IDs. Both pools are shorter than the configured cap.
        let seed = [5, 0, 0, 0, 4];
        let mut after_unary = PythonRandom::from_seed_words(&seed);
        after_unary.shuffle(&mut (0..32_769u32).collect::<Vec<_>>());
        for (len, prefix) in [
            (16_384, [11606, 31694, 13882, 26950, 6474]),
            (16_385, [11606, 31698, 13882, 26950, 6474]),
        ] {
            let order = ScreeningOrder::new(32_769, 20_000, u32::MAX, &seed).for_replay(len);
            assert!(order.unary.is_none());
            assert_eq!(order.positions.len(), if len == 16_384 { len } else { 0 });

            let mut expected = (0..len as u32).map(|i| 2 * i).collect::<Vec<_>>();
            let mut tied = expected.iter().map(|&id| (id, 0)).collect::<Vec<_>>();
            after_unary.clone().shuffle(&mut expected);
            let selected = order.select(&mut tied);
            assert_eq!(&selected[..5], &prefix);
            assert_eq!(selected, expected);
        }
    }

    #[test]
    fn screening_order_charges_capped_unary_ids_and_rank_positions_together() {
        // The same CPython stream gives 16,380 sampled IDs plus four or
        // five positions. The wider original pool is temporary.
        let seed = [5, 0, 0, 0, 4];
        for top in [4, 5] {
            let order = ScreeningOrder::new(32_769, 16_380, top, &seed).for_generated_replay();
            assert_eq!(order.unary.is_some(), top == 4);
            assert_eq!(order.positions.len(), if top == 4 { 4 } else { 0 });
            let unary = order.unary_features();
            assert_eq!(unary.len(), 16_380);
            assert_eq!(unary[16_379], 19468);
            let mut tied = unary.iter().map(|&id| (id, 0)).collect::<Vec<_>>();
            let expected: &[u32] = if top == 4 {
                &[6964, 25565, 16130, 13526]
            } else {
                &[25356, 6964, 25565, 16130, 13526]
            };
            assert_eq!(order.select(&mut tied), expected);
            // A shorter shortlist restarts at the post-unary state. It must
            // neither truncate the longer shuffle nor change the next draw.
            assert_eq!(order.select(&mut tied[..3]), [16130, 13526, 6964]);
            assert_eq!(order.select(&mut tied), expected);
        }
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
