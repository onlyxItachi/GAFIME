//! Typed Core precision storage and profile contracts.
//!
//! The legacy v1 CPU ABI is `f32`-only.  This module is deliberately separate
//! from that compatibility surface: callers select one [`PrecisionProfile`]
//! once when they construct a resident matrix, after which the storage enum
//! makes an accidental `f64 -> f32 -> f64` round trip impossible for the
//! `fp64` lane.  Structural values (rows, columns, ranks, and candidate ids)
//! remain integers everywhere in this module.

use core::{ffi::c_void, marker::PhantomData, ops::Deref};
use std::{borrow::Cow, sync::OnceLock};

use gafime_orchestrator::{MatrixHandle, OrchestratorError, OrchestratorResult};
pub use gafime_types::PrecisionProfile;
use gafime_types::GAFIME_PRECISION_ABI_VERSION;

mod wide_layout;

/// Floating representation used by an individual numeric execution domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuDtype {
    F32,
    F64,
}

/// The four precision decisions which make up the public profile contract.
///
/// Keeping these fields together prevents the old independently configurable
/// storage/compute-policy surface from reappearing inside the CPU backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuPrecisionContract {
    pub ingest_and_storage: CpuDtype,
    pub pointwise_and_interaction: CpuDtype,
    pub reduction_and_statistics: CpuDtype,
    pub ranking_and_public_result: CpuDtype,
}

/// CPU-specific facts derived from the shared public profile enum.
pub trait PrecisionProfileExt {
    /// Return the complete four-domain contract for this profile.
    fn cpu_contract(self) -> CpuPrecisionContract;

    /// A stable profile component for artifact/cache/descriptor keys.
    fn profile_identity(self) -> u32;

    /// `true` when the lane owns `f32` resident columns and targets.
    fn uses_f32_storage(self) -> bool;
}

impl PrecisionProfileExt for PrecisionProfile {
    fn cpu_contract(self) -> CpuPrecisionContract {
        match self {
            PrecisionProfile::Fp32 => CpuPrecisionContract {
                ingest_and_storage: CpuDtype::F32,
                pointwise_and_interaction: CpuDtype::F32,
                reduction_and_statistics: CpuDtype::F32,
                ranking_and_public_result: CpuDtype::F32,
            },
            PrecisionProfile::Mixed => CpuPrecisionContract {
                ingest_and_storage: CpuDtype::F32,
                pointwise_and_interaction: CpuDtype::F32,
                reduction_and_statistics: CpuDtype::F64,
                ranking_and_public_result: CpuDtype::F64,
            },
            PrecisionProfile::Fp64 => CpuPrecisionContract {
                ingest_and_storage: CpuDtype::F64,
                pointwise_and_interaction: CpuDtype::F64,
                reduction_and_statistics: CpuDtype::F64,
                ranking_and_public_result: CpuDtype::F64,
            },
        }
    }

    fn profile_identity(self) -> u32 {
        self as u32
    }

    fn uses_f32_storage(self) -> bool {
        matches!(self, PrecisionProfile::Fp32 | PrecisionProfile::Mixed)
    }
}

/// Owned typed numeric values used by CPU precision-aware APIs.
#[derive(Clone, Debug, PartialEq)]
pub enum CpuPrecisionValues {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

/// One profile-typed public numerical result.  It is intentionally not
/// `Into<f64>`: widening an fp32 public result is a presentation choice for a
/// caller, not a hidden CPU execution step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpuPrecisionScalar {
    F32(f32),
    F64(f64),
}

impl CpuPrecisionScalar {
    pub fn dtype(self) -> CpuDtype {
        match self {
            Self::F32(_) => CpuDtype::F32,
            Self::F64(_) => CpuDtype::F64,
        }
    }

    pub fn f32(self) -> Option<f32> {
        match self {
            Self::F32(value) => Some(value),
            Self::F64(_) => None,
        }
    }

    pub fn f64(self) -> Option<f64> {
        match self {
            Self::F32(_) => None,
            Self::F64(value) => Some(value),
        }
    }
}

impl CpuPrecisionValues {
    pub fn dtype(&self) -> CpuDtype {
        match self {
            Self::F32(_) => CpuDtype::F32,
            Self::F64(_) => CpuDtype::F64,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(values) => Some(values),
            Self::F64(_) => None,
        }
    }

    pub fn as_f64(&self) -> Option<&[f64]> {
        match self {
            Self::F32(_) => None,
            Self::F64(values) => Some(values),
        }
    }

    pub fn as_f32_mut(&mut self) -> Option<&mut [f32]> {
        match self {
            Self::F32(values) => Some(values),
            Self::F64(_) => None,
        }
    }

    pub fn as_f64_mut(&mut self) -> Option<&mut [f64]> {
        match self {
            Self::F32(_) => None,
            Self::F64(values) => Some(values),
        }
    }
}

/// Borrowed typed values used to pass a resident matrix into specialized CPU
/// kernels without allocating or coercing it.
#[derive(Clone, Copy, Debug)]
pub enum CpuPrecisionSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> CpuPrecisionSlice<'a> {
    pub fn dtype(self) -> CpuDtype {
        match self {
            Self::F32(_) => CpuDtype::F32,
            Self::F64(_) => CpuDtype::F64,
        }
    }

    pub fn len(self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
        }
    }

    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    pub fn as_f32(self) -> Option<&'a [f32]> {
        match self {
            Self::F32(values) => Some(values),
            Self::F64(_) => None,
        }
    }

    pub fn as_f64(self) -> Option<&'a [f64]> {
        match self {
            Self::F32(_) => None,
            Self::F64(values) => Some(values),
        }
    }
}

/// Original row order, with ranks only when the caller also needed Spearman.
/// The selected template and occupied label count can differ for tied data.
#[derive(Debug)]
pub(crate) struct AdaptiveAxis<R> {
    pub(crate) template: u32,
    pub(crate) labels: Vec<u8>,
    pub(crate) occupied: usize,
    pub(crate) ranks: Vec<R>,
}

#[derive(Debug)]
pub(crate) enum AdaptiveTarget {
    F32(AdaptiveAxis<f32>),
    F64(AdaptiveAxis<f64>),
}

// Both facts have the lifetime of one immutable target generation. Exclusive
// replacement discards them together. Cloning a matrix never copies a warm
// order, and cache temperature is independent of matrix value identity.
#[derive(Debug, Default)]
struct TargetFacts<T> {
    range: OnceLock<(T, T)>,
    adaptive: OnceLock<AdaptiveTarget>,
}

impl<T: Default> Clone for TargetFacts<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T> PartialEq for TargetFacts<T> {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[derive(Clone, Debug, PartialEq)]
enum CpuMatrixStorage {
    F32 {
        columns: Vec<f32>,
        target: Vec<f32>,
        target_facts: TargetFacts<f32>,
        column_means: Vec<f32>,
        column_centered_abs_max: Vec<f32>,
        column_finite_ranges: Vec<[f32; 2]>,
        column_has_nonfinite: Vec<bool>,
        target_has_nonfinite: bool,
    },
    F64 {
        columns: Vec<f64>,
        target: Vec<f64>,
        target_facts: TargetFacts<f64>,
        column_means: Vec<f64>,
        column_centered_abs_max: Vec<f64>,
        column_finite_ranges: Vec<[f64; 2]>,
        column_has_nonfinite: Vec<bool>,
        target_has_nonfinite: bool,
    },
}

/// Exact properties of one column in the resident precision lane.
/// The endpoints exclude nonfinite values and express numeric ordering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuColumnFacts {
    pub finite_range: Option<[f64; 2]>,
    pub has_nonfinite: bool,
}

fn column_facts<T: Copy + Into<f64>>(
    ranges: &[[T; 2]],
    nonfinite: &[bool],
    col: usize,
) -> Option<CpuColumnFacts> {
    let &[lower, upper] = ranges.get(col)?;
    let lower = lower.into();
    let upper = upper.into();
    Some(CpuColumnFacts {
        finite_range: (lower <= upper).then_some([lower, upper]),
        has_nonfinite: *nonfinite.get(col)?,
    })
}

/// Resident Core matrix whose storage is fixed by a single public precision
/// profile.  It has no global dtype state and carries its profile identity with
/// the resident allocation so callers can include it in cache/artifact keys.
#[derive(Clone, Debug, PartialEq)]
pub struct CpuPrecisionMatrix {
    profile: PrecisionProfile,
    rows: u64,
    cols: u32,
    storage: CpuMatrixStorage,
}

/// Borrowed native handle for the ABI 1.1 precision path. The profile is
/// embedded in [`MatrixHandle`], so a compiled/resident artifact cannot borrow
/// the same Core allocation under a different profile identity.
pub struct CpuPrecisionMatrixHandle<'a> {
    handle: MatrixHandle,
    _owner: PhantomData<&'a CpuPrecisionMatrix>,
}

impl Deref for CpuPrecisionMatrixHandle<'_> {
    type Target = MatrixHandle;

    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

// Target admission needs one bit and never reports a position. Reduce
// finite tests without a data-dependent branch per element. Stop at the
// first failing chunk to bound extra reads on early rejection. No values
// are combined arithmetically, so signs, NaN payloads and sums are untouched.
pub(crate) fn contains_nonfinite<T: Copy>(target: &[T], finite: impl Fn(T) -> bool) -> bool {
    target
        .chunks(256)
        .any(|chunk| chunk.iter().fold(false, |bad, &value| bad | !finite(value)))
}

impl CpuPrecisionMatrix {
    /// Internal bridge for synchronous generated-source screening. Both slices
    /// must use the same scalar type, with exactly rows * cols row-major values
    /// and rows target values. The owning constructors' shape, conversion and
    /// precision checks apply. No pointer into either slice escapes this call.
    #[doc(hidden)]
    pub fn copy_row_major(
        profile: PrecisionProfile,
        rows: u64,
        cols: u32,
        features: CpuPrecisionSlice<'_>,
        target: CpuPrecisionSlice<'_>,
    ) -> OrchestratorResult<Self> {
        match (features, target) {
            (CpuPrecisionSlice::F32(x), CpuPrecisionSlice::F32(y)) => {
                Self::build_f32_rows(profile, rows, cols, Cow::Borrowed(x), Cow::Borrowed(y))
            }
            (CpuPrecisionSlice::F64(x), CpuPrecisionSlice::F64(y)) => {
                Self::build_f64_rows(profile, rows, cols, Cow::Borrowed(x), Cow::Borrowed(y))
            }
            _ => Err(OrchestratorError::InvalidPlan(
                "CPU row-major features and target have different storage types",
            )),
        }
    }

    /// Construct an `fp32` or `mixed` matrix from native `f32` input.
    ///
    /// `fp64` rejects this constructor to make the no-intermediate-fp32
    /// guarantee explicit at the CPU boundary.
    pub fn from_row_major_f32(
        profile: PrecisionProfile,
        rows: u64,
        cols: u32,
        features: Vec<f32>,
        target: Vec<f32>,
    ) -> OrchestratorResult<Self> {
        Self::build_f32_rows(
            profile,
            rows,
            cols,
            Cow::Owned(features),
            Cow::Owned(target),
        )
    }

    fn build_f32_rows(
        profile: PrecisionProfile,
        rows: u64,
        cols: u32,
        features: Cow<'_, [f32]>,
        target: Cow<'_, [f32]>,
    ) -> OrchestratorResult<Self> {
        if !profile.uses_f32_storage() {
            return Err(OrchestratorError::InvalidPlan(
                "fp64 CPU matrix requires f64 input; f32 input would lose precision",
            ));
        }
        let (rows_usize, cols_usize) = validate_shape(rows, cols, features.len(), target.len())?;
        // One column is already in resident order. Move a compact owner or
        // copy the borrowed column exactly once. Do not retain spare capacity.
        let adopt =
            cols_usize == 1 && !matches!(&features, Cow::Owned(x) if x.capacity() != rows_usize);
        let layout = match profile {
            PrecisionProfile::Fp32 if adopt => projected_fp32(rows_usize, features.into_owned()),
            PrecisionProfile::Mixed if adopt => projected_mixed(rows_usize, features.into_owned()),
            PrecisionProfile::Fp32 => transpose_f32_fp32(rows_usize, cols_usize, &features),
            PrecisionProfile::Mixed => transpose_f32_mixed(rows_usize, cols_usize, &features),
            PrecisionProfile::Fp64 => unreachable!("fp64 was rejected before storage construction"),
        };
        Ok(Self::from_f32_layout(
            profile,
            rows,
            cols,
            layout,
            target.into_owned(),
        ))
    }

    fn from_f32_layout(
        profile: PrecisionProfile,
        rows: u64,
        cols: u32,
        layout: TransposedColumns<f32>,
        target: Vec<f32>,
    ) -> Self {
        let TransposedColumns {
            columns,
            means: column_means,
            centered_abs_max: column_centered_abs_max,
            has_nonfinite: column_has_nonfinite,
            finite_ranges: column_finite_ranges,
        } = layout;
        let target_has_nonfinite = contains_nonfinite(&target, f32::is_finite);
        Self {
            profile,
            rows,
            cols,
            storage: CpuMatrixStorage::F32 {
                columns,
                target,
                target_facts: TargetFacts::default(),
                column_means,
                column_centered_abs_max,
                column_finite_ranges,
                column_has_nonfinite,
                target_has_nonfinite,
            },
        }
    }

    /// Construct a precision matrix from native `f64` input.
    ///
    /// For the intentionally f32-storage profiles this performs the one allowed
    /// ingest conversion.  `fp64` transposes and owns the original binary64
    /// values directly and never materializes an f32 staging buffer.
    pub fn from_row_major_f64(
        profile: PrecisionProfile,
        rows: u64,
        cols: u32,
        features: Vec<f64>,
        target: Vec<f64>,
    ) -> OrchestratorResult<Self> {
        Self::build_f64_rows(
            profile,
            rows,
            cols,
            Cow::Owned(features),
            Cow::Owned(target),
        )
    }

    fn build_f64_rows(
        profile: PrecisionProfile,
        rows: u64,
        cols: u32,
        features: Cow<'_, [f64]>,
        target: Cow<'_, [f64]>,
    ) -> OrchestratorResult<Self> {
        let (rows_usize, cols_usize) = validate_shape(rows, cols, features.len(), target.len())?;
        if profile.uses_f32_storage() {
            // Preserve the owned conversion's opportunity to reuse its allocation.
            let narrow = |values: Cow<'_, [f64]>| match values {
                Cow::Owned(v) => v.into_iter().map(|x| x as f32).collect(),
                Cow::Borrowed(v) => v.iter().map(|&x| x as f32).collect(),
            };
            let features = narrow(features);
            let target = narrow(target);
            return Self::from_row_major_f32(profile, rows, cols, features, target);
        }
        let layout = if cols_usize == 1
            && !matches!(&features, Cow::Owned(x) if x.capacity() != rows_usize)
        {
            projected_fp64(rows_usize, features.into_owned())
        } else {
            wide_layout::transpose_wide(rows_usize, cols_usize, &features)
                .unwrap_or_else(|| transpose_f64(rows_usize, cols_usize, &features))
        };
        Ok(Self::from_f64_layout(
            rows,
            cols,
            layout,
            target.into_owned(),
        ))
    }

    fn from_f64_layout(
        rows: u64,
        cols: u32,
        layout: TransposedColumns<f64>,
        target: Vec<f64>,
    ) -> Self {
        let TransposedColumns {
            columns,
            means: column_means,
            centered_abs_max: column_centered_abs_max,
            has_nonfinite: column_has_nonfinite,
            finite_ranges: column_finite_ranges,
        } = layout;
        let target_has_nonfinite = contains_nonfinite(&target, f64::is_finite);
        Self {
            profile: PrecisionProfile::Fp64,
            rows,
            cols,
            storage: CpuMatrixStorage::F64 {
                columns,
                target,
                target_facts: TargetFacts::default(),
                column_means,
                column_centered_abs_max,
                column_finite_ranges,
                column_has_nonfinite,
                target_has_nonfinite,
            },
        }
    }

    // Only pass through a matrix that could have come from a fresh
    // projection. A previous projection can retain unused feature space
    // for rejected declarations. Warm target facts can change the scratch
    // plan. Neither should be inherited by an identity projection.
    pub(crate) fn can_reuse_projection(&self) -> bool {
        fn compact_and_cold<T>(columns: &Vec<T>, facts: &TargetFacts<T>) -> bool {
            columns.capacity() == columns.len()
                && facts.range.get().is_none()
                && facts.adaptive.get().is_none()
        }
        match &self.storage {
            CpuMatrixStorage::F32 {
                columns,
                target_facts,
                ..
            } => compact_and_cold(columns, target_facts),
            CpuMatrixStorage::F64 {
                columns,
                target_facts,
                ..
            } => compact_and_cold(columns, target_facts),
        }
    }

    /// Adopt a compact, column-major projection and its target without
    /// converting either buffer. The projection has already been quantized.
    pub(crate) fn from_projected_columns(
        profile: PrecisionProfile,
        rows: u64,
        cols: u32,
        features: CpuPrecisionValues,
        target: CpuPrecisionValues,
    ) -> OrchestratorResult<Self> {
        let (height, _) = validate_shape(rows, cols, features.len(), target.len())?;
        match (profile, features, target) {
            (PrecisionProfile::Fp32, CpuPrecisionValues::F32(x), CpuPrecisionValues::F32(y)) => {
                let layout = projected_fp32(height, x);
                Ok(Self::from_f32_layout(profile, rows, cols, layout, y))
            }
            (PrecisionProfile::Mixed, CpuPrecisionValues::F32(x), CpuPrecisionValues::F32(y)) => {
                let layout = projected_mixed(height, x);
                Ok(Self::from_f32_layout(profile, rows, cols, layout, y))
            }
            (PrecisionProfile::Fp64, CpuPrecisionValues::F64(x), CpuPrecisionValues::F64(y)) => {
                let layout = projected_fp64(height, x);
                Ok(Self::from_f64_layout(rows, cols, layout, y))
            }
            _ => Err(OrchestratorError::InvalidPlan(
                "projected features and target must match the CPU storage precision",
            )),
        }
    }

    pub fn profile(&self) -> PrecisionProfile {
        self.profile
    }

    pub fn handle(&self) -> CpuPrecisionMatrixHandle<'_> {
        // SAFETY: the guard borrows `self`, so the pointer cannot outlive the
        // CPU allocation. Shape and profile come from that same allocation.
        let handle = unsafe {
            MatrixHandle::native_with_precision(
                gafime_types::GAFIME_BACKEND_CPU,
                self.profile,
                self as *const Self as *mut c_void,
                self.rows,
                self.cols,
            )
        };
        CpuPrecisionMatrixHandle {
            handle,
            _owner: PhantomData,
        }
    }

    /// # Safety
    ///
    /// A non-null handle advertising ABI 1.1 must have been created by
    /// [`Self::handle`], and the owning precision matrix must remain alive for
    /// the returned borrow. Handles from other ABI generations are accepted as
    /// inputs only so they can be rejected before their pointer is cast.
    pub unsafe fn from_handle(handle: &MatrixHandle) -> OrchestratorResult<&Self> {
        let pointer = Self::checked_handle_ptr(handle)?;
        // SAFETY: checked_handle_ptr rejected null and non-ABI-1.1 handles. The
        // caller upholds the concrete CpuPrecisionMatrix ownership/lifetime
        // invariant documented above.
        let matrix = unsafe { &*pointer };
        if matrix.rows != handle.rows()
            || matrix.cols != handle.cols()
            || matrix.profile != handle.precision()
        {
            return Err(OrchestratorError::InvalidPlan(
                "CPU precision matrix handle identity mismatch",
            ));
        }
        Ok(matrix)
    }

    fn checked_handle_ptr(handle: &MatrixHandle) -> OrchestratorResult<*const Self> {
        // Keep host-only handles on their existing null rejection while making
        // cross-trait legacy handles fail before their pointer can be cast.
        if handle.raw().is_null() {
            return Err(OrchestratorError::InvalidPlan(
                "CPU precision matrix handle has null pointer",
            ));
        }
        if handle.native_abi_version() != Some(GAFIME_PRECISION_ABI_VERSION) {
            return Err(OrchestratorError::InvalidPlan(
                "precision CPU operation requires an ABI 1.1 matrix handle",
            ));
        }
        Ok(handle.raw().cast::<Self>().cast_const())
    }

    pub fn profile_identity(&self) -> u32 {
        self.profile.profile_identity()
    }

    pub fn contract(&self) -> CpuPrecisionContract {
        self.profile.cpu_contract()
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn cols(&self) -> u32 {
        self.cols
    }

    pub fn storage_dtype(&self) -> CpuDtype {
        match self.storage {
            CpuMatrixStorage::F32 { .. } => CpuDtype::F32,
            CpuMatrixStorage::F64 { .. } => CpuDtype::F64,
        }
    }

    /// Transfer the target when replacing all feature columns during projection.
    pub(crate) fn into_target(self) -> CpuPrecisionValues {
        match self.storage {
            CpuMatrixStorage::F32 { target, .. } => CpuPrecisionValues::F32(target),
            CpuMatrixStorage::F64 { target, .. } => CpuPrecisionValues::F64(target),
        }
    }

    pub fn target(&self) -> CpuPrecisionSlice<'_> {
        match &self.storage {
            CpuMatrixStorage::F32 { target, .. } => CpuPrecisionSlice::F32(target),
            CpuMatrixStorage::F64 { target, .. } => CpuPrecisionSlice::F64(target),
        }
    }

    pub fn column(&self, col: usize) -> CpuPrecisionSlice<'_> {
        let rows = self.rows as usize;
        let start = col * rows;
        match &self.storage {
            CpuMatrixStorage::F32 { columns, .. } => {
                CpuPrecisionSlice::F32(&columns[start..start + rows])
            }
            CpuMatrixStorage::F64 { columns, .. } => {
                CpuPrecisionSlice::F64(&columns[start..start + rows])
            }
        }
    }

    pub fn column_f32(&self, col: usize) -> Option<&[f32]> {
        let rows = self.rows as usize;
        let start = col.checked_mul(rows)?;
        match &self.storage {
            CpuMatrixStorage::F32 { columns, .. } => columns.get(start..start + rows),
            CpuMatrixStorage::F64 { .. } => None,
        }
    }

    pub fn column_f64(&self, col: usize) -> Option<&[f64]> {
        let rows = self.rows as usize;
        let start = col.checked_mul(rows)?;
        match &self.storage {
            CpuMatrixStorage::F32 { .. } => None,
            CpuMatrixStorage::F64 { columns, .. } => columns.get(start..start + rows),
        }
    }

    pub fn target_f32(&self) -> Option<&[f32]> {
        match &self.storage {
            CpuMatrixStorage::F32 { target, .. } => Some(target),
            CpuMatrixStorage::F64 { .. } => None,
        }
    }

    pub fn target_f64(&self) -> Option<&[f64]> {
        match &self.storage {
            CpuMatrixStorage::F32 { .. } => None,
            CpuMatrixStorage::F64 { target, .. } => Some(target),
        }
    }

    pub fn column_mean_f32(&self, col: usize) -> Option<f32> {
        match &self.storage {
            CpuMatrixStorage::F32 { column_means, .. } => column_means.get(col).copied(),
            CpuMatrixStorage::F64 { .. } => None,
        }
    }

    pub fn column_mean_f64(&self, col: usize) -> Option<f64> {
        match &self.storage {
            CpuMatrixStorage::F32 { .. } => None,
            CpuMatrixStorage::F64 { column_means, .. } => column_means.get(col).copied(),
        }
    }

    pub fn column_centered_abs_max_f32(&self, col: usize) -> Option<f32> {
        match &self.storage {
            CpuMatrixStorage::F32 {
                column_centered_abs_max,
                ..
            } => column_centered_abs_max.get(col).copied(),
            CpuMatrixStorage::F64 { .. } => None,
        }
    }

    pub fn column_centered_abs_max_f64(&self, col: usize) -> Option<f64> {
        match &self.storage {
            CpuMatrixStorage::F32 { .. } => None,
            CpuMatrixStorage::F64 {
                column_centered_abs_max,
                ..
            } => column_centered_abs_max.get(col).copied(),
        }
    }

    /// Returns stored facts without walking the column again. Values already
    /// quantized to f32 are widened exactly when a caller reads the endpoints.
    pub fn column_facts(&self, col: usize) -> Option<CpuColumnFacts> {
        match &self.storage {
            CpuMatrixStorage::F32 {
                column_finite_ranges,
                column_has_nonfinite,
                ..
            } => column_facts(column_finite_ranges, column_has_nonfinite, col),
            CpuMatrixStorage::F64 {
                column_finite_ranges,
                column_has_nonfinite,
                ..
            } => column_facts(column_finite_ranges, column_has_nonfinite, col),
        }
    }

    pub fn column_has_nonfinite(&self, col: usize) -> bool {
        match &self.storage {
            CpuMatrixStorage::F32 {
                column_has_nonfinite,
                ..
            }
            | CpuMatrixStorage::F64 {
                column_has_nonfinite,
                ..
            } => column_has_nonfinite.get(col).copied().unwrap_or(true),
        }
    }

    pub fn target_has_nonfinite(&self) -> bool {
        match &self.storage {
            CpuMatrixStorage::F32 {
                target_has_nonfinite,
                ..
            }
            | CpuMatrixStorage::F64 {
                target_has_nonfinite,
                ..
            } => *target_has_nonfinite,
        }
    }

    pub(crate) fn adaptive_target(&self) -> &OnceLock<AdaptiveTarget> {
        match &self.storage {
            CpuMatrixStorage::F32 { target_facts, .. } => &target_facts.adaptive,
            CpuMatrixStorage::F64 { target_facts, .. } => &target_facts.adaptive,
        }
    }

    pub(crate) fn finite_unary_ranges_f64(&self, col: usize) -> Option<[(f64, f64); 2]> {
        let CpuMatrixStorage::F64 {
            column_finite_ranges,
            column_has_nonfinite,
            target,
            target_facts,
            target_has_nonfinite: false,
            ..
        } = &self.storage
        else {
            return None;
        };
        if *column_has_nonfinite.get(col)? {
            return None;
        }
        let [lo, hi] = column_finite_ranges[col];
        let bounds = *target_facts.range.get_or_init(|| {
            target
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &v| {
                    (min.min(v), max.max(v))
                })
        });
        Some([(lo, hi), bounds])
    }

    pub(crate) fn finite_unary_ranges_f32(&self, col: usize) -> Option<[(f32, f32); 2]> {
        let CpuMatrixStorage::F32 {
            column_finite_ranges,
            column_has_nonfinite,
            target,
            target_facts,
            target_has_nonfinite: false,
            ..
        } = &self.storage
        else {
            return None;
        };
        if *column_has_nonfinite.get(col)? {
            return None;
        }
        let [lo, hi] = column_finite_ranges[col];
        let bounds = *target_facts.range.get_or_init(|| {
            target
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), &v| {
                    (min.min(v), max.max(v))
                })
        });
        Some([(lo, hi), bounds])
    }

    /// Replace a resident f32 target.  The operation is intentionally typed so
    /// an fp64 target update cannot pass through a f32 pointer by accident.
    pub fn replace_target_f32(&mut self, target: Vec<f32>) -> OrchestratorResult<()> {
        self.replace_target_f32_checked(target, false)
    }

    pub(crate) fn replace_target_f32_checked(
        &mut self,
        target: Vec<f32>,
        require_finite: bool,
    ) -> OrchestratorResult<()> {
        if target.len() != self.rows as usize {
            return Err(OrchestratorError::InvalidPlan(
                "CPU precision target update has invalid length",
            ));
        }
        match &mut self.storage {
            CpuMatrixStorage::F32 {
                target: current,
                target_facts,
                target_has_nonfinite,
                ..
            } => {
                let nonfinite = contains_nonfinite(&target, f32::is_finite);
                if require_finite && nonfinite {
                    return Err(OrchestratorError::InvalidPlan(
                        "recipe scoring requires a finite target",
                    ));
                }
                *target_facts = TargetFacts::default();
                *target_has_nonfinite = nonfinite;
                *current = target;
                Ok(())
            }
            CpuMatrixStorage::F64 { .. } => Err(OrchestratorError::InvalidPlan(
                "fp64 CPU matrix requires an f64 target update",
            )),
        }
    }

    /// Replace a resident f64 target.  `fp64` stores it unchanged; the f32
    /// lanes use the explicit ingest-compatible narrowing conversion.
    pub fn replace_target_f64(&mut self, target: Vec<f64>) -> OrchestratorResult<()> {
        self.replace_target_f64_checked(target, false)
    }

    pub(crate) fn replace_target_f64_checked(
        &mut self,
        target: Vec<f64>,
        require_finite: bool,
    ) -> OrchestratorResult<()> {
        if target.len() != self.rows as usize {
            return Err(OrchestratorError::InvalidPlan(
                "CPU precision target update has invalid length",
            ));
        }
        match &mut self.storage {
            CpuMatrixStorage::F32 { .. } if require_finite => Err(OrchestratorError::InvalidPlan(
                "f32 CPU matrix requires an f32 target update",
            )),
            CpuMatrixStorage::F32 { .. } => {
                self.replace_target_f32(target.into_iter().map(|value| value as f32).collect())
            }
            CpuMatrixStorage::F64 {
                target: current,
                target_facts,
                target_has_nonfinite,
                ..
            } => {
                let nonfinite = contains_nonfinite(&target, f64::is_finite);
                if require_finite && nonfinite {
                    return Err(OrchestratorError::InvalidPlan(
                        "recipe scoring requires a finite target",
                    ));
                }
                *target_facts = TargetFacts::default();
                *target_has_nonfinite = nonfinite;
                *current = target;
                Ok(())
            }
        }
    }
}

fn validate_shape(
    rows: u64,
    cols: u32,
    feature_len: usize,
    target_len: usize,
) -> OrchestratorResult<(usize, usize)> {
    if rows == 0 || cols == 0 {
        return Err(OrchestratorError::InvalidPlan(
            "CPU precision matrix requires non-empty shape",
        ));
    }
    let rows_usize = usize::try_from(rows).map_err(|_| {
        OrchestratorError::InvalidPlan("CPU precision matrix rows exceed host address space")
    })?;
    let cols_usize = usize::try_from(cols).map_err(|_| {
        OrchestratorError::InvalidPlan("CPU precision matrix columns exceed host address space")
    })?;
    let expected_features =
        rows_usize
            .checked_mul(cols_usize)
            .ok_or(OrchestratorError::InvalidPlan(
                "CPU precision matrix shape exceeds host address space",
            ))?;
    if feature_len != expected_features {
        return Err(OrchestratorError::InvalidPlan(
            "CPU precision matrix feature buffer has invalid length",
        ));
    }
    if target_len != rows_usize {
        return Err(OrchestratorError::InvalidPlan(
            "CPU precision matrix target buffer has invalid length",
        ));
    }
    Ok((rows_usize, cols_usize))
}

struct TransposedColumns<T> {
    columns: Vec<T>,
    means: Vec<T>,
    centered_abs_max: Vec<T>,
    has_nonfinite: Vec<bool>,
    finite_ranges: Vec<[T; 2]>,
}

// Scan each resident column in row order, matching the reduction and
// storage widths of the transposing constructors. Only the summaries
// allocate. A nonfinite input participates in the sum but not the range.
macro_rules! projected_layout {
    ($name:ident, $value:ty, $reduce:ty) => {
        fn $name(rows: usize, columns: Vec<$value>) -> TransposedColumns<$value> {
            let cols = columns.len() / rows;
            let mut means = Vec::with_capacity(cols);
            let mut centered_abs_max = Vec::with_capacity(cols);
            let mut has_nonfinite = Vec::with_capacity(cols);
            let mut finite_ranges = Vec::with_capacity(cols);
            for column in columns.chunks_exact(rows) {
                let mut sum: $reduce = 0.0;
                let mut lower = <$value>::INFINITY;
                let mut upper = <$value>::NEG_INFINITY;
                let mut nonfinite = false;
                for &value in column {
                    sum += value as $reduce;
                    if value.is_finite() {
                        lower = lower.min(value);
                        upper = upper.max(value);
                    } else {
                        nonfinite = true;
                    }
                }
                let mean = (sum / rows as $reduce) as $value;
                means.push(mean);
                has_nonfinite.push(nonfinite);
                finite_ranges.push([lower, upper]);
                centered_abs_max.push(if nonfinite {
                    <$value>::INFINITY
                } else {
                    (lower - mean).abs().max((upper - mean).abs())
                });
            }
            TransposedColumns {
                columns,
                means,
                centered_abs_max,
                has_nonfinite,
                finite_ranges,
            }
        }
    };
}

projected_layout!(projected_fp32, f32, f32);
projected_layout!(projected_mixed, f32, f64);
projected_layout!(projected_fp64, f64, f64);

fn transpose_f32_fp32(rows: usize, cols: usize, features: &[f32]) -> TransposedColumns<f32> {
    let mut columns = vec![0.0f32; rows * cols];
    let mut means = vec![0.0f32; cols];
    let mut finite_ranges = vec![[f32::INFINITY, f32::NEG_INFINITY]; cols];
    let mut has_nonfinite = vec![false; cols];
    for row in 0..rows {
        for col in 0..cols {
            let value = features[row * cols + col];
            columns[col * rows + row] = value;
            means[col] += value;
            has_nonfinite[col] |= !value.is_finite();
            if value.is_finite() {
                let [lower, upper] = &mut finite_ranges[col];
                *lower = lower.min(value);
                *upper = upper.max(value);
            }
        }
    }
    for mean in &mut means {
        *mean /= rows as f32;
    }
    let centered_abs_max = (0..cols)
        .map(|col| {
            if has_nonfinite[col] {
                f32::INFINITY
            } else {
                (finite_ranges[col][0] - means[col])
                    .abs()
                    .max((finite_ranges[col][1] - means[col]).abs())
            }
        })
        .collect();
    TransposedColumns {
        columns,
        means,
        centered_abs_max,
        has_nonfinite,
        finite_ranges,
    }
}

fn transpose_f32_mixed(rows: usize, cols: usize, features: &[f32]) -> TransposedColumns<f32> {
    let mut columns = vec![0.0f32; rows * cols];
    let mut sums = vec![0.0f64; cols];
    let mut finite_ranges = vec![[f32::INFINITY, f32::NEG_INFINITY]; cols];
    let mut has_nonfinite = vec![false; cols];
    for row in 0..rows {
        for col in 0..cols {
            let value = features[row * cols + col];
            columns[col * rows + row] = value;
            sums[col] += value as f64;
            has_nonfinite[col] |= !value.is_finite();
            if value.is_finite() {
                let [lower, upper] = &mut finite_ranges[col];
                *lower = lower.min(value);
                *upper = upper.max(value);
            }
        }
    }
    let means: Vec<f32> = sums
        .into_iter()
        .map(|sum| (sum / rows as f64) as f32)
        .collect();
    let centered_abs_max = (0..cols)
        .map(|col| {
            if has_nonfinite[col] {
                f32::INFINITY
            } else {
                (finite_ranges[col][0] - means[col])
                    .abs()
                    .max((finite_ranges[col][1] - means[col]).abs())
            }
        })
        .collect();
    TransposedColumns {
        columns,
        means,
        centered_abs_max,
        has_nonfinite,
        finite_ranges,
    }
}

fn transpose_f64(rows: usize, cols: usize, features: &[f64]) -> TransposedColumns<f64> {
    let mut columns = vec![0.0f64; rows * cols];
    let mut means = vec![0.0f64; cols];
    let mut finite_ranges = vec![[f64::INFINITY, f64::NEG_INFINITY]; cols];
    let mut has_nonfinite = vec![false; cols];
    for row in 0..rows {
        for col in 0..cols {
            let value = features[row * cols + col];
            columns[col * rows + row] = value;
            means[col] += value;
            has_nonfinite[col] |= !value.is_finite();
            if value.is_finite() {
                let [lower, upper] = &mut finite_ranges[col];
                *lower = lower.min(value);
                *upper = upper.max(value);
            }
        }
    }
    for mean in &mut means {
        *mean /= rows as f64;
    }
    let centered_abs_max = (0..cols)
        .map(|col| {
            if has_nonfinite[col] {
                f64::INFINITY
            } else {
                (finite_ranges[col][0] - means[col])
                    .abs()
                    .max((finite_ranges[col][1] - means[col]).abs())
            }
        })
        .collect();
    TransposedColumns {
        columns,
        means,
        centered_abs_max,
        has_nonfinite,
        finite_ranges,
    }
}

#[cfg(test)]
mod compile_layout_probe;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::CpuMatrix;

    #[test]
    fn profile_contracts_are_closed_and_cover_all_four_domains() {
        assert_eq!(
            PrecisionProfile::Fp32.cpu_contract(),
            CpuPrecisionContract {
                ingest_and_storage: CpuDtype::F32,
                pointwise_and_interaction: CpuDtype::F32,
                reduction_and_statistics: CpuDtype::F32,
                ranking_and_public_result: CpuDtype::F32,
            }
        );
        assert_eq!(
            PrecisionProfile::Mixed.cpu_contract(),
            CpuPrecisionContract {
                ingest_and_storage: CpuDtype::F32,
                pointwise_and_interaction: CpuDtype::F32,
                reduction_and_statistics: CpuDtype::F64,
                ranking_and_public_result: CpuDtype::F64,
            }
        );
        assert_eq!(
            PrecisionProfile::Fp64.cpu_contract(),
            CpuPrecisionContract {
                ingest_and_storage: CpuDtype::F64,
                pointwise_and_interaction: CpuDtype::F64,
                reduction_and_statistics: CpuDtype::F64,
                ranking_and_public_result: CpuDtype::F64,
            }
        );
    }

    #[test]
    fn fp64_matrix_preserves_adjacent_binary64_values_without_f32_staging() {
        let base = 1.0f64;
        let next = f64::from_bits(base.to_bits() + 1);
        assert_eq!(
            base as f32, next as f32,
            "oracle input must collapse in fp32"
        );

        let matrix = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            2,
            1,
            vec![base, next],
            vec![0.0, 1.0],
        )
        .unwrap();
        let column = matrix.column_f64(0).unwrap();
        assert_eq!(column[0].to_bits(), base.to_bits());
        assert_eq!(column[1].to_bits(), next.to_bits());
        assert_ne!(column[0].to_bits(), column[1].to_bits());
        assert!(matrix.column_f32(0).is_none());
    }

    #[test]
    fn fp64_rejects_f32_resident_input_before_allocation() {
        let error = CpuPrecisionMatrix::from_row_major_f32(
            PrecisionProfile::Fp64,
            1,
            1,
            vec![1.0],
            vec![1.0],
        )
        .unwrap_err();
        assert_eq!(
            error,
            OrchestratorError::InvalidPlan(
                "fp64 CPU matrix requires f64 input; f32 input would lose precision"
            )
        );
    }

    #[test]
    fn target_finiteness_matches_scalar_at_every_chunk_position() {
        macro_rules! check {
            ($t:ident, $nan:expr) => {{
                let mut values = vec![$t::MAX; 515];
                for i in 0..values.len() {
                    values[i] = [-$t::MAX, -0.0, $t::from_bits(1), $t::MIN_POSITIVE][i % 4];
                    assert!(!contains_nonfinite(&values[..=i], $t::is_finite));
                }
                for i in 0..values.len() {
                    let saved = values[i];
                    for bad in [$t::INFINITY, $t::NEG_INFINITY, $t::NAN, $t::from_bits($nan)] {
                        values[i] = bad;
                        assert!(contains_nonfinite(&values, $t::is_finite));
                        assert!(contains_nonfinite(&values[..=i], $t::is_finite));
                    }
                    values[i] = saved;
                }
            }};
        }
        check!(f32, 0x7f80_0001);
        check!(f64, 0x7ff0_0000_0000_0001);
    }

    #[test]
    fn owned_column_matches_transpose_without_retaining_spare_capacity() {
        macro_rules! check {
            ($ty:ident, $storage:ident, $lane:ident, $build:ident, $transpose:ident) => {{
                let profile = PrecisionProfile::$lane;
                // The allocation can fit three rows even when the input cannot.
                let mut short = vec![1.0; 3];
                short.truncate(2);
                assert!(CpuPrecisionMatrix::$build(profile, 3, 1, short, vec![1.0; 3]).is_err());
                assert!(
                    CpuPrecisionMatrix::$build(profile, 3, 1, vec![1.0; 3], vec![1.0; 2]).is_err()
                );
                let inputs: &[&[$ty]] = &[
                    &[16_777_216.0, 1.0, -16_777_216.0],
                    &[-0.0, 0.0, -0.0],
                    &[$ty::from_bits(1), -$ty::MIN_POSITIVE, 1.0],
                    &[$ty::MAX, $ty::MAX],
                    &[4.0, $ty::NAN, -3.0, $ty::INFINITY],
                    &[$ty::NEG_INFINITY, $ty::NEG_INFINITY],
                ];
                for &values in inputs {
                    let n = values.len();
                    let expected = $transpose(n, 1, values);
                    for spare in [0, 8] {
                        let mut x = Vec::with_capacity(n + spare);
                        x.extend_from_slice(values);
                        let y = vec![1.0; n];
                        let (xp, yp) = (x.as_ptr(), y.as_ptr());
                        let matrix =
                            CpuPrecisionMatrix::$build(profile, n as u64, 1, x, y).unwrap();
                        let CpuMatrixStorage::$storage {
                            columns,
                            target,
                            column_means,
                            column_centered_abs_max,
                            column_finite_ranges,
                            column_has_nonfinite,
                            ..
                        } = matrix.storage
                        else {
                            panic!("unexpected column storage")
                        };
                        assert_eq!(columns.as_ptr() == xp, spare == 0);
                        assert_eq!(columns.capacity(), n);
                        assert_eq!(target.as_ptr(), yp);
                        assert!(columns
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(values.iter().map(|v| v.to_bits())));
                        let (mean, reference) = (column_means[0], expected.means[0]);
                        assert!(
                            mean.to_bits() == reference.to_bits()
                                || mean.is_nan() && reference.is_nan()
                        );
                        assert_eq!(
                            column_centered_abs_max[0].to_bits(),
                            expected.centered_abs_max[0].to_bits()
                        );
                        assert_eq!(
                            column_finite_ranges[0].map($ty::to_bits),
                            expected.finite_ranges[0].map($ty::to_bits)
                        );
                        assert_eq!(column_has_nonfinite, expected.has_nonfinite);
                    }
                }
            }};
        }
        check!(f32, F32, Fp32, from_row_major_f32, transpose_f32_fp32);
        check!(f32, F32, Mixed, from_row_major_f32, transpose_f32_mixed);
        check!(f64, F64, Fp64, from_row_major_f64, transpose_f64);
    }

    #[test]
    fn copied_rows_own_their_columns_and_target_in_the_requested_lane() {
        let next = f64::from_bits(1.0f64.to_bits() + 1);
        let y = [-0.0, next, f64::NEG_INFINITY];
        let yf = y.map(|x| x as f32);
        for cols in [1, 2] {
            let x = if cols == 1 {
                vec![16_777_216.0, 1.0, -16_777_216.0]
            } else {
                vec![16_777_216.0, 1.0, 1.0, next, -16_777_216.0, f64::INFINITY]
            };
            let xf = x.iter().map(|&v| v as f32).collect::<Vec<_>>();
            for profile in [
                PrecisionProfile::Fp32,
                PrecisionProfile::Mixed,
                PrecisionProfile::Fp64,
            ] {
                let copy =
                    |x, y| CpuPrecisionMatrix::copy_row_major(profile, 3, cols, x, y).unwrap();
                let wide = copy(CpuPrecisionSlice::F64(&x), CpuPrecisionSlice::F64(&y));
                assert_eq!(
                    wide,
                    CpuPrecisionMatrix::from_row_major_f64(profile, 3, cols, x.clone(), y.to_vec())
                        .unwrap()
                );
                assert!(wide.target_has_nonfinite());
                if profile == PrecisionProfile::Fp64 {
                    assert_ne!(wide.column_f64(0).unwrap().as_ptr(), x.as_ptr());
                    let target = wide.target_f64().unwrap();
                    assert_ne!(target.as_ptr(), y.as_ptr());
                    assert_eq!(target[0].to_bits(), (-0.0f64).to_bits());
                    assert_eq!(target[1], next);
                    assert_eq!(wide.column_mean_f64(0), Some(1.0 / 3.0));
                    if cols == 2 {
                        assert_eq!(wide.column_f64(1).unwrap()[1], next);
                        assert!(wide.column_has_nonfinite(1));
                    }
                } else {
                    let native = copy(CpuPrecisionSlice::F32(&xf), CpuPrecisionSlice::F32(&yf));
                    assert_eq!(native, wide);
                    assert_ne!(native.column_f32(0).unwrap().as_ptr(), xf.as_ptr());
                    let target = native.target_f32().unwrap();
                    assert_ne!(target.as_ptr(), yf.as_ptr());
                    assert_eq!(target[0].to_bits(), (-0.0f32).to_bits());
                    let mean = if profile == PrecisionProfile::Fp32 {
                        0.0
                    } else {
                        1.0 / 3.0
                    };
                    assert_eq!(native.column_mean_f32(0), Some(mean));
                }
            }
        }
    }

    #[test]
    fn copied_rows_preserve_shape_and_precision_rejections() {
        let values = [0.0; 6];
        let single = |n| CpuPrecisionSlice::F32(&values[..n]);
        for (profile, rows, cols, x, y) in [
            (PrecisionProfile::Fp32, 0, 1, 0, 0),
            (PrecisionProfile::Mixed, 1, 0, 0, 1),
            (PrecisionProfile::Mixed, u64::MAX, 2, 1, 1),
            (PrecisionProfile::Fp32, 2, 3, 5, 2),
            (PrecisionProfile::Mixed, 2, 3, 6, 1),
            (PrecisionProfile::Fp64, 2, 3, 6, 2),
            (PrecisionProfile::Fp64, 0, 1, 0, 0),
        ] {
            let expected = CpuPrecisionMatrix::from_row_major_f32(
                profile,
                rows,
                cols,
                vec![0.0; x],
                vec![0.0; y],
            );
            assert_eq!(
                CpuPrecisionMatrix::copy_row_major(profile, rows, cols, single(x), single(y))
                    .unwrap_err(),
                expected.unwrap_err()
            );
        }
        assert!(CpuPrecisionMatrix::copy_row_major(
            PrecisionProfile::Mixed,
            1,
            1,
            single(1),
            CpuPrecisionSlice::F64(&[1.0])
        )
        .is_err());
    }

    #[test]
    fn projected_columns_adopt_both_allocations_and_preserve_profile_statistics() {
        let next = f64::from_bits(1.0f64.to_bits() + 1);
        // Cancellation separates fp32 and mixed reductions. The second column
        // retains adjacent fp64 values. The final two exercise finite ranges
        // with one or no finite endpoint pairs.
        let data = [
            [16_777_216.0, next, -4.0, f64::INFINITY],
            [1.0, 1.0, f64::INFINITY, f64::INFINITY],
            [-16_777_216.0, next, 6.0, f64::INFINITY],
        ];
        let target = [next, 2.0, f64::NEG_INFINITY];
        let columns: Vec<_> = (0..4)
            .flat_map(|col| data.iter().map(move |row| row[col]))
            .collect();
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let expected = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                3,
                4,
                data.into_iter().flatten().collect(),
                target.to_vec(),
            )
            .unwrap();
            let typed = |values: &[f64]| {
                if profile.uses_f32_storage() {
                    CpuPrecisionValues::F32(values.iter().map(|&v| v as f32).collect())
                } else {
                    CpuPrecisionValues::F64(values.to_vec())
                }
            };
            let features = typed(&columns);
            let target = typed(&target);
            let ptr = |values: &CpuPrecisionValues| match values {
                CpuPrecisionValues::F32(x) => x.as_ptr().cast::<u8>(),
                CpuPrecisionValues::F64(x) => x.as_ptr().cast::<u8>(),
            };
            let (x, y) = (ptr(&features), ptr(&target));
            let actual =
                CpuPrecisionMatrix::from_projected_columns(profile, 3, 4, features, target)
                    .unwrap();
            assert_eq!(actual, expected);
            let resident_ptr = |slice: CpuPrecisionSlice<'_>| match slice {
                CpuPrecisionSlice::F32(x) => x.as_ptr().cast::<u8>(),
                CpuPrecisionSlice::F64(x) => x.as_ptr().cast::<u8>(),
            };
            assert_eq!(resident_ptr(actual.column(0)), x);
            assert_eq!(resident_ptr(actual.target()), y);
        }
    }

    #[test]
    fn projected_fp64_matches_wide_column_groups_including_tail() {
        // Invoke the same wide grouping kernel on a small fixture. Nine
        // columns leave one column in the last group.
        let mut columns: Vec<_> = (0..27).map(|n| n as f64 - 15.0).collect();
        columns[24..].copy_from_slice(&[1.0e20, -1.0e20, 1.0]);
        let rows = (0..3)
            .flat_map(|row| columns.iter().skip(row).step_by(3).copied())
            .collect::<Vec<_>>();
        let expected = CpuPrecisionMatrix::from_f64_layout(
            3,
            9,
            wide_layout::column_groups(3, 9, &rows, 8),
            vec![0.0; 3],
        );
        let actual = CpuPrecisionMatrix::from_projected_columns(
            PrecisionProfile::Fp64,
            3,
            9,
            CpuPrecisionValues::F64(columns),
            CpuPrecisionValues::F64(vec![0.0; 3]),
        )
        .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.column_mean_f64(8), Some(1.0 / 3.0));
    }

    #[test]
    fn projected_columns_reject_malformed_shape_and_mismatched_storage() {
        let single = |n| CpuPrecisionValues::F32(vec![0.0; n]);
        for (rows, cols, x, y) in [
            (0, 1, 0, 0),
            (1, 0, 0, 1),
            (u64::MAX, 2, 1, 1),
            (2, 3, 5, 2),
            (2, 3, 7, 2),
            (2, 3, 6, 1),
        ] {
            assert!(CpuPrecisionMatrix::from_projected_columns(
                PrecisionProfile::Fp32,
                rows,
                cols,
                single(x),
                single(y),
            )
            .is_err());
        }
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let buffers = [single(1), CpuPrecisionValues::F64(vec![0.0])];
            for x in &buffers {
                for y in &buffers {
                    let expected = profile.cpu_contract().ingest_and_storage;
                    assert_eq!(
                        CpuPrecisionMatrix::from_projected_columns(
                            profile,
                            1,
                            1,
                            x.clone(),
                            y.clone(),
                        )
                        .is_ok(),
                        x.dtype() == expected && y.dtype() == expected
                    );
                }
            }
        }
    }

    #[test]
    fn resident_column_facts_keep_quantized_finite_ranges_across_target_update() {
        let features = vec![
            16_777_216.0,
            f64::NAN,
            f64::INFINITY,
            16_777_217.0,
            -2.0,
            f64::NEG_INFINITY,
            16_777_216.0,
            6.0,
            f64::NAN,
        ];
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                3,
                3,
                features.clone(),
                vec![1.0, 2.0, 3.0],
            )
            .unwrap();
            let expected_upper = if profile == PrecisionProfile::Fp64 {
                16_777_217.0
            } else {
                16_777_216.0
            };
            let facts = [
                CpuColumnFacts {
                    finite_range: Some([16_777_216.0, expected_upper]),
                    has_nonfinite: false,
                },
                CpuColumnFacts {
                    finite_range: Some([-2.0, 6.0]),
                    has_nonfinite: true,
                },
                CpuColumnFacts {
                    finite_range: None,
                    has_nonfinite: true,
                },
            ];
            for (column, expected) in facts.iter().enumerate() {
                assert_eq!(matrix.column_facts(column), Some(*expected));
            }
            assert_eq!(matrix.column_facts(3), None);
            matrix.replace_target_f64(vec![4.0, 1.0, 7.0]).unwrap();
            for (column, expected) in facts.iter().enumerate() {
                assert_eq!(matrix.column_facts(column), Some(*expected));
            }
        }
    }

    #[test]
    fn target_updates_are_typed_and_keep_fp64_bits() {
        let mut matrix = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            2,
            1,
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        )
        .unwrap();
        let exact = f64::from_bits(0x3ff0_0000_0000_0001);
        matrix.replace_target_f64(vec![exact, 2.0]).unwrap();
        assert_eq!(matrix.target_f64().unwrap()[0].to_bits(), exact.to_bits());
        assert!(matrix.replace_target_f32(vec![1.0, 2.0]).is_err());
    }

    #[test]
    fn fp32_mean_never_uses_hidden_f64_reduction() {
        let values = vec![16_777_216.0f32, 1.0, -16_777_216.0];
        let fp32 = CpuPrecisionMatrix::from_row_major_f32(
            PrecisionProfile::Fp32,
            3,
            1,
            values.clone(),
            vec![0.0; 3],
        )
        .unwrap();
        let mixed = CpuPrecisionMatrix::from_row_major_f32(
            PrecisionProfile::Mixed,
            3,
            1,
            values,
            vec![0.0; 3],
        )
        .unwrap();
        assert_eq!(fp32.column_mean_f32(0), Some(0.0));
        assert_eq!(mixed.column_mean_f32(0), Some(1.0 / 3.0));
    }

    #[test]
    fn precision_handle_guard_rejects_legacy_generation_before_cast() {
        let legacy_matrix =
            CpuMatrix::from_row_major(2, 1, vec![1.0, 2.0], vec![1.0, 2.0]).unwrap();
        let legacy_handle = legacy_matrix.handle();

        assert_eq!(
            legacy_handle.native_abi_version(),
            Some(gafime_types::GAFIME_ABI_VERSION)
        );
        assert_eq!(
            CpuPrecisionMatrix::checked_handle_ptr(&legacy_handle).unwrap_err(),
            OrchestratorError::InvalidPlan(
                "precision CPU operation requires an ABI 1.1 matrix handle"
            )
        );
    }

    #[test]
    fn precision_handle_guard_preserves_native_and_host_null_behavior() {
        let matrix = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            2,
            1,
            vec![1.0, 2.0],
            vec![1.0, 2.0],
        )
        .unwrap();
        let handle = matrix.handle();
        assert_eq!(
            handle.native_abi_version(),
            Some(GAFIME_PRECISION_ABI_VERSION)
        );
        assert_eq!(
            CpuPrecisionMatrix::checked_handle_ptr(&handle).unwrap(),
            &matrix as *const CpuPrecisionMatrix
        );

        let host = MatrixHandle::host_with_precision(
            gafime_types::GAFIME_BACKEND_CPU,
            PrecisionProfile::Fp64,
            2,
            1,
        );
        assert_eq!(host.native_abi_version(), None);
        assert_eq!(
            CpuPrecisionMatrix::checked_handle_ptr(&host).unwrap_err(),
            OrchestratorError::InvalidPlan("CPU precision matrix handle has null pointer")
        );
    }
}
