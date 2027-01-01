//! Bounded, ordered tabular feature recipes for native Core precision routes.

use std::{collections::HashMap, mem};

use gafime_orchestrator::{
    plan::combos::DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES, OrchestratorError, OrchestratorResult,
};
use gafime_types::PrecisionProfile;
use rayon::prelude::*;

use crate::kernels::{
    precision::{score_precision_signal, ObservedScorer, PrecisionScoreScratch},
    MetricKernel,
};
use crate::precision::{
    CpuPrecisionMatrix, CpuPrecisionScalar, CpuPrecisionSlice, CpuPrecisionValues,
};

mod batches;
#[cfg(test)]
mod identity_projection;
pub use batches::{RecipeBatch, RecipeBatches};

pub const MAX_TERMS: usize = 5;
pub const MAX_CANDIDATES: usize = 1024;
pub const MAX_INPUT_VALUES: usize = 10_000_000;
pub const MAX_CANDIDATE_ROWS: usize = 10_000_000;

#[derive(Clone, Copy, Debug)]
pub enum Transform {
    Identity,
    Log,
    Exp,
    Sqrt,
    Tanh,
    Sigmoid,
    Square,
    Negate,
    Abs,
    Inverse,
    Cube,
    Relu,
    LeakyRelu(f64),
    GeluTanh,
    Silu,
    Softplus,
}

impl Transform {
    pub fn parse(name: &str, parameter: f64) -> OrchestratorResult<Self> {
        if name == "leaky_relu" {
            if !(0.0..=1.0).contains(&parameter) {
                return Err(OrchestratorError::InvalidPlan("invalid leaky ReLU slope"));
            }
            return Ok(Self::LeakyRelu(parameter));
        }
        if parameter != 0.0 {
            return Err(OrchestratorError::InvalidPlan(
                "only leaky ReLU accepts a parameter",
            ));
        }
        match name {
            "identity" => Ok(Self::Identity),
            "log" => Ok(Self::Log),
            "exp" => Ok(Self::Exp),
            "sqrt" => Ok(Self::Sqrt),
            "tanh" => Ok(Self::Tanh),
            "sigmoid" => Ok(Self::Sigmoid),
            "square" => Ok(Self::Square),
            "negate" => Ok(Self::Negate),
            "abs" => Ok(Self::Abs),
            "inverse" => Ok(Self::Inverse),
            "cube" => Ok(Self::Cube),
            "relu" => Ok(Self::Relu),
            "gelu_tanh" => Ok(Self::GeluTanh),
            "silu" => Ok(Self::Silu),
            "softplus" => Ok(Self::Softplus),
            _ => Err(OrchestratorError::Unsupported("unknown recipe transform")),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Combiner {
    Multiply,
    Add,
    Subtract,
    Divide,
    Maximum,
    Minimum,
}

impl Combiner {
    pub fn parse(name: &str) -> OrchestratorResult<Self> {
        match name {
            "multiply" => Ok(Self::Multiply),
            "add" => Ok(Self::Add),
            "subtract" => Ok(Self::Subtract),
            "divide" => Ok(Self::Divide),
            "maximum" => Ok(Self::Maximum),
            "minimum" => Ok(Self::Minimum),
            _ => Err(OrchestratorError::Unsupported("unknown recipe combiner")),
        }
    }
}

trait RecipeValue: Copy + Send + Sync + std::ops::Sub<Output = Self> + Into<f64> {
    fn column(matrix: &CpuPrecisionMatrix, index: usize) -> Option<&[Self]>;
    fn mean(matrix: &CpuPrecisionMatrix, index: usize) -> Option<Self>;
    fn slice(values: &[Self]) -> CpuPrecisionSlice<'_>;
    fn saved_mean(value: f64) -> Option<Self>;
    fn sigmoid(self) -> Self;
    fn transform(self, operator: Transform) -> Option<Self>;
    fn combine(self, operator: Combiner, right: Self) -> Option<Self>;
}

macro_rules! impl_recipe_value {
    ($float:ty, $column:ident, $mean:ident, $variant:ident) => {
        impl RecipeValue for $float {
            fn column(matrix: &CpuPrecisionMatrix, index: usize) -> Option<&[Self]> {
                matrix.$column(index)
            }

            fn mean(matrix: &CpuPrecisionMatrix, index: usize) -> Option<Self> {
                matrix.$mean(index)
            }

            fn slice(values: &[Self]) -> CpuPrecisionSlice<'_> {
                CpuPrecisionSlice::$variant(values)
            }

            fn saved_mean(value: f64) -> Option<Self> {
                let native = value as Self;
                (native.is_finite() && f64::from(native) == value).then_some(native)
            }

            fn transform(self, operator: Transform) -> Option<Self> {
                let x = self;
                if !x.is_finite() {
                    return None;
                }
                let result = match operator {
                    Transform::Identity => x,
                    Transform::Log if x > 0.0 => x.ln(),
                    Transform::Exp => x.exp(),
                    Transform::Sqrt if x >= 0.0 => x.sqrt(),
                    Transform::Tanh => x.tanh(),
                    Transform::Sigmoid => x.sigmoid(),
                    Transform::Square => x * x,
                    Transform::Negate => -x,
                    Transform::Abs => x.abs(),
                    Transform::Inverse if x != 0.0 => x.recip(),
                    Transform::Cube => (x * x) * x,
                    Transform::Relu if x < 0.0 => 0.0,
                    Transform::LeakyRelu(slope) if x < 0.0 => (slope as Self) * x,
                    Transform::Relu | Transform::LeakyRelu(_) => x,
                    Transform::GeluTanh if x <= -10.0 => -0.0,
                    Transform::GeluTanh if x >= 10.0 => x,
                    Transform::GeluTanh => {
                        let scale =
                            (std::f64::consts::FRAC_2_SQRT_PI / std::f64::consts::SQRT_2) as Self;
                        0.5 * x * (1.0 + (scale * (x + 0.044715 * x * x * x)).tanh())
                    }
                    Transform::Silu => x * x.sigmoid(),
                    Transform::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
                    Transform::Log | Transform::Sqrt | Transform::Inverse => return None,
                };
                result.is_finite().then_some(result)
            }

            fn combine(self, operator: Combiner, right: Self) -> Option<Self> {
                let left = self;
                let result = match operator {
                    Combiner::Multiply => left * right,
                    Combiner::Add => left + right,
                    Combiner::Subtract => left - right,
                    Combiner::Divide if right != 0.0 => left / right,
                    Combiner::Divide => return None,
                    Combiner::Maximum => {
                        if right > left {
                            right
                        } else {
                            left
                        }
                    }
                    Combiner::Minimum => {
                        if right < left {
                            right
                        } else {
                            left
                        }
                    }
                };
                result.is_finite().then_some(result)
            }

            fn sigmoid(self) -> Self {
                let x = self;
                if x < 0.0 {
                    let e = x.exp();
                    e / (1.0 + e)
                } else {
                    1.0 / (1.0 + (-x).exp())
                }
            }
        }
    };
}

impl_recipe_value!(f32, column_f32, column_mean_f32, F32);
impl_recipe_value!(f64, column_f64, column_mean_f64, F64);

#[derive(Clone, Copy, Debug)]
pub struct Term {
    pub column: u32,
    pub transform: Transform,
    pub center: bool,
}

impl Term {
    fn evaluate<T: RecipeValue>(self, value: T, center: Option<T>) -> Option<T> {
        let centered = match center {
            Some(mean) => value - mean,
            None => value,
        };
        centered.transform(self.transform)
    }

    fn reusable_key(self) -> Option<SharedTermKey> {
        match self.transform {
            Transform::Log
            | Transform::Exp
            | Transform::Tanh
            | Transform::Sigmoid
            | Transform::GeluTanh
            | Transform::Silu
            | Transform::Softplus => Some(SharedTermKey {
                column: self.column,
                center: self.center,
                transform: mem::discriminant(&self.transform),
            }),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SharedTermKey {
    column: u32,
    center: bool,
    transform: mem::Discriminant<Transform>,
}

fn select_shared_term(recipes: &[Recipe]) -> Option<Term> {
    const MIN_REUSE: usize = 4;
    if recipes.len() < MIN_REUSE {
        return None;
    }
    let mut counts = HashMap::new();
    let mut best = None;
    let mut best_count = MIN_REUSE - 1;
    for recipe in recipes {
        for (i, &term) in recipe.terms.iter().enumerate() {
            let Some(key) = term.reusable_key() else {
                continue;
            };
            if recipe.terms[..i]
                .iter()
                .any(|previous| previous.reusable_key() == Some(key))
            {
                continue;
            }
            let count = counts.entry(key).or_insert(0);
            *count += 1;
            if *count > best_count {
                best_count = *count;
                best = Some(term);
            }
        }
    }
    best
}

#[derive(Debug)]
pub struct Recipe {
    pub terms: Vec<Term>,
    pub combiners: Vec<Combiner>,
    pub output: Transform,
}

impl Recipe {
    fn validate(&self, cols: u32) -> OrchestratorResult<()> {
        if self.terms.is_empty()
            || self.terms.len() > MAX_TERMS
            || self.combiners.len() != self.terms.len() - 1
            || self.terms.iter().any(|term| term.column >= cols)
        {
            return Err(OrchestratorError::InvalidPlan(
                "invalid recipe arity or column",
            ));
        }
        Ok(())
    }

    fn direct_column(&self, matrix: &CpuPrecisionMatrix) -> Option<usize> {
        let [Term {
            column,
            transform: Transform::Identity,
            center: false,
        }] = self.terms.as_slice()
        else {
            return None;
        };
        let column = *column as usize;
        (matches!(self.output, Transform::Identity)
            && matrix
                .column_facts(column)
                .is_some_and(|facts| !facts.has_nonfinite))
        .then_some(column)
    }

    fn validate_fitted_shape(&self, cols: u32, centers: &[Option<f64>]) -> OrchestratorResult<()> {
        self.validate(cols)?;
        if centers.len() != self.terms.len() {
            return Err(OrchestratorError::InvalidPlan(
                "invalid fitted recipe means",
            ));
        }
        Ok(())
    }

    fn fitted_centers<T: RecipeValue>(
        &self,
        centers: &[Option<f64>],
    ) -> OrchestratorResult<[Option<T>; MAX_TERMS]> {
        let mut native = [None; MAX_TERMS];
        for (index, (&mean, term)) in centers.iter().zip(&self.terms).enumerate() {
            native[index] = match (term.center, mean) {
                (false, None) => None,
                (true, Some(value)) => Some(T::saved_mean(value).ok_or(
                    OrchestratorError::InvalidPlan("invalid fitted recipe means"),
                )?),
                _ => {
                    return Err(OrchestratorError::InvalidPlan(
                        "invalid fitted recipe means",
                    ))
                }
            };
        }
        Ok(native)
    }

    fn evaluate<T: RecipeValue>(
        &self,
        centers: &[Option<T>],
        input: impl Fn(usize) -> T,
    ) -> Option<T> {
        self.evaluate_operands(|index| self.terms[index].evaluate(input(index), centers[index]))
    }

    fn evaluate_row<T: RecipeValue>(&self, row: &[T], centers: &[Option<T>]) -> Option<T> {
        self.evaluate(centers, |term| row[self.terms[term].column as usize])
    }

    fn evaluate_operands<T: RecipeValue>(
        &self,
        transformed: impl Fn(usize) -> Option<T>,
    ) -> Option<T> {
        let mut value = transformed(0)?;
        for (offset, &operator) in self.combiners.iter().enumerate() {
            value = value.combine(operator, transformed(offset + 1)?)?;
        }
        value.transform(self.output)
    }
}

pub type CandidateResult = Result<(Vec<Option<f64>>, Vec<f64>), usize>;

/// Owned Core data and validated scoring declarations for repeat execution.
/// Target updates leave column storage and fitted feature means unchanged.
pub struct CompiledRecipes {
    matrix: CpuPrecisionMatrix,
    recipes: Vec<Recipe>,
    metrics: Vec<MetricKernel>,
    mi_bins: u32,
    scratch: ScoreScratch,
}

impl CompiledRecipes {
    pub fn new(
        matrix: CpuPrecisionMatrix,
        recipes: Vec<Recipe>,
        metrics: Vec<MetricKernel>,
        mi_bins: u32,
    ) -> OrchestratorResult<Self> {
        Self::new_with_parallel_groups(matrix, recipes, metrics, mi_bins, 1)
    }

    /// Opt in to scoring contiguous recipe groups on the current Rayon pool.
    /// The matrix and any cached term have one owner. Each group owns its
    /// signal and metric scratch. Results remain in declaration order.
    pub fn new_with_parallel_groups(
        matrix: CpuPrecisionMatrix,
        recipes: Vec<Recipe>,
        metrics: Vec<MetricKernel>,
        mi_bins: u32,
        max_groups: usize,
    ) -> OrchestratorResult<Self> {
        if !(1..=4).contains(&max_groups) {
            return Err(OrchestratorError::InvalidPlan(
                "recipe scratch groups must be between one and four",
            ));
        }
        let rows = validate_scoring(&matrix, &recipes, &metrics, mi_bins)?;
        let groups = if max_groups > 1 && recipes.len() > 1 {
            max_groups
                .min(recipes.len())
                .min(rayon::current_num_threads())
        } else {
            1
        };
        let scratch = ScoreScratch::new(
            &matrix,
            &recipes,
            rows,
            select_shared_term(&recipes),
            groups,
        )?;
        Ok(Self {
            matrix,
            recipes,
            metrics,
            mi_bins,
            scratch,
        })
    }

    pub fn analyze(&mut self) -> OrchestratorResult<Vec<CandidateResult>> {
        self.scratch
            .score(&self.matrix, &self.recipes, &self.metrics, self.mi_bins)
    }

    pub fn replace_target_f32(&mut self, target: Vec<f32>) -> OrchestratorResult<()> {
        self.matrix.replace_target_f32_checked(target, true)
    }

    pub fn replace_target_f64(&mut self, target: Vec<f64>) -> OrchestratorResult<()> {
        self.matrix.replace_target_f64_checked(target, true)
    }
}

pub fn score(
    matrix: &CpuPrecisionMatrix,
    recipes: &[Recipe],
    metrics: &[MetricKernel],
    mi_bins: u32,
) -> OrchestratorResult<Vec<CandidateResult>> {
    let rows = validate_scoring(matrix, recipes, metrics, mi_bins)?;
    ScoreScratch::new(matrix, recipes, rows, None, 1)?.score(matrix, recipes, metrics, mi_bins)
}

fn validate_scoring(
    matrix: &CpuPrecisionMatrix,
    recipes: &[Recipe],
    metrics: &[MetricKernel],
    mi_bins: u32,
) -> OrchestratorResult<usize> {
    let rows = validate_fit_budget(matrix, recipes)?;
    if metrics.is_empty() || metrics.len() > 4 || !(2..=96).contains(&mi_bins) {
        return Err(OrchestratorError::InvalidPlan(
            "invalid recipe scoring configuration",
        ));
    }
    validate_fit_input(matrix, recipes)?;
    Ok(rows)
}

fn validate_fit_budget(
    matrix: &CpuPrecisionMatrix,
    recipes: &[Recipe],
) -> OrchestratorResult<usize> {
    let rows = usize::try_from(matrix.rows())
        .map_err(|_| OrchestratorError::InvalidPlan("recipe row count overflow"))?;
    if recipes.is_empty()
        || recipes.len() > MAX_CANDIDATES
        || rows > MAX_CANDIDATE_ROWS / recipes.len()
    {
        return Err(OrchestratorError::InvalidPlan(
            "recipe scoring budget exceeded",
        ));
    }
    Ok(rows)
}

fn validate_fit_input(matrix: &CpuPrecisionMatrix, recipes: &[Recipe]) -> OrchestratorResult<()> {
    validate_fit_declarations(matrix.cols(), matrix.target_has_nonfinite(), recipes)
}

fn validate_fit_declarations(
    cols: u32,
    target_has_nonfinite: bool,
    recipes: &[Recipe],
) -> OrchestratorResult<()> {
    if target_has_nonfinite {
        return Err(OrchestratorError::InvalidPlan(
            "recipe scoring requires a finite target",
        ));
    }
    for recipe in recipes {
        recipe.validate(cols)?;
    }
    Ok(())
}

enum ScoreScratch {
    F32(TypedScoreScratch<f32>),
    F64(TypedScoreScratch<f64>),
}

impl ScoreScratch {
    fn new(
        matrix: &CpuPrecisionMatrix,
        recipes: &[Recipe],
        rows: usize,
        shared: Option<Term>,
        groups: usize,
    ) -> OrchestratorResult<Self> {
        match matrix.profile() {
            PrecisionProfile::Fp64 => Ok(Self::F64(TypedScoreScratch::new(
                matrix, recipes, rows, shared, groups,
            )?)),
            PrecisionProfile::Fp32 | PrecisionProfile::Mixed => Ok(Self::F32(
                TypedScoreScratch::new(matrix, recipes, rows, shared, groups)?,
            )),
        }
    }

    fn score(
        &mut self,
        matrix: &CpuPrecisionMatrix,
        recipes: &[Recipe],
        metrics: &[MetricKernel],
        mi_bins: u32,
    ) -> OrchestratorResult<Vec<CandidateResult>> {
        match self {
            Self::F32(scratch) => scratch.score(matrix, recipes, metrics, mi_bins),
            Self::F64(scratch) => scratch.score(matrix, recipes, metrics, mi_bins),
        }
    }
}

struct CachedTerm<T> {
    key: SharedTermKey,
    values: Vec<T>,
}

impl<T: RecipeValue> CachedTerm<T> {
    fn new(matrix: &CpuPrecisionMatrix, term: Term) -> Option<Self> {
        let key = term.reusable_key()?;
        let column = T::column(matrix, term.column as usize)?;
        let center = if term.center {
            Some(T::mean(matrix, term.column as usize)?)
        } else {
            None
        };
        let mut values = Vec::new();
        values.try_reserve_exact(column.len()).ok()?;
        for &value in column {
            // No consumer can proceed beyond this term's first invalid row.
            let Some(transformed) = term.evaluate(value, center) else {
                break;
            };
            values.push(transformed);
        }
        Some(Self { key, values })
    }
}

fn append_rows<T>(
    signal: &mut Vec<T>,
    rows: usize,
    value_at: impl Fn(usize) -> Option<T>,
) -> Result<(), usize> {
    // A rejected declaration contributes no values. Preserve all earlier
    // columns and report a row relative to this declaration, not the buffer.
    let start = signal.len();
    for row in 0..rows {
        let Some(value) = value_at(row) else {
            signal.truncate(start);
            return Err(row);
        };
        signal.push(value);
    }
    Ok(())
}

/// For a column traversal, discriminate the single uncentered operation once.
/// The transform implementation already rejects nonfinite inputs and outputs,
/// so a following identity cannot change either the bits or the rejection row.
/// All composed and centered shapes keep the ordinary evaluator.
fn append_columns<T: RecipeValue>(
    signal: &mut Vec<T>,
    recipe: &Recipe,
    columns: &[&[T]; MAX_TERMS],
    centers: &[Option<T>; MAX_TERMS],
) -> Result<(), usize> {
    if let [Term {
        transform,
        center: false,
        ..
    }] = recipe.terms.as_slice()
    {
        if matches!(recipe.output, Transform::Identity) {
            let input = columns[0];
            let mut run =
                |operation| append_rows(signal, input.len(), |row| input[row].transform(operation));
            return match transform {
                Transform::Square => run(Transform::Square),
                Transform::Softplus => run(Transform::Softplus),
                other => run(*other),
            };
        }
    }
    append_rows(signal, columns[0].len(), |row| {
        recipe.evaluate(centers, |index| columns[index][row])
    })
}

struct TypedScoreScratch<T> {
    first: RecipeScoreGroup<T>,
    additional: Vec<RecipeScoreGroup<T>>,
    chunk_size: usize,
    shared: Option<CachedTerm<T>>,
}

impl<T: RecipeValue> TypedScoreScratch<T> {
    fn new(
        matrix: &CpuPrecisionMatrix,
        recipes: &[Recipe],
        rows: usize,
        shared: Option<Term>,
        groups: usize,
    ) -> OrchestratorResult<Self> {
        let chunk_size = recipes.len().div_ceil(groups);
        let (first, rest) = recipes.split_at(chunk_size);
        let first = RecipeScoreGroup::new(matrix, first, rows)?;
        let additional = rest
            .chunks(chunk_size)
            .map(|chunk| RecipeScoreGroup::new(matrix, chunk, rows))
            .collect::<OrchestratorResult<_>>()?;
        Ok(Self {
            first,
            additional,
            chunk_size,
            shared: shared.and_then(|term| CachedTerm::new(matrix, term)),
        })
    }

    fn score(
        &mut self,
        matrix: &CpuPrecisionMatrix,
        recipes: &[Recipe],
        metrics: &[MetricKernel],
        mi_bins: u32,
    ) -> OrchestratorResult<Vec<CandidateResult>> {
        let shared = self.shared.as_ref();
        // Direct columns and transformed signals see the same immutable target.
        // Each analyze call owns a fresh order, including after replacement.
        let scorer = ObservedScorer::new(matrix, metrics, false, recipes.len() > 1);
        if self.additional.is_empty() {
            return self.first.score(&scorer, recipes, mi_bins, shared);
        }
        let chunks = recipes.par_chunks(self.chunk_size);
        let groups = rayon::iter::once(&mut self.first).chain(self.additional.par_iter_mut());
        if chunks.len() != groups.len() {
            return Err(OrchestratorError::InvalidPlan(
                "recipe score group count changed",
            ));
        }
        let results: Vec<_> = chunks
            .zip(groups)
            .map(|(chunk, group)| group.score(&scorer, chunk, mi_bins, shared))
            .collect();
        let mut ordered = Vec::with_capacity(recipes.len());
        for result in results {
            ordered.extend(result?);
        }
        Ok(ordered)
    }
}

struct RecipeScoreGroup<T> {
    signal: Vec<T>,
    metrics: PrecisionScoreScratch,
}

impl<T: RecipeValue> RecipeScoreGroup<T> {
    fn new(
        matrix: &CpuPrecisionMatrix,
        recipes: &[Recipe],
        rows: usize,
    ) -> OrchestratorResult<Self> {
        let mut signal = Vec::new();
        if recipes
            .iter()
            .any(|recipe| recipe.direct_column(matrix).is_none())
        {
            signal
                .try_reserve_exact(rows)
                .map_err(|_| OrchestratorError::InvalidPlan("cannot reserve recipe signal"))?;
        }
        Ok(Self {
            signal,
            metrics: PrecisionScoreScratch::new(matrix.profile()),
        })
    }

    fn score(
        &mut self,
        scorer: &ObservedScorer<'_>,
        recipes: &[Recipe],
        mi_bins: u32,
        shared: Option<&CachedTerm<T>>,
    ) -> OrchestratorResult<Vec<CandidateResult>> {
        let matrix = scorer.matrix();
        let mut results = Vec::with_capacity(recipes.len());
        for recipe in recipes {
            // An uncentered, finite identity has no fitted parameters and
            // exactly the resident unary signal. Use the joint metric route
            // so adaptive MI can reuse its facts without splitting the batch.
            let (means, scores) = if let Some(column) = recipe.direct_column(matrix) {
                let scores = scorer.score(&[column as u32], mi_bins, &mut self.metrics)?;
                (vec![None], scores)
            } else {
                let signal =
                    match fit_signal(matrix, recipe, FitBuffer::Scratch(&mut self.signal), shared)?
                    {
                        Ok(signal) => signal,
                        Err(row) => {
                            results.push(Err(row));
                            continue;
                        }
                    };
                // Every row passed the final transform, including rows
                // assembled from shared terms. Keep this proof on the
                // accepted slice only, never on the reusable scratch.
                let accepted = ScoringSignal {
                    values: T::slice(signal.values),
                    finite: true,
                };
                let scores = scorer.score_signal(accepted, mi_bins, &mut self.metrics)?;
                (signal.means, scores)
            };
            let scores = match scores {
                CpuPrecisionSlice::F32(scores) => scores.iter().copied().map(f64::from).collect(),
                CpuPrecisionSlice::F64(scores) => scores.to_vec(),
            };
            results.push(Ok((means, scores)));
        }
        Ok(results)
    }
}

/// Only the native fitter can certify a supplied signal. Device projection
/// also uses TrainingSignal, but does not supply this proof to Core scoring.
pub(crate) struct ScoringSignal<'a> {
    values: CpuPrecisionSlice<'a>,
    finite: bool,
}

impl<'a> ScoringSignal<'a> {
    pub(crate) fn into_parts(self) -> (CpuPrecisionSlice<'a>, bool) {
        (self.values, self.finite)
    }
}

impl<'a> From<CpuPrecisionSlice<'a>> for ScoringSignal<'a> {
    fn from(values: CpuPrecisionSlice<'a>) -> Self {
        Self {
            values,
            finite: false,
        }
    }
}

struct TrainingSignal<'a, T> {
    values: &'a [T],
    means: Vec<Option<f64>>,
}

/// One fitting and rejection path for explicit scoring and ordinary discovery.
fn training_centers<T: RecipeValue>(
    matrix: &CpuPrecisionMatrix,
    recipe: &Recipe,
) -> OrchestratorResult<[Option<T>; MAX_TERMS]> {
    training_centers_from(recipe, |col| T::mean(matrix, col))
}

fn training_centers_from<T: Copy>(
    recipe: &Recipe,
    mean: impl Fn(usize) -> Option<T>,
) -> OrchestratorResult<[Option<T>; MAX_TERMS]> {
    let mut centers = [None; MAX_TERMS];
    for (index, term) in recipe.terms.iter().enumerate() {
        if term.center {
            centers[index] = Some(mean(term.column as usize).ok_or(
                OrchestratorError::InvalidPlan("recipe mean precision mismatch"),
            )?);
        }
    }
    Ok(centers)
}

enum FitBuffer<'a, T> {
    /// Scoring and row-major export borrow identities and reuse a single column.
    Scratch(&'a mut Vec<T>),
    /// The scoring matrix owns accepted columns in declaration order.
    Resident(&'a mut Vec<T>),
}

fn fit_signal<'a, T: RecipeValue>(
    matrix: &'a CpuPrecisionMatrix,
    recipe: &Recipe,
    buffer: FitBuffer<'a, T>,
    shared: Option<&CachedTerm<T>>,
) -> OrchestratorResult<Result<TrainingSignal<'a, T>, usize>> {
    let centers = training_centers::<T>(matrix, recipe)?;
    let mut columns = [&[][..]; MAX_TERMS];
    for (index, term) in recipe.terms.iter().enumerate() {
        columns[index] = T::column(matrix, term.column as usize).ok_or(
            OrchestratorError::InvalidPlan("recipe column precision mismatch"),
        )?;
    }
    let values = if recipe.direct_column(matrix).is_some() {
        // The resident column already satisfies the recipe's entire
        // pointwise contract, including rejection of nonfinite values.
        if let FitBuffer::Resident(values) = buffer {
            values.extend_from_slice(columns[0]);
        }
        columns[0]
    } else {
        let signal = match buffer {
            FitBuffer::Scratch(signal) => {
                signal.clear();
                signal
            }
            FitBuffer::Resident(values) => values,
        };
        let start = signal.len();
        let mut reuse = [false; MAX_TERMS];
        let cached = shared.filter(|cached| {
            for (slot, &term) in reuse.iter_mut().zip(&recipe.terms) {
                *slot = term.reusable_key() == Some(cached.key);
            }
            reuse.contains(&true)
        });
        let result = if let Some(cached) = cached {
            append_rows(signal, columns[0].len(), |row| {
                recipe.evaluate_operands(|index| {
                    if reuse[index] {
                        cached.values.get(row).copied()
                    } else {
                        recipe.terms[index].evaluate(columns[index][row], centers[index])
                    }
                })
            })
        } else {
            append_columns(signal, recipe, &columns, &centers)
        };
        if let Err(row) = result {
            return Ok(Err(row));
        }
        &signal[start..]
    };
    let means = centers[..recipe.terms.len()]
        .iter()
        .map(|mean| mean.map(Into::into))
        .collect();
    Ok(Ok(TrainingSignal { values, means }))
}

/// Ordered training results. Only successful entries contribute columns to
/// the row-major feature matrix. Errors carry the first invalid row.
pub type RecipeFit = Result<Vec<Option<f64>>, usize>;

pub struct DiscoveryProjection {
    pub features: CpuPrecisionValues,
    pub target: CpuPrecisionValues,
    pub fits: Vec<RecipeFit>,
}

/// Admission for the complete typed discovery projection, before any
/// domain failures are known. Other recipe APIs retain their original limits.
#[derive(Clone, Copy, Debug, Default)]
pub struct DiscoveryBudget {
    projection_bytes: Option<usize>,
}

impl DiscoveryBudget {
    pub fn new(projection_bytes: usize) -> OrchestratorResult<Self> {
        if projection_bytes == 0
            || projection_bytes as u64 > DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES
        {
            return Err(OrchestratorError::InvalidPlan(
                "projection_bytes must be positive and at most 512 MiB",
            ));
        }
        Ok(Self {
            projection_bytes: Some(projection_bytes),
        })
    }

    pub fn max_candidates(self) -> usize {
        // Keep the compact scoring width within the CUDA/HIP pointwise
        // descriptor's column range, even if every declaration survives.
        if self.projection_bytes.is_some() {
            100_000
        } else {
            MAX_CANDIDATES
        }
    }

    /// Derive the same limit for row iterators, paired batches and the
    /// acquired matrix. Division avoids multiplying untrusted dimensions.
    pub fn row_limit(
        self,
        precision: PrecisionProfile,
        cols: u32,
        count: usize,
    ) -> OrchestratorResult<(usize, &'static str)> {
        if cols == 0 || count == 0 || count > self.max_candidates() {
            return Err(OrchestratorError::InvalidPlan(
                "invalid recipe discovery shape or bounds",
            ));
        }
        let (work_rows, reason) = if let Some(bytes) = self.projection_bytes {
            let width = match precision {
                PrecisionProfile::Fp32 | PrecisionProfile::Mixed => mem::size_of::<f32>(),
                PrecisionProfile::Fp64 => mem::size_of::<f64>(),
            };
            (
                bytes / width / count,
                "recipe projection_bytes budget exceeded",
            )
        } else {
            (MAX_CANDIDATE_ROWS / count, "recipe scoring budget exceeded")
        };
        let input_rows = MAX_INPUT_VALUES / cols as usize;
        let limit = if input_rows < work_rows {
            (input_rows, "recipe input value budget exceeded")
        } else {
            (work_rows, reason)
        };
        if limit.0 == 0 {
            return Err(OrchestratorError::InvalidPlan(limit.1));
        }
        Ok(limit)
    }

    fn validate(
        self,
        matrix: &CpuPrecisionMatrix,
        recipes: &[Recipe],
    ) -> OrchestratorResult<usize> {
        let rows = self.validate_rows(
            matrix.profile(),
            matrix.rows(),
            matrix.cols(),
            recipes.len(),
        )?;
        validate_fit_input(matrix, recipes)?;
        Ok(rows)
    }

    fn validate_rows(
        self,
        profile: PrecisionProfile,
        rows: u64,
        cols: u32,
        count: usize,
    ) -> OrchestratorResult<usize> {
        let (limit, reason) = self.row_limit(profile, cols, count)?;
        let rows = usize::try_from(rows)
            .map_err(|_| OrchestratorError::InvalidPlan("recipe row count overflow"))?;
        if rows == 0 || rows > limit {
            return Err(OrchestratorError::InvalidPlan(reason));
        }
        Ok(rows)
    }
}

/// Project once before ordinary unary discovery. The target does not select
/// recipes or change their values, so the projection also serves permutations,
/// conditional bootstrap stability and subsequent target updates.
pub fn project_discovery(
    matrix: CpuPrecisionMatrix,
    recipes: &[Recipe],
) -> OrchestratorResult<DiscoveryProjection> {
    project_discovery_with_budget(matrix, recipes, DiscoveryBudget::default())
}

/// Project on Core with explicit discovery-only admission.
pub fn project_discovery_with_budget(
    matrix: CpuPrecisionMatrix,
    recipes: &[Recipe],
    budget: DiscoveryBudget,
) -> OrchestratorResult<DiscoveryProjection> {
    let rows = budget.validate(&matrix, recipes)?;
    let (features, fits) = match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
            let (features, fits) = project_typed::<f32>(&matrix, recipes, rows)?;
            (CpuPrecisionValues::F32(features), fits)
        }
        PrecisionProfile::Fp64 => {
            let (features, fits) = project_typed::<f64>(&matrix, recipes, rows)?;
            (CpuPrecisionValues::F64(features), fits)
        }
    };
    Ok(DiscoveryProjection {
        features,
        target: matrix.into_target(),
        fits,
    })
}

/// Fitted declarations and their resident scoring columns. Only Core consumes
/// this layout. Device upload still takes the row-major projection.
pub struct ResidentDiscovery {
    pub matrix: CpuPrecisionMatrix,
    pub fits: Vec<RecipeFit>,
}

/// A fully rejected family has no scoring matrix. Admission still charges
/// every declaration before evaluation, including the ones later rejected.
pub fn project_resident_discovery(
    matrix: CpuPrecisionMatrix,
    recipes: &[Recipe],
    budget: DiscoveryBudget,
) -> OrchestratorResult<Option<ResidentDiscovery>> {
    let rows = budget.validate(&matrix, recipes)?;
    // Only a complete ordered list of finite identities has exactly
    // these stored columns and summaries. The matrix is already owned.
    // A finite column can have an infinite mean, but an uncentered
    // identity never reads that mean.
    if recipes.len() == matrix.cols() as usize
        && matrix.can_reuse_projection()
        && recipes
            .iter()
            .enumerate()
            .all(|(i, recipe)| recipe.direct_column(&matrix) == Some(i))
    {
        let mut fits = reserve_signal(recipes.len())?;
        for _ in recipes {
            let mut means = reserve_signal(1)?;
            means.push(None);
            fits.push(Ok(means));
        }
        return Ok(Some(ResidentDiscovery { matrix, fits }));
    }
    let profile = matrix.profile();
    let (features, fits) = match profile {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
            let (x, fits) = resident_columns::<f32>(&matrix, recipes, rows)?;
            (CpuPrecisionValues::F32(x), fits)
        }
        PrecisionProfile::Fp64 => {
            let (x, fits) = resident_columns::<f64>(&matrix, recipes, rows)?;
            (CpuPrecisionValues::F64(x), fits)
        }
    };
    let cols = fits.iter().filter(|f| f.is_ok()).count();
    if cols == 0 {
        return Ok(None);
    }
    let matrix = CpuPrecisionMatrix::from_projected_columns(
        profile,
        matrix.rows(),
        cols as u32,
        features,
        matrix.into_target(),
    )?;
    Ok(Some(ResidentDiscovery { matrix, fits }))
}

fn resident_columns<T: RecipeValue>(
    matrix: &CpuPrecisionMatrix,
    recipes: &[Recipe],
    rows: usize,
) -> OrchestratorResult<(Vec<T>, Vec<RecipeFit>)> {
    let capacity = rows
        .checked_mul(recipes.len())
        .ok_or(OrchestratorError::InvalidPlan(
            "recipe projection length overflow",
        ))?;
    let mut values = reserve_signal(capacity)?;
    let mut fits = reserve_signal(recipes.len())?;
    let shared = select_shared_term(recipes).and_then(|term| CachedTerm::new(matrix, term));
    for recipe in recipes {
        let result = fit_signal(
            matrix,
            recipe,
            FitBuffer::Resident(&mut values),
            shared.as_ref(),
        )?;
        fits.push(result.map(|signal| signal.means));
    }
    Ok((values, fits))
}

fn project_typed<T: RecipeValue + Default>(
    matrix: &CpuPrecisionMatrix,
    recipes: &[Recipe],
    rows: usize,
) -> OrchestratorResult<(Vec<T>, Vec<RecipeFit>)> {
    let mut projection = ProjectionBuffer::new(rows, recipes.len())?;
    let mut signal = if recipes.iter().all(|r| r.direct_column(matrix).is_some()) {
        Vec::new()
    } else {
        reserve_signal(rows)?
    };
    let shared = select_shared_term(recipes).and_then(|term| CachedTerm::new(matrix, term));
    for recipe in recipes {
        projection.push(fit_signal(
            matrix,
            recipe,
            FitBuffer::Scratch(&mut signal),
            shared.as_ref(),
        )?);
    }
    Ok(projection.finish())
}

// Both routes consume declarations in order. Compact only once, in place,
// without retaining a second matrix or recomputing the accepted signals.
struct ProjectionBuffer<T> {
    features: Vec<T>,
    fits: Vec<RecipeFit>,
    width: usize,
    accepted: usize,
}

impl<T: Copy + Default> ProjectionBuffer<T> {
    fn new(rows: usize, width: usize) -> OrchestratorResult<Self> {
        Self::with_storage(rows, width, None)
    }

    fn with_storage(
        rows: usize,
        width: usize,
        storage: Option<Vec<T>>,
    ) -> OrchestratorResult<Self> {
        let len = rows
            .checked_mul(width)
            .ok_or(OrchestratorError::InvalidPlan(
                "recipe projection length overflow",
            ))?;
        // Every accepted position is overwritten before finish compacts the
        // accepted prefix. The unaccepted tail never becomes visible. Do not
        // pin excess capacity or silently expand the projection byte budget.
        let features = match storage.filter(|x| x.len() == len && x.capacity() == len) {
            Some(x) => x,
            None => {
                let mut x = reserve_signal(len)?;
                x.resize(len, T::default());
                x
            }
        };
        Ok(Self {
            features,
            fits: reserve_signal(width)?,
            width,
            accepted: 0,
        })
    }

    fn push(&mut self, result: Result<TrainingSignal<'_, T>, usize>) {
        self.fits.push(result.map(|training| {
            for (row, &value) in self
                .features
                .chunks_exact_mut(self.width)
                .zip(training.values)
            {
                row[self.accepted] = value;
            }
            self.accepted += 1;
            training.means
        }));
    }

    fn finish(mut self) -> (Vec<T>, Vec<RecipeFit>) {
        let rows = self.features.len() / self.width;
        if self.accepted > 0 && self.accepted < self.width {
            for row in 1..rows {
                let start = row * self.width;
                self.features
                    .copy_within(start..start + self.accepted, row * self.accepted);
            }
        }
        self.features.truncate(rows * self.accepted);
        (self.features, self.fits)
    }
}

/// A host destination for one synchronously evaluated device column.
pub enum DeviceSignal<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

/// Fit in the resident storage lane. The owning thread evaluates each declaration
/// on its device and either fills the signal or reports the first invalid row.
/// Transport errors abort the entire projection and cannot become rejected rows.
pub fn project_with_device<E: From<OrchestratorError>>(
    matrix: CpuPrecisionMatrix,
    recipes: &[Recipe],
    evaluate: impl FnMut(&Recipe, &[Option<f64>], DeviceSignal<'_>) -> Result<Option<usize>, E>,
) -> Result<DiscoveryProjection, E> {
    project_with_device_budget(matrix, recipes, DiscoveryBudget::default(), evaluate)
}

/// Use the same source and full output limits as Core before dispatch.
pub fn project_with_device_budget<E: From<OrchestratorError>>(
    matrix: CpuPrecisionMatrix,
    recipes: &[Recipe],
    budget: DiscoveryBudget,
    mut evaluate: impl FnMut(&Recipe, &[Option<f64>], DeviceSignal<'_>) -> Result<Option<usize>, E>,
) -> Result<DiscoveryProjection, E> {
    let rows = budget.validate(&matrix, recipes)?;
    let (features, fits) = match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
            let (features, fits) = project_device_typed(
                recipes,
                rows,
                None,
                |col| matrix.column_mean_f32(col),
                |r, means, out| evaluate(r, means, DeviceSignal::F32(out)),
            )?;
            (CpuPrecisionValues::F32(features), fits)
        }
        PrecisionProfile::Fp64 => {
            let (features, fits) = project_device_typed(
                recipes,
                rows,
                None,
                |col| matrix.column_mean_f64(col),
                |r, means, out| evaluate(r, means, DeviceSignal::F64(out)),
            )?;
            (CpuPrecisionValues::F64(features), fits)
        }
    };
    Ok(DiscoveryProjection {
        features,
        target: matrix.into_target(),
        fits,
    })
}

/// Consume a row-major snapshot only after synchronous upload to an
/// independent owner. The callback reads the device copy. Compute each
/// required training mean once before reusing any input storage.
pub fn project_uploaded_with_device_budget<E: From<OrchestratorError>>(
    profile: PrecisionProfile,
    rows: u64,
    cols: u32,
    input: (CpuPrecisionValues, CpuPrecisionValues),
    recipes: &[Recipe],
    budget: DiscoveryBudget,
    mut evaluate: impl FnMut(&Recipe, &[Option<f64>], DeviceSignal<'_>) -> Result<Option<usize>, E>,
) -> Result<DiscoveryProjection, E> {
    let rows = budget.validate_rows(profile, rows, cols, recipes.len())?;
    let cols = cols as usize;
    let (source, target) = input;
    // validate_rows bounds rows * cols by MAX_INPUT_VALUES.
    if source.len() != rows * cols || target.len() != rows {
        return Err(OrchestratorError::InvalidPlan(
            "device projection source or target length mismatch",
        )
        .into());
    }
    let nonfinite = match (&target, profile) {
        (CpuPrecisionValues::F32(y), PrecisionProfile::Fp32 | PrecisionProfile::Mixed) => {
            crate::precision::contains_nonfinite(y, f32::is_finite)
        }
        (CpuPrecisionValues::F64(y), PrecisionProfile::Fp64) => {
            crate::precision::contains_nonfinite(y, f64::is_finite)
        }
        _ => {
            return Err(OrchestratorError::InvalidPlan(
                "device projection target precision mismatch",
            )
            .into())
        }
    };
    validate_fit_declarations(cols as u32, nonfinite, recipes)?;
    let (features, fits) = match (source, profile) {
        (CpuPrecisionValues::F32(x), PrecisionProfile::Fp32 | PrecisionProfile::Mixed) => {
            let means = if profile == PrecisionProfile::Fp32 {
                uploaded_means::<_, f32>(&x, cols, recipes, |sum| sum / rows as f32)?
            } else {
                uploaded_means::<_, f64>(&x, cols, recipes, |sum| (sum / rows as f64) as f32)?
            };
            let (features, fits) = project_device_typed(
                recipes,
                rows,
                Some(x),
                |col| means.get(col),
                |r, means, out| evaluate(r, means, DeviceSignal::F32(out)),
            )?;
            (CpuPrecisionValues::F32(features), fits)
        }
        (CpuPrecisionValues::F64(x), PrecisionProfile::Fp64) => {
            let means = uploaded_means::<_, f64>(&x, cols, recipes, |sum| sum / rows as f64)?;
            let (features, fits) = project_device_typed(
                recipes,
                rows,
                Some(x),
                |col| means.get(col),
                |r, means, out| evaluate(r, means, DeviceSignal::F64(out)),
            )?;
            (CpuPrecisionValues::F64(features), fits)
        }
        _ => {
            return Err(OrchestratorError::InvalidPlan(
                "device projection source precision mismatch",
            )
            .into())
        }
    };
    Ok(DiscoveryProjection {
        features,
        target,
        fits,
    })
}

struct UploadedMeans<T>(Vec<(usize, T)>);

impl<T: Copy> UploadedMeans<T> {
    fn get(&self, col: usize) -> Option<T> {
        self.0
            .binary_search_by_key(&col, |x| x.0)
            .ok()
            .map(|i| self.0[i].1)
    }
}

// A row-major traversal over only the columns that have centered terms.
// Preserve the resident constructor's row order, accumulator lane, divisor
// and single cast to storage precision. No feature read for uncentered work.
fn uploaded_means<T: Copy, R: From<T> + Default + std::ops::AddAssign>(
    source: &[T],
    cols: usize,
    recipes: &[Recipe],
    finish: impl Fn(R) -> T,
) -> OrchestratorResult<UploadedMeans<T>> {
    let needed = recipes
        .iter()
        .flat_map(|recipe| &recipe.terms)
        .filter(|term| term.center);
    let mut sums = reserve_signal(needed.clone().count())?;
    sums.extend(needed.map(|term| (term.column as usize, R::default())));
    if sums.is_empty() {
        return Ok(UploadedMeans(Vec::new()));
    }
    sums.sort_unstable_by_key(|x| x.0);
    sums.dedup_by_key(|x| x.0);
    for row in source.chunks_exact(cols) {
        for (col, sum) in &mut sums {
            *sum += R::from(row[*col]);
        }
    }
    let mut means = reserve_signal(sums.len())?;
    means.extend(sums.into_iter().map(|(col, sum)| (col, finish(sum))));
    Ok(UploadedMeans(means))
}

fn project_device_typed<T: RecipeValue + Default, E: From<OrchestratorError>>(
    recipes: &[Recipe],
    rows: usize,
    storage: Option<Vec<T>>,
    mean: impl Fn(usize) -> Option<T>,
    mut evaluate: impl FnMut(&Recipe, &[Option<f64>], &mut [T]) -> Result<Option<usize>, E>,
) -> Result<(Vec<T>, Vec<RecipeFit>), E> {
    let mut projection = ProjectionBuffer::with_storage(rows, recipes.len(), storage)?;
    let mut signal = reserve_signal(rows)?;
    signal.resize(rows, T::default());
    for recipe in recipes {
        let centers = training_centers_from(recipe, &mean)?;
        let means: Vec<_> = centers[..recipe.terms.len()]
            .iter()
            .map(|mean| mean.map(Into::<f64>::into))
            .collect();
        if means.iter().flatten().any(|x| !x.is_finite()) {
            // Every centered operand is invalid, including the first row.
            projection.push(Err(0));
            continue;
        }
        match evaluate(recipe, &means, &mut signal)? {
            Some(row) if row < rows => projection.push(Err(row)),
            Some(_) => {
                return Err(
                    OrchestratorError::InvalidPlan("device recipe rejection outside input").into(),
                )
            }
            None => projection.push(Ok(TrainingSignal {
                values: &signal,
                means,
            })),
        }
    }
    Ok(projection.finish())
}

/// The earliest invalid row, with ties resolved in output recipe order.
pub struct RecipeBatchRejection {
    pub row: usize,
    pub recipe: usize,
}

/// Materialize an ordered batch of fitted recipes on one typed row-major input.
pub fn apply_batch(
    features: CpuPrecisionSlice<'_>,
    cols: u32,
    recipes: &[(Recipe, Vec<Option<f64>>)],
) -> OrchestratorResult<Result<Vec<CpuPrecisionValues>, RecipeBatchRejection>> {
    let stride = cols as usize;
    let rows = validate_apply_input(features.len(), stride)?;
    if recipes.is_empty()
        || recipes.len() > MAX_CANDIDATES
        || rows > MAX_CANDIDATE_ROWS / recipes.len()
    {
        return Err(OrchestratorError::InvalidPlan(
            "recipe materialization budget exceeded",
        ));
    }
    for (recipe, centers) in recipes {
        recipe.validate_fitted_shape(cols, centers)?;
    }
    match features {
        CpuPrecisionSlice::F32(features) => {
            apply_batch_typed(features, stride, rows, recipes, CpuPrecisionValues::F32)
        }
        CpuPrecisionSlice::F64(features) => {
            apply_batch_typed(features, stride, rows, recipes, CpuPrecisionValues::F64)
        }
    }
}

pub fn apply(
    features: CpuPrecisionSlice<'_>,
    cols: u32,
    recipe: &Recipe,
    centers: &[Option<f64>],
) -> OrchestratorResult<Result<Vec<f64>, usize>> {
    recipe.validate_fitted_shape(cols, centers)?;
    match features {
        CpuPrecisionSlice::F32(features) => {
            apply_typed(features, cols as usize, recipe, centers, f64::from)
        }
        CpuPrecisionSlice::F64(features) => apply_typed(
            features,
            cols as usize,
            recipe,
            centers,
            std::convert::identity,
        ),
    }
}

fn validate_apply_input(len: usize, stride: usize) -> OrchestratorResult<usize> {
    if len == 0 || stride == 0 || !len.is_multiple_of(stride) || len > MAX_INPUT_VALUES {
        return Err(OrchestratorError::InvalidPlan(
            "invalid recipe matrix shape",
        ));
    }
    Ok(len / stride)
}

fn reserve_signal<T>(rows: usize) -> OrchestratorResult<Vec<T>> {
    let mut signal = Vec::new();
    signal
        .try_reserve_exact(rows)
        .map_err(|_| OrchestratorError::InvalidPlan("cannot reserve recipe signal"))?;
    Ok(signal)
}

fn apply_typed<T: RecipeValue, Output>(
    features: &[T],
    stride: usize,
    recipe: &Recipe,
    centers: &[Option<f64>],
    convert: impl Fn(T) -> Output,
) -> OrchestratorResult<Result<Vec<Output>, usize>> {
    let rows = validate_apply_input(features.len(), stride)?;
    let centers = recipe.fitted_centers(centers)?;
    let mut signal = reserve_signal(rows)?;
    for (index, row) in features.chunks_exact(stride).enumerate() {
        let Some(value) = recipe.evaluate_row(row, &centers) else {
            return Ok(Err(index));
        };
        signal.push(convert(value));
    }
    Ok(Ok(signal))
}

fn apply_batch_typed<T: RecipeValue>(
    features: &[T],
    stride: usize,
    rows: usize,
    recipes: &[(Recipe, Vec<Option<f64>>)],
    into_values: impl Fn(Vec<T>) -> CpuPrecisionValues,
) -> OrchestratorResult<Result<Vec<CpuPrecisionValues>, RecipeBatchRejection>> {
    let mut plans = recipes
        .iter()
        .map(|(recipe, centers)| {
            Ok((
                recipe,
                recipe.fitted_centers(centers)?,
                reserve_signal(rows)?,
            ))
        })
        .collect::<OrchestratorResult<Vec<_>>>()?;
    for (row_index, row) in features.chunks_exact(stride).enumerate() {
        for (recipe_index, (recipe, centers, output)) in plans.iter_mut().enumerate() {
            let Some(value) = recipe.evaluate_row(row, centers) else {
                return Ok(Err(RecipeBatchRejection {
                    row: row_index,
                    recipe: recipe_index,
                }));
            };
            output.push(value);
        }
    }
    Ok(Ok(plans
        .into_iter()
        .map(|(_, _, values)| into_values(values))
        .collect()))
}

/// Consume a fitted signal while its existing column or temporary replay
/// buffer is live. The consumer cannot return a borrow of that signal.
pub fn with_resident_fitted_signal<T>(
    matrix: &CpuPrecisionMatrix,
    recipe: &Recipe,
    centers: &[Option<f64>],
    consume: impl FnOnce(CpuPrecisionSlice<'_>) -> T,
) -> OrchestratorResult<Result<T, usize>> {
    recipe.validate_fitted_shape(matrix.cols(), centers)?;
    let rows = usize::try_from(matrix.rows())
        .map_err(|_| OrchestratorError::InvalidPlan("recipe row count overflow"))?;
    if rows > MAX_CANDIDATE_ROWS {
        return Err(OrchestratorError::InvalidPlan(
            "resident recipe row budget exceeded",
        ));
    }
    if let Some(column) = recipe.direct_column(matrix).filter(|_| centers == [None]) {
        return Ok(Ok(consume(matrix.column(column))));
    }
    match matrix.profile() {
        PrecisionProfile::Fp32 | PrecisionProfile::Mixed => {
            Ok(replay_resident::<f32>(matrix, rows, recipe, centers)?
                .map(|values| consume(CpuPrecisionSlice::F32(&values))))
        }
        PrecisionProfile::Fp64 => Ok(replay_resident::<f64>(matrix, rows, recipe, centers)?
            .map(|values| consume(CpuPrecisionSlice::F64(&values)))),
    }
}

fn replay_resident<T: RecipeValue>(
    matrix: &CpuPrecisionMatrix,
    rows: usize,
    recipe: &Recipe,
    centers: &[Option<f64>],
) -> OrchestratorResult<Result<Vec<T>, usize>> {
    let centers = recipe.fitted_centers::<T>(centers)?;
    let mut columns = [&[][..]; MAX_TERMS];
    for (column, term) in columns.iter_mut().zip(&recipe.terms) {
        *column = T::column(matrix, term.column as usize).ok_or(OrchestratorError::InvalidPlan(
            "recipe column precision mismatch",
        ))?;
    }
    let mut signal = reserve_signal(rows)?;
    Ok(append_columns(&mut signal, recipe, &columns, &centers).map(|()| signal))
}

/// Score a replay against the current Core target using its native result lane.
pub fn score_resident_fitted_pearson(
    matrix: &CpuPrecisionMatrix,
    recipe: &Recipe,
    centers: &[Option<f64>],
) -> OrchestratorResult<Result<f64, usize>> {
    if matrix.target_has_nonfinite() {
        return Err(OrchestratorError::InvalidPlan(
            "recipe scoring requires a finite target",
        ));
    }
    let score = match with_resident_fitted_signal(matrix, recipe, centers, |signal| {
        score_precision_signal(
            matrix.profile(),
            signal,
            matrix.target(),
            MetricKernel::Pearson,
            2,
            false,
        )
    })? {
        Ok(score) => score?,
        Err(row) => return Ok(Err(row)),
    };
    Ok(Ok(match score {
        CpuPrecisionScalar::F32(score) => f64::from(score),
        CpuPrecisionScalar::F64(score) => score,
    }))
}

#[cfg(test)]
mod fitted_signal_tests {
    use super::*;

    #[test]
    fn discovery_budget_uses_storage_width_and_independent_input_limit() {
        use PrecisionProfile::{Fp32, Fp64, Mixed};
        let ceiling = DEFAULT_UNRANKED_HOST_STORAGE_BUDGET_BYTES as usize;
        assert!(DiscoveryBudget::new(0).is_err());
        assert!(DiscoveryBudget::new(ceiling + 1).is_err());
        let budget = DiscoveryBudget::new(ceiling).unwrap();
        assert_eq!(budget.row_limit(Fp32, 1, 100_000).unwrap().0, 1342);
        assert_eq!(budget.row_limit(Mixed, 1, 100_000).unwrap().0, 1342);
        assert_eq!(budget.row_limit(Fp64, 1, 100_000).unwrap().0, 671);
        assert_eq!(budget.row_limit(Mixed, 100_000, 1).unwrap().0, 100);
        for (cols, count) in [(0, 1), (1, 0), (1, 100_001), (u32::MAX, 1), (1, usize::MAX)] {
            assert!(budget.row_limit(Fp32, cols, count).is_err());
        }
        assert!(DiscoveryBudget::default().row_limit(Fp32, 1, 1025).is_err());
        assert_eq!(
            DiscoveryBudget::default()
                .row_limit(Fp32, 1, 1024)
                .unwrap()
                .0,
            9765
        );
    }

    #[test]
    fn declared_width_is_admitted_before_device_evaluation() {
        let matrix = || {
            CpuPrecisionMatrix::from_row_major_f64(
                PrecisionProfile::Mixed,
                2,
                1,
                vec![1., -1.],
                vec![2., 3.],
            )
            .unwrap()
        };
        let declarations = [Recipe {
            terms: vec![Term {
                column: 0,
                transform: Transform::Log,
                center: false,
            }],
            combiners: vec![],
            output: Transform::Identity,
        }];
        let too_small = DiscoveryBudget::new(7).unwrap();
        assert!(project_discovery_with_budget(matrix(), &declarations, too_small).is_err());
        assert!(project_with_device_budget::<OrchestratorError>(
            matrix(),
            &declarations,
            too_small,
            |_, _, _| panic!("over-budget dispatch")
        )
        .is_err());
        let exact = DiscoveryBudget::new(8).unwrap();
        let core = project_discovery_with_budget(matrix(), &declarations, exact).unwrap();
        let device = project_with_device_budget::<OrchestratorError>(
            matrix(),
            &declarations,
            exact,
            |_, _, _| Ok(Some(1)),
        )
        .unwrap();
        assert_eq!(core.fits, [Err(1)]);
        assert_eq!(device.fits, core.fits);
    }

    #[test]
    fn column_dispatch_matches_checked_row_evaluation() {
        fn check<T: RecipeValue>(input: &[T], mean: T) {
            let mut columns = [&[][..]; MAX_TERMS];
            columns[0] = input;
            for transform in [
                Transform::Identity,
                Transform::Log,
                Transform::Exp,
                Transform::Sqrt,
                Transform::Tanh,
                Transform::Sigmoid,
                Transform::Square,
                Transform::Negate,
                Transform::Abs,
                Transform::Inverse,
                Transform::Cube,
                Transform::Relu,
                Transform::LeakyRelu(0.01),
                Transform::GeluTanh,
                Transform::Silu,
                Transform::Softplus,
            ] {
                for (center, output) in [
                    (false, Transform::Identity),
                    (true, Transform::Identity),
                    (false, Transform::Negate),
                ] {
                    let recipe = Recipe {
                        terms: vec![Term {
                            column: 0,
                            transform,
                            center,
                        }],
                        combiners: vec![],
                        output,
                    };
                    let mut centers = [None; MAX_TERMS];
                    centers[0] = center.then_some(mean);
                    let mut actual = vec![mean];
                    let expected: Vec<_> = (0..input.len())
                        .map_while(|row| recipe.evaluate_row(&input[row..], &centers))
                        .collect();
                    let result = append_columns(&mut actual, &recipe, &columns, &centers);
                    let bits = |value: &T| Into::<f64>::into(*value).to_bits();
                    if expected.len() < input.len() {
                        assert_eq!(result, Err(expected.len()));
                        assert_eq!(actual.len(), 1);
                        assert_eq!(bits(&actual[0]), bits(&mean));
                        // Rollback hides the successfully evaluated prefix.
                        // Append it alone to check every value independently.
                        let mut prefix = columns;
                        prefix[0] = &input[..expected.len()];
                        append_columns(&mut actual, &recipe, &prefix, &centers).unwrap();
                    } else {
                        result.unwrap();
                    }
                    assert_eq!(bits(&actual[0]), bits(&mean));
                    assert!(actual[1..].iter().map(bits).eq(expected.iter().map(bits)));
                }
            }
        }
        check::<f32>(
            &[
                2.,
                0.125,
                -0.,
                0.,
                -12.,
                f32::MIN_POSITIVE,
                f32::MAX,
                f32::NAN,
            ],
            0.5,
        );
        check::<f64>(
            &[
                2.,
                0.125,
                -0.,
                0.,
                -12.,
                f64::MIN_POSITIVE,
                f64::MAX,
                f64::NAN,
            ],
            0.5,
        );
        check::<f32>(&[f32::NEG_INFINITY], 0.);
        check::<f64>(&[f64::INFINITY], 0.);
    }

    #[test]
    fn upload_fits_distinct_means_before_overwriting_source() {
        let term = |column, center| Term {
            column,
            center,
            transform: Transform::Identity,
        };
        let unary = |col, center| Recipe {
            terms: vec![term(col, center)],
            combiners: vec![],
            output: Transform::Identity,
        };
        let recipes = [
            unary(1, false),
            unary(2, true),
            unary(3, false),
            Recipe {
                terms: vec![term(0, true), term(1, false), term(0, true)],
                combiners: vec![Combiner::Add, Combiner::Add],
                output: Transform::Identity,
            },
        ];
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            // A complete first column is overwritten by the first accepted
            // projection. Its last consumer still needs the original mean.
            let original = vec![
                16777216.,
                1.,
                1.,
                5.,
                1.,
                2.,
                f64::NAN,
                0.,
                -16777216.,
                3.,
                4.,
                0.,
            ];
            let target = vec![1., -0., 3.];
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                3,
                4,
                original.clone(),
                target.clone(),
            )
            .unwrap();
            let (x, y) = if profile == PrecisionProfile::Fp64 {
                (
                    CpuPrecisionValues::F64(original),
                    CpuPrecisionValues::F64(target),
                )
            } else {
                (
                    CpuPrecisionValues::F32(original.iter().map(|v| *v as f32).collect()),
                    CpuPrecisionValues::F32(target.iter().map(|v| *v as f32).collect()),
                )
            };
            let address = |v: &CpuPrecisionValues| match v {
                CpuPrecisionValues::F32(x) => x.as_ptr().cast::<()>(),
                CpuPrecisionValues::F64(x) => x.as_ptr().cast::<()>(),
            };
            let (ptr_x, ptr_y) = (address(&x), address(&y));
            let expected_mean = match profile {
                PrecisionProfile::Fp32 => 0.,
                PrecisionProfile::Mixed => f64::from(1.0f32 / 3.),
                PrecisionProfile::Fp64 => 1.0 / 3.,
            };
            let calls = std::cell::Cell::new(0);
            let mut eval = |recipe: &Recipe,
                            means: &[Option<f64>],
                            out: DeviceSignal<'_>|
             -> OrchestratorResult<Option<usize>> {
                let call = calls.get();
                calls.set(call + 1);
                assert!(std::ptr::eq(recipe, &recipes[[0, 2, 3][call]]));
                if call == 2 {
                    assert_eq!(means, &[Some(expected_mean), None, Some(expected_mean)]);
                } else {
                    assert_eq!(means, &[None]);
                }
                // A partial signal on rejection must not leak to the result.
                let raw = [[-0., 2., 3.], [91., 92., 93.], [4., 5., 6.]][call];
                match out {
                    DeviceSignal::F32(x) => x.copy_from_slice(&raw.map(|x| x as f32)),
                    DeviceSignal::F64(x) => x.copy_from_slice(&raw),
                }
                Ok((call == 1).then_some(1))
            };
            let result = project_uploaded_with_device_budget(
                profile,
                3,
                4,
                (x, y),
                &recipes,
                DiscoveryBudget::default(),
                &mut eval,
            )
            .unwrap();
            assert_eq!(address(&result.features), ptr_x);
            assert_eq!(address(&result.target), ptr_y);
            assert_eq!(result.fits[1], Err(0));
            assert_eq!(result.fits[2], Err(1));
            assert_eq!(calls.get(), 3);
            calls.set(0);
            let oracle = project_with_device(matrix, &recipes, eval).unwrap();
            assert_eq!(result.fits, oracle.fits);
            assert_eq!(result.features, oracle.features);
            assert_eq!(result.target, oracle.target);
            assert_eq!(calls.get(), 3);
            let bits = match result.features {
                CpuPrecisionValues::F32(v) => v.into_iter().map(f64::from).collect(),
                CpuPrecisionValues::F64(v) => v,
            };
            assert_eq!(bits, [-0., 4., 2., 5., 3., 6.]);
            assert!(bits[0].is_sign_negative());
        }
    }

    #[test]
    fn projection_storage_never_pins_oversized_source_or_exposes_rejected_rows() {
        let mut padded = Vec::with_capacity(1024);
        padded.resize(6, 123f32);
        let mut projection = ProjectionBuffer::with_storage(3, 2, Some(padded)).unwrap();
        assert_eq!(projection.features, vec![0.; 6]);
        assert_eq!(projection.features.capacity(), 6);
        projection.push(Err(2));
        projection.push(Err(1));
        assert!(projection.finish().0.is_empty());
        let wrong = ProjectionBuffer::with_storage(2, 2, Some(vec![7.; 6])).unwrap();
        assert_eq!(wrong.features, vec![0.; 4]);
    }

    #[test]
    fn uncentered_device_projection_matches_the_resident_fitter() {
        let unary = |column, transform| Recipe {
            terms: vec![Term {
                column,
                transform,
                center: false,
            }],
            combiners: vec![],
            output: Transform::Identity,
        };
        let declarations = [
            unary(1, Transform::Inverse),
            unary(0, Transform::Identity),
            Recipe {
                terms: vec![
                    Term {
                        column: 0,
                        transform: Transform::Square,
                        center: false,
                    },
                    Term {
                        column: 1,
                        transform: Transform::Identity,
                        center: false,
                    },
                ],
                combiners: vec![Combiner::Add],
                output: Transform::Relu,
            },
        ];
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let tiny = 1.0 + f64::EPSILON;
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                2,
                2,
                vec![-0., 2., tiny, 0.],
                vec![-0., tiny],
            )
            .unwrap();
            let target = if profile == PrecisionProfile::Fp64 {
                CpuPrecisionValues::F64(vec![-0., tiny])
            } else {
                CpuPrecisionValues::F32(vec![-0., tiny as f32])
            };
            let expected = project_discovery(matrix, &declarations).unwrap();
            let mut calls = 0;
            let result = project_uploaded_with_device_budget::<OrchestratorError>(
                profile,
                2,
                2,
                (
                    if profile == PrecisionProfile::Fp64 {
                        CpuPrecisionValues::F64(vec![-0., 2., tiny, 0.])
                    } else {
                        CpuPrecisionValues::F32(vec![-0., 2., tiny as f32, 0.])
                    },
                    target,
                ),
                &declarations,
                DiscoveryBudget::default(),
                |recipe, means, signal| {
                    assert!(std::ptr::eq(recipe, &declarations[calls]));
                    assert_eq!(means.len(), recipe.terms.len());
                    assert!(means.iter().all(Option::is_none));
                    calls += 1;
                    if calls == 1 {
                        return Ok(Some(1));
                    }
                    let values = if calls == 2 {
                        [-0., tiny]
                    } else {
                        [2., tiny * tiny]
                    };
                    match signal {
                        DeviceSignal::F32(out) => out.copy_from_slice(&values.map(|v| v as f32)),
                        DeviceSignal::F64(out) => out.copy_from_slice(&values),
                    }
                    Ok(None)
                },
            )
            .unwrap();
            assert_eq!(calls, 3);
            assert_eq!(result.fits, expected.fits);
            for (actual, reference) in [
                (result.features, expected.features),
                (result.target, expected.target),
            ] {
                match (actual, reference) {
                    (CpuPrecisionValues::F32(a), CpuPrecisionValues::F32(b)) => assert!(a
                        .into_iter()
                        .map(f32::to_bits)
                        .eq(b.into_iter().map(f32::to_bits))),
                    (CpuPrecisionValues::F64(a), CpuPrecisionValues::F64(b)) => assert!(a
                        .into_iter()
                        .map(f64::to_bits)
                        .eq(b.into_iter().map(f64::to_bits))),
                    _ => panic!("changed projection precision"),
                }
            }
        }
    }

    #[test]
    fn uploaded_projection_checks_every_declaration_before_dispatch() {
        let recipe = |column, center| Recipe {
            terms: vec![Term {
                column,
                transform: Transform::Square,
                center,
            }],
            combiners: vec![],
            output: Transform::Identity,
        };
        let run = |last, target, bytes| match project_uploaded_with_device_budget::<OrchestratorError>(
            PrecisionProfile::Mixed,
            2,
            1,
            (CpuPrecisionValues::F32(vec![1., 2.]), target),
            &[recipe(0, false), last],
            DiscoveryBudget::new(bytes).unwrap(),
            |_, _, _| panic!("invalid family reached device"),
        ) {
            Ok(_) => panic!("invalid family was accepted"),
            Err(error) => error,
        };
        let good = || CpuPrecisionValues::F32(vec![0., 1.]);
        for (last, target, bytes, reason) in [
            (recipe(0, false), good(), 15, "projection_bytes"),
            (
                recipe(0, false),
                CpuPrecisionValues::F32(vec![0.]),
                16,
                "target length",
            ),
            (
                recipe(0, false),
                CpuPrecisionValues::F64(vec![0., 1.]),
                16,
                "target precision",
            ),
            (
                recipe(1, false),
                CpuPrecisionValues::F32(vec![0., f32::INFINITY]),
                16,
                "finite target",
            ),
            (recipe(1, false), good(), 16, "arity or column"),
            (recipe(1, true), good(), 16, "arity or column"),
        ] {
            let error = run(last, target, bytes);
            assert!(
                matches!(error, OrchestratorError::InvalidPlan(message) if message.contains(reason)),
                "expected {reason}, got {error:?}"
            );
        }
    }

    #[test]
    fn device_projection_preserves_lanes_centers_and_rejection_order() {
        let centered = || Recipe {
            terms: vec![Term {
                column: 0,
                transform: Transform::Square,
                center: true,
            }],
            combiners: vec![],
            output: Transform::Identity,
        };
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let matrix =
                CpuPrecisionMatrix::from_row_major_f64(profile, 2, 1, vec![1., 3.], vec![8., -2.])
                    .unwrap();
            let mut calls = 0;
            let declarations = [centered(), centered(), centered()];
            let projected = project_with_device::<OrchestratorError>(
                matrix,
                &declarations,
                |_, means, signal| {
                    calls += 1;
                    assert_eq!(means, &[Some(2.)]);
                    if calls == 2 {
                        return Ok(Some(1));
                    }
                    match signal {
                        DeviceSignal::F32(out) => {
                            assert_ne!(profile, PrecisionProfile::Fp64);
                            out.copy_from_slice(&[calls as f32, -0.]);
                        }
                        DeviceSignal::F64(out) => {
                            assert_eq!(profile, PrecisionProfile::Fp64);
                            out.copy_from_slice(&[calls as f64, -0.]);
                        }
                    }
                    Ok(None)
                },
            )
            .unwrap();
            assert_eq!(
                projected.fits,
                [Ok(vec![Some(2.)]), Err(1), Ok(vec![Some(2.)])]
            );
            match projected.features {
                CpuPrecisionValues::F32(x) => assert_eq!(x, [1., 3., -0., -0.]),
                CpuPrecisionValues::F64(x) => assert_eq!(x, [1., 3., -0., -0.]),
            }
        }
    }

    #[test]
    fn device_projection_cannot_convert_transport_errors_to_rejections() {
        let recipe = Recipe {
            terms: vec![Term {
                column: 0,
                transform: Transform::Identity,
                center: false,
            }],
            combiners: vec![],
            output: Transform::Identity,
        };
        let input = |target| {
            CpuPrecisionMatrix::from_row_major_f64(
                PrecisionProfile::Fp64,
                2,
                1,
                vec![1., 3.],
                vec![8., target],
            )
            .unwrap()
        };
        let declarations = std::slice::from_ref(&recipe);
        assert!(project_with_device::<OrchestratorError>(
            input(f64::NAN),
            declarations,
            |_, _, _| panic!("target must be checked first"),
        )
        .is_err());
        assert!(
            project_with_device::<OrchestratorError>(input(1.), declarations, |_, _, _| Ok(Some(
                2
            )),)
            .is_err()
        );
        assert!(matches!(
            project_with_device(input(1.), declarations, |_, _, _| Err(
                OrchestratorError::Unsupported("transport")
            ),),
            Err(OrchestratorError::Unsupported("transport"))
        ));
    }

    #[test]
    fn resident_projection_rolls_back_cached_partial_columns_in_place() {
        let term = |column| Term {
            column,
            transform: Transform::Identity,
            center: false,
        };
        let shared = Term {
            column: 0,
            transform: Transform::Softplus,
            center: true,
        };
        let ratio = |column| Recipe {
            terms: vec![shared, term(column)],
            combiners: vec![Combiner::Divide],
            output: Transform::Identity,
        };
        let declarations = [
            ratio(1),
            ratio(4),
            ratio(2),
            Recipe {
                terms: vec![term(0)],
                combiners: vec![],
                output: Transform::Identity,
            },
            ratio(3),
            ratio(5),
            ratio(3),
        ];
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let input = || {
                CpuPrecisionMatrix::from_row_major_f64(
                    profile,
                    4,
                    6,
                    vec![
                        -0., 0., 1., 1., 2., -1., -1., 1., 1., 1., 3., 4., 1., 1., 0., 1., 4., 3.,
                        2., 1., 1., 0., 5., 2.,
                    ],
                    vec![4., 3., 2., 1.],
                )
                .unwrap()
            };
            let width = if profile == PrecisionProfile::Fp64 {
                8
            } else {
                4
            };
            let bytes = width * 4 * declarations.len();
            assert!(project_resident_discovery(
                input(),
                &declarations,
                DiscoveryBudget::new(bytes - 1).unwrap()
            )
            .is_err());
            let actual = project_resident_discovery(
                input(),
                &declarations,
                DiscoveryBudget::new(bytes).unwrap(),
            )
            .unwrap()
            .unwrap();
            let fitted = || Ok(vec![Some(0.5), None]);
            assert_eq!(
                actual.fits,
                [
                    Err(0),
                    fitted(),
                    Err(2),
                    Ok(vec![None]),
                    Err(3),
                    fitted(),
                    Err(3)
                ]
            );
            let reference = project_discovery(input(), &declarations).unwrap();
            assert_eq!(actual.fits, reference.fits);
            assert_eq!(actual.matrix.cols(), 3);
            let expected = match reference.features {
                CpuPrecisionValues::F32(x) => {
                    CpuPrecisionMatrix::from_row_major_f32(profile, 4, 3, x, vec![4., 3., 2., 1.])
                }
                CpuPrecisionValues::F64(x) => {
                    CpuPrecisionMatrix::from_row_major_f64(profile, 4, 3, x, vec![4., 3., 2., 1.])
                }
            }
            .unwrap();
            for col in 0..3 {
                assert_eq!(actual.matrix.column_facts(col), expected.column_facts(col));
                if profile == PrecisionProfile::Fp64 {
                    assert!(actual
                        .matrix
                        .column_f64(col)
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(expected
                            .column_f64(col)
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())));
                } else {
                    assert!(actual
                        .matrix
                        .column_f32(col)
                        .unwrap()
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(expected
                            .column_f32(col)
                            .unwrap()
                            .iter()
                            .map(|v| v.to_bits())));
                }
            }
        }
    }

    #[test]
    fn projection_compacts_columns_without_widening_or_losing_signed_zero() {
        let unary = |column, transform| Recipe {
            terms: vec![Term {
                column,
                transform,
                center: false,
            }],
            combiners: vec![],
            output: Transform::Identity,
        };
        let declarations = [
            unary(1, Transform::Log),
            unary(0, Transform::Identity),
            unary(1, Transform::Inverse),
            unary(1, Transform::Negate),
            unary(0, Transform::Sqrt),
        ];
        let tiny = 1.0 + f64::EPSILON;
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let input = || {
                CpuPrecisionMatrix::from_row_major_f64(
                    profile,
                    3,
                    2,
                    vec![tiny, 1.0, -0.0, -1.0, -2.0, 0.0],
                    vec![0.0, tiny, -1.0],
                )
                .unwrap()
            };
            let matrix = input();
            let original_target = match matrix.target() {
                CpuPrecisionSlice::F32(values) => values.as_ptr() as usize,
                CpuPrecisionSlice::F64(values) => values.as_ptr() as usize,
            };
            let projection = project_discovery(matrix, &declarations).unwrap();
            assert_eq!(
                projection.fits,
                [Err(1), Ok(vec![None]), Err(2), Ok(vec![None]), Err(2)]
            );
            let direct =
                project_resident_discovery(input(), &declarations, DiscoveryBudget::default())
                    .unwrap()
                    .unwrap();
            assert_eq!(direct.fits, projection.fits);
            assert_eq!(direct.matrix.cols(), 2);
            assert!(project_resident_discovery(
                input(),
                &declarations[..1],
                DiscoveryBudget::default()
            )
            .unwrap()
            .is_none());
            let expected = [tiny, -1.0, -0.0, 1.0, -2.0, -0.0];
            match (projection.features, projection.target) {
                (CpuPrecisionValues::F32(x), CpuPrecisionValues::F32(y)) => {
                    assert_ne!(profile, PrecisionProfile::Fp64);
                    assert_eq!(
                        x.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                        expected.map(|v| (v as f32).to_bits())
                    );
                    for col in 0..2 {
                        let actual = direct.matrix.column_f32(col).unwrap();
                        for (row, value) in actual.iter().enumerate() {
                            assert_eq!(value.to_bits(), x[2 * row + col].to_bits());
                        }
                    }
                    assert_eq!(original_target, y.as_ptr() as usize);
                }
                (CpuPrecisionValues::F64(x), CpuPrecisionValues::F64(y)) => {
                    assert_eq!(profile, PrecisionProfile::Fp64);
                    assert_eq!(
                        x.iter().copied().map(f64::to_bits).collect::<Vec<_>>(),
                        expected.map(f64::to_bits)
                    );
                    for col in 0..2 {
                        let actual = direct.matrix.column_f64(col).unwrap();
                        for (row, value) in actual.iter().enumerate() {
                            assert_eq!(value.to_bits(), x[2 * row + col].to_bits());
                        }
                    }
                    assert_eq!(original_target, y.as_ptr() as usize);
                }
                _ => panic!("projection changed the target lane"),
            }
        }
    }

    #[test]
    fn identity_adaptive_mi_tracks_current_target_in_joint_scoring() {
        let term = |column| Term {
            column,
            transform: Transform::Identity,
            center: false,
        };
        let unary = |term| Recipe {
            terms: vec![term],
            combiners: vec![],
            output: Transform::Identity,
        };
        let metrics = [
            MetricKernel::Pearson,
            MetricKernel::MutualInfo,
            MetricKernel::R2,
            MetricKernel::Spearman,
        ];
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let x = (0..257).map(|i| (i % 11) as f64 - 4.).collect::<Vec<_>>();
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                x.len() as u64,
                3,
                x.iter()
                    .enumerate()
                    .flat_map(|(i, &v)| [2., v, if i == 4 { f64::NAN } else { v }])
                    .collect(),
                x.clone(),
            )
            .unwrap();
            let recipes = vec![
                unary(term(1)),
                unary(Term {
                    center: true,
                    ..term(1)
                }),
                unary(Term {
                    transform: Transform::Square,
                    ..term(1)
                }),
                Recipe {
                    terms: vec![term(1), term(0)],
                    combiners: vec![Combiner::Subtract],
                    output: Transform::Identity,
                },
                Recipe {
                    output: Transform::Square,
                    ..unary(term(1))
                },
                unary(term(2)),
            ];
            let eager = score(&matrix, &recipes, &metrics, 96).unwrap();
            let mut compiled =
                CompiledRecipes::new_with_parallel_groups(matrix, recipes, metrics.to_vec(), 96, 2)
                    .unwrap();
            let verify = |compiled: &CompiledRecipes, results: &[CandidateResult]| {
                assert_eq!(results[5], Err(4));
                for (recipe, result) in compiled.recipes.iter().zip(&results[..5]) {
                    let (centers, scores) = result.as_ref().unwrap();
                    let expected =
                        with_resident_fitted_signal(&compiled.matrix, recipe, centers, |signal| {
                            metrics.map(|metric| {
                                match score_precision_signal(
                                    profile,
                                    signal,
                                    compiled.matrix.target(),
                                    metric,
                                    96,
                                    false,
                                )
                                .unwrap()
                                {
                                    CpuPrecisionScalar::F32(v) => f64::from(v).to_bits(),
                                    CpuPrecisionScalar::F64(v) => v.to_bits(),
                                }
                            })
                        })
                        .unwrap()
                        .unwrap();
                    assert!(scores.iter().map(|v| v.to_bits()).eq(expected));
                }
            };
            assert!(eager[0].as_ref().unwrap().1[1] > 0.);
            verify(&compiled, &eager);
            let current = compiled.analyze().unwrap();
            verify(&compiled, &current);
            let rows = x.len();
            for (target, expected_identity_mi) in [
                (vec![0.; rows], 0.0),
                (x, eager[0].as_ref().unwrap().1[1]),
                (vec![f64::NAN; rows], eager[0].as_ref().unwrap().1[1]),
            ] {
                let invalid = !target[0].is_finite();
                let update = match profile {
                    PrecisionProfile::Fp64 => compiled.replace_target_f64(target),
                    _ => {
                        compiled.replace_target_f32(target.into_iter().map(|x| x as f32).collect())
                    }
                };
                assert_eq!(update.is_err(), invalid);
                let current = compiled.analyze().unwrap();
                verify(&compiled, &current);
                assert_eq!(
                    current[0].as_ref().unwrap().1[1].to_bits(),
                    expected_identity_mi.to_bits()
                );
            }
        }
    }

    #[test]
    fn finite_identity_reuses_the_typed_column_with_its_zero_signs() {
        let recipe = Recipe {
            terms: vec![Term {
                column: 1,
                transform: Transform::Identity,
                center: false,
            }],
            combiners: Vec::new(),
            output: Transform::Identity,
        };
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                3,
                2,
                vec![1.0, -0.0, 2.0, 0.0, 3.0, 4.0],
                vec![3.0, 5.0, 1.0],
            )
            .unwrap();
            with_resident_fitted_signal(&matrix, &recipe, &[None], |signal| {
                match (signal, matrix.column(1)) {
                    (CpuPrecisionSlice::F32(signal), CpuPrecisionSlice::F32(column)) => {
                        assert!(std::ptr::eq(signal, column));
                        assert_eq!(signal[0].to_bits(), (-0.0_f32).to_bits());
                        assert_eq!(signal[1].to_bits(), 0.0_f32.to_bits());
                    }
                    (CpuPrecisionSlice::F64(signal), CpuPrecisionSlice::F64(column)) => {
                        assert!(std::ptr::eq(signal, column));
                        assert_eq!(signal[0].to_bits(), (-0.0_f64).to_bits());
                        assert_eq!(signal[1].to_bits(), 0.0_f64.to_bits());
                    }
                    _ => panic!("fitted signal had a different storage width"),
                }
            })
            .unwrap()
            .unwrap();
            assert!(with_resident_fitted_signal(&matrix, &recipe, &[Some(1.0)], |_| ()).is_err());
        }
    }
}

#[cfg(test)]
mod allocation_tests {
    use super::*;

    fn unary(transform: Transform) -> Recipe {
        Recipe {
            terms: vec![Term {
                column: 0,
                transform,
                center: false,
            }],
            combiners: vec![],
            output: Transform::Identity,
        }
    }

    fn scratch_counts(scratch: &ScoreScratch) -> (usize, usize, usize, usize) {
        fn counts<T>(scratch: &TypedScoreScratch<T>) -> (usize, usize, usize, usize) {
            let capacities = std::iter::once(&scratch.first)
                .chain(&scratch.additional)
                .map(|group| group.signal.capacity());
            (
                scratch.additional.len() + 1,
                capacities.clone().sum(),
                capacities.filter(|capacity| *capacity > 0).count(),
                scratch.shared.as_ref().map_or(0, |term| term.values.len()),
            )
        }
        match scratch {
            ScoreScratch::F32(value) => counts(value),
            ScoreScratch::F64(value) => counts(value),
        }
    }

    #[test]
    fn reserve_signal_only_when_some_recipe_can_need_it() {
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let features = vec![-0.0, 1.0, 2.0, 4.0];
            let target = vec![1.0, 4.0, -2.0, 8.0];
            let matrix = CpuPrecisionMatrix::from_row_major_f64(
                profile,
                4,
                1,
                features.clone(),
                target.clone(),
            )
            .unwrap();
            let metrics = vec![MetricKernel::Pearson];
            let mut identities =
                CompiledRecipes::new(matrix, vec![unary(Transform::Identity)], metrics.clone(), 8)
                    .unwrap();
            assert_eq!(scratch_counts(&identities.scratch), (1, 0, 0, 0));
            let matrix =
                CpuPrecisionMatrix::from_row_major_f64(profile, 4, 1, features, target.clone())
                    .unwrap();
            let mut mixed = CompiledRecipes::new(
                matrix,
                vec![unary(Transform::Identity), unary(Transform::Square)],
                metrics,
                8,
            )
            .unwrap();
            let (groups, capacity, allocated, shared) = scratch_counts(&mixed.scratch);
            assert_eq!((groups, allocated, shared), (1, 1, 0));
            assert!(capacity >= 4);
            assert_eq!(
                identities.analyze().unwrap()[0],
                mixed.analyze().unwrap()[0]
            );
            if profile == PrecisionProfile::Fp64 {
                identities.replace_target_f64(target).unwrap();
            } else {
                identities
                    .replace_target_f32(target.into_iter().map(|v| v as f32).collect())
                    .unwrap();
            }
            assert_eq!(
                identities.analyze().unwrap()[0],
                mixed.analyze().unwrap()[0]
            );
            assert_eq!(scratch_counts(&identities.scratch), (1, 0, 0, 0));
        }
    }

    #[test]
    fn parallel_groups_share_one_term_and_reserve_only_needed_signals() {
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            pool.install(|| {
                let matrix = CpuPrecisionMatrix::from_row_major_f64(
                    PrecisionProfile::Fp64,
                    3,
                    1,
                    vec![1.0, 2.0, 3.0],
                    vec![3.0, 5.0, 1.0],
                )
                .unwrap();
                let recipes = [
                    Transform::Identity,
                    Transform::Identity,
                    Transform::Softplus,
                    Transform::Softplus,
                    Transform::Softplus,
                    Transform::Softplus,
                    Transform::Identity,
                ]
                .into_iter()
                .map(unary)
                .collect();
                let mut compiled = CompiledRecipes::new_with_parallel_groups(
                    matrix,
                    recipes,
                    vec![MetricKernel::Pearson],
                    8,
                    4,
                )
                .unwrap();
                let before = scratch_counts(&compiled.scratch);
                assert_eq!((before.0, before.3), (workers, 3));
                assert_eq!(before.2, if workers == 4 { 2 } else { 1 });
                assert_eq!(compiled.analyze().unwrap().len(), 7);
                assert_eq!(scratch_counts(&compiled.scratch), before);
            });
        }
    }

    #[test]
    fn grouped_spearman_uses_the_current_target_for_direct_and_fitted_signals() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            let x = [-3.0, -0.0, 0.0, 0.5, 1.0, 1.0, 5.0, 9.0];
            let matrix =
                CpuPrecisionMatrix::from_row_major_f64(profile, 8, 1, x.to_vec(), x.to_vec())
                    .unwrap();
            let recipes = [
                Transform::Log,
                Transform::Identity,
                Transform::Softplus,
                Transform::Softplus,
                Transform::Negate,
                Transform::Softplus,
                Transform::Softplus,
                Transform::Sqrt,
            ]
            .map(unary);
            let metrics = [MetricKernel::Spearman, MetricKernel::Pearson];
            let mut compiled = pool.install(|| {
                CompiledRecipes::new_with_parallel_groups(
                    matrix,
                    Vec::from(recipes),
                    metrics.to_vec(),
                    8,
                    4,
                )
                .unwrap()
            });
            let layout = scratch_counts(&compiled.scratch);
            assert_eq!((layout.0, layout.3), (4, 8));
            for sign in [1.0, -1.0] {
                if sign < 0.0 {
                    let updated = x.map(|v| -v);
                    if profile == PrecisionProfile::Fp64 {
                        compiled.replace_target_f64(updated.to_vec()).unwrap();
                    } else {
                        compiled
                            .replace_target_f32(updated.map(|v| v as f32).to_vec())
                            .unwrap();
                    }
                }
                let expected: Vec<_> = compiled
                    .recipes
                    .iter()
                    .map(|recipe| {
                        score(&compiled.matrix, std::slice::from_ref(recipe), &metrics, 8)
                            .unwrap()
                            .pop()
                            .unwrap()
                    })
                    .collect();
                let actual = pool.install(|| compiled.analyze().unwrap());
                assert_eq!(actual[0], Err(0));
                assert_eq!(actual[7], Err(0));
                assert_eq!(actual[1].as_ref().unwrap().1[0], sign);
                assert_eq!(actual[4].as_ref().unwrap().1[0], -sign);
                assert_eq!(actual, expected);
                let invalid = if profile == PrecisionProfile::Fp64 {
                    compiled.replace_target_f64(vec![f64::NAN; 8])
                } else {
                    compiled.replace_target_f32(vec![f32::NAN; 8])
                };
                assert!(invalid.is_err());
                assert_eq!(actual, pool.install(|| compiled.analyze().unwrap()));
                assert_eq!(scratch_counts(&compiled.scratch), layout);
                assert!(compiled.matrix.adaptive_target().get().is_none());
            }
        }
    }

    #[test]
    fn only_an_accepted_fitted_signal_can_warm_target_order() {
        let matrix = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Mixed,
            4,
            1,
            vec![1.0, -2.0, 3.0, 4.0],
            vec![2.0, 3.0, 1.0, 4.0],
        )
        .unwrap();
        let metrics = [MetricKernel::Spearman, MetricKernel::MutualInfo];
        let rejected = score(&matrix, &[unary(Transform::Log)], &metrics, 8).unwrap();
        assert_eq!(rejected, [Err(1)]);
        assert!(matrix.adaptive_target().get().is_none());
        let mut compiled =
            CompiledRecipes::new(matrix, vec![unary(Transform::Square)], metrics.to_vec(), 8)
                .unwrap();
        let first = compiled.analyze().unwrap();
        assert!(first[0].is_ok());
        assert!(compiled.matrix.adaptive_target().get().is_some());
        assert!(compiled.replace_target_f32(vec![f32::INFINITY; 4]).is_err());
        assert!(compiled.matrix.adaptive_target().get().is_some());
        assert_eq!(first, compiled.analyze().unwrap());
        compiled
            .replace_target_f32(vec![4.0, 3.0, 2.0, 1.0])
            .unwrap();
        assert!(compiled.matrix.adaptive_target().get().is_none());
        assert_ne!(first, compiled.analyze().unwrap());
    }

    #[test]
    fn nonfinite_identity_still_reports_first_invalid_row() {
        let matrix = CpuPrecisionMatrix::from_row_major_f64(
            PrecisionProfile::Fp64,
            4,
            1,
            vec![1.0, f64::NAN, 2.0, f64::INFINITY],
            vec![0.0; 4],
        )
        .unwrap();
        let mut compiled = CompiledRecipes::new(
            matrix,
            vec![unary(Transform::Identity)],
            vec![MetricKernel::Pearson],
            8,
        )
        .unwrap();
        assert_eq!(compiled.analyze().unwrap(), vec![Err(1)]);
    }

    #[test]
    fn shared_native_transform_preserves_scores_and_the_first_rejection() {
        for profile in [
            PrecisionProfile::Fp32,
            PrecisionProfile::Mixed,
            PrecisionProfile::Fp64,
        ] {
            for (transform, center_cache, invalid) in [
                (Transform::Log, false, false),
                (Transform::Log, false, true),
                (Transform::Tanh, true, false),
            ] {
                let mut features = vec![1.0, 1.0, 2.0, 4.0, 4.0, 9.0, 8.0, 16.0];
                if invalid {
                    features[3] = -1.0;
                    features[6] = 0.0;
                }
                let matrix = CpuPrecisionMatrix::from_row_major_f64(
                    profile,
                    4,
                    2,
                    features,
                    vec![1.0, 4.0, 9.0, 2.0],
                )
                .unwrap();
                let shared = || {
                    let mut recipe = unary(transform);
                    recipe.terms[0].center = center_cache;
                    recipe
                };
                let mut interaction = shared();
                interaction.terms.push(Term {
                    column: 1,
                    transform: Transform::Sqrt,
                    center: false,
                });
                interaction.combiners.push(Combiner::Add);
                let mut inverse = shared();
                inverse.output = Transform::Negate;
                let mut squared = shared();
                squared.output = Transform::Square;
                let mut alternate_center = shared();
                alternate_center.terms[0].center = !center_cache;
                let recipes = vec![shared(), interaction, inverse, squared, alternate_center];
                let metrics = vec![
                    MetricKernel::Pearson,
                    MetricKernel::Spearman,
                    MetricKernel::MutualInfo,
                    MetricKernel::R2,
                ];
                let mut compiled = CompiledRecipes::new(matrix, recipes, metrics, 8).unwrap();
                let cached_rows = match &compiled.scratch {
                    ScoreScratch::F32(scratch) => scratch.shared.as_ref().unwrap().values.len(),
                    ScoreScratch::F64(scratch) => scratch.shared.as_ref().unwrap().values.len(),
                };
                assert_eq!(cached_rows, if invalid { 3 } else { 4 });
                for _ in 0..2 {
                    let reference =
                        score(&compiled.matrix, &compiled.recipes, &compiled.metrics, 8).unwrap();
                    let actual = compiled.analyze().unwrap();
                    if invalid {
                        assert_eq!(&actual[..4], &[Err(3), Err(1), Err(3), Err(3)]);
                    }
                    assert_eq!(actual, reference);
                    if !invalid {
                        assert_eq!(actual[0].as_ref().unwrap().0[0].is_some(), center_cache);
                    }
                    for (result, expected) in actual.into_iter().zip(reference) {
                        if let (Ok((_, result)), Ok((_, expected))) = (result, expected) {
                            assert_eq!(
                                result.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                        }
                    }
                    if profile == PrecisionProfile::Fp64 {
                        compiled
                            .replace_target_f64(vec![4.0, 3.0, 2.0, 1.0])
                            .unwrap();
                    } else {
                        compiled
                            .replace_target_f32(vec![4.0, 3.0, 2.0, 1.0])
                            .unwrap();
                    }
                }
            }
        }
    }
}
