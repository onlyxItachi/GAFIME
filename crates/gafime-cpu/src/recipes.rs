//! Bounded, ordered tabular feature recipes for the native FP64 Core route.

use gafime_orchestrator::{OrchestratorError, OrchestratorResult};
use gafime_types::PrecisionProfile;

use crate::kernels::{
    precision::{score_precision_signal_metrics_into, PrecisionScoreScratch},
    MetricKernel,
};
use crate::precision::{CpuPrecisionMatrix, CpuPrecisionSlice};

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

    fn evaluate(self, x: f64) -> Option<f64> {
        if !x.is_finite() {
            return None;
        }
        let result = match self {
            Self::Identity => x,
            Self::Log if x > 0.0 => x.ln(),
            Self::Exp => x.exp(),
            Self::Sqrt if x >= 0.0 => x.sqrt(),
            Self::Tanh => x.tanh(),
            Self::Sigmoid => sigmoid(x),
            Self::Square => x * x,
            Self::Negate => -x,
            Self::Abs => x.abs(),
            Self::Inverse if x != 0.0 => x.recip(),
            Self::Cube => (x * x) * x,
            Self::Relu if x < 0.0 => 0.0,
            Self::LeakyRelu(slope) if x < 0.0 => slope * x,
            Self::Relu | Self::LeakyRelu(_) => x,
            Self::GeluTanh if x <= -10.0 => -0.0,
            Self::GeluTanh if x >= 10.0 => x,
            Self::GeluTanh => {
                let scale = std::f64::consts::FRAC_2_SQRT_PI / std::f64::consts::SQRT_2;
                0.5 * x * (1.0 + (scale * (x + 0.044715 * x * x * x)).tanh())
            }
            Self::Silu => x * sigmoid(x),
            Self::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
            Self::Log | Self::Sqrt | Self::Inverse => return None,
        };
        result.is_finite().then_some(result)
    }
}

fn sigmoid(x: f64) -> f64 {
    if x < 0.0 {
        let e = x.exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + (-x).exp())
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

    fn evaluate(self, left: f64, right: f64) -> Option<f64> {
        let result = match self {
            Self::Multiply => left * right,
            Self::Add => left + right,
            Self::Subtract => left - right,
            Self::Divide if right != 0.0 => left / right,
            Self::Divide => return None,
            Self::Maximum => {
                if right > left {
                    right
                } else {
                    left
                }
            }
            Self::Minimum => {
                if right < left {
                    right
                } else {
                    left
                }
            }
        };
        result.is_finite().then_some(result)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Term {
    pub column: u32,
    pub transform: Transform,
    pub center: bool,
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

    fn columns<'a>(&self, matrix: &'a CpuPrecisionMatrix) -> OrchestratorResult<Vec<&'a [f64]>> {
        self.validate(matrix.cols())?;
        self.terms
            .iter()
            .map(|term| {
                matrix
                    .column_f64(term.column as usize)
                    .ok_or(OrchestratorError::InvalidPlan(
                        "recipe requires a valid FP64 feature column",
                    ))
            })
            .collect()
    }

    fn fit(&self, matrix: &CpuPrecisionMatrix) -> Vec<Option<f64>> {
        self.terms
            .iter()
            .map(|term| {
                term.center.then(|| {
                    matrix
                        .column_mean_f64(term.column as usize)
                        .unwrap_or(f64::NAN)
                })
            })
            .collect()
    }

    fn evaluate(&self, centers: &[Option<f64>], input: impl Fn(usize) -> f64) -> Option<f64> {
        let transformed = |index| {
            let x = input(index);
            let term: &Term = &self.terms[index];
            let centered = match centers[index] {
                Some(mean) => x - mean,
                None => x,
            };
            term.transform.evaluate(centered)
        };
        let mut value = transformed(0)?;
        for (offset, combiner) in self.combiners.iter().enumerate() {
            value = combiner.evaluate(value, transformed(offset + 1)?)?;
        }
        self.output.evaluate(value)
    }
}

type CandidateResult = Result<(Vec<Option<f64>>, Vec<f64>), usize>;

pub fn score(
    matrix: &CpuPrecisionMatrix,
    recipes: &[Recipe],
    metrics: &[MetricKernel],
    mi_bins: u32,
) -> OrchestratorResult<Vec<CandidateResult>> {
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
    if matrix.profile() != PrecisionProfile::Fp64 || matrix.target_has_nonfinite() {
        return Err(OrchestratorError::InvalidPlan(
            "recipe scoring requires FP64 input and a finite target",
        ));
    }
    let columns: Vec<_> = recipes
        .iter()
        .map(|recipe| recipe.columns(matrix))
        .collect::<OrchestratorResult<_>>()?;
    let mut signal = Vec::new();
    signal
        .try_reserve_exact(rows)
        .map_err(|_| OrchestratorError::InvalidPlan("cannot reserve recipe signal"))?;
    let mut scratch = PrecisionScoreScratch::new(PrecisionProfile::Fp64);
    let mut results = Vec::with_capacity(recipes.len());
    for (recipe, columns) in recipes.iter().zip(columns) {
        let centers = recipe.fit(matrix);
        signal.clear();
        let mut invalid_row = None;
        for (row, _) in columns[0].iter().enumerate() {
            let Some(value) = recipe.evaluate(&centers, |index| columns[index][row]) else {
                invalid_row = Some(row);
                break;
            };
            signal.push(value);
        }
        if let Some(row) = invalid_row {
            results.push(Err(row));
            continue;
        }
        let CpuPrecisionSlice::F64(scores) = score_precision_signal_metrics_into(
            PrecisionProfile::Fp64,
            CpuPrecisionSlice::F64(&signal),
            matrix.target(),
            metrics,
            mi_bins,
            false,
            &mut scratch,
        )?
        else {
            return Err(OrchestratorError::InvalidPlan(
                "unexpected recipe score precision",
            ));
        };
        results.push(Ok((centers, scores.to_vec())));
    }
    Ok(results)
}

pub fn apply(
    features: &[f64],
    cols: u32,
    recipe: &Recipe,
    centers: &[Option<f64>],
) -> OrchestratorResult<Result<Vec<f64>, usize>> {
    recipe.validate(cols)?;
    let stride = cols as usize;
    if features.is_empty()
        || !features.len().is_multiple_of(stride)
        || features.len() > MAX_INPUT_VALUES
    {
        return Err(OrchestratorError::InvalidPlan(
            "invalid recipe matrix shape",
        ));
    }
    if centers.len() != recipe.terms.len()
        || centers
            .iter()
            .zip(&recipe.terms)
            .any(|(mean, term)| match mean {
                Some(value) => !term.center || !value.is_finite(),
                None => term.center,
            })
    {
        return Err(OrchestratorError::InvalidPlan(
            "invalid fitted recipe means",
        ));
    }
    let mut signal = Vec::new();
    signal
        .try_reserve_exact(features.len() / stride)
        .map_err(|_| OrchestratorError::InvalidPlan("cannot reserve recipe signal"))?;
    for (index, row) in features.chunks_exact(stride).enumerate() {
        let Some(value) = recipe.evaluate(centers, |term| row[recipe.terms[term].column as usize])
        else {
            return Ok(Err(index));
        };
        signal.push(value);
    }
    Ok(Ok(signal))
}
