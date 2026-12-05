//! Explicit ordered target statistics preprocessing for numerical GAFIME inputs.

use arrow::{
    array::{Array, Float32Array, UInt32Array},
    datatypes::DataType,
    record_batch::RecordBatchReader,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyCapsule, PyList};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rustc_hash::FxHashMap;
use std::collections::hash_map::Entry;
use std::collections::TryReserveError;

use crate::{acquisition::import_stream, py_api::export_arrow_array};

const FITTED_STATE_TAG: &[u8; 8] = b"GAFOTS\x00\x01";
const FITTED_STATE_HEADER_BYTES: usize = 24;
const FITTED_STATE_RECORD_BYTES: usize = 20;

#[derive(Debug)]
enum OtsError {
    LengthMismatch,
    NonFiniteTarget(usize),
    WorkOverflow,
    WorkBudgetExceeded { updates: usize, limit: usize },
    InvalidFittedState(&'static str),
    Allocation(TryReserveError),
}

impl From<TryReserveError> for OtsError {
    fn from(error: TryReserveError) -> Self {
        Self::Allocation(error)
    }
}

impl From<OtsError> for PyErr {
    fn from(error: OtsError) -> Self {
        match error {
            OtsError::LengthMismatch => {
                PyValueError::new_err("categories and targets must have same length")
            }
            OtsError::NonFiniteTarget(row) => {
                PyValueError::new_err(format!("target at row {row} must be finite"))
            }
            OtsError::WorkOverflow => PyValueError::new_err("row/permutation count overflows"),
            OtsError::WorkBudgetExceeded { updates, limit } => PyValueError::new_err(format!(
                "ordered training needs {updates} row updates, exceeding max_ordered_updates={limit}"
            )),
            OtsError::InvalidFittedState(reason) => {
                PyValueError::new_err(format!("invalid OTS fitted state: {reason}"))
            }
            OtsError::Allocation(error) => {
                PyMemoryError::new_err(format!("could not allocate OTS data: {error}"))
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct TargetStatistics {
    sum: f64,
    count: usize,
}

impl TargetStatistics {
    fn observe(&mut self, target: f32) {
        self.sum += f64::from(target);
        self.count += 1;
    }
}

#[derive(Clone, Copy)]
struct Settings {
    prior: f32,
    prior_weight: f32,
    seed: u64,
    n_permutations: usize,
    max_ordered_updates: usize,
}

impl Settings {
    fn smooth(self, statistics: TargetStatistics) -> f64 {
        let prior = f64::from(self.prior);
        if statistics.count == 0 {
            return prior;
        }
        let weight = f64::from(self.prior_weight);
        (statistics.sum + prior * weight) / (statistics.count as f64 + weight)
    }

    fn ordered_training(
        self,
        fitted: &FittedStatistics,
        categories: &[u32],
        targets: &[f32],
    ) -> Result<Vec<f32>, OtsError> {
        let rows = categories.len();
        if rows == 0 {
            return Ok(Vec::new());
        }
        if rows == fitted.full_training.len() {
            // No permutation can expose a preceding row with the same category.
            return filled_vec(rows, self.prior);
        }
        let updates = rows
            .checked_mul(self.n_permutations)
            .ok_or(OtsError::WorkOverflow)?;
        if updates > self.max_ordered_updates {
            return Err(OtsError::WorkBudgetExceeded {
                updates,
                limit: self.max_ordered_updates,
            });
        }

        let mut row_categories = Vec::new();
        row_categories.try_reserve_exact(rows)?;
        row_categories.extend(categories.iter().map(|id| fitted.indices[id]));

        let mut indices = Vec::new();
        indices.try_reserve_exact(rows)?;
        indices.extend(0..rows);

        let mut preceding = filled_vec(fitted.full_training.len(), TargetStatistics::default())?;
        let mut training_sums = filled_vec(rows, 0.0_f64)?;
        for permutation in 0..self.n_permutations {
            // Always shuffle original row order with the historical seed schedule.
            let seed = self
                .seed
                .wrapping_add((permutation as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            indices.iter_mut().zip(0..rows).for_each(|(index, row)| {
                *index = row;
            });
            indices.shuffle(&mut rng);
            preceding.fill(TargetStatistics::default());

            for &row in &indices {
                let statistics = &mut preceding[row_categories[row]];
                training_sums[row] += self.smooth(*statistics);
                statistics.observe(targets[row]);
            }
        }

        let mut output = Vec::new();
        output.try_reserve_exact(rows)?;
        let count = self.n_permutations as f64;
        output.extend(training_sums.into_iter().map(|sum| (sum / count) as f32));
        Ok(output)
    }
}

fn filled_vec<T: Clone>(size: usize, value: T) -> Result<Vec<T>, OtsError> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(size)?;
    buffer.resize(size, value);
    Ok(buffer)
}

#[derive(Default)]
struct FittedStatistics {
    indices: FxHashMap<u32, usize>,
    full_training: Vec<TargetStatistics>,
}

impl FittedStatistics {
    fn learn(categories: &[u32], targets: &[f32]) -> Result<Self, OtsError> {
        if categories.len() != targets.len() {
            return Err(OtsError::LengthMismatch);
        }
        let mut fitted = Self::default();
        for (row, (&id, &target)) in categories.iter().zip(targets).enumerate() {
            fitted.observe(id, target, row)?;
        }
        Ok(fitted)
    }

    fn observe(&mut self, id: u32, target: f32, row: usize) -> Result<(), OtsError> {
        if !target.is_finite() {
            return Err(OtsError::NonFiniteTarget(row));
        }
        if self.indices.len() == self.indices.capacity() {
            self.indices.try_reserve(1)?;
        }
        let index = match self.indices.entry(id) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let index = self.full_training.len();
                self.full_training.try_reserve(1)?;
                self.full_training.push(TargetStatistics::default());
                entry.insert(index);
                index
            }
        };
        self.full_training[index].observe(target);
        Ok(())
    }

    fn statistics_for(&self, category: u32) -> Option<TargetStatistics> {
        self.indices
            .get(&category)
            .map(|&index| self.full_training[index])
    }

    fn encode(&self, settings: Settings) -> Result<Vec<u8>, OtsError> {
        let count = self.indices.len();
        let size = count
            .checked_mul(FITTED_STATE_RECORD_BYTES)
            .and_then(|size| size.checked_add(FITTED_STATE_HEADER_BYTES))
            .ok_or(OtsError::InvalidFittedState(
                "byte length exceeds address space",
            ))?;
        let mut categories = Vec::new();
        categories.try_reserve_exact(count)?;
        categories.extend(self.indices.keys().copied());
        categories.sort_unstable();

        let mut state = Vec::new();
        state.try_reserve_exact(size)?;
        state.extend_from_slice(FITTED_STATE_TAG);
        state.extend_from_slice(&settings.prior.to_le_bytes());
        state.extend_from_slice(&settings.prior_weight.to_le_bytes());
        state.extend_from_slice(&(count as u64).to_le_bytes());
        for category in categories {
            let statistics = self.full_training[self.indices[&category]];
            validate_inference_statistics(settings, statistics)?;
            state.extend_from_slice(&category.to_le_bytes());
            state.extend_from_slice(&(statistics.count as u64).to_le_bytes());
            state.extend_from_slice(&statistics.sum.to_le_bytes());
        }
        Ok(state)
    }

    fn decode_records(
        records: &[[u8; FITTED_STATE_RECORD_BYTES]],
        settings: Settings,
    ) -> Result<Self, OtsError> {
        let mut fitted = Self::default();
        fitted.indices.try_reserve(records.len())?;
        fitted.full_training.try_reserve_exact(records.len())?;
        let mut previous_category = None;
        let mut total_count = 0usize;
        for record in records {
            // The array's compile-time size guarantees every field is present.
            let category = u32::from_le_bytes(record[0..4].try_into().unwrap());
            let count = u64::from_le_bytes(record[4..12].try_into().unwrap());
            let sum = f64::from_le_bytes(record[12..20].try_into().unwrap());
            if previous_category.is_some_and(|last| category <= last) {
                return Err(OtsError::InvalidFittedState(
                    "category IDs must be strictly ordered",
                ));
            }
            let count = usize::try_from(count)
                .map_err(|_| OtsError::InvalidFittedState("count exceeds address space"))?;
            let statistics = TargetStatistics { sum, count };
            validate_inference_statistics(settings, statistics)?;
            total_count = total_count
                .checked_add(count)
                .ok_or(OtsError::InvalidFittedState(
                    "total count exceeds address space",
                ))?;
            fitted.indices.insert(category, fitted.full_training.len());
            fitted.full_training.push(statistics);
            previous_category = Some(category);
        }
        Ok(fitted)
    }
}

fn validate_inference_statistics(
    settings: Settings,
    statistics: TargetStatistics,
) -> Result<(), OtsError> {
    if statistics.count == 0 {
        return Err(OtsError::InvalidFittedState("counts must be positive"));
    }
    if !statistics.sum.is_finite() || !(settings.smooth(statistics) as f32).is_finite() {
        return Err(OtsError::InvalidFittedState(
            "category sums and inference values must be finite",
        ));
    }
    Ok(())
}

/// Explicit native categorical target encoding with reproducible training order.
#[pyclass(name = "OTSEncoder")]
pub struct PyOTSEncoder {
    settings: Settings,
    fitted: Option<FittedStatistics>,
}

impl PyOTSEncoder {
    fn inference_value(&self, category: u32) -> f32 {
        let statistics = self
            .fitted
            .as_ref()
            .and_then(|fitted| fitted.statistics_for(category))
            .unwrap_or_default();
        self.settings.smooth(statistics) as f32
    }
}

/// An independently owned Float32 inference column.
#[pyclass(name = "_OTSArrowColumn")]
pub(crate) struct PyOTSArrowColumn(Float32Array);

#[pymethods]
impl PyOTSArrowColumn {
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        let _ = requested_schema; // OTS maintains its fixed Float32 result dtype.
        export_arrow_array(py, &self.0.to_data())
    }
}

#[pymethods]
impl PyOTSEncoder {
    /// Configure the smoothing prior, its positive weight and the training permutations.
    #[new]
    #[pyo3(signature = (prior=0.5, prior_weight=1.0, seed=42, n_permutations=4, *, max_ordered_updates=100_000_000))]
    fn new(
        prior: f32,
        prior_weight: f32,
        seed: u64,
        n_permutations: usize,
        max_ordered_updates: usize,
    ) -> PyResult<Self> {
        if !prior.is_finite() {
            return Err(PyValueError::new_err("prior must be finite"));
        }
        if !prior_weight.is_finite() || prior_weight <= 0.0 {
            return Err(PyValueError::new_err(
                "prior_weight must be finite and positive",
            ));
        }
        if max_ordered_updates == 0 {
            return Err(PyValueError::new_err(
                "max_ordered_updates must be positive",
            ));
        }
        Ok(Self {
            settings: Settings {
                prior,
                prior_weight,
                seed,
                n_permutations: n_permutations.max(1),
                max_ordered_updates,
            },
            fitted: None,
        })
    }

    /// Learn inference statistics from training rows without generating training encodings.
    fn fit(&mut self, py: Python<'_>, categories: Vec<u32>, targets: Vec<f32>) -> PyResult<()> {
        let fitted = py.detach(move || FittedStatistics::learn(&categories, &targets))?;
        self.fitted = Some(fitted);
        Ok(())
    }

    /// Fit inference statistics in one pass from ordered, paired CPU Arrow streams.
    #[pyo3(signature = (batches, *, category, target))]
    fn fit_arrow_batches(
        &mut self,
        py: Python<'_>,
        batches: &Bound<'_, PyAny>,
        category: &str,
        target: &str,
    ) -> PyResult<()> {
        if category == target {
            return Err(PyValueError::new_err(
                "category and target field names must differ",
            ));
        }

        let mut fitted = FittedStatistics::default();
        let mut rows = 0usize;
        for provider in batches.try_iter()? {
            let stream = import_stream(&provider?)?;
            let schema = stream.schema();
            let fields = schema.fields();
            if fields.len() != 2
                || fields[0].name() != category
                || fields[0].data_type() != &DataType::UInt32
                || fields[1].name() != target
                || fields[1].data_type() != &DataType::Float32
            {
                return Err(PyValueError::new_err(format!(
                    "expected Arrow fields [{category:?}: UInt32, {target:?}: Float32] in order"
                )));
            }
            for batch in stream {
                let batch = batch
                    .map_err(|error| PyValueError::new_err(format!("Arrow batch: {error}")))?;
                let next_row = rows.checked_add(batch.num_rows()).ok_or_else(|| {
                    PyValueError::new_err("OTS Arrow row count exceeds host address space")
                })?;
                let categories = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt32Array>()
                    .ok_or_else(|| PyValueError::new_err("Arrow category batch must be UInt32"))?;
                let targets = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .ok_or_else(|| PyValueError::new_err("Arrow target batch must be Float32"))?;
                for (offset, (&id, &value)) in categories
                    .values()
                    .iter()
                    .zip(targets.values().iter())
                    .enumerate()
                {
                    let row = rows + offset;
                    if categories.is_null(offset) || targets.is_null(offset) {
                        return Err(PyValueError::new_err(format!(
                            "OTS Arrow category and target at row {row} must be non-null"
                        )));
                    }
                    fitted.observe(id, value, row)?;
                }
                rows = next_row;
                drop(batch);
                py.check_signals()?;
            }
        }
        self.fitted = Some(fitted);
        Ok(())
    }

    /// Encode training rows using preceding samples and learn inference statistics.
    fn fit_transform<'py>(
        &mut self,
        py: Python<'py>,
        categories: Vec<u32>,
        targets: Vec<f32>,
    ) -> PyResult<Bound<'py, PyList>> {
        let settings = self.settings;
        let (fitted, output) = py.detach(move || {
            let fitted = FittedStatistics::learn(&categories, &targets)?;
            let output = settings.ordered_training(&fitted, &categories, &targets)?;
            Ok::<_, OtsError>((fitted, output))
        })?;
        // A failed Python result allocation must not install the new fit.
        let output = PyList::new(py, output)?;
        self.fitted = Some(fitted);
        Ok(output)
    }

    /// Encode inference rows using training statistics and prior fallback for unseen IDs.
    fn transform(&self, py: Python<'_>, categories: Vec<u32>) -> PyResult<Vec<f32>> {
        py.detach(move || {
            let mut output = Vec::new();
            output
                .try_reserve_exact(categories.len())
                .map_err(OtsError::from)?;
            output.extend(categories.into_iter().map(|id| self.inference_value(id)));
            Ok::<_, OtsError>(output)
        })
        .map_err(Into::into)
    }

    /// Encode one caller-bounded Arrow batch as an owned Float32 Arrow column.
    #[pyo3(signature = (batch, *, category))]
    fn transform_arrow_batch(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        category: &str,
    ) -> PyResult<PyOTSArrowColumn> {
        let stream = import_stream(batch)?;
        let schema = stream.schema();
        let fields = schema.fields();
        if fields.len() != 1
            || fields[0].name() != category
            || fields[0].data_type() != &DataType::UInt32
        {
            return Err(PyValueError::new_err(format!(
                "expected one Arrow field {category:?}: UInt32"
            )));
        }
        let mut output = Vec::new();
        for batch in stream {
            let batch =
                batch.map_err(|error| PyValueError::new_err(format!("Arrow batch: {error}")))?;
            let values = batch
                .column(0)
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| PyValueError::new_err("Arrow category batch must be UInt32"))?;
            if values.null_count() != 0 {
                return Err(PyValueError::new_err(
                    "OTS Arrow category values must be non-null",
                ));
            }
            output.try_reserve(values.len()).map_err(OtsError::from)?;
            output.extend(values.values().iter().map(|&id| self.inference_value(id)));
            drop(batch);
            py.check_signals()?;
        }
        Ok(PyOTSArrowColumn(Float32Array::from(output)))
    }

    /// Export fitted inference statistics as deterministic versioned bytes.
    fn export_fitted_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let fitted = self
            .fitted
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("cannot export an unfitted OTS encoder"))?;
        let state = py.detach(|| fitted.encode(self.settings))?;
        PyBytes::new_with(py, state.len(), |output| {
            output.copy_from_slice(&state);
            Ok(())
        })
    }

    /// Reload fitted inference statistics with caller-selected future training settings.
    #[staticmethod]
    #[pyo3(signature = (state, *, seed=42, n_permutations=4, max_ordered_updates=100_000_000))]
    fn from_fitted_state(
        py: Python<'_>,
        state: &Bound<'_, PyBytes>,
        seed: u64,
        n_permutations: usize,
        max_ordered_updates: usize,
    ) -> PyResult<Self> {
        let state = state.as_bytes();
        py.detach(|| {
            let (header, records) = state
                .split_first_chunk::<FITTED_STATE_HEADER_BYTES>()
                .ok_or(OtsError::InvalidFittedState("truncated header"))?;
            if !header.starts_with(FITTED_STATE_TAG) {
                return Err(OtsError::InvalidFittedState("unknown format or version").into());
            }
            let prior = f32::from_le_bytes(header[8..12].try_into().unwrap());
            let prior_weight = f32::from_le_bytes(header[12..16].try_into().unwrap());
            let count = u64::from_le_bytes(header[16..24].try_into().unwrap());
            let (records, tail) = records.as_chunks::<FITTED_STATE_RECORD_BYTES>();
            if count > u64::from(u32::MAX) + 1 || !tail.is_empty() || records.len() as u64 != count
            {
                return Err(
                    OtsError::InvalidFittedState("record count or byte length differs").into(),
                );
            }
            let mut encoder = Self::new(
                prior,
                prior_weight,
                seed,
                n_permutations,
                max_ordered_updates,
            )?;
            encoder.fitted = Some(FittedStatistics::decode_records(records, encoder.settings)?);
            Ok(encoder)
        })
    }

    /// Discard the fitted training statistics while keeping encoder configuration.
    fn reset(&mut self) {
        self.fitted = None;
    }

    /// Report whether the most recent fit succeeded and has not been reset.
    fn is_fitted(&self) -> bool {
        self.fitted.is_some()
    }

    /// Return the number of distinct learned category IDs.
    fn n_categories(&self) -> usize {
        self.fitted
            .as_ref()
            .map_or(0, |fitted| fitted.indices.len())
    }

    /// Return the configured prior.
    fn get_prior(&self) -> f32 {
        self.settings.prior
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_outputs_match_direct_reference() {
        let settings = Settings {
            prior: 0.375,
            prior_weight: 2.0,
            seed: 137,
            n_permutations: 5,
            max_ordered_updates: 100,
        };
        let categories = [1, 5, 5, 1, 9, 5, 1];
        let targets = [1.25, -4.0, 2.25, 9.5, 2.0, 0.5, -0.75];
        let fitted = FittedStatistics::learn(&categories, &targets).unwrap();
        let output = settings
            .ordered_training(&fitted, &categories, &targets)
            .unwrap();

        let orders: Vec<_> = (0_u64..5)
            .map(|permutation| {
                let mut rows: Vec<_> = (0..categories.len()).collect();
                let seed = 137_u64.wrapping_add(permutation.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                rows.shuffle(&mut Xoshiro256PlusPlus::seed_from_u64(seed));
                rows
            })
            .collect();
        let expected: Vec<f32> = (0..categories.len())
            .map(|row| {
                let means = orders.iter().map(|order| {
                    let preceding: Vec<f64> = order
                        .iter()
                        .copied()
                        .take_while(|&other| other != row)
                        .filter(|&other| categories[other] == categories[row])
                        .map(|other| f64::from(targets[other]))
                        .collect();
                    (preceding.iter().sum::<f64>() + 0.75) / (preceding.len() as f64 + 2.0)
                });
                (means.sum::<f64>() / 5.0) as f32
            })
            .collect();
        assert_eq!(output, expected);
    }

    #[test]
    fn full_training_sums_allow_large_finite_targets() {
        let settings = Settings {
            prior: f32::MAX,
            prior_weight: f32::MAX,
            seed: 1,
            n_permutations: 2,
            max_ordered_updates: 100,
        };
        let targets = [f32::MAX; 3];
        let categories = [u32::MAX; 3];
        let fitted = FittedStatistics::learn(&categories, &targets).unwrap();
        assert_eq!(
            settings
                .ordered_training(&fitted, &categories, &targets)
                .unwrap(),
            targets
        );
        assert_eq!(
            settings.smooth(fitted.statistics_for(u32::MAX).unwrap()) as f32,
            f32::MAX
        );
    }
}
