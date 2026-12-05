//! Local source-build bridge for the optional CUDA/ROCm resident recipe query.
//! The ordinary payload loader and installed backend policy do not use it.

use gafime_types::{
    GafimeGpuMatrix, GafimeMutableBufferView, GafimeStatus, PrecisionProfile, GAFIME_BACKEND_CUDA,
    GAFIME_BACKEND_ROCM, GAFIME_DTYPE_F32, GAFIME_DTYPE_F64, GAFIME_PRECISION_ABI_VERSION,
};

use crate::{
    abi::{load_optional_symbol, status_to_gpu_result},
    GpuSysError, OwnedGpuMatrix,
};

const VERSION: u32 = 1;
const QUERY: &str = "gafime_gpu_query_recipe_apply_v1";
const MAX_TERMS: usize = 5;
const MAX_INPUT_VALUES: u64 = 10_000_000;
const NO_ROW: u32 = u32::MAX;

/// Operator IDs of the local version-one query.
#[repr(u32)]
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
    LeakyRelu,
    GeluTanh,
    Silu,
    Softplus,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug)]
pub enum Combiner {
    Multiply,
    Add,
    Subtract,
    Divide,
    Maximum,
    Minimum,
}

#[derive(Clone, Copy, Debug)]
pub struct Operation {
    pub transform: Transform,
    pub parameter: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Term {
    pub column: u32,
    pub operation: Operation,
    pub fitted_mean: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct Recipe<'a> {
    pub terms: &'a [Term],
    pub combiners: &'a [Combiner],
    pub output: Operation,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WireTerm {
    column: u32,
    transform: u32,
    flags: u32,
    reserved: u32,
    parameter: f64,
    fitted_mean: f64,
}

#[repr(C)]
struct Request {
    version: u32,
    struct_size: u32,
    profile: u32,
    term_count: u32,
    terms: [WireTerm; MAX_TERMS],
    combiners: [u32; MAX_TERMS - 1],
    output_transform: u32,
    reserved: u32,
    output_parameter: f64,
}

#[repr(C)]
struct ApplyResult {
    status: GafimeStatus,
    invalid_row: u32,
}

type Apply = unsafe extern "C" fn(
    GafimeGpuMatrix,
    *const Request,
    *const GafimeMutableBufferView,
) -> ApplyResult;

#[repr(C)]
struct Api {
    version: u32,
    struct_size: u32,
    profile_mask: u32,
    reserved: u32,
    apply: Option<Apply>,
}

type Query = unsafe extern "C" fn(u32, u32) -> *const Api;

fn operation_parameter(operation: Operation) -> Result<f64, GpuSysError> {
    if (matches!(operation.transform, Transform::LeakyRelu)
        && (0.0..=1.0).contains(&operation.parameter))
        || (!matches!(operation.transform, Transform::LeakyRelu) && operation.parameter == 0.0)
    {
        Ok(operation.parameter)
    } else {
        Err(GpuSysError::InvalidInput("invalid local recipe parameter"))
    }
}

fn request(
    recipe: Recipe<'_>,
    columns: u32,
    profile: PrecisionProfile,
) -> Result<Request, GpuSysError> {
    if recipe.terms.is_empty()
        || recipe.terms.len() > MAX_TERMS
        || recipe.combiners.len() + 1 != recipe.terms.len()
    {
        return Err(GpuSysError::InvalidInput("invalid local recipe arity"));
    }
    let mut request = Request {
        version: VERSION,
        struct_size: size_of::<Request>() as u32,
        profile: profile as u32,
        term_count: recipe.terms.len() as u32,
        terms: [WireTerm::default(); MAX_TERMS],
        combiners: [0; MAX_TERMS - 1],
        output_transform: recipe.output.transform as u32,
        reserved: 0,
        output_parameter: operation_parameter(recipe.output)?,
    };
    for (out, term) in request.terms.iter_mut().zip(recipe.terms) {
        if term.column >= columns {
            return Err(GpuSysError::InvalidInput(
                "local recipe column out of range",
            ));
        }
        let mean = term.fitted_mean.unwrap_or(0.0);
        if !mean.is_finite()
            || (profile.storage_dtype() == GAFIME_DTYPE_F32 && f64::from(mean as f32) != mean)
        {
            return Err(GpuSysError::InvalidInput(
                "local recipe mean does not match the resident precision",
            ));
        }
        *out = WireTerm {
            column: term.column,
            transform: term.operation.transform as u32,
            flags: u32::from(term.fitted_mean.is_some()),
            reserved: 0,
            parameter: operation_parameter(term.operation)?,
            fitted_mean: mean,
        };
    }
    for (out, &combiner) in request.combiners.iter_mut().zip(recipe.combiners) {
        *out = combiner as u32;
    }
    Ok(request)
}

impl OwnedGpuMatrix {
    // Look up only in the library that owns this resident matrix. No second
    // loader, process symbol, or backend fallback participates in admission.
    fn local_recipe_apply_fn(&self) -> Option<Apply> {
        if !matches!(
            self.handle().backend_kind(),
            GAFIME_BACKEND_CUDA | GAFIME_BACKEND_ROCM
        ) || self.handle().native_abi_version() != Some(GAFIME_PRECISION_ABI_VERSION)
        {
            return None;
        }
        let library = self.library.as_deref()?;
        // SAFETY: the optional versioned name and function type match the
        // native experiment header, and self keeps the trusted DSO live.
        let query = unsafe { load_optional_symbol::<Query>(library, QUERY)? };
        let size = size_of::<Api>() as u32;
        // SAFETY: the query accepts plain integers and returns an immutable
        // table from this DSO or null. The ABI requires a pointer to the exact
        // table for the requested version and size.
        let raw = unsafe { query(VERSION, size) };
        if raw.is_null() || !raw.is_aligned() {
            return None;
        }
        // SAFETY: the successful query supplied the exact table as above; the
        // trusted library stays loaded while the matrix is alive.
        let api = unsafe { &*raw };
        if api.version != VERSION
            || api.struct_size != size
            || api.reserved != 0
            || api.profile_mask & self.precision().capability_mask() == 0
        {
            return None;
        }
        api.apply
    }

    /// Whether this matrix's source-build DSO provides its recipe lane.
    pub fn supports_local_recipe_apply(&self) -> bool {
        self.local_recipe_apply_fn().is_some()
    }

    /// Required host output elements after capability and matrix-shape admission.
    pub fn local_recipe_output_len(&self) -> Result<usize, GpuSysError> {
        if !self.supports_local_recipe_apply() {
            return Err(GpuSysError::MissingFunction(QUERY));
        }
        self.local_recipe_rows()
    }

    fn local_recipe_rows(&self) -> Result<usize, GpuSysError> {
        let rows = self.rows();
        let columns = u64::from(self.cols());
        if rows == 0 || columns == 0 || rows > MAX_INPUT_VALUES / columns {
            return Err(GpuSysError::InvalidInput(
                "local recipe matrix exceeds its supported shape",
            ));
        }
        usize::try_from(rows).map_err(|_| GpuSysError::SizeOverflow)
    }

    /// Materialize one fitted recipe into an owned binary32 host slice.
    /// A returned row rejects the recipe without touching the output slice.
    pub fn apply_local_recipe_f32(
        &mut self,
        recipe: Recipe<'_>,
        output: &mut [f32],
    ) -> Result<Option<u32>, GpuSysError> {
        self.apply_local_recipe(recipe, GAFIME_DTYPE_F32, output)
    }

    /// Materialize one fitted recipe into an owned binary64 host slice.
    /// A returned row rejects the recipe without touching the output slice.
    pub fn apply_local_recipe_f64(
        &mut self,
        recipe: Recipe<'_>,
        output: &mut [f64],
    ) -> Result<Option<u32>, GpuSysError> {
        self.apply_local_recipe(recipe, GAFIME_DTYPE_F64, output)
    }

    fn apply_local_recipe<T>(
        &mut self,
        recipe: Recipe<'_>,
        dtype: u32,
        output: &mut [T],
    ) -> Result<Option<u32>, GpuSysError> {
        let apply = self
            .local_recipe_apply_fn()
            .ok_or(GpuSysError::MissingFunction(QUERY))?;
        let rows = self.local_recipe_rows()?;
        if dtype != self.precision().storage_dtype() || output.len() != rows {
            return Err(GpuSysError::InvalidInput(
                "local recipe output or matrix shape mismatch",
            ));
        }
        let request = request(recipe, self.cols(), self.precision())?;
        let rows = rows as u64;
        let stride = size_of::<T>() as u64;
        let view = GafimeMutableBufferView {
            dtype,
            data: output.as_mut_ptr().cast(),
            element_capacity: rows,
            byte_length: rows * stride,
            byte_stride: stride,
            ..Default::default()
        };
        // SAFETY: this matrix owns the exact handle and its emitting DSO.
        // The request lives for the call and the output is an exclusive typed
        // mutable slice of precisely the validated length. The native apply
        // is synchronous and will not retain either pointer.
        let result = unsafe { apply(self.handle().raw(), &request, &view) };
        status_to_gpu_result(QUERY, result.status)?;
        if result.invalid_row == NO_ROW {
            Ok(None)
        } else if u64::from(result.invalid_row) < rows {
            Ok(Some(result.invalid_row))
        } else {
            Err(GpuSysError::InvalidInput(
                "local recipe returned an out-of-range row",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_layout_matches_the_version_one_c_table() {
        assert_eq!(size_of::<WireTerm>(), 32);
        assert_eq!(size_of::<Request>(), 208);
        assert_eq!(size_of::<ApplyResult>(), 8);
        assert_eq!(std::mem::offset_of!(Api, apply), 16);
    }
}
