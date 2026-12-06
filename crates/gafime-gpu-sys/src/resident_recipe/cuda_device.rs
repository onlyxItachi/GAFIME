//! Rust ownership for the optional CUDA recipe device export table.

use std::{ffi::c_void, ptr::NonNull, sync::Arc};

use gafime_types::{
    GafimeGpuMatrix, PrecisionProfile, GAFIME_BACKEND_CUDA, GAFIME_PRECISION_ABI_VERSION,
};
use libloading::Library;

use super::{request, InvokeResult, Recipe, Request, NO_ROW, VERSION};
use crate::{
    abi::{load_optional_symbol, status_to_gpu_result},
    GpuSysError, OwnedGpuMatrix,
};

const EXPORT_QUERY: &str = "gafime_gpu_query_recipe_device_export_v1";

#[repr(C)]
#[derive(Default)]
struct DeviceView {
    owner: *mut c_void,
    data: *mut c_void,
    length: u64,
    device_id: u32,
    reserved: u32,
}

type Materialize =
    unsafe extern "C" fn(GafimeGpuMatrix, *const Request, *mut DeviceView) -> InvokeResult;
type Release = unsafe extern "C" fn(*mut c_void) -> i32;

#[repr(C)]
struct ExportApi {
    version: u32,
    struct_size: u32,
    view_size: u32,
    profile_mask: u32,
    materialize: Option<Materialize>,
    release: Option<Release>,
}

type ExportQuery = unsafe extern "C" fn(u32, u32) -> *const ExportApi;

struct DeviceAllocation {
    owner: Option<NonNull<c_void>>,
    release: Release,
    _library: Arc<Library>,
}

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.take() {
            // SAFETY: the handle came from this exact DSO and is exclusively
            // owned. Its release enters the payload gate with its own device
            // scope. The retained library stays loaded until release returns.
            unsafe { (self.release)(owner.as_ptr()) };
        }
    }
}

/// Independently owned, completed one-dimensional CUDA FP32 signal.
pub struct CudaRecipeSignal {
    _allocation: DeviceAllocation,
    data: NonNull<c_void>,
    elements: i64,
    device_id: i32,
}

// SAFETY: ownership can move after the producer has completed. The data and
// owner are opaque, immutable addresses in Rust. The native release serializes
// through the payload gate and restores the releasing thread's CUDA device.
unsafe impl Send for CudaRecipeSignal {}

impl CudaRecipeSignal {
    /// CUDA device address, valid while the allocation is owned. It cannot
    /// be dereferenced by the host.
    pub fn device_address(&self) -> NonNull<c_void> {
        self.data
    }

    pub fn elements(&self) -> i64 {
        self.elements
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }
}

pub enum CudaRecipeOutcome {
    Signal(CudaRecipeSignal),
    InvalidRow(u32),
}

impl OwnedGpuMatrix {
    /// Materialize an FP32 recipe directly to a standalone CUDA allocation.
    pub fn materialize_local_cuda_recipe(
        &mut self,
        recipe: Recipe<'_>,
    ) -> Result<CudaRecipeOutcome, GpuSysError> {
        if self.handle().backend_kind() != GAFIME_BACKEND_CUDA
            || self.precision() != PrecisionProfile::Fp32
            || self.handle().native_abi_version() != Some(GAFIME_PRECISION_ABI_VERSION)
        {
            return Err(GpuSysError::InvalidInput(
                "device export requires a CUDA ABI 1.1 FP32 matrix",
            ));
        }
        let rows = self.local_recipe_rows()?;
        let library = self
            .library
            .as_ref()
            .ok_or(GpuSysError::MissingFunction(EXPORT_QUERY))?;
        // SAFETY: the matrix owns this trusted DSO; the optional symbol has
        // the versioned device-query signature defined by the native fixture.
        let query = unsafe { load_optional_symbol::<ExportQuery>(library, EXPORT_QUERY) }
            .ok_or(GpuSysError::MissingFunction(EXPORT_QUERY))?;
        let size = size_of::<ExportApi>() as u32;
        // SAFETY: this query accepts two integers and returns null or the
        // exact immutable table retained by the loaded DSO.
        let table = unsafe { query(VERSION, size) };
        if table.is_null() || !table.is_aligned() {
            return Err(GpuSysError::MissingFunction(EXPORT_QUERY));
        }
        // SAFETY: the exact version/size query succeeded on a trusted DSO.
        let api = unsafe { &*table };
        if api.version != VERSION
            || api.struct_size != size
            || api.view_size != size_of::<DeviceView>() as u32
            || api.profile_mask != PrecisionProfile::Fp32.capability_mask()
        {
            return Err(GpuSysError::MissingFunction(EXPORT_QUERY));
        }
        let materialize = api
            .materialize
            .ok_or(GpuSysError::MissingFunction(EXPORT_QUERY))?;
        let release = api
            .release
            .ok_or(GpuSysError::MissingFunction(EXPORT_QUERY))?;
        let mut allocation = DeviceAllocation {
            owner: None,
            release,
            _library: Arc::clone(library),
        };
        let request = request(recipe, self.cols(), self.precision())?;
        let mut view = DeviceView::default();
        // SAFETY: the matrix owns the live native handle and the function's
        // DSO. Request and output storage are exact and exclusive during the
        // call. Native completes the signal before returning a new owner.
        let result = unsafe { materialize(self.handle().raw(), &request, &mut view) };
        allocation.owner = NonNull::new(view.owner);
        status_to_gpu_result(EXPORT_QUERY, result.status)?;
        if result.invalid_row != NO_ROW {
            return if allocation.owner.is_none() && (result.invalid_row as usize) < rows {
                Ok(CudaRecipeOutcome::InvalidRow(result.invalid_row))
            } else {
                Err(GpuSysError::InvalidInput("invalid CUDA recipe rejection"))
            };
        }
        let data = NonNull::new(view.data)
            .filter(|pointer| pointer.cast::<f32>().is_aligned())
            .ok_or(GpuSysError::InvalidInput(
                "invalid CUDA recipe device address",
            ))?;
        let device_id = i32::try_from(view.device_id)
            .map_err(|_| GpuSysError::InvalidInput("invalid CUDA recipe device identifier"))?;
        if allocation.owner.is_none() || view.length != self.rows() || view.reserved != 0 {
            return Err(GpuSysError::InvalidInput("invalid CUDA recipe device view"));
        }
        Ok(CudaRecipeOutcome::Signal(CudaRecipeSignal {
            _allocation: allocation,
            data,
            elements: i64::try_from(view.length).map_err(|_| GpuSysError::SizeOverflow)?,
            device_id,
        }))
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use std::mem::offset_of;

    #[test]
    fn layout_matches_native_recipe_device_view() {
        assert_eq!(size_of::<DeviceView>(), 32);
        assert_eq!(offset_of!(DeviceView, length), 16);
        assert_eq!(offset_of!(DeviceView, device_id), 24);
        assert_eq!(size_of::<ExportApi>(), 32);
        assert_eq!(offset_of!(ExportApi, materialize), 16);
        assert_eq!(offset_of!(ExportApi, release), 24);
    }
}
