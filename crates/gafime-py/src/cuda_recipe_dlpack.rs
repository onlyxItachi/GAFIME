//! DLPack 1.0 handoff of an independent, completed CUDA recipe signal.

use std::{ffi::c_void, ptr, sync::Mutex};

use gafime_gpu_sys::resident_recipe::CudaRecipeSignal;
use pyo3::{exceptions::PyBufferError, ffi, prelude::*};

const DL_CUDA: i32 = 2;
const DL_FLOAT: u8 = 2;

#[repr(C)]
struct Device {
    kind: i32,
    id: i32,
}

#[repr(C)]
struct Dtype {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
struct Tensor {
    data: *mut c_void,
    device: Device,
    ndim: i32,
    dtype: Dtype,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct DLPackVersion {
    major: u32,
    minor: u32,
}

#[repr(C)]
struct ManagedTensor {
    version: DLPackVersion,
    manager_ctx: *mut c_void,
    deleter: unsafe extern "C" fn(*mut ManagedTensor),
    flags: u64,
    tensor: Tensor,
}

struct CapsuleContext {
    managed: ManagedTensor,
    elements: i64,
    stride: i64,
    signal: CudaRecipeSignal,
}

unsafe extern "C" fn release_managed(managed: *mut ManagedTensor) {
    // SAFETY: the DLPack consumer invokes the provided deleter once with the
    // live tensor. The context is the Box relinquished on capsule creation.
    // Dropping it releases native storage independently from Python and the
    // original matrix, while keeping the allocating DSO loaded through release.
    unsafe {
        let context = (*managed).manager_ctx.cast::<CapsuleContext>();
        drop(Box::from_raw(context));
    }
}

unsafe extern "C" fn release_capsule(capsule: *mut ffi::PyObject) {
    // SAFETY: CPython calls this with the capsule object during destruction.
    // The exact original name distinguishes unconsumed capsules. Consumers
    // rename their capsules before taking responsibility for the tensor.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, c"dltensor_versioned".as_ptr()) != 0 {
            let managed = ffi::PyCapsule_GetPointer(capsule, c"dltensor_versioned".as_ptr());
            release_managed(managed.cast());
        }
    }
}

#[pyclass(name = "_CudaRecipeDLPack")]
pub(crate) struct PyCudaRecipeDLPack {
    device_id: i32,
    signal: Mutex<Option<CudaRecipeSignal>>,
}

impl From<CudaRecipeSignal> for PyCudaRecipeDLPack {
    fn from(signal: CudaRecipeSignal) -> Self {
        Self {
            device_id: signal.device_id(),
            signal: Mutex::new(Some(signal)),
        }
    }
}

#[pymethods]
impl PyCudaRecipeDLPack {
    fn __dlpack_device__(&self) -> (i32, i32) {
        (DL_CUDA, self.device_id)
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<isize>,
        max_version: Option<(u32, u32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if max_version.is_none_or(|version| version < (1, 0)) {
            return Err(PyBufferError::new_err(
                "CUDA recipes require DLPack 1.0 or newer",
            ));
        }
        if dl_device.is_some_and(|device| device != self.__dlpack_device__()) || copy == Some(true)
        {
            return Err(PyBufferError::new_err(
                "CUDA recipe export only transfers its existing device allocation",
            ));
        }
        if stream.is_some_and(|value| value == 0 || value < -1) {
            return Err(PyBufferError::new_err("invalid DLPack CUDA stream token"));
        }

        // CUDA synchronized the producer's stream before providing a signal.
        // No consumer stream is passed to the runtime or dereferenced here.
        let signal = self
            .signal
            .lock()
            .map_err(|_| PyBufferError::new_err("CUDA recipe owner unavailable"))?
            .take()
            .ok_or_else(|| PyBufferError::new_err("CUDA recipe signal already consumed"))?;
        let context = Box::into_raw(Box::new(CapsuleContext {
            managed: ManagedTensor {
                version: DLPackVersion { major: 1, minor: 0 },
                manager_ctx: ptr::null_mut(),
                deleter: release_managed,
                flags: 0,
                tensor: Tensor {
                    data: signal.device_address().as_ptr(),
                    device: Device {
                        kind: DL_CUDA,
                        id: self.device_id,
                    },
                    ndim: 1,
                    dtype: Dtype {
                        code: DL_FLOAT,
                        bits: signal.element_bits(),
                        lanes: 1,
                    },
                    shape: ptr::null_mut(),
                    strides: ptr::null_mut(),
                    byte_offset: 0,
                },
            },
            elements: signal.elements(),
            stride: 1,
            signal,
        }));
        // SAFETY: context is a live, exclusively owned Box that does not move.
        // Its data/shape/strides remain valid until the selected deleter runs.
        // After success CPython owns the capsule and invokes that deleter if
        // unused; after consumption the DLPack consumer invokes it instead.
        let capsule = unsafe {
            (*context).managed.manager_ctx = context.cast();
            (*context).managed.tensor.shape = ptr::addr_of_mut!((*context).elements);
            (*context).managed.tensor.strides = ptr::addr_of_mut!((*context).stride);
            let capsule = ffi::PyCapsule_New(
                ptr::addr_of_mut!((*context).managed).cast(),
                c"dltensor_versioned".as_ptr(),
                Some(release_capsule),
            );
            Bound::from_owned_ptr_or_err(py, capsule)
        };
        if capsule.is_err() {
            // SAFETY: capsule creation returned null and did not accept the
            // context, so this is the only remaining owner.
            let recovered = unsafe { Box::from_raw(context) };
            *self
                .signal
                .lock()
                .map_err(|_| PyBufferError::new_err("CUDA recipe owner unavailable"))? =
                Some(recovered.signal);
        }
        capsule
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn layout_matches_dlpack_v1_header() {
        assert_eq!(size_of::<Dtype>(), 4);
        assert_eq!(size_of::<Device>(), 8);
        assert_eq!(size_of::<Tensor>(), 48);
        assert_eq!(offset_of!(Tensor, shape), 24);
        assert_eq!(offset_of!(Tensor, strides), 32);
        assert_eq!(offset_of!(Tensor, byte_offset), 40);
        assert_eq!(size_of::<ManagedTensor>(), 80);
        assert_eq!(offset_of!(ManagedTensor, manager_ctx), 8);
        assert_eq!(offset_of!(ManagedTensor, deleter), 16);
        assert_eq!(offset_of!(ManagedTensor, flags), 24);
        assert_eq!(offset_of!(ManagedTensor, tensor), 32);
    }
}
