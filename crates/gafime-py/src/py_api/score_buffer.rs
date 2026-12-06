use pyo3::{exceptions::PyBufferError, ffi, prelude::*, types::PyMemoryView};

use crate::common::{MetricValuesRef, ResultTableView};

pub(super) type MetricSnapshot<'py> = (Bound<'py, PyMemoryView>, (usize, usize));

pub(super) fn snapshot<'py>(
    py: Python<'py>,
    table: &impl ResultTableView,
) -> PyResult<MetricSnapshot<'py>> {
    let rows = table.row_count();
    let columns = table.metric_count();
    let (data, itemsize, storage_len, format) = match table.metric_values() {
        MetricValuesRef::F32(values) => {
            (values.as_ptr().cast(), size_of::<f32>(), values.len(), "f")
        }
        MetricValuesRef::F64(values) => {
            (values.as_ptr().cast(), size_of::<f64>(), values.len(), "d")
        }
    };
    let length = rows
        .checked_mul(columns)
        .ok_or_else(|| PyBufferError::new_err("native metric table dimensions overflow"))?;
    if length > storage_len {
        return Err(PyBufferError::new_err(
            "native metric table dimensions exceed the available storage",
        ));
    }
    let bytes = length
        .checked_mul(itemsize)
        .and_then(|size| isize::try_from(size).ok())
        .ok_or_else(|| PyBufferError::new_err("native metric buffer size overflows"))?;

    // SAFETY: `bytes` is the size of an initialized prefix of the borrowed
    // typed slice. CPython copies it synchronously into a new bytearray. The
    // returned reference is owned, or null with the Python allocation error set.
    let owner = unsafe {
        Bound::from_owned_ptr_or_err(py, ffi::PyByteArray_FromStringAndSize(data, bytes))?
    };
    let raw = PyMemoryView::from(&owner)?;
    let values = raw
        .call_method1("cast", (format,))?
        .cast_into::<PyMemoryView>()?;
    Ok((values, (rows, columns)))
}

#[cfg(test)]
mod tests {
    use gafime_cpu::result::OwnedResultTableF64;

    use super::*;

    #[test]
    fn empty_buffer_preserves_metric_width() {
        let table = OwnedResultTableF64::new(3, 1, 2);
        Python::initialize();
        Python::attach(|py| {
            let (values, shape) = snapshot(py, &table).unwrap();
            assert_eq!(shape, (0, 2));
            assert_eq!(values.len().unwrap(), 0);
            assert_eq!(
                values.getattr("format").unwrap().extract::<&str>().unwrap(),
                "d"
            );
        });
    }

    #[test]
    fn inconsistent_dimensions_are_rejected_before_copying() {
        let mut table = OwnedResultTableF64::new(1, 1, 2);
        table.raw_mut().row_count = 2;
        Python::initialize();
        Python::attach(|py| {
            let error = snapshot(py, &table).unwrap_err();
            assert!(error.is_instance_of::<PyBufferError>(py));
        });
    }
}
