"""Validate the source-only CUDA recipe capsule with CuPy 14.2."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import threading
from collections.abc import Callable

import cupy as cp
import numpy as np

import gafime

ROWS = 517
DEVICE = (2, 0)
VERSION = (1, 0)
TERMS = ((0, "identity", 0.0, True), (1, "identity", 0.0, False))
IDENTITY = ("identity", 0.0)
MULTIPLY = ("multiply",)
DESCRIPTOR = (TERMS, MULTIPLY, IDENTITY)
MEANS = (1.5, None)
METHOD = "_apply_local_cuda_recipe_dlpack"


class CapsulePrefix(ctypes.Structure):
    """Versioned DLPack header followed by the tensor data pointer."""

    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("manager", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
    ]


CAPSULE_POINTER = ctypes.pythonapi.PyCapsule_GetPointer
CAPSULE_POINTER.argtypes = (ctypes.py_object, ctypes.c_char_p)
CAPSULE_POINTER.restype = ctypes.POINTER(CapsulePrefix)


def capsule_address(capsule: object) -> int:
    header = CAPSULE_POINTER(capsule, b"dltensor_versioned").contents
    assert (header.major, header.minor) == VERSION and header.flags == 0
    assert header.data is not None
    return header.data


def expect_error(
    error_type: type[Exception], fragment: str, call: Callable[[], object]
) -> None:
    try:
        call()
    except error_type as error:
        if fragment not in str(error):
            raise
    else:
        raise AssertionError(f"expected {error_type.__name__} containing {fragment!r}")


def require_allocator_released(address: int) -> None:
    # Pointer attributes query the allocator. There is no dereference after free.
    try:
        attributes = cp.cuda.runtime.pointerGetAttributes(address)
    except cp.cuda.runtime.CUDARuntimeError as error:
        if error.status != 1:  # cudaErrorInvalidValue on older CUDA runtimes
            raise
    else:
        assert attributes.type != cp.cuda.runtime.memoryTypeDevice


class ObservedProducer:
    def __init__(self, signal):
        self.signal = signal
        self.address = None
        self.stream = None

    def __dlpack_device__(self):
        return self.signal.__dlpack_device__()

    def __dlpack__(self, *, stream, **options):
        self.stream = stream
        capsule = self.signal.__dlpack__(stream=stream, **options)
        self.address = capsule_address(capsule)
        return capsule


def fixture(backend: str, profile: str):
    indices = np.arange(ROWS)
    features = np.column_stack(
        [np.where(indices == 17, -1, indices % 7 + 1), (indices % 5 + 1) / 2]
    ).astype(np.float32)
    target = ((indices % 13) - 6).astype(np.float32)
    config = gafime.EngineConfig(
        backend=backend,
        precision=profile,
        metric_names=("pearson",),
        permutation_tests=0,
        num_repeats=1,
        random_seed=201,
    )
    artifact = gafime.GafimeEngine(config).compile(features, target, ("x", "control"))
    return artifact, (features[:, 0] - np.float32(1.5)) * features[:, 1]


def check_controls(mode: str) -> None:
    selected = "cpu" if mode == "default-wheel" else "cuda"
    artifact, _ = fixture(selected, "fp32")
    try:
        export = getattr(artifact.native_handle, METHOD, None)
        if mode == "default-wheel":
            assert export is None
        else:
            assert callable(export)
            expect_error(
                NotImplementedError,
                "gafime_gpu_query_recipe_device_export_v1 is missing",
                lambda: export(DESCRIPTOR, MEANS),
            )
            assert artifact.analyze().backend.selected_backend == "cuda"
    finally:
        artifact.close()


def check_device() -> None:
    artifact, expected = fixture("cuda", "fp32")
    export = getattr(artifact.native_handle, METHOD)
    try:
        assert artifact.analyze().backend.selected_backend == "cuda"
        invalid_terms = ((0, "log", 0.0, False), TERMS[1])
        expect_error(
            ValueError,
            "rejected row 17",
            lambda: export((invalid_terms, MULTIPLY, IDENTITY), (None, None)),
        )
        for mismatched in ((None, None), (1.5, 0.0)):
            expect_error(
                ValueError,
                "fitted mean does not match recipe centering",
                lambda: export(DESCRIPTOR, mismatched),
            )
        signal = export(DESCRIPTOR, MEANS)
        assert signal.__dlpack_device__() == DEVICE
        assert not hasattr(signal, "__cuda_array_interface__")
        expect_error(
            BufferError, "DLPack 1.0", lambda: signal.__dlpack__(max_version=(0, 8))
        )
        expect_error(
            BufferError,
            "existing device allocation",
            lambda: signal.__dlpack__(max_version=VERSION, copy=True),
        )
        expect_error(
            BufferError,
            "existing device allocation",
            lambda: signal.__dlpack__(max_version=VERSION, dl_device=(1, 0)),
        )
        expect_error(
            BufferError,
            "invalid DLPack CUDA stream",
            lambda: signal.__dlpack__(max_version=VERSION, stream=0),
        )
        unconsumed = export(DESCRIPTOR, MEANS).__dlpack__(max_version=VERSION)
        unused_address = capsule_address(unconsumed)
        del unconsumed
        gc.collect()
        require_allocator_released(unused_address)
    finally:
        artifact.close()

    observed = ObservedProducer(signal)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        result = cp.from_dlpack(observed, copy=False)
        assert result.shape == (ROWS,) and result.dtype == cp.float32
        assert result.device.id == DEVICE[1]
        assert result.data.ptr == observed.address and observed.stream == stream.ptr
        result += cp.float32(0.25)
    stream.synchronize()
    np.testing.assert_array_equal(result.get(), expected + np.float32(0.25))
    expect_error(BufferError, "already consumed", lambda: cp.from_dlpack(signal))
    address = result.data.ptr
    used = [result]
    del result, observed, artifact
    signal = None
    export = None
    release = threading.Thread(target=used.clear)
    release.start()
    release.join()
    gc.collect()
    require_allocator_released(address)

    mixed, _ = fixture("cuda", "mixed")
    try:
        expect_error(
            ValueError,
            "requires a CUDA ABI 1.1 FP32 matrix",
            lambda: getattr(mixed.native_handle, METHOD)(DESCRIPTOR, MEANS),
        )
    finally:
        mixed.close()
    print(
        json.dumps(
            {
                "status": "passed",
                "cupy": cp.__version__,
                "rows": ROWS,
                "dtype": "float32",
                "device": DEVICE,
                "producer_closed_before_export": True,
                "nondefault_stream": True,
                "matching_device_pointer": True,
                "consumed_and_unused_releases": True,
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("device", "default-wheel", "default-payload"),
        default="device",
    )
    mode = parser.parse_args().mode
    if mode == "device":
        check_device()
    else:
        check_controls(mode)
        print(f"{mode}: PASS")


if __name__ == "__main__":
    main()
