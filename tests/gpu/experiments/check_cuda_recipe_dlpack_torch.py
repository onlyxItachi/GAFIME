#!/usr/bin/env python3
"""Check an opt-in CUDA recipe signal on PyTorch's nondefault stream."""

import argparse
import ctypes
import importlib
import json

import numpy as np

import gafime
from gafime.recipes import FeatureRecipe, FeatureTerm, FittedRecipe


class CapsulePrefix(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("manager", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
        ("flags", ctypes.c_uint64),
        ("data", ctypes.c_void_p),
    ]


CAPSULE_POINTER = ctypes.pythonapi.PyCapsule_GetPointer
CAPSULE_POINTER.argtypes = [ctypes.py_object, ctypes.c_char_p]
CAPSULE_POINTER.restype = ctypes.POINTER(CapsulePrefix)


class ObservedSignal:
    def __init__(self, signal):
        self.signal = signal
        self.stream = None
        self.address = None

    def __dlpack_device__(self):
        return self.signal.__dlpack_device__()

    def __dlpack__(self, **kwargs):
        assert kwargs.get("max_version") == (1, 0)
        self.stream = kwargs["stream"]
        capsule = self.signal.__dlpack__(**kwargs)
        fields = CAPSULE_POINTER(capsule, b"dltensor_versioned").contents
        assert (fields.major, fields.minor, fields.flags) == (1, 0, 0)
        self.address = fields.data
        return capsule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize-torch-first", action="store_true")
    parser.add_argument(
        "--precision", choices=("fp32", "mixed", "fp64"), default="fp32"
    )
    args = parser.parse_args()
    dtype = np.float64 if args.precision == "fp64" else np.float32
    torch = None
    if args.initialize_torch_first:
        torch = importlib.import_module("torch")
        torch.cuda.init()

    rows = 517
    indices = np.arange(rows)
    features = np.column_stack(
        [np.where(indices == 17, -1, indices % 7 + 1), (indices % 5 + 1) / 2]
    ).astype(dtype)
    if args.precision == "fp64":
        features[0, 0] += 2.0**-35
    target = ((indices % 13) - 6).astype(dtype)
    config = gafime.EngineConfig(
        backend="cuda",
        precision=args.precision,
        metric_names=("pearson",),
        permutation_tests=0,
    )
    # Resolve an ordinary fitted definition against reordered resident input.
    fitted = FittedRecipe(
        FeatureRecipe(
            (FeatureTerm("x", center=True), FeatureTerm("control")), ("multiply",)
        ),
        (1.5, None),
        precision=args.precision,
    )
    restored = FittedRecipe.from_json(fitted.to_json())
    artifact = gafime.compile(
        features[:, ::-1].copy(), target, ("control", "x"), config=config
    )
    try:
        signal = restored._execute_compiled(artifact, "_apply_local_cuda_recipe_dlpack")
    finally:
        artifact.close()

    if torch is None:
        torch = importlib.import_module("torch")
    assert torch.cuda.is_available()
    kind, ordinal = signal.__dlpack_device__()
    assert kind == 2
    device = torch.device("cuda", ordinal)
    stream = torch.cuda.Stream(device=device)
    expected_dtype = torch.float64 if args.precision == "fp64" else torch.float32
    observed = ObservedSignal(signal)
    with torch.cuda.stream(stream):
        result = torch.from_dlpack(observed, copy=False)
        assert result.device == device and result.dtype == expected_dtype
        assert result.shape == (rows,) and result.stride() == (1,)
        assert result.data_ptr() == observed.address
        assert stream.cuda_stream == observed.stream and observed.stream not in {
            0,
            1,
            2,
        }
        result.add_(1.0)
        # The imported tensor is an independent leaf. Gradients belong to
        # PyTorch and cannot flow back through a closed GAFIME producer.
        result.requires_grad_()
        result.square().sum().backward()
        actual = result.detach().cpu().numpy()
        gradient = result.grad.cpu().numpy()
    expected = (features[:, 0] - dtype(1.5)) * features[:, 1] + dtype(1.0)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(gradient, expected * dtype(2))
    try:
        torch.from_dlpack(observed, copy=False)
    except BufferError as error:
        assert "already consumed" in str(error)
    else:
        raise AssertionError("producer allowed a second transfer")
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "torch_cuda_build": torch.version.cuda,
                "device": torch.cuda.get_device_name(device),
                "rows": rows,
                "precision": args.precision,
                "dtype": actual.dtype.name,
                "leaf_gradient_equal": True,
                "torch_initialized_first": args.initialize_torch_first,
                "same_device_pointer": True,
                "artifact_closed": True,
                "nondefault_stream": True,
                "result_equal": True,
            }
        )
    )


if __name__ == "__main__":
    main()
