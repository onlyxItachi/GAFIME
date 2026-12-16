#!/usr/bin/env python3
"""Verify one-shot delivery of compact discovery columns on a physical CUDA device."""

import argparse
import json

import numpy as np

from gafime import ComputeBudget, EngineConfig
from gafime.errors import V1UnsupportedError
from gafime.recipes import FeatureRecipe, FeatureTerm, compile_discovery


def consume(mode, signal, expected):
    assert signal.__dlpack_device__() == (2, 0)
    if mode == "torch":
        import torch
        from check_cuda_recipe_dlpack_torch import ObservedSignal

        observed = ObservedSignal(signal)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            result = torch.from_dlpack(observed, copy=False)
            assert result.device.index == 0 and result.stride() == (1,)
            assert result.data_ptr() == observed.address
            assert observed.stream == stream.cuda_stream
            original = result.cpu().numpy()
            result.add_(1.0)
        stream.synchronize()
    else:
        import cupy as cp
        from check_cuda_recipe_dlpack import ObservedProducer

        observed = ObservedProducer(signal)
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            result = cp.from_dlpack(observed, copy=False)
            assert result.device.id == 0 and result.flags.c_contiguous
            assert result.data.ptr == observed.address and observed.stream == stream.ptr
            original = result.get()
            result += expected.dtype.type(1.0)
        stream.synchronize()
    assert original.shape == expected.shape and original.dtype == expected.dtype
    assert original.tobytes() == expected.tobytes()  # Includes signed zero.
    try:
        signal.__dlpack__(max_version=(1, 0))
    except BufferError as error:
        assert "already consumed" in str(error)
    else:
        raise AssertionError("signal transferred twice")
    return result


def check(mode, precision, projection):
    dtype = np.float64 if precision == "fp64" else np.float32
    a = (np.arange(517) % 7 - 3).astype(dtype)
    a[3] = -0.0
    b = (np.arange(len(a)) % 5 + 1).astype(dtype)
    if precision == "fp64":
        b[0] += 2.0**-35
    expected = a * b**2
    config = EngineConfig(
        backend="cuda",
        precision=precision,
        budget=ComputeBudget(max_comb_size=1),
        metric_names=("pearson",),
        num_repeats=1,
        permutation_tests=0,
    )
    declarations = [
        FeatureRecipe((FeatureTerm("a", "sqrt"),)),
        FeatureRecipe((FeatureTerm("a"),)),
        FeatureRecipe((FeatureTerm("a", "inverse"),)),
        FeatureRecipe((FeatureTerm("a"), FeatureTerm("b", "square")), ("multiply",)),
    ]
    with compile_discovery(
        np.column_stack([a, b]),
        expected,
        ["a", "b"],
        declarations,
        config=config,
        projection=projection,
    ) as search:
        assert search.declaration_indices == (1, 3)
        assert search.rejected == ((0, 0), (2, 3))
        assert search.artifact.backend.selected_backend == "cuda"
        if mode.startswith("standard-"):
            try:
                next(search.iter_cuda_features([0]))
            except V1UnsupportedError as error:
                if mode == "standard-wheel":
                    assert "local-cuda-recipe-dlpack" in str(error)
                else:
                    version = 1 if precision == "fp32" else 2
                    assert (
                        f"gafime_gpu_query_recipe_device_export_v{version} is missing"
                        in str(error)
                    )
            else:
                raise AssertionError("ordinary build unexpectedly exported a signal")
            assert search.artifact.analyze().backend.selected_backend == "cuda"
            return
        search.artifact.feature_names.reverse()
        signals = search.iter_cuda_features([1, 0])
        declaration, first = next(signals)
        assert declaration == 3
        mutated = consume(mode, first, expected)
        search.artifact.update_target(-expected)
        declaration, second = next(signals)
        assert declaration == 1
        # A fresh pull after mutation must still see the original projection.
        declaration, repeated = next(search.iter_cuda_features([1]))
        assert declaration == 3
        pending = search.iter_cuda_features([0])
    try:
        next(pending)
    except RuntimeError as error:
        assert "closed" in str(error)
    else:
        raise AssertionError("pull after artifact closure succeeded")
    after = mutated.cpu().numpy() if mode == "torch" else mutated.get()
    np.testing.assert_array_equal(after, expected + dtype(1.0))
    consume(mode, second, a)
    consume(mode, repeated, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("torch", "cupy", "standard-wheel", "standard-payload")
    )
    mode = parser.parse_args().mode
    for precision in ("fp32", "mixed", "fp64"):
        for projection in (
            ("core",) if mode.startswith("standard-") else ("core", "backend")
        ):
            check(mode, precision, projection)
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        precision=precision,
                        projection=projection,
                        status="passed",
                    )
                )
            )


if __name__ == "__main__":
    main()
