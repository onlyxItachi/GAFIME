"""Extract the pinned CUDA computation for the standalone tag-reuse experiment."""

import argparse
import hashlib
from pathlib import Path


def emit(source: Path, output: Path) -> None:
    kernel = source.read_bytes()
    if hashlib.sha256(kernel).hexdigest() != (
        "be2d9ada7b4edb72ef67d1b18582c547784104a5c0f42a55aaac20ec95543541"
    ):
        raise ValueError("review the changed mixed histogram source before rebuilding")
    begin = kernel.index(b"__global__ void mutual_info_kernel(")
    decl = kernel.index(b"    __shared__ Storage minimum_x;", begin)
    raw = kernel.index(b"    Storage local_min_x =", decl)
    done = kernel.index(
        b"    const Accumulation total = static_cast<Accumulation>(valid_count);", raw
    )
    end = kernel.index(b"\n}\n\ntemplate <typename Storage>", done)
    histogram = kernel[raw:done]
    # Record the actual paired count on the same branch that returns zero
    # before building a histogram. The non-instrumented branch compiles out.
    statement = b"            metric_values[combo_row * metric_count + metric_index] = static_cast<Result>(0);"
    if histogram.count(statement) != 1:
        raise ValueError("early return layout")
    histogram = histogram.replace(
        statement,
        b"            if constexpr (inspect) audit[combo_row] = {unsigned(route), valid_count, 0, 0, 0};\n"
        + statement,
    )
    finalize = kernel[done:end] + b"\n"
    if hashlib.sha256(finalize).hexdigest() != (
        "5150a34b0a5685f679ec23ac6e731bc094483045e8454bc81d0e03d1950786b9"
    ):
        raise ValueError("changed mixed reduction")
    for name, buf in (
        ("declare", kernel[decl:raw]),
        ("raw", histogram),
        ("finalize", finalize),
    ):
        target = output / f"cuda_mi_tag_{name}.inc"
        with target.open("xb") as stream:
            stream.write(buf)
        print(hashlib.sha256(buf).hexdigest(), target.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="writable build directory")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    emit(root / "src/cuda/precision_kernels.cu", args.output)
