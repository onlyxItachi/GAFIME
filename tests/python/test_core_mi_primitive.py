import math
import os
import struct

import pytest

from gafime import ComputeBudget, EngineConfig, GafimeEngine, subfunctions


@pytest.fixture
def core_mi():
    if os.environ.get("GAFIME_TEST_INSTALLED_PACKAGE") == "1":
        return subfunctions.core_mutual_info
    pytest.importorskip("gafime.gafime_py")
    return subfunctions.core_mutual_info


def _packed(precision, values):
    code = "d" if precision == "fp64" else "f"
    return struct.pack(f"<{len(values)}{code}", *values)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize("approximate", [False, True])
def test_core_mi_matches_independent_balanced_histogram_oracle(
    core_mi, precision, approximate
):
    finite_rows = 64
    signal = [float(index % 2) for index in range(finite_rows)] + [math.nan, 1.0]
    target = signal[:finite_rows] + [0.0, math.inf]
    score = core_mi(
        _packed(precision, signal),
        _packed(precision, target),
        rows=len(signal),
        precision=precision,
        mi_bins=2,
        mi_approximate=approximate,
    )
    expected = math.log(2.0) - 1.0 / (2.0 * finite_rows)
    if approximate:
        expected /= math.log(2.0)
    tolerance = 2e-7 if precision == "fp32" else 1e-15
    assert type(score) is float
    assert score == pytest.approx(expected, rel=0.0, abs=tolerance)
    if precision == "fp32":
        assert score == struct.unpack("<f", struct.pack("<f", score))[0]


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize("pairs,bins", [(508, 8), (512, 8), (16384, 8), (73728, 96)])
def test_fixed_core_mi_recovers_unequal_global_marginals(
    core_mi, precision, pairs, bins
):
    # Four equally likely X states map deterministically to three Y states.
    # At the largest size individual stripes can be constant. Two extreme
    # unpaired values must affect neither the ranges nor the marginals.
    width = pairs // 4
    signal = [value for value in (0, 3, 5, 8) for _ in range(width)]
    target = [value for value in (0, 4, 4, 8) for _ in range(width)]
    signal.extend([math.nan, -1e6])
    target.extend([1e6, math.inf])
    if pairs == 508:
        # Match the declared shape of the 512-pair case. Only the
        # retained count crosses the small-input counting threshold.
        signal.extend([math.nan] * 4)
        target.extend([0.0] * 4)
    score = core_mi(
        _packed(precision, signal),
        _packed(precision, target),
        rows=len(signal),
        precision=precision,
        mi_bins=bins,
        mi_approximate=True,
    )
    expected = (1.5 * math.log(2.0) - 3.0 / pairs) / math.log(3.0)
    tolerance = 2e-7 if precision == "fp32" else 1e-15
    assert score == pytest.approx(expected, rel=0.0, abs=tolerance)


@pytest.mark.parametrize("precision", ["fp32", "mixed", "fp64"])
@pytest.mark.parametrize("approximate", [False, True])
@pytest.mark.parametrize("finite_rows", [96, 320])
def test_core_mi_matches_the_existing_unary_core_route(
    core_mi, precision, approximate, finite_rows
):
    signal = [math.sin(index / 7) for index in range(320)]
    signal[finite_rows:] = [math.nan] * (len(signal) - finite_rows)
    target = [math.cos(index / 9) for index in range(320)]
    config = EngineConfig(
        backend="core",
        precision=precision,
        metric_names=("mutual_info",),
        mi_bins=13,
        mi_approximate=approximate,
        budget=ComputeBudget(max_comb_size=1),
        num_repeats=1,
        permutation_tests=0,
    )
    report = GafimeEngine(config).analyze([[value] for value in signal], target, ["x"])
    score = core_mi(
        _packed(precision, signal),
        _packed(precision, target),
        rows=len(signal),
        precision=precision,
        mi_bins=13,
        mi_approximate=approximate,
    )
    assert len(report.interactions) == 1
    assert score == report.interactions[0].metrics["mutual_info"]


@pytest.mark.parametrize("mutable", [bytearray(8), memoryview(bytes(8)), [0.0, 1.0]])
def test_core_mi_requires_an_immutable_byte_snapshot(core_mi, mutable):
    with pytest.raises(TypeError):
        core_mi(mutable, bytes(8), rows=2, precision="mixed")
    with pytest.raises(TypeError):
        core_mi(bytes(8), mutable, rows=2, precision="mixed")


@pytest.mark.parametrize(
    ("signals", "options", "message"),
    [
        ((b"", b""), {"rows": 0}, "rows must be in"),
        ((b"", b""), {"rows": 1_048_577}, "rows must be in"),
        ((bytes(8), bytes(8)), {"precision": "float32"}, "precision must be one of"),
        ((bytes(8), bytes(8)), {"precision": "fp64"}, "byte lengths must match"),
        ((bytes(8), bytes(4)), {}, "byte lengths must match"),
        ((bytes(9), bytes(8)), {}, "byte lengths must match"),
        ((bytes(8), bytes(8)), {"mi_bins": 1}, "mi_bins must be at least 2"),
    ],
)
def test_core_mi_rejects_unsupported_input_before_scoring(
    core_mi, signals, options, message
):
    options = {"rows": 2, "precision": "mixed", **options}
    with pytest.raises(ValueError, match=message):
        core_mi(*signals, **options)
