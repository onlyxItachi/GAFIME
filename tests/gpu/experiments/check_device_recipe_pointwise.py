"""Compare the standalone device fixture with an installed typed Core recipe wheel."""

import argparse
import csv
import math
import re
import struct
import subprocess
from pathlib import Path

from gafime.recipes import FeatureRecipe, FeatureTerm, FittedRecipe

ROWS = 517
COLUMNS = (
    "x",
    "positive",
    "divisor",
    "domain",
    "minus_zero",
    "zero",
    "large",
    "overflow",
    "nonfinite",
)
PROFILES = ("fp32", "mixed", "fp64")
TRANSFORMS = (
    "identity",
    "log",
    "exp",
    "sqrt",
    "tanh",
    "sigmoid",
    "square",
    "negate",
    "abs",
    "inverse",
    "cube",
    "relu",
    "leaky_relu",
    "gelu_tanh",
    "silu",
    "softplus",
)
FOLDS = ("multiply", "add", "subtract", "divide")
ALLOW_LIBM_DIFFERENCE = {
    "log",
    "exp",
    "sqrt",
    "tanh",
    "sigmoid",
    "gelu_tanh",
    "silu",
    "softplus",
    "composition",
    "tail",
}


def declarations():
    term = FeatureTerm
    cases = {
        name: FeatureRecipe(
            (
                term(
                    "positive" if name in ("log", "sqrt", "inverse") else "x",
                    name,
                    parameter=0.2 if name == "leaky_relu" else 0.0,
                ),
            ),
        )
        for name in TRANSFORMS
    }
    cases.update(
        {
            operator: FeatureRecipe((term("x"), term("positive")), (operator,))
            for operator in FOLDS
        }
    )
    for operator in ("maximum", "minimum"):
        cases[operator] = FeatureRecipe((term("minus_zero"), term("zero")), (operator,))
    cases.update(
        {
            "composition": FeatureRecipe(
                (
                    term("positive", "log"),
                    term("divisor", "sqrt"),
                    term("x", center=True),
                ),
                ("multiply", "subtract"),
                "softplus",
            ),
            "five_terms": FeatureRecipe(
                tuple(map(term, ("positive", "divisor", "x", "positive", "divisor"))),
                ("subtract", "multiply", "add", "divide"),
            ),
            "width": FeatureRecipe(
                (term("large"), term("positive"), term("large")), ("add", "subtract")
            ),
            "invalid_log": FeatureRecipe((term("domain", "log"),)),
            "invalid_sqrt": FeatureRecipe((term("domain", "sqrt"),)),
            "invalid_divide": FeatureRecipe(
                (term("divisor"), term("domain")), ("divide",)
            ),
            "invalid_overflow": FeatureRecipe((term("overflow", "square"),)),
            "invalid_output": FeatureRecipe(
                (term("positive"), term("divisor")), ("subtract",), "log"
            ),
            "invalid_inverse": FeatureRecipe((term("domain", "inverse"),)),
            "invalid_combiner": FeatureRecipe(
                (term("overflow"), term("overflow")), ("multiply",)
            ),
            "invalid_nonfinite": FeatureRecipe((term("nonfinite"),)),
            "signed_zero": FeatureRecipe((term("minus_zero", "relu"),)),
            "tail": FeatureRecipe((term("positive", "sqrt"),), output="inverse"),
        }
    )
    return cases


def dataset(profile):
    high = float.fromhex(
        "0x1.fffffffffffffp+1023" if profile == "fp64" else "0x1.fffffep+127"
    )
    tiny = math.ldexp(1.0, -1074 if profile == "fp64" else -149)
    rows = []
    for row in range(ROWS):
        x = {0: -10.0, 1: 10.0, 2: -tiny}.get(row, (row % 17 - 8) * 0.25 or -0.0)
        domain = -1.0 if row in (17, 300) else -0.0 if row in (3, 512) else 1.0
        nonfinite = {258: math.nan, 513: math.inf}.get(row, 1.0)
        rows.append(
            (
                x,
                (row % 13 + 1) / 8,
                (row % 7 + 1) / 4,
                domain,
                -0.0,
                0.0,
                100_000_000.0,
                high if row in (257, 516) else 1.0,
                nonfinite,
            )
        )
    return rows


def compare(binary):
    output = subprocess.run(
        [str(binary.resolve())], check=True, capture_output=True, text=True
    )
    cases = declarations()
    data = {profile: dataset(profile) for profile in PROFILES}
    remaining = {(profile, case) for profile in PROFILES for case in cases}
    counts = {profile: [0, 0, 0.0] for profile in PROFILES}
    for profile, name, invalid, *encoded in csv.reader(output.stdout.splitlines()):
        remaining.remove((profile, name))
        recipe = cases[name]
        means = tuple(0.5 if term.center else None for term in recipe.terms)
        fitted = FittedRecipe(recipe, means, precision=profile)
        try:
            expected = fitted.apply(data[profile], COLUMNS)
        except ValueError as exc:
            error = re.fullmatch(
                r"recipe domain or overflow error at row (\d+)", str(exc)
            )
            if error is None or invalid != error[1] or encoded:
                raise AssertionError((profile, name, invalid, str(exc))) from exc
            counts[profile][1] += 1
            continue
        if invalid or len(encoded) != ROWS:
            raise AssertionError(
                (profile, name, "unexpected disposition", invalid, len(encoded))
            )
        precision = "d" if profile == "fp64" else "f"
        epsilon = math.ldexp(1.0, -52 if profile == "fp64" else -23)
        for row, (actual_text, want) in enumerate(zip(encoded, expected, strict=True)):
            actual = float.fromhex(actual_text)
            exact = struct.pack(precision, actual) == struct.pack(precision, want)
            error = abs(actual - want) / max(1.0, abs(want))
            if not math.isfinite(actual) or (
                not exact
                and (
                    name not in ALLOW_LIBM_DIFFERENCE
                    or (actual == want == 0.0)
                    or error > 8 * epsilon
                )
            ):
                raise AssertionError((profile, name, row, actual, want))
            counts[profile][0] += 1
            counts[profile][2] = max(counts[profile][2], error)
    if remaining:
        raise AssertionError(("missing fixture results", remaining))
    for profile, (cells, invalid, error) in counts.items():
        print(
            f"{profile},{cells} valid rows,{invalid} matching rejections,{error:.9e} max error"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    compare(parser.parse_args().executable)
