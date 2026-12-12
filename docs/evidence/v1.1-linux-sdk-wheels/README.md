# CUDA 13.5 and ROCm 10.2 on installed Linux wheels

These are private development builds for Linux x86-64. The package version in
metadata is inherited from the checkout. Never install by version from an
index, publish these builds or mix them with the v1.0.0 release.

The [3.11 receipt](cp311.json) and [3.14 receipt](cp314.json) bind the
installed Core wheel, Python dependencies, SDK payload archives, installed
libraries, loaded runtimes and the companion machine-code reports. CUDA
13.5.37 ran on an RTX 4060 Laptop (SM89). ROCm 10.2 ran on a Radeon 890M
(gfx1150). Each clean environment passed the installed three-profile checks
and the Core/CUDA/ROCm end-to-end precision suite, including 36 cross-backend
comparisons, 58 graph replays and 27 target changes. These counts are per
environment. The existing suite defines tolerances and exercise boundaries.

| Check | CUDA | ROCm |
|---|---|---|
| Static precision, split top-k and spill gates | 7 SM targets plus two sm_120 PTX entries listed separately | 13 gfx targets |
| Packaging | system CUDA wheel after auditwheel repair, CUDA composition passed | diagnostic thin linux_x86_64 wheel |
| Runtime | CUDA API 13050 | HIP API 71726434, HIP and HSA file hashes checked |

Only SM89 and gfx1150 executed physically. The HIP SONAME alone cannot
distinguish the 10.2 SDK from the existing 7.2.3 environment. The isolated
builder sets the actual runtime policy in staging and the installed checker
requires the real loaded files to resolve to the expected SDK files.
The production ROCm composition and publication gates still require 7.2.3.

## Provenance and reproduction

Core was built from #233 with Rust 1.100.1. For 3.11 the checked-in builder
ran at af01d2ef. For 3.14 a prototype at 4353e0fb used the same payload
stager, build from sdist, and SDKs. Its setup.py, pyproject.toml, README
and per-backend policy matched the new staging outputs byte for byte.
Only the 3.11 build has a builder-generated receipt. Both installations
were checked with b1f97a5f. Each JSON file names the exact revisions.
The precision summaries retain a digest of the local full log for traceability.

For each interpreter, use a dedicated builder with build 1.6.1, setuptools
84.2.1, wheel 0.48.0 and patchelf 0.19.3.0. Use auditwheel 6.8.2 for repair.
Set CUDA and HIP to separate absolute SDK prefixes, OUT to a private scratch
directory and CORE to the matching Core development wheel. Use a clean
runtime venv with the corresponding NumPy, PyArrow and Polars versions.
Run from the checkout with these variables and the builder active.

```bash
set -euo pipefail
src=$PWD
probe="$src/tests/gpu/experiments"
measure="$src/tests/release_measure"
python "$probe/build_sdk_payload.py" cuda "$CUDA" "$OUT/cuda"
python "$probe/build_sdk_payload.py" rocm "$HIP" "$OUT/rocm"
auditwheel repair --plat manylinux_2_28_x86_64 --exclude libcudart.so.13 \
  --wheel-dir "$OUT/repaired" "$OUT"/cuda/dist/*.whl
python "$measure/artifact_01_release_composition.py" --scope cuda-wheel --artifacts "$OUT/repaired"
cd "$OUT"
unset PYTHONPATH GAFIME_CUDA_V1_LIB GAFIME_ROCM_V1_LIB
export LD_LIBRARY_PATH="$CUDA/lib:$HIP/lib:$HIP/lib/llvm/lib:$HIP/lib/rocm_sysdeps/lib"
export PATH="$CUDA/bin:$HIP/bin:$HIP/lib/llvm/bin:$PATH"
py="$RUNTIME/bin/python"
"$py" -m pip install --no-index --no-deps "$CORE" repaired/*.whl rocm/dist/*.whl
"$py" "$probe/check_sdk_install.py" cuda "$CUDA" repaired/*.whl
"$py" "$probe/check_sdk_install.py" rocm "$HIP" rocm/dist/*.whl
site=$("$py" -c 'import sysconfig;print(sysconfig.get_path("platlib"))')
flags=(--require-precision-profiles --require-topk-split --require-no-spills)
cuobjdump --all-fatbin --list-ptx "$site/gafime_cuda/libgafime_cuda.so"
"$py" "$measure/gpu_static_kernel_report.py" "${flags[@]}" \
  --write-evidence-dir cuda-static --evidence-wheel repaired/*.whl \
  --cuda-lib "$site/gafime_cuda/libgafime_cuda.so"
"$py" "$measure/gpu_static_kernel_report.py" "${flags[@]}" \
  --write-evidence-dir hip-static --evidence-wheel rocm/dist/*.whl \
  --hip-all-targets --hip-lib "$site/gafime_rocm/libgafime_rocm.so"
"$py" "$measure/precision_01_end_to_end_profiles.py" --backend core --backend cuda --backend rocm
```

Set RUNTIME to the absolute path of the runtime venv. Supply working
cuobjdump, nvdisasm and LLVM tools as for the existing static gate.
The [prefix tests](../v1.1-linux-recipe-toolchain-diagnostic.md) cover
separate experimental local recipes. Neither study qualifies a production
pin change. Windows, intermediate Python wheels, hosted release builds,
runtime distribution policy and full release provenance remain separate.
