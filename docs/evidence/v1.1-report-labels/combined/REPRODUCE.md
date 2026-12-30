# Replaying the combined study

From this directory, use Python 3.11+ with standard-library LZMA support.
The default commands need no installed GAFIME, network, Git or device.
They never import or execute the archived programs.

```bash
sha256sum --check SHA256SUMS
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --tables | cmp - RESULTS.md
python3 -IB replay.py --json | sha256sum
```

The last command should print the historical summary SHA-256
`26dd58f591f94dbfd7a1ac046860a82b3e0f9fe71b5e726d1fe249245be2b486`.
The original protocol manifest SHA-256 is
`88241d418740a9fd9430f835a0cf9d2042bea9763212727157bf856a99570585`.
Checksums bind bytes to this packet. They provide no independent signature.

Both XZ files contain JSON dictionaries mapping relative names to exact file
texts. `--extract NEW_DIRECTORY` writes both under a new directory, preserving
the original bytes. `--git LOCAL_CHECKOUT` optionally checks the two commit
trees and all four Python blobs using local Git objects, with lazy fetching
disabled. The checkout must already contain both commits.

- `raw.json.xz` contains `summary.json`, `binding.json` and 96 primary worker
  JSON files under `rows/`. Each filename identifies the zero-based phase,
  lane and role. Each sample is `[wall_ns, process_ns]` under `ns`, directly
  on lifecycle workers and under `cases[case]` on other workers. The clocks
  are `perf_counter_ns` and `process_time_ns`. The latter's interval brackets
  the former. The absolute timestamps and numeric worker IDs are used only
  for order, interval containment and process uniqueness.
- `runner.json.xz` includes the original plan, protocol, manifest, controller
  and five helpers, plus the two changed Python modules per revision under
  `source/{A,B}/python/`. The frozen controller and its historical README
  refer to private operations scripts. The standalone commands here replace
  that infrastructure for readers.
- Replay pins both archives and the original binding, manifest and summary.
  It checks the plan, each worker hash, launcher and artifact binding,
  time ordering, phase boundaries, guard metrics, CPU and thread settings,
  case order, clock samples and cross-lane result identities. It reconstructs
  ordered interaction descriptors and name digests, checks the recorded
  oracle relationships and recomputes all comparisons and RSS summaries.
  There are 48 endpoints × 2 clocks × 2 contrasts × 3 order groupings.
  `--json` includes all arm medians and both orders for both contrasts.
  `checks.py` includes mutations with repaired inner checksums.
- The live controller verified archive, build, smoke and package receipts.
  Workers checked installed files against their wheel and native mappings.
  The summary and binding preserve their recorded hashes. Wheels, installed
  environments, build and smoke logs and raw guard logs remain outside
  this packet. The original private replay checked all twelve guard digests
  and their ordered worker lines. Public replay checks the pinned aggregate
  fields only. The original phase requests were 0.008 GiB additional disk,
  1.85 GiB RAM and 85 seconds each, with a 25-second worker timeout. The
  largest phase took 7.362 seconds. The lowest reported available RAM and
  free disk were 8.396 and 141.723 GiB. These are observed host margins,
  separate from process peak RSS.

## Fresh Linux comparison

This optional procedure produces a separate study with new artifacts,
measurements and guard records. Use an isolated Linux environment with
`/proc`, `taskset`, logical CPU 2 and offline dependencies. Review the
extracted sources before running them. The historical toolchain used
maturin 1.16.0, rustc 1.100.1 (LLVM 23.1.5), CPython 3.15.3,
Polars 2.2.0 and NumPy 2.5.5. Set `PY` to the absolute Python executable,
`GAFIME_CHECKOUT` to an absolute trusted local checkout and `WORK_ROOT` to
a private scratch directory outside that checkout.

The historical build used fresh Git archives and clean temporary Cargo
targets. This example keeps its build directories. Allow ample space for
two clean builds and their environments. The small phase budgets above
apply only to measurement. Keep build and measurement phases separate.
Use an appropriate external resource guard for each heavy action and
save that guard's status, timing, resource observations and output. The
private guard, build wrappers and dependency cache are not included.

```bash
set -euo pipefail
umask 077
packet=$PWD
export GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1 GIT_OPTIONAL_LOCKS=0
export GIT_ALLOW_PROTOCOL="" UV_OFFLINE=1
unset GAFIME_V1_BOUNDARY_MODULE
study=$(mktemp -d "${WORK_ROOT:?}/labels.XXXXXXXX")
python3 -IB replay.py --git "${GAFIME_CHECKOUT:?}" --extract "$study/input"
cd "$study/input/runner"
sha256sum --check MANIFEST.sha256
ln -s helpers ops
ln -s "$GAFIME_CHECKOUT" core
mkdir -p run/clean
A=b7e49ad848b361d10d5f4d5b2d315a3835e50b61
B=f416bc6fe5eec20d9e5d73c58d9fac02305d51c1

# Invoke once for each revision inside a suitable build guard.
build_arm() (
  set -euo pipefail
  h=$1
  out="$PWD/run/clean/wheel-${h:0:10}"
  mkdir "$out" "$out/project" "$out/dist"
  git -C core archive "$h" | sha256sum > "$out/source.tar.sha256"
  git -C core archive "$h" | tar xf - -C "$out/project"
  git -C core rev-parse "$h" "$h^{tree}" > "$out/receipt"
  cd "$out/project"
  export CARGO_TARGET_DIR="$out/target" CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2
  maturin build --locked --offline --release --interpreter "${PY:?}" --out "$out/dist"
  cd "$out"
  uv venv --python "$PY" env
  uv pip install --offline --python env/bin/python dist/*.whl polars==2.2.0 numpy==2.5.5
  uv pip check --python env/bin/python
  {
    sha256sum dist/*.whl
    maturin --version
    rustc -Vv
    env/bin/python -IB - <<'PY'
from pathlib import Path
import hashlib, numpy, polars, sys
import gafime.gafime_py as native
print(sys.version, polars.__version__, numpy.__version__)
print(hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest())
PY
    env/bin/python -IB project/tests/release_measure/installed_wheel_smoke.py \
      --source-root "$out/project" --check-polars-profile
  } >> "$out/receipt"
)
```

Call `build_arm "$A"` then `build_arm "$B"` serially under the chosen
build controls. Keep the same shell and the extracted runner directory.
For measurement, set `CPU_GUARD` to the absolute path of a local wrapper
that accepts a command and its arguments, grants exclusive access, enforces
local limits, logs each invocation separately, propagates failures and
releases the lock between invocations. This wrapper is site-specific.
Run one phase per acquisition.

```bash
for i in {0..11}
do
  "${CPU_GUARD:?}" nice -n 12 python3 -IB "$packet/fresh.py" --phase "$i"
done
python3 -IB "$packet/fresh.py" --summarize
```

`fresh.py` checks the extracted files against this packet. It reuses the
controller's binding checks, job construction, worker environment, order and
result checks. Workers use isolated Python in each wheel's environment.
The driver requires identical native bytes across the two fresh wheels and
exact tracked Python bytes. Rebuilt hashes can differ from historical
hashes. A partial or failed phase ends the series. Preserve that directory
and start a new study for a retry. Keep the external guard receipts with
`fresh/binding.json`, the raw `fresh/rows/`, per-phase digest files and
`fresh/comparison.json`. The fresh summary makes no assertion about the
external guard. Do not substitute it into the historical archives.
