# Replaying and repeating

From this directory, offline verification requires Python 3.11+ with
standard-library LZMA support. No wheel, device, NumPy or Git access is
needed for the default commands. The first command prints every arm's
wall and process medians and **all** within-block wall contrasts.
`--json` returns every validated summary including process contrasts.
The tests mutate copies in memory, including internally rehashed
records, and verify rejection. The archival programs are never imported
by the verifier.

```bash
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --json
# Optional, with the historical commits present in a trusted local clone
python3 -IB replay.py --git /path/to/GAFIME
```

The compressed JSON objects map relative names to exact file text.
`raw.json.xz` preserves the original worker JSON, summary JSON and
guard logs. Each summary pins the raw workers. `runner.json.xz`
preserves the measured launchers and workers including shared helpers.
Offline replay checks both archive hashes, worker and script identities,
sample shape, execution order, guard outcomes, host controls, source,
tree, wheel, native and result consistency, and recomputes every paired
summary. Optional Git checking verifies the historical trees and
tracked Python bytes. The original local smoke receipts include
workstation paths and are referenced by hash only. No wheel or installed
environment is embedded. The optional Git check does not rebuild,
re-execute or authenticate those original local artifacts.

## Fresh Linux comparison

Use a new private directory, an existing local clone holding the
commits, and a compatible offline build environment. Read the extracted
scripts before use. The workers use `taskset -c 2`, `/proc`, and
one thread. The original build used clean Cargo targets, default
features and no incremental compilation. Set `PY` to an absolute
CPython 3.15.3 executable. Set `GAFIME_CHECKOUT` to the absolute
clone path and `WORK_ROOT` to a private scratch directory outside the
checkout. Make sure Cargo and uv already have the dependencies cached.
Use the recorded tool versions above for comparability. Keep space for
one clean build and four wheels and environments. Use an appropriate
resource guard before each heavy step. These are fresh measurements
with new provenance, never replacements for the saved records.

```bash
set -euo pipefail
umask 077
export GIT_NO_REPLACE_OBJECTS=1 GIT_NO_LAZY_FETCH=1 GIT_OPTIONAL_LOCKS=0
unset GAFIME_V1_BOUNDARY_MODULE
study=$(mktemp -d "${WORK_ROOT:?}/labels.XXXXXXXX")
python3 -IB replay.py --git "${GAFIME_CHECKOUT:?}" --extract "$study/ops"
cd "$study"
ln -s "$GAFIME_CHECKOUT" core
mkdir -p run/clean
A=f50e5f745e5f81198edb868bb2167cfa60853f0b
B=4626f0c63a11465e11ad84da43247fa1cb16e93d
C=a69182d56da4a857e2785057e2936f7d4cd7eaa2
D=1013951710319059cbe6674f0baa1923a06e569d

# Call once per commit, serially, inside your build guard.
build_arm() (
  set -euo pipefail
  h=$1
  out="$study/run/clean/wheel-${h:0:10}"
  mkdir "$out" "$out/project" "$out/dist"
  git -C core archive "$h" | sha256sum >"$out/source.tar.sha256"
  git -C core archive "$h" | tar xf - -C "$out/project"
  git -C core rev-parse "$h" "$h^{tree}" >"$out/receipt"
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
    env/bin/python -I - <<'PY'
from pathlib import Path
import hashlib, numpy, polars, sys
import gafime.gafime_py as native
print(sys.version, polars.__version__, numpy.__version__)
print(hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest())
PY
    env/bin/python -I project/tests/release_measure/installed_wheel_smoke.py \
      --source-root "$out/project" --check-polars-profile
  } >>receipt
)
# build_arm "$A"   # repeat for "$B", "$C" and "$D"
```

The launchers verify the fixed receipt layout and require the
**same native binary** in the four-arm comparisons. Toolchain or
path-dependent differences should be investigated before comparison.
For each study run the slice commands serially with fresh tags. Each
`compare` rechecks the workers and installed source identities.
For the earlier two-arm and three-arm contrasts use
`ops/labels-live/driver.py` without an extra option for eight AB blocks
or with `--third "$C"` for six ABC blocks. Use `iteration.py` without
`--fourth` for the six ABC delivery blocks.

```bash
for spec in four:warm iteration:delivery; do
  script="ops/labels-live/${spec%:*}.py"
  tag="${spec#*:}"
  for first in 0 2 4 6; do
    python3 -IB "$script" run "$tag" "$first" "$((first + 2))" --fourth "$D"
  done
  python3 -IB "$script" compare "$tag" 0 8 --fourth "$D" >"$tag.json"
done
```
