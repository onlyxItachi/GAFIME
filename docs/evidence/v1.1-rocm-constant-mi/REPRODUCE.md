# Replaying the ROCm constant-target MI comparison

Run from this directory on CPython 3.11 or newer with the standard
library and LZMA support. Offline replay requires neither an accelerator
nor an installed GAFIME package.

```bash
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --json
```

The first command checks both pinned archives before decompressing them.
It recalculates typed result hashes, candidate sets, ranks, positive-zero
MI, duplicate lanes, flat-target permutation ties, target byte patterns
and the single rare-class arithmetic witness. For general varying inputs
it checks the recorded independent NumPy references and their error
bounds. It verifies the original per-worker proof on each setup and
timing block, the guard outcomes, time envelopes and order. All timed
observations reproduce the two original comparison texts byte for byte.
The printed tables omit setup lines. The JSON includes unrounded
per-launch medians.

The second command checks all 70 rows of [RESULTS.md](RESULTS.md) and
exercises 11 in-memory rejection controls. These cover the library, gate,
resource checks, proof, scheduling, timer, target digest, rank, signed
zero, significance decision and aggregate report. The scripts never
import or execute the archived runner text.

### Optional source and input checks

```bash
# With local historical Git objects available
python3 -IB replay.py --git "$GAFIME_CHECKOUT" --require-core

# Rebuild all 50 sets of X and y hashes, including alternate targets
OPENBLAS_NUM_THREADS=1 python3 -IB replay.py --inputs
```

The Git check verifies the measured native commits, trees, first-parent
chain, test-only HM2 increment, HM3 change scope, ABI headers and shared
measurement helpers. It also compares the selected bridge paths between
the historical Core commit and baseline. They are `src/rocm`,
`src/common`, `python`, `crates/gafime-gpu-sys` and `crates/gafime-py`.
Other Core files differ. Without `--require-core` the check explicitly
reports an unavailable Core commit and leaves that part unchecked.
The native commits are always required with `--git`. The reader does not
fetch commits. A shallow clone may omit research objects.

Input regeneration uses NumPy. The original version was 2.5.5.
It does not run the engine. The default standard-library replay can
reconstruct the constant and one-ULP target streams without NumPy.

## Artifact identities

| Source | Git commit | Tree |
| --- | --- | --- |
| A, baseline | `4749185335e6c4c42d72e940a3028f11a61ddccd` | `ccd610602379f5d57150b4e68170fce4ff5ae95a` |
| HM1, first implementation | `8ce6d4139efe8c91a7e1b4b9e0b28ea750d39f8c` | `2ace34a31a09e32f369ee1a225b36c8296fb5533` |
| B, HM2 | `8775e07a37ef910e5f906e47be24912cf2e5c27e` | `10d2e20c83fe1150eb72fa2470a2c70fe67794e9` |
| B, HM3 | `7f7c178c25e5236e092402dedf4e8697669f9d46` | `90ff5d6b9670750d8942350ebd291631569c7526` |
| Installed Core | `eaa8a14112fc89fda8863db86989034bdbc3c425` | `3669e936de8833ab659503052b789bc60fdb85a1` |

| Arm | Native source tar SHA-256 | Loaded ROCm library SHA-256 |
| --- | --- | --- |
| A | `bc17c65971f18b7042a1f97dc9bd76c062349863989e564ab31a8f8aad47004e` | `aefdafe7f564e3f41a0d6efe00333d767ac0339fb6f1f7d462a8ec0d43c2da86` |
| HM2 | `e9c652686fd3190a04e2801024122e50a9d44f4bf39294395f33aee4693f58d0` | `fc595790a75851dcbf25cc94354862807f13b55f4efb887f83956c198ef62b7f` |
| HM3 | `e1c0e309134dc143f6e30acd1424e1196ab630e5812372d5f61f12fded70c7cb` | `bf7d1cedeb1125c8ed18ace47c38f40a17d4f9e0db778d284d8ba3409c3e1663` |

Both libraries in each measurement used the same installed Core wheel,
SHA-256 `c5dedfadf776a97982ac6dc5dd1f39158321500c9d7d279d611c57f4459586ea`,
and extension
`21278c272d95f39b7308195bb83c7d918666cfccad131f6765c9dafefbf9cc34`.
This was a development artifact even though the wheel metadata retained
version 1.0.0. The measured configuration used CPython 3.15.3, Maturin
1.16.0, Rust 1.100.1, NumPy 2.5.5 and Polars 2.2.0. No claim here applies
to a published wheel.

### Evidence contents and redactions

- `raw.json.xz`, SHA-256
  `087715d11ce7c58b98c67e86659612c36dd84246b880f1a03f58961b10ae7123`,
  includes input and result proofs, all 18 phase records, nanosecond
  samples, setup measurements, outside-block sensors, guard excerpts,
  installation and build identities, the 30-case reference, native probe
  reference outputs and the two original summary texts. Identical
  fixtures were stored once by name. Each worker's SHA-256 binds
  the same canonical JSON object in `proofs`. The six-entry build
  checksum lists can be reconstructed from `builds`.
- `runner.json.xz`, SHA-256
  `903412101193e681eae7f59b463625d1ff805a108def7cc9f22fd6e4c744eb35`,
  contains the original measurement controllers, wrappers, private
  readers, source of the ABI probe and its headers, fixture generator,
  installed reference checks and helpers as inert UTF-8 text.
  The independent oracle from the HIP projection study has SHA-256
  `8aeb38cd5000d2962a43361026a43925035bcf3388264aa928c9e28babb9b3f0`.
  The `eligible` field in its associated reference data describes an
  older two-endpoint projection experiment. The HM predicate is
  `facts.constant` on the entire finite target. Neither field is a
  hardware dispatch counter.
- Absolute application paths, host name, process IDs, dynamic loader
  addresses and unrelated workstation process information were removed.
  `$ROCM` represents a local toolchain prefix. `private_*_sha` values
  identify original private records. Those hashes cannot be regenerated
  from redacted fields. The scripts verify retained proofs and archive
  digests. They do not authenticate the private workstation, restore
  executable bytes or rerun physical measurements.

The live readers required matching native payload files and resource
guard logs. Sealing rechecked all three library build manifests.
The physical gate records have SHA-256
`7c54419bf4c549c09c28c8383b5ee209188dc426b88a6248491823aaf1d8b714`
for HM2 and
`08404db6b900511b509c4a56fb15262de1e57904ec745800743e005aad485aa2`
for HM3. The 30-case reference digest shared by all gate workers is
`c3cc1f45195e407e64d04640df37e4b80d884e507e8e76eaa55da4d1897b1938`.
The initial HM2 controller failed its final library binding check
because a timing record shadowed a path argument. Its observations
were discarded. The repaired controller ran a fresh gate and all
phases for the HM2 and HM3 evidence here.

## Reconstructing a new study

Use an isolated development environment. A rebuilt binary gets a new
identity. Do not overwrite the historical records or reuse their
provenance for a new artifact. The original native build used ROCm
10.2, AMD clang 24.0.0git at `bdc35841c97ff51400273b91d7bc05c96e19c2d9`,
CMake 4.5.1 and Ninja 1.13.2.git.kitware.jobserver-pipe-1. The resident
device reported driver and runtime integers 71726434 and 71726434.
The host CPU was a Ryzen AI 9 HX 370. Only a gfx1150 library was built
for each of these comparisons.

For each of A, HM2 and HM3, choose the commit from the table and a new
empty directory. Use a Linux host with a matching ROCm toolkit, set
`ROCM` to its prefix and run the following in an isolated shell.

```bash
set -eu
scratch=$(mktemp -d)
git -C "$GAFIME_CHECKOUT" archive --format=tar -o "$scratch/export.tar" "$COMMIT"
sha256sum "$scratch/export.tar"
tar -xf "$scratch/export.tar" -C "$scratch"
cmake -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM" \
  -DCMAKE_HIP_COMPILER_ROCM_LIB="$ROCM/lib" \
  "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM --hip-path=$ROCM" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1150 \
  -S "$scratch/src/rocm" -B "$scratch/native"
cmake --build "$scratch/native" -j 1 --target gafime_rocm_v1
sha256sum "$scratch/native/libgafime_rocm_v1.so"
```

Build the Core revision from a separate Git archive with
`maturin build --locked --release --interpreter "$PYTHON"` and install
that development wheel into a clean matching environment. Retain the
wheel, hash the installed extension and use the same environment for
both workers. Record the actual versions and mapped files before and
after the study. Use a different result label if the historical commits,
dependencies or device are unavailable.

Inspect the runner as data. The example extracts only the controller
text to standard output.

```bash
python3 -IB - <<'PY'
import json, lzma
with lzma.open("runner.json.xz", "rt", encoding="utf-8") as stream:
    print(json.load(stream)["ops/hm3-lab/bench.py"])
PY
```

The archived wrappers expect private workspace paths, resource locks,
installed artifact receipts and historical hashes. They are source
references for a port, not a portable launcher. Match the same controls
when adapting them.

1. Build the direct ABI probe from `ops/hb7-lab/tail.cpp`, its included
   `ops/compact-verify/probe.cpp` and the three archived headers. The
   original used C++20, `-O1 -g1 -Wall -Wextra -Wpedantic -Werror` and
   a dynamically resolved `libgafime_rocm_v1.so`. Run it with no arguments
   and with `tail` for each library after verifying the dynamic link.
   Check the full outputs against `raw["abi"]`. The tail probe runs 24
   unary candidates followed by 255, 256, 257 or 276 pairs, with metrics
   Pearson, MI, R² and MI and two sentinel words.
2. Use one fresh CPython process per library and set
   `GAFIME_ROCM_V1_LIB` before importing the package. Match the environment
   in `raw["common"]`, including a single native thread per configured
   pool and affinity to two CPUs. Use separate processes in A/A too.
   Run the 30-case reference and the 50 fixtures from
   `ops/hm3-lab/design.py`. Verify the public, typed and native result
   checks before collecting timing samples.
3. Recreate the per-launch fixture shuffle, slot layout and block order
   in `replay.py`. Use four A/B and four A/A launches in the preserved
   sequence. Each report block uses six warm-ups and 21 measured calls,
   except the 300-candidate and three-draw rows with three and seven.
   Each update block uses four warm-up pairs and 17 measured pairs,
   except the 262,147-row case with 15 measured pairs. Check restoration
   and the alternate outside timing. Retain reports until after their
   timed block. Record guard decisions, CPU resource samples and raw
   intervals separately.
4. Take each arm's median microseconds per block. Pair A and B in a
   round to compute the ratio. Aggregate the four rounds by their median
   within each launch, then the four launches by their median. Split
   update samples into forward and restore before aggregation. Run the
   same process on A/A and report the observed launch ranges.
