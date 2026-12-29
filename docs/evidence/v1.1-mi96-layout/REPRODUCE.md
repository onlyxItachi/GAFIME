# Replaying the MI96 layout comparison

## Offline verification

Keep this directory beside the complete [mask packet](../v1.1-mi96-mask/README.md).
The Python 3.11+ standard-library reader verifies both packages' numerical
records. It needs no toolkit, device, installed package or network.

From this directory run

```sh
sha256sum --check --strict SHA256SUMS
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --json
```

For a local clone with the historical Git objects, also run
`python3 -IB replay.py --git "$(git rev-parse --show-toplevel)"`.
This optional check verifies both commits and trees in the table, selected
blob IDs and SHA-256 digests, the parent of the layout revision and the
older revisions used by the mask verifier. It disables lazy fetch, Git
replacement objects and optional locks. It reads historical objects
without changing the checkout.

| Role | Commit | Tree |
|---|---|---|
| Six layout builds | `df27d2f96643a12623245e03d4f31725e0f011ac` | `ca78d1f80f185c361dfa0b9058c3d1e5f781bc85` |
| Client and comparison procedure | `247f4f4451f26c62a00b876e70d5c90ac56fb4f2` | `9c1c269196808324b1de843a40821f5fbd2c73b8` |

The second revision supplied an archived copy of
`docs/evidence/v1.1-mi96-mask`. The comparison baseline within that
directory is `mask96g1` at `cd075088090adb7d467c542f627e9ce7759ac608`.
Its ordinary OFF response is common to all its arms on each device.
The layout study used a freshly compiled client whose digest matched
that baseline's probe. The three ABI headers at the layout revision
also matched the ones used to build the earlier client. Evidence stays
bound to these revisions even if the directories move into a later tree.

## How the evidence is joined

1. [builds.json](builds.json) retains all six recipe arrays, compiler
   identities, file hashes, normalized compilation commands and selected
   guard and host CTest results. Each `receipt` hashes the original
   `build.json`. The private importer rehashed all files listed there
   and checked `compiler_row_sha` against the original kernel command.
   It replaced the temporary source tree with `<source>` and toolkit
   prefixes with `<toolkit>` or `<hip>`. The published command strings
   therefore have different bytes from the private originals.
2. The reader verifies the Release recipes against the earlier OFF
   recipes, allowing the standalone project arguments and the native
   test switch from ON to OFF. The wrapper adds its own layout test.
   For both kernel and launcher, device options match the OFF rows
   after accounting for the `payload/` object directory and the
   experimental definition and include path. Linear defines no layout
   macro. XOR and mix define the values 1 and 2 respectively.
3. The [extractor](source/j30isa.py.txt) hashed the same original
   receipts and libraries as the [client controller](source/jlcheck1.sh.txt).
   The reader checks their order and chronology in both guard
   transcripts, with the [build summaries](builds.json) preceding
   disassembly and the device run. Only the twelve original run-directory
   prefixes in [jl30a](logs/jl30a.txt) became `<run>`. The original
   log digest is retained. Both guard endpoints list zero NVIDIA compute
   clients. NVIDIA utilization read 53% at the start of the correctness
   run. The records give no evidence of continuous exclusive use.
4. Each process opened one library by absolute path. The [ABI loader](../v1.1-mi96-mask/source/swapi.hpp.txt)
   checked the resolved symbols with `dladdr`. The controller verified
   file hashes before launching each client. JL1 has no independent
   live inode trace or post-run library hash. A matching transcript on
   its own cannot prove the producing process's identity.
5. The [prior checker](../v1.1-mi96-mask/replay.py) rebuilds the 94-case
   schedule and independently checks fingerprints, score constraints,
   sampled references, inclusive comparisons, permutations, graph
   observations and target restoration. The [earlier replay output](logs/offline.txt)
   was captured before the JL1 clients ran. Its host diagnostic matched
   on that machine. A different local math library can change diagnostic
   low bits. The measured words remain the basis for comparison.
6. The reader regenerates the client input digest and compares both
   complete output streams to their same-device baseline using the
   neighboring checker. It also reconstructs the proof dictionaries,
   checks the OFF answer digests, and recreates the six confirmations
   and [checksum index](logs/live-sums.txt). Each compressed JSON Lines
   file holds the literal output bytes common to that device's three
   layouts. All six original file names and digests are retained.

Each input stream includes 94 `gate`, 80 `step`, 52 `null`, 14
`exchange`, 52 `reject`, 94 `end` and one `quit`. The client reports
its device first and sends no response to `quit`. This yields 387
JSON lines. See the [reply format](../v1.1-mi96-mask/REPRODUCE.md)
for the unsigned score words, input fingerprints and significance
checks. Observation replay flags are checked separately from requesting
a graph for significance. No `time` command appears in these inputs.

The [negative controls](checks.py) alter copies after the outer file
checks, so they reach the semantic checks. They cover altered layout
switches, libraries, offload images, compiler rows, unrelated template
changes, unchanged experimental functions, spills, transcript and log
substitution, graph flags, maxima, score and p-value words, and truncated
streams or duplicate JSON keys. The optional extraction adapter is tested with
synthetic metadata.

## What the static digest represents

The raw [ISA record](isa.json.gz) retains symbols, resource fields,
opcode tallies and function hashes. CUDA used `cuobjdump -res-usage`
and the text emitted by `cuobjdump -sass -fun`. Its instruction count
sums recognized opcode lines and groups suffixes under their leading
mnemonic. HIP used `llvm-readobj --notes` and `llvm-objdump` on the
gfx1150 offload image. The extractor checked that a second extraction
from the same library produced identical image bytes. It hashed
`bytes.fromhex` of the displayed instruction words in listing order.
Those digests describe two different representations. Compare only
within one target, parser version and toolchain.

For each layout the reader requires all nine CUDA templates
(three numeric types with runtime arity and bin parameters 0, 64
and 96) and 30 HIP templates (three numeric types, arities 1–5 and
bins 64 and 96). CUDA parameter zero denotes a runtime selection.
`fdd` means float storage with double accumulation and result. Every
function's symbol, resource dictionary and opcode count are checked.
Each pairwise digest difference set must consist exactly of the
`fdd` functions for 96 bins. Unchanged records must also match the
earlier OFF records in full.

The original libraries, tool binaries, private build directories and
complete disassembly listings are excluded. This replay verifies the
captured records. Regenerating disassembly requires new or retained
binaries. The [CUDA](source/j30-cuda.py.txt) and [HIP](source/j30-rocm.py.txt)
build scripts and the controller snapshots are archival inputs. They
depend on the original environment. The offline reader never runs them.

## Optional fresh build and device comparison

The following Linux Bash example requires the historical Git objects,
a reserved machine and matching runtime paths. Set `CUDA_HOME` and
`ROCM_PATH` to the CUDA toolkit and ROCm core prefixes. The recorded
tools were GNU C++ 15.2.0, CMake 4.5.1, Ninja 1.13.2, CUDA 13.5.37
for SM89 and ROCm 10.2 with AMD Clang 24.0.0git for gfx1150. The
comparator also checks reported hardware, runtime and driver fields.
Start in this evidence directory. Use a trusted local clone and verify
the packet before running the recipes.

```bash
set -euo pipefail
: "${CUDA_HOME:?}" "${ROCM_PATH:?}"
export CUDA_HOME ROCM_PATH
export PATH="$CUDA_HOME/bin:$PATH"
repo=$(git rev-parse --show-toplevel)
head=df27d2f96643a12623245e03d4f31725e0f011ac
mask=../v1.1-mi96-mask
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
printf 'New evidence directory %s\n' "$work"
sha256sum --check --strict SHA256SUMS
python3 -IB replay.py --git "$repo"
mkdir "$work/source" "$work/host"
git --no-replace-objects -C "$repo" archive --format=tar -o "$work/tree.tar" "$head"
sha256sum "$work/tree.tar"
tar xf "$work/tree.tar" -C "$work/source"
python3 -IB "$mask/replay.py" --commands > "$work/inputs"
for name in client.cpp hip_order.hpp residue.hpp swapi.hpp threshold.hpp witness.hpp
do
  cp "$mask/source/$name.txt" "$work/host/$name"
done
for name in gafime_gpu_abi gafime_gpu_internal_abi precision_abi_smoke_adapter
do
  cp "$work/source/src/common/$name.hpp" "$work/host/"
done
(
  cd "$work/host"
  g++ -pipe -std=c++20 -O2 -fno-fast-math -ffp-contract=off -DNDEBUG \
    -frandom-seed=dm29 -Wall -Wextra -Werror -I. client.cpp -ldl -o client
)
sha256sum "$work/inputs" "$work/host/"*
python3 -IB - "$work" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

work = Path(sys.argv[1])
project = work / "source/tests/gpu/experiments/mi96_joint"
records = json.loads(Path("builds.json").read_bytes())
for backend in ("cuda", "rocm"):
    for layout in ("linear", "xor", "mix"):
        build = work / f"{backend}-{layout}"
        args = records[backend][layout]["build"]["recipe"]
        args = [
            item.replace("<toolkit>", os.environ["CUDA_HOME"])
            .replace("<hip>", os.environ["ROCM_PATH"])
            for item in args
        ]
        subprocess.run([*args, "-S", project, "-B", build], check=True)
        subprocess.run(
            ["cmake", "--build", build, "-j", "1", "--target",
             f"gafime_{backend}_v1", "gafime_mi96_layout_test"],
            check=True,
        )
        subprocess.run(
            ["ctest", "--test-dir", build, "-R", "^gafime_mi96_layout$",
             "--no-tests=error", "--output-on-failure"],
            check=True,
        )
PY

export CUDA_CACHE_DISABLE=1 CUDA_MODULE_LOADING=EAGER HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
for backend in cuda rocm
do
  for layout in linear xor mix
  do
    pair="$backend-$layout"
    lib="$work/$pair/payload/libgafime_${backend}_v1.so"
    sha256sum "$lib" "$work/$pair/compile_commands.json"
    "$work/host/client" "$lib" < "$work/inputs" > "$work/$pair.out"
    sha256sum "$work/$pair.out"
    python3 -IB "$mask/replay.py" --compare "$backend" "$work/$pair.out"
  done
  cmp "$work/$backend-linear.out" "$work/$backend-xor.out"
  cmp "$work/$backend-linear.out" "$work/$backend-mix.out"
done
```

To inspect those six new libraries, keep the same shell and run

```bash
: "${work:?}"
python3 -IB extract.py "$work"
python3 -IB replay.py --compare-isa "$work/fresh-isa.json"
```

[extract.py](extract.py) stages temporary copies of existing libraries,
extracts the HIP image and runs the archived parser. It does not load a
library. The new capture uses the historical position names but leaves
source and tree identities unset. It refuses to overwrite an existing
result. The comparison requires identical extractor, tools and function
records. It reports whole-library and image equality separately. Record
the new source, compile commands, runtime environment, library identities,
device observations and supervision independently for any new claim.
