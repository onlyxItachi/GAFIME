# Reproducing the target-update checks

[Results and scope](README.md) · [Manifest](manifest.json) ·
[Source client](chain.cpp.txt) · [Generator](draws.py.txt)

## Replay without a GPU

From this directory with CPython 3.11 or later and its standard
library, including `lzma`, run

```bash
python3 -IB replay.py
python3 -IB checks.py
```

The default replay neither builds a client nor loads a GPU library.
It reads the bounded [XZ stream](records.xz), validates six original
stdout byte strings, reconstructs the two original proof digests,
recomputes the analytical score checks and all corrected p-value
words, then compares the three typed profiles across backends.

The [negative controls](checks.py) reject 49 in-memory changes. They
check ordering, file identity, incomplete and concatenated archives,
incomplete output, changed signs of zero, altered MI slots, a lost
hidden tie, restored observations, rejection sentinels, the wrong
legacy prefix and individual decision words. Numerical tests run on
the decoded data after integrity validation so a checksum mismatch
cannot stand in for a failed numerical check.

If the four commits and their ancestry already exist locally, run

```bash
python3 -IB replay.py --repo "$GAFIME_CHECKOUT"
```

This verifies commit trees, ancestry, changed paths under common code,
the relevant backend and CMake inputs, and identical header digests.
The check reads Git objects with lazy fetching disabled. For the last
step of each chain only [the shared shuffler](../../../src/common/gpu_abi_impl.hpp)
and the corresponding [CUDA](../../../src/cuda/precision_launcher.cu)
or [HIP](../../../src/rocm/launcher.hip) launcher change in this scope.
The earlier hop includes the [target facts](../../../src/common/covariance_policy.hpp),
backend launcher, kernels and smoke tests. Read these links at the
[recorded SW1 revision](https://github.com/onlyxItachi/GAFIME/tree/2d0980bd50dbde79e4856b442b68fc79566ec832).

## What the packet preserves

Each run used one host client build per backend and a new process per
payload. The host checked the intended shared object's path for the
public functions it called, the architecture, stream capture support,
descriptor generation and numeric route declarations. The client
uses [source-level test adapters](../../../src/common/precision_abi_smoke_adapter.hpp)
to call [public ABI 1.1 functions](../../../src/common/gafime_gpu_abi.hpp).
It uses the legacy functions directly for ABI 1.0.

The two verification steps have different evidence.

* The live checks require successful allocations and typed operations,
  pinned pointer attributes, returned row metadata and replay flags.
  They also check rejected operations, immediate post-return poisoning,
  restoration after every prefix and exact equality with the final
  graph result. Individual runtime status codes, pointers, graph events
  and every intermediate restoration are not printed. A graph request
  in a significance call has no independent replay flag. HIP uses eager
  draw scoring, including when the caller requests graphs.
* The offline checks replay the original printed words. The 1,466,859
  decoded bytes contain CUDA main, CM2 and SW1 followed by HIP main,
  HM3 and SW1. The manifest gives each length and digest. Each line
  starts with a tag, profile (0 legacy, 1 fp32, 2 mixed, 3 fp64),
  target stage and trial. The remaining tokens are hexadecimal IEEE
  words in row-major order. Stages 0–8 use 128 rows. Stage 9 uses 129.

| Tag | Stored words |
|---|---|
| `OBS`, `SOLO` | Eager batch, then fresh single-candidate results |
| `BADLEN`, `END` | Baseline copied after a verified rejection and restoration, then final graph result |
| `GATHER`, `SHUFFLE` | Fresh four-candidate scores for each explicit gather or index-generated shuffle |
| `GE`, `GG` | Gather prefix p-values for three selected candidates |
| `BADIDX` | Unchanged −99 sentinels on rejected schedules, trial 0 eager and 1 graph requested |
| `IE`, `IG`, `XE`, `XG` | Implicit and corresponding explicit prefix p-values |
| `DOT`, `NULL` | Eight Pearson observations and fresh null scores |
| `PIE`, `PIG`, `PXE`, `PXG` | Eight Pearson p-values per implicit or explicit prefix |

For the significance tags ending in E or G the last letter selects
eager or graph requested. A prefix trial starts at one. The exact
[generator](draws.py.txt) emits C++ row-index tables for both shuffle
mixers. The [reader](replay.py) derives each draw counter independently
and checks the generated table's digest. A tolerance of 10⁻¹⁴ on the
reported *maximum host errors* permits small host math library variation.
The score gates and exact decisions remain as stated in [Results](README.md).

The manifest preserves the source commit, tree and source archive
digest for each payload. Its build file entries reproduce the ordered
build checksum lists and the digest of the original six-row identity
table. The reader combines these with stdout, input, build and summary
checksums to reconstruct the original proof digests. Local launch
scripts, original binaries, build commands and path-bearing identity
lines are represented by digests. They cannot be recovered or
independently authenticated from this packet alone. The recorded return
codes come from the completed runs. The digests verify consistency
within this evidence and do not authenticate the hardware.

## Optional native reproduction

The physical runs used Linux, GNU C++ 15.2.0, CMake 4.5.1, Ninja
1.13.2.git.kitware.jobserver-pipe-1 and Release payloads. CUDA used
13.5.37 with `GAFIME_CUDA_ARCHITECTURES=89-real` and
`GAFIME_CUDA_RT_BUILD_MODE=off`. HIP used ROCm 10.2, AMD clang
24.0.0git and `CMAKE_HIP_ARCHITECTURES=gfx1150`. The recorded clients
require the same device architecture. [Manifest](manifest.json) gives
the device models, driver and runtime fields as returned by the ABI.

For a separate native run, use the corresponding Release builds at
the pinned revisions. Check the library hashes for exact-artifact
claims. Build the client once for each backend with the same three
headers. The following Bash example uses a disposable build directory.
Set `GAFIME_CHECKOUT` to the local clone, `BACKEND` to `cuda` or `rocm`,
`SDK` to the respective SDK prefix, and `BASE_LIB` to the directory of
the backend's main library. Keep the supporting driver and SDK runtime
dependencies on the library search path.

```bash
set -euo pipefail
client_dir=$(mktemp -d)
rev=4749185335e6c4c42d72e940a3028f11a61ddccd
for h in gafime_gpu_abi.hpp gafime_gpu_internal_abi.hpp precision_abi_smoke_adapter.hpp
do
  git -C "$GAFIME_CHECKOUT" show "$rev:src/common/$h" > "$client_dir/$h"
done
python3 -IB draws.py.txt "$client_dir/draws.hpp"
cp chain.cpp.txt "$client_dir/chain.cpp"
case "$BACKEND" in
  cuda) args=(-DCHAIN_CUDA -lcudart) ;;
  rocm) args=(-DCHAIN_ROCM -D__HIP_PLATFORM_AMD__ -lamdhip64) ;;
  *) exit 2 ;;
esac
g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
  -fPIC -I"$client_dir" -isystem "$SDK/include" "$client_dir/chain.cpp" \
  -L"$BASE_LIB" "-lgafime_${BACKEND}_v1" -L"$SDK/lib" "${args[@]}" \
  "-Wl,-rpath-link,$SDK/lib" -ldl -o "$client_dir/client"
```

For each payload in order, set `PAYLOAD_DIR` to its own directory
and `ARM` to the recorded label. Invoke the client in a fresh process.
Use the same GPU resource controls as for other native tests.

```bash
libdir=$(realpath "$PAYLOAD_DIR")
lib="$libdir/libgafime_${BACKEND}_v1.so"
sha256sum "$lib"
LD_LIBRARY_PATH="$libdir:$SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$client_dir/client" "$lib" > "$client_dir/$ARM.raw"
python3 -IB replay.py --fresh "$BACKEND" "$client_dir/$ARM.raw"
```

The final check compares stdout against the recorded bytes. A fresh
run has its own source, binary, driver and process provenance even
when the output matches.
