# Replaying the public ABI checks

## Verify the recorded results

Use Python 3.11 or newer. The scripts use only the standard library.
From the directory containing this document, run

```sh
python3 -IB replay.py
python3 -IB checks.py
python3 -IB checks.py --git "$(git rev-parse --show-toplevel)" --sibling ../v1.1-mi96-scheduling
```

The first two commands need no GPU, SDK, network or repository. The
third additionally checks both original commits in an existing clone
and the [scheduling packet](../v1.1-mi96-scheduling/README.md). It
checks the two pinned generator digests before running those generators,
reconstructs six translation units, matches the exact earlier build
records and reproduces the later kernel source using
[source/kernel.json](source/kernel.json). Missing historical objects
fail that optional check. A different commit with a similar patch does
not substitute for a measured revision.

[checks.py](checks.py) exercises 28 negative controls including changes
to build flags, compiler identities, kernel helper, precision words,
permutation order, evidence about failure and the nonexclusive context.
Proof mutations rebind their response digests to test the underlying
semantic checks. The reader verifies the numeric results retained in
the receipts. It cannot reproduce driver behavior without a new run.

## Source and build identity

| Gate | Revision | Tree |
|---|---|---|
| d29p1 | `2d0980bd50dbde79e4856b442b68fc79566ec832` | `879ccf8f404a4c42d27dfa84d3e2103ed9fcef21` |
| f96p3 | `b8fd5ea162792f600aefddc6c2171fd27249a157` | `fbf500041326f1fd05ca0991ebb964e60c25fa3c` |

The first gate used generated native, fold3, skip, fold, spread and
skip3 variants. The second gate built that revision twice with
`GAFIME_CUDA_LOCAL_MI_FOLD96` OFF and ON. The only CMake option change
was that switch. The logged NVCC commands differ by the corresponding
definition and experiment include directory. Both used the 89-real
architecture, CUDA 13.5.37, CMake 4.5.1, Ninja 1.13.2 and GNU C++
15.2.0 on Linux. The reported mixed static-96 symbol used 47 registers
and 37,940 static shared bytes in both rebuilt payloads.

| Rebuilt payload | Public library SHA-256 |
|---|---|
| OFF | `a92eb6e1dfa5dee86fbf1233310e26f6b62531b64641730ef47b9748c835e4a6` |
| ON | `2d1673cdda53d995ae57be2e3f197dde552fb54e0044297e3c4325d242adc1e1` |

The rebuilt trial pinned the NVCC and ptxas executable hashes at
build and gate time. The earlier trial retains compiler version,
generator hashes, artifact and disassembly digests. Do not transfer
the later tool-hash check to it. [manifest.json](manifest.json)
includes the normalized compile invocations for the rebuilt kernel
and launcher. The records include hashes of local build and controller
inputs. Libraries, build trees, host executables and private logs are
excluded.

## Run the physical fixture again

These steps are optional. They require a trusted local source clone,
an isolated writable build location, the matching Linux toolchain, a
compatible CUDA driver and access to the measured GPU class. The
historical comparator is strict even about device name, runtime and
driver. Reserve the hardware separately and keep output in a new
directory. Paths below are derived from the current checkout. Set the
CUDA toolkit location via `CUDA_HOME`.

```sh
set -eu
repo=$(git rev-parse --show-toplevel)
evidence=$(pwd -P)
work=$(mktemp -d)
mkdir "$work/source" "$work/host"
head=b8fd5ea162792f600aefddc6c2171fd27249a157
git -C "$repo" archive --format=tar -o "$work/source.tar" "$head"
tar xf "$work/source.tar" -C "$work/source"

python3 -IB replay.py --client f96p3 > "$work/host/client.cpp"
python3 -IB replay.py --commands f96p3 > "$work/inputs"
cp source/swapi.hpp.txt "$work/host/swapi.hpp"
cp source/witness.hpp.txt "$work/host/witness.hpp"
for name in gafime_gpu_abi.hpp gafime_gpu_internal_abi.hpp precision_abi_smoke_adapter.hpp
do
  cp "$work/source/src/common/$name" "$work/host/"
done
(
  cd "$work/host"
  g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -DNDEBUG \
      -frandom-seed=dm29 -Wall -Wextra -Werror -I. client.cpp -ldl -o client
)

export CUDA_CACHE_DISABLE=1 CUDA_MODULE_LOADING=EAGER
for mode in OFF ON
do
  build="$work/build-$mode"
  cmake -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
      -DGAFIME_CUDA_ARCHITECTURES=89-real -DGAFIME_CUDA_RT_BUILD_MODE=off \
      -DGAFIME_CUDA_BUILD_TESTS=ON -DGAFIME_CUDA_LOCAL_MI_FOLD96="$mode" \
      -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -S "$work/source/src/cuda" -B "$build"
  cmake --build "$build" -j 1 --target gafime_cuda_v1
  if test "$mode" = ON
  then
    cmake --build "$build" -j 1 --target gafime_cuda_mi_fold96_test
    ctest --test-dir "$build" -R '^gafime_cuda_mi_fold96$' --no-tests=error --output-on-failure
  fi
  lib="$build/libgafime_cuda_v1.so"
  sha256sum "$lib" "$work/host/client"
  "$work/host/client" "$lib" < "$work/inputs" > "$work/$mode.out"
  python3 -IB "$evidence/replay.py" --compare f96p3 "$work/$mode.out"
done
```

For d29p1, use its earlier revision, replace both host-emission labels
and the comparator label with `d29p1`, and regenerate each kernel in a
fresh source snapshot. For example, use
`python3 -IB ../v1.1-mi96-scheduling/replay.py --source fold3` and
redirect stdout into `src/cuda/precision_kernels.cu` **in the disposable
snapshot**. Build the public target with Release, 89-real, RT mode off
and the same CUDA compiler. Omit the experiment switch and test targets.
The first gate used the public library even though the sibling experiment
also built a private timing handle.

These commands reproduce the standalone stimulus and compare the replies.
For a new claim, preserve source, binary, toolchain, command, device,
isolation, clock and log evidence afresh. The original coordinator also
checked loaded images and mapped inodes, exact source and payload hashes
before and after, and used a shared resource lock. A matching replay
alone cannot certify a binary or establish timing isolation.

## Data and recovery notes

The two JSON files hold the original canonical gate documents plus one
terminal LF. Removing that LF restores the recorded JSON hash in
`manifest.json`. The original gzip digests identify the private transport
copies. The archive retains one copy of the responses per gate. All
arm digests matched during collection. The first gate hashed each case
and then the case-to-hash mapping. The rebuilt gate hashed the response
mapping directly. Their 44 common responses agree after removing the
additional explicit-offset fingerprints from the rebuilt version.

The plan records profile (1 FP32, 2 mixed, 3 FP64), dimensions, target
and input recipes, maximum arity, metric count, bins and the reserved
timing request. Gate observations always compare eager and graph calls.
`score`, `max` and `p` are unsigned IEEE words. Matrix and permutation
fingerprints use FNV-1a on little-endian input bytes. Artifact identity
uses SHA-256. Histogram rows give candidate, valid count, active X and Y
counts, populations at Y=0, midpoint and terminal bin, and the binary64
word of the scalar reference. For ordinary mixed cases up to 4,096 rows
the host checks every candidate. Above that it checks the first two
and last where present. The additional order witness checks all eight.
The reader independently recomputes the synthetic witnesses and uses
the original scalar comparisons for general inputs.

- **f96p1 stopped on the first build.** The Python reference assigned
  positive zero to every low target. The client emitted negative zero
  at 43 odd-indexed positions in the masked permutation fixture. Fixing
  the reference preserved the exact byte assertion.
- **f96p2 passed the physical gate but failed its offline rejection test.**
  The display name `aba-48` identified kind 30, whose target and checked
  fingerprint actually represent bin 49. The rejection test looked for
  `aba-49`. The final trial used explicit mappings and a name-versus-label
  assertion. The public reader reconstructs the failed trial's exact
  canonical JSON from the corrected receipt and the retained metadata
  differences, including the original key. Every response word was
  unchanged. Neither failure is counted as an accepted gate.
- **f96p3 passed the fresh gate and reader.** The recorded workload and
  C++ source remained identical through both reference corrections.
