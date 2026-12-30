# Replaying the L36 host control

The [procedure](../../../tests/gpu/experiments/host_mi_shuffle_direct.md)
and [local protocol](raw/protocol.md) define this host-only, four-draw
experiment. The measured source was commit
`1813f2178c34d13ce2e5c539657162b5a61eb021`, tree
`d1f7d1085db9275e328ef3ae4244c6f734b306cc`. The procedure also gives
directions for new measurements. Use a separate directory for new data.

## Offline use

Run with Python 3.11+ and the standard library from this directory. Use a
trusted copy of the manifest digest. The reader checks the entire `raw`
inventory before loading the archived analysis and negative controls.

    h=c08686901621e173fa8de18230fd0405324f04b468418273f054659f8d393159
    printf '%s  raw/SHA256SUMS\n' "$h" | sha256sum --check --strict -
    (cd raw && sha256sum --check --strict SHA256SUMS)
    python3 -IB raw/replay.py "$h"

Optionally verify all six non-system inputs, reader and procedure against
an LF checkout of the historical source. Save the reconstructed CSVs in
a **new** directory. Either flag can be used alone.

    python3 -IB raw/replay.py "$h" --source "$SOURCE_ROOT" --out derived

The replay runs offline. It uses temporary copies of the admitted workers
for the [original reader](raw/reader.py.txt) and destructive negative
controls. Without `--source` it checks the recorded source identities.
No compiler, GPU, counter service, Git or original process environment is
needed. Digests bind the archived bytes. They cannot attest to execution.

## Receipts and boundaries

- `build.sha` binds the source identity and dependency list, GCC and Clang
  executables, Clang sanitizer build, both full linked disassemblies and
  all three successful check outputs. The preparer verified each original
  file, the compiler dependency files and the named Git inputs. The
  executables, system headers and libraries stay outside this packet.
- `receipts.json.xz` contains the build excerpt, controller digests, dependency
  file texts, linked-code audit, historical negative checks and summary
  logs, all eleven lease plans and logs, and the ordered worker byte
  lengths. The compiler names and CUDA-13.5 include prefix replace local
  paths. The wrapper passed `-MMD -MF NAME.d` and `-o NAME` separately from
  the logged argument list. The build excerpt omits a scratch-size line.
  Its last wrapper line says `PASS L34`. That inherited label differs from
  the L36 source, three check outputs, independent word gate and manifest.
  The full original log digest is preserved. Private control programs,
  absolute paths and benchmark binaries are omitted.
- `attempts.jsonl.xz` holds 34 original metadata objects with one LF added
  after each, ordered by lease and roster index. `admitted.jsonl.xz` joins
  the 32 accepted worker files unchanged. `excluded.bin.xz` joins the two
  rejected files in rejection order. The replay checks these boundaries
  and SHA-256 values before decoding accepted records. It only slices and
  hashes the rejected files. No rejected clock enters a table.
- Each roster index determines the CPU, compiler and launch. A stopped
  lease keeps its accepted prefix. At indices 13 and 30 the sampled SMT
  sibling busy fractions were 3/10 and 3/14, above the 15% limit. The
  next lease retried that same cell. Index 16 passed the 92% process share
  check at approximately 92.2%. Index 12 coincided with four system swap-ins.
  Swap-in counters do not identify the process responsible.
- The replay checks the recorded precheck commands, policies, quiet
  fractions, pressure, time order, VM and tick counters, faults and process
  CPU accounting against the lease logs. Worker CPU and sibling fractions
  use the sampled tick differences. Peer occupancy combines the remaining
  CPUs in the recorded shared-cache domain. Sensor and frequency fields
  are snapshots. They cannot establish a fixed or average frequency.
  Process IDs, continuous affinity history, initial quiet-window ticks,
  actual quiet elapsed time, per-worker scratch space and per-worker GPU
  client lists were not recorded. The lease logs include client snapshots.
  The supervisor's checks and coordination cannot prove exclusive CPU use.

## Linked code and clocks

Both full `objdump -Cd -Mintel` outputs are compressed under `raw`.
The reader re-counts the frozen inclusive instruction spans and checks
the helper target, back edges, arithmetic and the logged six-line census.
After compiler and variant the columns are instructions, explicit memory
operands, div, mul, imul, call, ret, push, pop, conditional moves and the
back-edge opcode and target. Explicit operands use the logged `PTR [` rule
excluding lea and nop. Counts are per static loop body. The Clang original
includes the helper it calls at 0x9494. The two-lane count is for one of
the two groups. This check provides static evidence only.

Each worker runs two sizes. Each panel contains 16 primers, 64 measured
calls and eight empty windows. The source and linked clock sites show
that the thread clock surrounds both raw monotonic wall reads. Each
measured call includes seeding, copies and dispatch. The timed producer
call sites are 0x482c on GCC and 0x529b on Clang. GCC also emits a separate
empty timing clone with a direct no-op call at 0x46c4. Calibration uses
four empty calls before and four after each panel. Nothing is subtracted.

- `clocks.csv` contains 5,632 admitted clock pairs, including primers and
  calibration, in execution order. Wall minus thread is signed. A single
  clock must be positive and at most 110,000,000,000 ns. Each worker's
  sums over **all** windows must fit the outer monotonic duration plus
  1,000 ns and process user plus system CPU time plus 1,000,000 ns.
- `context.csv` gives 34 exterior records. Exclusions have blank inner
  clock sums. The exact before and after snapshots remain in the archive.
- [results.csv](raw/results.csv) must regenerate byte for byte. The 96
  rows preserve all CPU, compiler, size, clock and contrast combinations.
  The denominator is paired within each worker, after taking 16-window
  medians per arm. The reader checks the four-position and predecessor
  balance in every square. Calibration uses the largest pre and post
  worker medians separately. The A/A bound is the largest symmetric ratio.
  `clear_gain` and `reverse_gain` use strict exact ratio and signed saving
  comparisons, including the reciprocal bound in the reverse direction.
  Display rounding never determines a flag.

The historical mutation check ran after the first worker and before
the second. The portable replay repeats its 18 worker rejections and
18 synthetic flag checks. Additional mutations probe the aggregate
clock budgets, exterior checks, exclusions and retry sequence.
