# L34 ordinary host clocks

This packet replays four-draw host shuffle timings for
[d1d002ac](https://github.com/onlyxItachi/GAFIME/commit/d1d002acba3160bf5b366dfc3b8ef3b157fd7a23).
The [source procedure](https://github.com/onlyxItachi/GAFIME/blob/d1d002acba3160bf5b366dfc3b8ef3b157fd7a23/tests/gpu/experiments/host_mi_shuffle_lanes.md),
[local plan](raw/protocol.md) and [conditioning amendment](raw/amendment.md)
define the experiment. No GPU execution, engine requests, transfers or hardware
counter measurements enter these clocks.

## Offline replay

Run from this directory with Python 3.11+ and the standard library. Use a
trusted copy of this recipe to obtain the manifest pin.

    h=705e2fdced3eb400f91d70f64c9324f4c2a27f4a2b9c8e656448f39a174cd6ee
    printf '%s  raw/SHA256SUMS\n' "$h" | sha256sum --check --strict -
    (cd raw && sha256sum --check --strict SHA256SUMS)
    python3 -IB raw/replay.py "$h"

To retain tables in a **new** directory and check the six project inputs
and procedure against a separately obtained exact source tree, use

    python3 -IB raw/replay.py "$h" --out derived --source "$SOURCE_ROOT"

Either option can be used alone. SOURCE_ROOT should contain tests/gpu/experiments
at the historical revision. Without it, the reader validates the source identities
and recorded dependency digests. The replay performs no Git or network operation.
It verifies the complete raw inventory, recomputes all input and output word
fingerprints, replays the external admission logic, validates all admitted workers,
runs semantic mutation checks and re-creates the five original tables. Only the
compressed representation of the clock CSV may differ across zlib versions.
The exact uncompressed bytes, row order, signed gaps and every sample must match.
Without --out the tables live in a temporary directory for the duration of replay.

## What is preserved

* build.sha binds the source identity, project dependencies, three executables,
  linked disassembly extracts and the three successful check transcripts. The
  GCC and Clang extracts are archived. The binaries and system headers remain
  outside the packet. The preparer checked compiler dependency files and actual
  source bytes against Git, then rehashed the original build outputs. The
  compiler invocation excerpts preserve the recorded flags. They normalize
  compiler paths to names and the CUDA include directory to CUDA-13.5/include.
  The build script supplied dependency and output flags separately. The build
  receipt omits the scratch directory and an unrelated tool-availability probe.
* receipts.json.xz holds the plans and surrounding logs for 17 leases, build
  excerpts, the word and table proof logs, control-script digests and ordered
  byte lengths. A relative reader name in the proof log is normalized. The
  control scripts themselves and their environment stay outside this packet.
  The original admission reader, independent word oracle and word table are
  included. Digests verify record consistency. They cannot attest to execution.
* attempts.jsonl.xz preserves 72 original metadata documents, each followed
  by LF in lease order. admitted.jsonl.xz concatenates 64 untouched worker
  streams in admission order. excluded.bin.xz concatenates the other eight in
  rejection order. Their respective lengths and worker checksums link them
  to attempts. The reader only slices and hashes excluded bytes. They never
  enter the JSON worker decoder, estimates, ranges or outlier checks.
* For each attempted process, check the launch rotation and tile, command and
  executable, worker status, unique payload, recorded UTC brackets, policies,
  core and sibling topology, pressure, reported quiet fractions, measured
  interval tick fractions, process CPU share, faults and VM deltas. A stopped
  lease retains its previously admitted prefix. The next lease resumes with
  the rejected cell. Index 0 incurred one major fault. Following the amendment,
  every later attempt has the same untimed executable check command before
  quiet admission. Seven more attempts exceeded the 15% SMT threshold at
  indices 12, 17 twice, 34, 36, 39 and 55. The first accepted attempt ran alone.
* Global swap-out was stable through each worker. Admitted index 56 coincided
  with seven global swap-ins. Swap-ins are recorded context. The counts do not
  identify the process responsible. CPU-affinity commands, worker CPU checks
  and sequential envelopes support the placement record. Numeric process IDs,
  the initial quiet ticks, quiet elapsed interval, per-worker scratch headroom
  and per-worker compute-client list were not saved. Those admission checks
  depend on the recorded monitor and guard behavior. The leases record their
  own client snapshots. A shared workstation can still have competing activity.
* host.json records CPU and kernel context captured **after** the run and
  references other same-workstation observations around the study. These
  are separate from worker-level topology and policy. Each worker has quiet,
  before and after CPU frequency **snapshots**. Neither an average frequency
  nor a fixed-frequency experiment follows. A current reading can exceed the
  corresponding policy field. Temperature samples are host sensor readings.

## How to read the tables

workers.csv binds each admitted filename to its digest. clocks.csv.gz retains
all 40,960 clock pairs, with signed wall minus thread nanoseconds. Thread CPU
time surrounds both raw monotonic wall reads. Preserve negative gaps as well as
positive ones. The clock table groups panels by size. The worker streams retain
their actual panel order. context.csv is an additional audit view of all 72
exterior envelopes, including failure causes and global VM deltas.

absolute.csv aggregates eight worker medians separately for each CPU, compiler,
tile, size, arm and clock. pairs.csv computes A/B and A−B from medians within
each worker. Ratios above one favor B. shifts.csv follows the source procedure
and the pinned pre-run reader. Divide the tall ratio by the short ratio within
each worker before aggregation. The local plan calls this change a “difference”.
The recorded operation is division. The primary shift compares l2_a2/l2_a4 at
131,083 versus 8,197 rows with K=512. Retain both levels and the absolute
times when interpreting it. The same-task controls at 2,049 rows and K=2,048
use distinct positions inside each worker. Forward and reverse split launches
by parity. Only the staged arms reverse pre-copy order. The select2/select4
contrast includes copies and seeding. Neither elapsed ratios nor frequency
snapshots isolate a cache or another causal mechanism.
