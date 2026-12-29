# Replaying the CUDA finite-target study

Run in this directory with CPython 3.11+ and standard-library LZMA support.
The tools do not load GAFIME, launch a device or run archived code.

```sh
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --json
```

The first command verifies both archive digests, reconstructs the
arm and workload schedule, checks the typed reports and rebuilds the
original warm summary byte for byte. The second checks all 121 rows
in [RESULTS.md](RESULTS.md) and exercises 19 in-memory rejection cases.
Use `checks.py --render` to regenerate the table on stdout. JSON from
the third command reports separate A/B and A/A launch summaries.
Each launch triple contains the two µs medians and the paired ratio.

Optional checks use a repository containing the experiment commits
and NumPy (recorded version 2.5.5). These still perform no GAFIME work.

```sh
python3 -IB replay.py --git ../../.. --require-core
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -IB replay.py --inputs
```

The Git check verifies trees, first-parent ancestry, changed paths,
two shared helpers and the Core bridge. Research objects can be absent
in a shallow or squashed checkout. Omitting `--require-core` permits
an absent historical Core commit with an explicit warning. No fetch is
requested. Input regeneration independently reconstructs every X and y
digest, including replacements and controls. For unary inputs it also
recounts global histograms and evaluates MI from H(X) + H(Y) − H(X,Y),
occupied-support bias correction and normalization. For higher arities
the target is constant. Support after filtering suffices to prove zero.
The standard-library path already rebuilds signed-zero, subnormal and
ULP targets and checks typed score hashes, rankings, decisions, MI errors,
permutation tails and the hidden-candidate control.

## Source and binary identities

| Revision | Commit | Tree |
| --- | --- | --- |
| A, baseline | `4749185335e6c4c42d72e940a3028f11a61ddccd` | `ccd610602379f5d57150b4e68170fce4ff5ae95a` |
| B, CM1 | `3d961d5cb75b1f89993d146d0a540406539b9f3f` | `97b3d601db0d8da6e7556413782177b50bf758de` |
| Common installed Core | `eaa8a14112fc89fda8863db86989034bdbc3c425` | `3669e936de8833ab659503052b789bc60fdb85a1` |

The direct parent of CM1 is `7f7c178c25e5236e092402dedf4e8697669f9d46`,
which provided the shared target predicate. The baseline here precedes that
work. The installed client is a separate, unbundled development wheel.
Its Python, Python bindings, GPU bindings, common header and CUDA trees
match the baseline. Eight CPU paths differ and are listed in
`manifest.cpu_deltas`. Both arms used this identical client.

| Object | SHA-256 |
| --- | --- |
| A source archive | `bc17c65971f18b7042a1f97dc9bd76c062349863989e564ab31a8f8aad47004e` |
| A CUDA library, 2,422,944 bytes | `45fc45ec8b5d72f04cfff9367deb87eacb86c8d5801c2af8015d9533448854ac` |
| B source archive | `a86983714dc1b7a2971690d77b53b38b4b870b95a0771f1f0e0dcf675aad0121` |
| B CUDA library, 2,428,776 bytes | `135391e114625329f44193479af9aca998cb895b901f6be9fac9b5469bc67c55` |
| Core wheel | `c5dedfadf776a97982ac6dc5dd1f39158321500c9d7d279d611c57f4459586ea` |
| Installed native extension | `21278c272d95f39b7308195bb83c7d918666cfccad131f6765c9dafefbf9cc34` |
| Gate record before redaction | `cd00b4a9124991c3613af547413a5c5efa4a4d4ca5dbc0c7af88732ed06e5ee6` |
| Original summary | `80b3defbdedc19eba9b97db01d2c8fd6f8886c8b934bb7ad91acf81dda00e632` |
| [raw.json.xz](raw.json.xz) | `bfd173410827466c3f3f116e0ee7402000b3838e5fa26ed9c786e264a1ed5f21` |
| [runner.json.xz](runner.json.xz) | `3ca5241d911bf7fe877e8e7964a91977ab345bc1d147937ae46bf7a4f0c99c33` |

Linux x86-64, Ryzen AI 9 HX 370, CPU affinity 2 and 3, single-thread
Rayon, OpenMP, Polars and OpenBLAS. CPython 3.15.3, NumPy 2.5.5, NVIDIA
GeForce RTX 4060 Laptop GPU, device 0, compute capability 8.9, 24 SMs,
warp size 32, driver 620.70.10, CUDA runtime and driver API 13050.
Both libraries used Release, `89-real`, RT off, no local optimization
switches, CMake 4.5.1, Ninja, GCC 15.2.0 and NVCC 13.5.37.

## What the records establish

`raw.json.xz` contains the single gate, three guarded timing batches,
all timings in integer ns, launch and block context, controls, build
identities and summary. Worker PIDs were checked for distinctness before
removal. Common metadata and identical fixture proofs appear once.
Worker hashes bind these canonical JSON proofs across all cells. Original
`receipt` digests identify private records that cannot be reconstructed
after redaction. The original reader rechecked library files and resource
guards. Offline validation reconstructs the eight-file build checksum
lists from recorded digests. It cannot remeasure a device, authenticate
a host or restore omitted executables.

`runner.json.xz` maps names to the exact measurement and helper sources
as inert UTF-8. The `before/` keys preserve the two earlier oracle files.
Inspect individual entries without execution, for example

```sh
python3 -IB -c 'import lzma,json; print(json.load(lzma.open("runner.json.xz"))["design.py"])'
```

A fresh study needs its own isolated guarded workspace, installed wheel,
build directories and source pins. The archived shell wrapper and build
helper depend on the original workstation layout. Use `design.py` for
the workload schedule, `fixture.py` for public API configuration and
`bench.py` for timing. Bind the loaded extension and libraries before
and after each worker. Run a new paired gate before timing any new
binary and label changed artifacts separately.

### Independent mathematical controls

The workload seed is 201. Default cases use 81,923 rows, eight unary
columns, mixed precision, one MI metric, zero draws, one repeat and
a 96-bin cap. The legal nominal template is the largest supported count
up to the cap with `8 × bins² ≤ rows`. Template inference and the borrowed
oracle's historical `eligible` field do not identify actual device kernels.
For one minority perfectly identified by feature zero, MI is

```text
((n − 1) log1p(1 / (n − 1)) + log(n) − 1/2) / (n log(2)).
```

The original `cm1a` attempt stopped before timings. Its fixture planted
the independent host shuffle, which first consumes an additional
SplitMix64 output under a different domain. The fixed-plan CUDA path
instead seeds Fisher–Yates with
`seed XOR (draw × 0xD1B54A32D192ED03) XOR 0xA5A5A5A59E3779B9` modulo
2⁶⁴ and uses the first SplitMix64 output immediately. Only the fixture
and verifier changed for `cm1b`. The host draw remains a negative control.

For 8,192 balanced rows, columns are the original class, the first CUDA
draw and a constant. [oracle.py](oracle.py) independently permutes row
indices and computes each 2 × 2 joint histogram from the count of
overlapping ones. Observed MI was 0.9999119448827583. The hidden column
tied it on draw zero and the other two maxima were zero. Counting ties
in the maxT tail gives (1 + 1) / (3 + 1) = **0.5**, no signal at 0.25.
Excluding the tie incorrectly gives 0.25. The live control required
identical outcomes with and without graph replay. This witness does not
qualify other reduction orders or draw schedules.

## Timing protocol

The gate compared 57 cases plus controls. Each timing launch replayed 33
cases. Order was AB0, AA0, AA1, AB1, AB2, AB3. A/A loads A in both workers.
The logical worker layout is AB for indices 0 and 3, BA for 1 and 2.
Within a launch, seed `912011 + index` shuffles case order and chooses
the starting worker for each case. Four rounds give each worker first
position twice. Workers retain separate contexts and run serially.

- Handle construction and first report each have one observation per
  arm, launch and case with input generation and device probing complete.
  No process or device boot measurement is implied.
- Repeated reports retain returned objects through the block. Enumeration,
  validation and destruction happen outside each timed call.
- `update-` alternates replacement and restoration without scoring between
  them. The graph may already have been invalidated. Separate reports
  verify both states after the block.
- `cycle-` alternates update and immediate report. Rows with `_total`
  use sums of adjacent observations, including one intermediate clock
  read, before any median. Only `cycle-eager-ulp` disables the graph
  among cycle rows. All three still use compiled handles.

The six timing launches retain 19,824 report and 10,560 update times.
For each round take the median within each worker and form A/B.
Take medians over rounds within each launch, then over launches, separately
for A, B and A/B. Dividing the printed times can give a different ratio.
Ranges describe observed launch variation, without a confidence level.

Resource guards reported no competing compute process at admission.
Minimum free disk was 142.089 GiB and available RAM 10.009 GiB.
The largest sum of controller and worker high-water RSS was 972,740 KiB.
Launch-boundary GPU readings ranged from 5% to 60%. They cannot exclude
background activity, measure interval energy or prove uncontended clocks.
