# Reusing a generated screen and a signed score column

This is a pair of **private build experiments** on generated device null
draws. The supported build keeps the complete ranked plan and scores
both signed queries. The experiments change neither the public configuration
nor the ABI. They do not admit any new arithmetic to significance.

## What changed

When an adaptive screen already scored every unary for this draw, Rust
can fold its saved unary table and submit only the surviving higher
orders to the device. The shortlisted interactions depend on the current
target. The screen may be used only within the state that built the
complete family. The opt-in checks materialized plans, unranked inputs,
ordered metrics, a nonempty higher plan, metric widths and the complete
row partition. Plan construction establishes descriptor identity. A shape
match alone cannot prove this for independently supplied plans. Other
routes retain their original behavior.

Independently, a native top-one high query leaves a score column that
the immediately following low query can select again. The second query
still runs normal validation, admission, selection and synchronization.
Only a successful canonical producer can offer the column. It needs the
same live matrix state, storage, immutable descriptor generation, layout,
flags, precision, metric and ordered chunk partition. A caller must obey
the immutable-generation promise. No content hash replaces that contract.
A failed or ineligible operation cannot reissue the opportunity.
This is a single-use handoff. Its scope includes eligible ABI 1.1 Pearson
and Spearman continuous projections outside generated discovery. It
excludes graphs, legacy dispatch, ties-included requests, multi-metric
calls and device-side permutation payloads.

The distinction matters for a signed statistic. Keeping only the largest
positive value can change which draws cross the observed threshold.
Reusing a score column keeps the negative extreme and original tie order.

## Installed observations

The integrated [packet](fold76.json.xz) contains 24 acquisitions, one per
combination of two devices, three profiles (`fp32`, `mixed`, `fp64`) and
the four build pairs below. Counts refer to a single marked child on
**each** device and profile. Its two 32-row families are decision paths
and one-step lags. Each runs first, repeat, changed target and restore
with seven draws. There are 112 uploads, 344 preflight/execution pairs
and 224 ranked queries.

| Rust ranking input | Native column replay | Ranked rows submitted | Score launches | Selector launches |
| --- | --- | ---: | ---: | ---: |
| Complete | Off | 1,568 | 448 | 224 |
| Complete | On | 1,568 | 224 | 224 |
| Higher only | Off | 672 | 224 | 224 |
| Higher only | On | 672 | 112 | 224 |

The two reductions compose. The score calls disappear on 112 low
queries when replay is on. There are still 448 CUDA or 784 HIP successful
synchronization returns inside ranked execution, including the score
fences. The earlier [packet](fold62.json.xz) predates the
[direct selector](../v1.1-single-block-topk/README.md) and has 448
selector launches in the same scope. Its score counts and submitted rows
are unchanged. These are host observations at the launch boundary. Neither
panel measures wall time, thread instructions, device allocation or
throughput.

Within each device and profile, the public reports, reconstructed complete
signed winners, draw maxima and inclusive crossing sets match across all
four arms. For a fixed Rust arm, native replay also preserves the observed
ABI event stream. The [paired check](comparison.json) compares all 24
matching cells across revisions, allowing only selector count and the
corresponding normalized launch digest to differ in their derived results.
The source and binary identities remain separate.

The observed tables are bounded. The reader reconstructs full-family
answers from the ABI returns, current unary screen and fixed reference
values. It checks earliest ties, 48 threshold equalities and 16 negative-only
cases per cell. Agreement with the independent score oracle uses the
recorded precision tolerances. The two metrics intentionally agree on
these binary fixtures. That does not establish their equivalence on
arbitrary data.

Each cell uses three fresh children. Plain and debugger-observed execution
must agree. A separate compiled replay control confirms eight graph
reports, including recovery after a rejected 31-row replacement and
caller-side list mutation. The generated null operations themselves
clear graph requests. No claim extends to graph replay of null draws,
Metal, other architectures, arbitrary workloads or release qualification.

## Resource and lifetime controls

The split route retains the complete-family ranked capacity check. It
charges native peak growth for the actual smaller submission. Thus it
can admit a draw that a combined launch would reject. The CUDA FP32
control with 244 rows and 1,024 columns exercised this at 1 MiB. The
combined call failed, the split call succeeded and both worked at 2 MiB.
The 236-row, 1,067-column control still rejected the complete ranked
capacity at 1 MiB even when the higher plan alone fit. These are
[admission tests](../../../crates/gafime-py/src/continuous/temporal_maxima_tests/screened_device.rs),
not peak resident memory measurements.

The [host transition tests](../../../tests/gpu/experiments/local_signed_replay_test.cpp)
and [native partition and replacement controls](../../../crates/gafime-gpu-sys/src/tests/extremum.rs)
cover state changes separately. The split Rust test binaries ran against
both native toggle settings on each device. The generated-screen oracle,
fixed-generation partition test and three existing selector cases ran in
each combination. The budget control ran in both CUDA combinations.

## Source and artifact identities

Both panels are local Linux x86-64 acquisitions. The integrated host used
CPython 3.15.3, Polars 2.2.0, NumPy 2.5.5, Rust 1.100.1 and GDB 17.1.
The physical targets were a GeForce RTX 4060 Laptop GPU (SM 8.9, CUDA
13.5) and a Radeon 890M (gfx1150, ROCm 10.2). These development artifacts
are unrelated to the published v1.0.0 wheels despite the package version.

| Panel | Host build commit | Payload build commit |
| --- | --- | --- |
| Earlier | `ea67c5a62b4164449bc38e6e9f68ba498d90f3ff` | `7c87d259fea637b450c0f46228b49bdaad5054e2` |
| Integrated | `ec6a9e2e07cf8c29f45b8119953c21d050194ba5` | `0210701a9ebd2cd4b6c673b84a2ea31855889e8e` |

The earlier artifacts are identified by the recorded source, build and
binary hashes. The research commits are retained in the integration history.
The integrated payloads preceded the source-package correction and CUDA
budget test. Their build inputs are identical at the host revision.
Check this in the project checkout.

```sh
git diff --exit-code 0210701a9ebd2cd4b6c673b84a2ea31855889e8e \
  ec6a9e2e07cf8c29f45b8119953c21d050194ba5 -- src tests/gpu CMakeLists.txt
```

Only the split Core wheel enables Cargo feature
`local-screened-device-maxima`. Only the replay payloads compile the
native launcher with `-DGAFIME_LOCAL_SIGNED_REPLAY=1`. These require a
source checkout. Standard Core source archives omit the opt-in module
and its tests. Feature declarations and disabled references remain.
GPU staging keeps the ordinary launcher source with disabled guards and
excludes the private replay header. No normal build selects either opt-in.

A first source package included the inline split implementation even
though the default build disabled it. We moved that implementation and
its tests into excluded modules, added checks on the actual member names,
and tested a fresh build **from the corrected Core source distribution**.
On Linux x86-64 the 140-file archive passed composition. After extraction
outside the checkout, Maturin 1.16.0 built a locked offline CPython 3.15
wheel with the default Cargo features. Installation and the Polars and
installed-wheel smoke checks passed. The native extension bytes matched
the default wheel built from Git. The wheel containers had distinct hashes.

| Local default build item | SHA-256 |
| --- | --- |
| Source distribution | `a201608b2ed1de58b106861c1de3ccf0201f0431bd2f4a907ab728506c752205` |
| Wheel from source distribution | `763d46fb128437c81c6f7b2f92c78fdbad97f1175592b8aa807215be997730fd` |
| Wheel from Git archive | `52217a3277381d1251b3107cd88f8a22754d552ab8e4a9d63a7f4f6576c3e118` |
| Extension in both installations | `14a05a013caee008d692999dac7160c2d250b016a3dc066564b5fd466eea7f5b` |

The source-package build is a separate composition control. The 24
integrated acquisitions use the Git builds, including the distinct
split wheel. An archive member check alone cannot establish the effective
features of compiled code.

## Offline review

Use a trusted copy of the reader with CPython 3.11 or later. Each command
takes a separately recorded compressed SHA-256. Run from this directory.
The reader checks the embedded acquisition files, parses only pinned
literals and verifies all cells before emitting any trace. It does not
run embedded code, load an extension or need a device.

```sh
early=e95df52534662e55eab22f5542d92cd7d8378ad98773fe9dac5604cd129d5a0f
late=5a95d7da4e6770c3388d1719a9a8918a55813ac1531b0b873d59fd9602a305f8
python3 -IBS review.py fold76.json.xz --sha256 "$late" \
  --against fold62.json.xz "$early" > observed.json
cmp comparison.json observed.json
python3 -IBS review.py fold76.json.xz --sha256 "$late" --trace f76-r-mixed-a3 > trace.json
python3 -IBS review.py fold76.json.xz --sha256 "$late" --source fold76/stage.py > controller.txt
```

Each packet carries the acquisition controller, observer, graph control,
fixture worker, source manifest, per-cell observations, redacted process
reports and the original trace values. See `--source fold76/README.md`
for acquisition context. Private build directories, installed binaries,
logs and workstation guards are intentionally outside the packets. The
controller documents the original environment and is not a portable
launcher. The installed artifact identities include source archives,
Cargo feature receipt hashes, binary hashes and debugger pins.
The reader verifies the sanitized records and trace digests. It cannot
authenticate the omitted local material or independently recreate
the devices from those hashes.
