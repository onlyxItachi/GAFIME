# CUDA target lifetime and constant-target MI

**Physical development evidence, 29 December 2026.** On one GeForce
RTX 4060 Laptop GPU, copying directly from the caller's pinned target
recovered a small regression in 81,923-row replacement. With mixed
precision, the median synchronized replacement times were 183.17 µs
before CM1, 191.98 µs on CM1 and 183.70 µs on CM2. Larger inputs were
less consistent. The installed client retained the constant-target
shortcut and also showed a cost on dense replace-and-report workloads.

[Native ABI measurements](DMA.md) · [Installed client results](RESULTS.md) ·
[Replay and source](REPRODUCE.md) · [Earlier CM1 study](../v1.1-cuda-target-scan/README.md)

## Two different questions

| Study | A | B | C | Measurement |
|---|---|---|---|---|
| Native ABI | HM3 | CM1 | CM2 | Full upload or target replacement, with both API-return and synchronized wall times |
| Installed client | Historical baseline | CM2 | — | Handle construction, first and repeated public reports, target replacement, update followed by immediate report |

Only the native **B/C** comparison isolates the source change in
`src/cuda/precision_launcher.cu`. Both variants save an owned copy of
the target. CM1 sends that vector to the device. CM2 passes the original
caller pointer to the two synchronous host-to-device copies. A caller
can supply page-locked storage directly. The saved storage words still
drive the exact finite-constant predicate and permutation restoration.
The caller must keep its contiguous host data stable until return.
There is no retained loan or claim of zero-copy transfer.

The installed comparison starts before the shared target predicate and
the CUDA shortcut. It measures the combined change behind one installed
development client. Do not subtract the previous study's timings to
estimate the copy cost. The installed path did not test a pinned
Python target. Neither comparison measures a stand-alone DMA engine,
a kernel speedup, an entire training workflow or release wheels.

## Native upload and replacement

The following synchronized replacement results include the target copy,
bookkeeping, target statistics and runtime barrier. Each cell shows
the median across 12 blocks in µs. The ratio is the median of the
within-block CM1/CM2 ratios. Above one favors CM2.

| Rows | Profile | Caller memory | HM3 | CM1 | CM2 | Ratio | CM2 wins vs CM1 |
|---:|---|---|---:|---:|---:|---:|---:|
| 81,923 | FP32 | pinned | 155.62 | 162.68 | 155.56 | 1.039 | 11/12 |
| 81,923 | mixed | pinned | 183.17 | 191.98 | 183.70 | 1.047 | 10/12 |
| 81,923 | FP64 | pinned | 224.08 | 241.00 | 223.99 | 1.068 | 10/12 |
| 81,923 | mixed | pageable | 188.49 | 188.66 | 188.58 | 1.000 | 6/12 |
| 1,048,583 | mixed | pinned | 2230.80 | 2256.87 | 2238.62 | 1.011 | 8/12 |
| 1,048,583 | FP64 | pinned | 3147.70 | 2874.12 | 2840.20 | 1.000 | 6/12 |

At 81,923 rows the three pinned profiles showed a similar direction
in both six-block rounds. The mixed paired ratios were 1.031 and 1.075.
The 12 individual ratios ranged from 0.951 to 1.137. The three pageable
profiles were near parity at that size. At 1,048,583 rows FP64 pinned
replacement ranged from 0.844 to 1.530, despite a rounded median of
1.000. This study provides no universal size or memory-type threshold.

Full uploads include packing and transferring two feature columns.
At 1,048,583 rows mixed pageable uploads took 5,917.12 µs on CM1 and
6,605.47 µs on CM2. CM2 won 3/12 blocks with a paired ratio of 0.940.
The two rounds disagreed at 0.857 and 1.031. Pinned uploads there
also had a paired ratio below one at 0.980. The [full table](DMA.md)
keeps every cell, both clock boundaries and the spread.

### What immediate reuse establishes

In a separate gate, the probe overwrites the caller's target with zeros
**after the ABI call returns and before scoring**, with no intervening
device barrier. Both ordinary vector storage and `cudaMallocHost` storage
produced identical recorded Pearson and MI words across the three
libraries. Changed nonconstant targets and the restored first target
discriminate between the intended data, stale targets and zeros. An
all-ones target also produced positive-zero MI. That last observation
alone could not detect a late read of zeros because both are constant.

These are successful observed post-return overwrites, with mutation
of live storage. They do not test mutation during the call, immediate
free or unregistration, device pointers, asynchronous API contracts,
error recovery or a pinned caller crossed with graph replay and
permutation restoration. The direct gate uses eager typed ABI 1.1.

## Installed client

All **57 paired cases** and the additional gate controls matched,
including metric words, candidate identities, ranks, public report
fingerprints and recorded p-values. Their canonical proof records
match CM1's. The typed matrix checks finite constants, signed zeros,
subnormals, invalid features, a one-ULP departure near or at the
end, arity through five, repeated MI lanes and graph transitions.
The independent hidden-candidate control still gives a maxT p-value
of 0.5 when a tie counts. The [companion oracle](../v1.1-cuda-target-scan/REPRODUCE.md)
details that specific decision. This gives no qualification of
unrelated reductions or arbitrary significance or stability workloads.

Selected paired host times in µs are shown below. The ratio compares
the historical baseline to CM2. Each row uses 81,923 input rows and
mixed precision. Wins count faster CM2 launches out of four.

| Operation | Baseline | CM2 | Ratio | Wins |
|---|---:|---:|---:|---:|
| Constant, 48 unary, warm report | 65.02 | 18.12 | 3.583 | 4 |
| Same with graph replay | 62.84 | 17.21 | 3.633 | 4 |
| Constant, 24 unary and 276 pairs, graph | 831.48 | 21.55 | 40.022 | 4 |
| Joint metrics, three draws | 1801.54 | 1477.80 | 1.243 | 4 |
| Binary varying target, 48 unary | 263.26 | 263.37 | 1.000 | 3 |
| Dense varying target, 48 unary | 394.10 | 393.81 | 1.000 | 2 |
| Near-end ULP change plus graph report | 547.15 | 513.70 | 1.065 | 4 |
| Restore constant plus graph report | 439.05 | 357.22 | 1.225 | 4 |
| Rotate dense target plus graph report | 649.71 | 672.28 | 0.965 | 1 |
| Restore dense target plus graph report | 657.74 | 685.81 | 0.939 | 1 |

For a finite constant target, filtering invalid pairs and gathering
in-range offsets cannot introduce a new value. The MI denominator or
sample support is degenerate. Filling every requested MI column with
positive zero eliminates histogram work while preserving other metrics.
This explains the large specialized gain. Ordinary varying targets still
require the estimator. The joint case requests Pearson, MI, R² and MI
again on eight unary features. The target cycles use eight features.

**Adverse and uncertain results remain.** The dense restore-plus-report
ratio ranged from 0.922 to 1.042, against A/A from 0.991 to 0.999. The
constant restore-plus-report A/A range was much wider at 0.999–1.372.
A late-ULP FP64 report lost in all four launches by a small amount
(0.999 paired, A/A 0.996). Construction of the 24-feature pair workload
took 10,073.76 → 12,298.85 µs with a ratio of 0.818 and A/A spanning
0.965–1.291. Each setup comparison has a single observation per worker
and launch. Keep these costs separate from warm execution.

The two studies use distinct source comparisons, activation patterns
and input distributions. They support continued testing of CM2 with
a synchronous caller-lifetime contract. They do not resolve the cost of
dense graph invalidation or establish a general performance guarantee.
