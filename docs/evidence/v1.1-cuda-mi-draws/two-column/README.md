# Preserve the MI reduction order with two active target bins

For **81,923 rows, 48 features and 15 shuffled targets** in the
balanced case, using a single warp for the final reduction lowered
the median warm interval from **5,916.1 to 3,445.1 µs**. With skewed
features and different class balance, the same change took the time
from **3,414.4 to 3,244.7 µs**. The host shuffle still took **2,639.2 µs**
in the latter case. These are measurements of an isolated CUDA
experiment. No production path or significance rule changed.

This follow-up reran the [ten original arms](../README.md) with two
new finalizers. All ratios use **only this twelve-arm trial**. The
control for each new arm is `mask`, with the same host mask emission,
X tags, marginal counts, minority histogram kernel and device workspace.
Only finalization differs. See [every paired result](RESULTS.md) for
the ABI, graph, native float bank, remaining controls and per-launch ratios.

| Shape | Mask µs | Skip µs | Fold µs | Mask/skip | Mask/fold |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 799.8 | 740.1 | 699.9 | 1.0827 | 1.1369 |
| narrow | 5,023.4 | 4,776.7 | 4,582.5 | 1.0520 | 1.0954 |
| wide | 1,765.4 | 1,441.5 | 1,217.8 | 1.2171 | 1.4524 |
| balanced | 5,916.1 | 4,469.0 | 3,445.1 | 1.3406 | 1.7416 |
| sparse | 5,675.1 | 4,279.4 | 3,258.7 | 1.3316 | 1.7470 |
| skew | 3,414.4 | 3,340.8 | 3,244.7 | 1.0204 | 1.0566 |

Each of four launches ran three two-shape processes. Each shape had
a warmup and twelve rounds with balanced positions and within-round
neighbors. Odd launches reversed arm and shape order. Each time is
the median of four process medians. Each ratio is the median of four
within-process medians of same-round control/arm ratios. All 24
shape-launch medians favored each new arm over mask, but **24 of 288**
individual skip intervals and **16 of 288** fold intervals took longer
than their paired control. All 3,456 intervals are retained.

Warm host wall time for these three arms includes admission, batched
shuffle, threshold and input transfers, full-family maxT, readback,
synchronization and p-value delivery. Initial data upload, observations,
allocation, graph construction and validation copies are outside the
timer. The remainder after admission and shuffle includes host and
transfer work. These data cannot isolate kernel throughput or predict
end-to-end discovery performance. This shared workstation used an
exclusive research lock. The 24 device samples at timing process
boundaries reported 0–61% utilization and 45.87–51.29 °C. They cannot
establish uncontended execution throughout each interval.

## Why the tree matters

The experiment fixes a complete unary family in mixed precision,
finite binary32 inputs, zero and +1 targets with both classes present,
96 bins, up to 262,147 rows, 48 features and 15 implicit permutation
draws. Only columns 0 and 95 of the nominal 96 × 96 table can be
occupied. A generic 256-thread finalizer visits index `t + 256i`
for each thread `t`. For X bin `x` the two possible terms land
in lane 0 of warp `3x mod 8` and lane 31 of warp `(3x + 2) mod 8`.

- **Skip** keeps eight warps. For each warp `w` the two streams
  start at `3w mod 8` and `(3w + 2) mod 8`, then advance by eight
  X bins at a time. Each stream visits twelve possible terms in order.
- **Fold** packs those streams into lanes `w` and `w + 8` of one
  warp. In the original warp, lanes 0 and 31 only meet on the last
  shuffle addition. Folding combines the same two partial sums first
  and reduces the eight resulting roots in their original order.
  Only the first side counts active X bins.

The offline audit enumerates all lanes and compares both symbolic
addition trees after ignoring structural zeros. It does not prove
bitwise equivalence for arbitrary inputs or architectures. The device
trial checked global integer counts, binary64 MI scores, full-family
draw maxima, inclusive hits and corrected p-values. Scores and
decisions had to match the eager oracle exactly. The hidden tie
retained one hit and p = 1/2. The independent count-ratio check alone
used an absolute tolerance of 2 × 10⁻¹³, with a maximum recorded error
of 3.01 × 10⁻¹⁶. All ten control cases retained
their score and decision records from the prior corrected trial.

No claim covers additional target bins, missing pairs, explicit
gathers with replacement, other arities, concurrent ownership, cached
target changes or integration into distributed packages.

## Inspect and reproduce

The measured revision was `c27d9611ec8f1e777377b9599e0464df6c372c5a`,
tree `9f1f3281e0bfcbaac4946a4ec9469849e019d998`, directly after
`02577656e0bfa4889c400efc51a9fe1ae3717867`. The physical device
was an NVIDIA GeForce RTX 4060 Laptop GPU, SM89, 24 SMs and warp size
32, driver 620.70.10. The build used NVCC 13.5.37 and GCC 15.2.0.

| Item | SHA-256 |
| --- | --- |
| Build record | `d278613e89f0ddb480b8b1717a6313b0d641584dfc77849d77f163e5c50b98cc` |
| Measured executable, excluded from packet | `867e916261ed4bc7277215250de0d9bc078150cc10656d3ea87f8a585ae42e8b` |
| [Original twelve-arm checker](oracle.py) | `8e41068dda07acfbe99c04eb5082d30f675714d9dfe1b842c766c147e74cb65a` |
| [Additional records and fixture deltas](evidence.json.xz) | `915c9982aea82b3ffd2704de8d371e5304e365fc56a235d4246a75c2f3e3683f` |

Keep this directory under the parent study when unpacking. From here
run Python 3.11+ with standard-library XZ. The [audit](replay.py)
reuses the parent's pinned record parser and unchanged fixture bytes.
It reads its own checker as plain source. It never executes code
from the compressed records. Offline replay requires neither Git
nor CUDA and cannot certify a fresh build.

```bash
python3 -IB replay.py
python3 -IB checks.py
python3 -IB replay.py --tables | diff -u RESULTS.md -
python3 -IB replay.py --json
python3 -IB replay.py --raw
```

`--json` exposes per-process statistics. `--raw` preserves the
original timing records, source and binary digests, probes and guards.
For optional Git verification add `--git "$GAFIME_CHECKOUT"` in a
trusted clone containing the measured commit. To obtain all eight
historical experiment files without Git, use `--extract "$NEW_DIR"`
with a new directory. To build, follow the
[reproduction guide](../REPRODUCE.md#inspect-or-reproduce-the-corrected-source)
using **this directory's** `replay.py --native-root … --extract …`
and the extracted twelve-arm fixture. The native inputs are unchanged.
Use four launches and all twelve batches. Keep new timings separate.
