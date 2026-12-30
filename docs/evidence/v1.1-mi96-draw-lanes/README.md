# Sharing division across null targets in mixed MI96

On a Ryzen AI 9 HX 370 with an RTX 4060 Laptop GPU (SM89), two
independent shuffle lanes cut the median warm request from **5.089 to
3.700 ms** for eight five-way products on 131,083 rows. All eight
matched workers favored two lanes over both the scalar producer and
four lanes. The predeclared four-lane comparison also succeeded. The
gain came from preparing the permutation bank on the host.

| Producer | Median worker request | Median paired scalar / producer |
| --- | ---: | ---: |
| One draw, unsigned remainder | 5.089 ms | 1 |
| Four draws, unsigned remainder | 4.984 ms | 1.020× |
| Four draws, corrected reciprocal | 3.910 ms | 1.302× |
| Two draws, corrected reciprocal | 3.700 ms | 1.373× |

The eight pairs for scalar vs four corrected lanes saved a median
1.196 ms each. After subtracting the nested shuffle clock **within**
each sample, the median paired difference was 0.74 µs. The remaining
interval includes both GPU work and host overhead. The [raw timing
tables](TIMINGS.md) include every panel and adverse tail.

## What changed

Each draw still uses its original seed, prefix lengths, swap positions
and output order. Independent lanes share the divisor. The reciprocal
and an unsigned correction return the exact integer remainder. The linked
host disassembly shows four divides in the four-lane modulo group and
one divide plus four high multiplications and corrections in the matched
reciprocal group. This counts static instructions in the linked functions.
The study has no retired-instruction or cache-miss counters.

Two lanes need fewer simultaneously active prefixes, but also change
instruction scheduling, call counts and group width. At 8,197 rows with
240 products, four lanes won the nested shuffle comparison 8/8, by only
2.73 µs. Whole requests split 5/8, a median ratio of 1.0007. This panel
has zero observed and null scores. With three draws both schedules
actually use two lanes then one. That control split 3/8 on requests.
The result supports a working-set experiment before choosing any policy.

## Qualification boundary

- Experimental [TG32 implementation and controls](../../../tests/gpu/experiments/cuda_mi_prefix_shuffle.md)
  at `738d5d4bf4b2bb3bccbe3b137c2edca3c211ebe1`. The CUDA library came
  from `4749185335e6c4c42d72e940a3028f11a61ddccd` with matching production
  inputs. NVCC 13.5.37, GCC 15.2.0, driver 620.70.10. See
  [provenance](provenance.json) and [protocol](protocol.md).
- A fixed family, mixed precision and 96 bins. The clock starts with
  generating pinned targets and includes the single bank upload, scoring,
  full-family maximum, inclusive comparison, readback and corrected
  p-values. Observation, setup, allocation, Python and post-run checks
  are outside. Resident workloads in this experiment do not measure
  public analysis latency. Some small cases force 96 bins.
- Thirteen controls, host reference checks and a clean device memcheck.
  Timed panels use 3–15 draws. The 20-draw controls exercise decisions
  across 0.05. Competing candidates remain in maxT even when omitted
  from the result. A distinguishable permutation can still yield an
  identical score. The gate therefore also checks bank identity.
- Eight balanced blocks, 64 fresh workers and 2,048 request samples.
  The separate pilot used a less strict process check. The first attempt
  at block 5 stopped before timing at the utilization gate. It recorded
  35% at entry. The later gate query has no retained numeric sample.
  No partial worker contributes to a ratio. GPU state was sampled at
  boundaries on a shared laptop. No claim of exclusive hardware, energy
  savings, production routing or portable speedup follows.

## Reproduce the analysis

From this directory with Python 3.11 or later, run

```sh
sha256sum --check --strict --quiet SHA256SUMS
python3 -IB replay.py
```

The offline replay checks the compressed receipts, control identities,
worker order, measurements and linked assembly extracts, then regenerates
the tables for comparison. To also match the original source files,
add `--source /path/to/checkout-at-738d5d4b`. Use the measured revision
even when subsequent experiments change a shared test header.
