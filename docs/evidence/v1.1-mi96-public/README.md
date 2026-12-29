# CUDA MI96 through the public native ABI

**Physical correctness study · 29 December 2026 · RTX 4060 Laptop GPU (SM89).**
With the experimental traversal switched on and off, the two CUDA builds
returned identical score and permutation words across 47 cases. A synthetic
input exposed a one-ULP change when the same four masses were reduced in
a different order. Both builds preserved the distinct answers on either
side of that change.

[Reproduction and provenance](REPRODUCE.md) · [Manifest](manifest.json) ·
[Original gate](d29p1.json) · [Rebuilt gate](f96p3.json) ·
[Separate kernel experiment](../v1.1-mi96-scheduling/README.md)

## Why test an order change?

The proposed optimization visits fewer cells of the joint histogram. For
mixed precision, 96 bins and 256 threads, it can use a shorter walk when
the first and last Y bins are populated and the entire finite-pair
population fits in columns 0, 48 and 95. This check uses each candidate's
actual counts after invalid-pair filtering. The row range is bounded by
the 32-bit histogram contract and the sum is widened. The ordinary loop
handles ineligible cases. Binning, correction, normalization and statistical
decisions must stay the same.

The native traversal assigns flattened cell `96*x+y` to thread
`(96*x+y) mod 256`. The [experimental walk](source/fold96.hpp.txt) retains
the ascending sequence within each nonempty lane and reconstructs the
warp addition order. Simply rearranging the three streams could change
the least significant bit.

The test engineers these 88,458 finite pairs. Raw endpoints 0 and 96
give an inverse span of one, with the maximum mapped to bin 95.

| X bin | Y bin | Pairs | Native warp and lane |
|---:|---:|---:|---:|
| 0 | 0 | 49,460 | 0, 0 |
| 2 | 95 | 21,904 | 0, 31 |
| 5 | 48 | 7,101 | 0, 16 |
| 95 | 95 | 9,993 | 7, 31 |

A second feature relabels only X bin 5 to bin 1. This moves the third
mass to warp 4, lane 16. For terms A, B, C and D in row order, the
descending shuffle distances give `((A+C)+B)+D` for the original and
`((A+B)+C)+D` for its relabeling. The distributions agree up to a
one-to-one label change, so their real-valued MI is identical.

| Feature | Mixed score, both builds | Binary64 word as unsigned integer |
|---|---:|---:|
| Original | 0.8149478889227697 | 4605515617563034332 |
| Relabeled | 0.8149478889227698 | 4605515617563034333 |

All eight relabelings together produced two distinct words. The device
witness establishes sensitivity on this input. It does not prove a
general error bound or a specific p-value change from this one ULP.

## A permutation can change eligibility

A 257-row test gives one target row a value in bin 47 or 49. All three
features mask that row through NaN or signed infinity. Three **bijective**
permutations keep the global target counts fixed. The middle permutation
exposes the rare value by swapping rows 1 and 4. The remaining 256 valid
pairs then span four Y bins instead of three. Reverting the permutation
restores the tie exactly.

| Draw | Finite Y support | Full-family maximum, both builds | Corrected p-value at this prefix |
|---|---|---:|---:|
| Identity | 0, 48, 95 | 0.9928748848728965 | 1 |
| Swap | 0, 47 or 49, 48, 95 | 0.9893192628938855 | 2/3 |
| Identity | 0, 48, 95 | 0.9928748848728965 | 3/4 |

The comparison is inclusive. For each observed score and prefix of *d*
draws the result is `(1 + hits)/(1 + d)`. This test checks the output
decision against exact native null maxima and an independent calculation
of the winning feature's score. Separate cases use a maximum from a
candidate outside the selected prefix, explicit repeated indices, implicit
shuffles and rejection of an out-of-range final offset.

## Scope and limits

Each arm ran in a separate process using the standard synchronous
numeric ABI 1.1 entries. Counts below are per arm.

| Gate | Builds | Cases | Score snapshots | Score words | Mixed scalar comparisons | Null prefixes |
|---|---:|---:|---:|---:|---:|---:|
| d29p1 · generated kernel variants | 6 | 44 | 98 | 3,215 | 480 | 66 |
| f96p3 · separate OFF and ON builds | 2 | 47 | 116 | 3,349 | 614 | 78 |

- All 44 shared cases matched across the two gates after accounting for
  additional gather-index fingerprints. The rebuilt gate had 41 mixed
  cases plus three each for FP32 and FP64. It checked 132 null-maximum
  words and 1,506 p-value words per arm. The largest absolute difference
  from the sampled mixed scalar oracle was **3.33 × 10⁻¹⁶**. That oracle
  uses a tolerance of 2 × 10⁻¹³. Comparisons between builds require
  exact words.
- Inputs cover 1 through 1,048,583 rows at selected sizes, arities 1, 2
  and 5, duplicate candidates, repeated MI slots beside Pearson and R²,
  constant targets, subnormals, nonfinite coordinates, overflow and
  neighboring representable values. Controls include 2 and 64 bins.
  The 16-state sequence moves the central mass to bins 47 and 49,
  tests one-row exceptions and restores the original target.
- Each observation compared eager execution to two graph requests and
  required the replay flag on the second. A successful graph launch can
  set that flag even on initial capture. Replacing the target invalidates
  the existing graph. The significance ABI reports no separate graph
  replay flag. The results test observable behavior without counting
  captures or proving which branches ran inside each draw.
- The guard recorded a concurrent process on the GPU at each gate
  boundary. This packet supplies correctness evidence only. It establishes
  no clean timings, speedup, device-memory safety proof, cross-platform
  equivalence or release qualification. Default execution and the other
  GPU backends require their own evidence.
