# TG32 · Interleaving mixed MI96 target shuffles

This opt-in study changes the host producer in the
[TG31 private bank](cuda_mi_prefix.md). The question is whether one thread
can build a complete set of null targets faster by sharing an integer
division across independent draws. All four arms write the same pinned,
draw-major binary32 bank. They use one transfer, the same lean label and
paired histogram kernels, all competitors, inclusive maxT and the same
corrected p-value return.

| Arm | Draws in flight | Index rule |
| --- | --- | --- |
| `lean_swap` | 1 | TG31 scalar swap, unsigned remainder |
| `mod4` | Up to 4 | Interleaved swaps, unsigned remainder |
| `select2` | Up to 2 | One reciprocal per active prefix, unsigned correction |
| `select4` | Up to 4 | Same reciprocal and correction |

The reciprocal and lane expansion come from the
[binary-mask experiment](../../../docs/evidence/v1.1-cuda-mi-draws/host-correction/README.md).
With B = 2⁶⁴ and m = floor((B−1)/n), the high word of x·m is the
quotient or one less because 1 ≤ B−mn ≤ n and x < B. The full unsigned
remainder therefore needs at most one subtraction. Inspect the linked
non-audit `group` functions to see whether the compiler emits conditional
moves or jumps. The expression alone cannot predict that.

Each lane starts at its own absolute draw index with seed 201 and takes
one SplitMix word for each descending prefix n ≥ 2. Four-way tails use
two lanes and then one. Three draws exercise exactly 2+1 for both select
arms. Swaps read both words into locals before either write, preserving
object representations and allowing self-swaps. Only canonical empty
offsets are eligible. The bank has no extra row-sized scratch or stored
reciprocal table. More live draws can still increase cache pressure.

## Reproduce

For a host-only check, use C++20, a GNU-compatible compiler with unsigned
128-bit multiplication and the CUDA headers. From the repository root,
set `build` to a private output directory and `CUDA_HOME` to the toolkit.

```sh
p=tests/gpu/experiments
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -I "$CUDA_HOME/include" \
    "$p/cuda_mi_prefix_shuffle_test.cpp" -o "$build/shuffletest"
"$build/shuffletest"
```

For the GPU comparison, follow the [TG31 procedure](cuda_mi_prefix.md)
on the revision containing this study. Include `cuda_mi_draw_remainder.hpp`
alongside the tag and prefix files. Add `-DGAFIME_MI_PREFIX_SHUFFLE` to
the NVCC command. Run the ordinary check and Compute Sanitizer gate.
Audit clones compare each interleaved index and RNG state with the scalar
schedule. A separate test uses unique words, including signed zeros,
subnormals and NaN payloads. The non-audit methods must also match the
entire reference bank, uploaded data and score, maximum and correction
words. Eager and graph-requested ABI paths remain correctness controls.

For the original TG31 hardware and DSO, run the following gate comparison.
For each block k, collect eight workers in TG31 visiting order as
`bench-k-PANEL.jsonl` in one fresh directory and append `--block k DIR`.

```sh
python3 -IB "$p/cuda_mi_prefix_shuffle.py" "$build/check.jsonl"
```

The checker requires the historical gate bytes after removing only the
study identifier. It verifies worker identity, within-worker order and
positive nested clocks. Separate launch records must establish physical
process order, disassembly, binary provenance and resource conditions.

Each worker warms all four arms, then runs two four-row Williams squares
with opposite traversal. Use paired ratios of worker medians within each
panel. The request includes the shuffle, upload, scoring, reduction,
synchronous readback and p-value construction. The nested shuffle clock
includes the initial copies. Compiler barriers precede both stop clocks.
Exclude allocation, observed scores, validation copies and Python work.
This is a warm fixed-family experiment. It does not time public discovery
or qualify an alternative production schedule.
