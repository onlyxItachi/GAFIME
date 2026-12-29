# MI96 joint histogram address controls

This source-only experiment changes the word used for each joint count
in fixed 96-bin mixed precision. Column labels, logical bins, finite
pairs, histogram size and the floating-point reduction order stay fixed.
For logical cell `i = 96*x + y`, the layouts use `i`, `i ^ (x & 31)`
and `i ^ m(x & 31)`. Rows start on a 32-word boundary. A mask below
32 cannot escape its segment. The same mask at write and read time
therefore restores the original count. Zeroing still touches every word.

The default projects under `src` do not enable the experiment.
For the host checks, use a fresh build directory from the repository root.

```bash
study=tests/gpu/experiments/mi96_joint
cmake -S "$study" -B build/layout-host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/layout-host
ctest --test-dir build/layout-host --no-tests=error --output-on-failure
```

For a local payload, use the native toolchain settings and a separate
directory for each combination. Set `-DDEVICE=cuda` or `-DDEVICE=rocm`
and `-DLAYOUT=linear`, `-DLAYOUT=xor` or `-DLAYOUT=mix`. Build
`gafime_cuda_v1` or `gafime_rocm_v1` in addition to the host test.
Record the exact device architecture, build flags, payload hash and
loaded path. Only that payload under `payload/` receives the private
layout setting. Do not package these builds or infer the setting from
the library name or an independently compiled timing helper.

`mi96_joint_layout_test.cpp` checks all 9,216 logical cells per layout.
Each mapping permutes words within a 32-word segment. It is its own inverse.
The test scatters integer counts and compares each original thread's ordered
sequence of nonempty cells and counts on a dense table, columns {0,48,95}
and columns {0,1,32,48,64,95}. The last table interleaves three columns
in residue zero. Only the physical joint address changes. Bin indices,
stream ownership and traversal use the logical cell throughout.

## Predicted address patterns

For 32 consecutive lanes, assign word address `p` to bank `p % 32`.
Let `l` be the lane and `m(l) = ((l << 1) & 31) ^ ((l >> 4) * 5)`.
Each entry gives **banks touched / most distinct words in one bank /
most updates to one word** for one joint scatter.

| X bin | Y bin | Linear | Xor | Mix |
|---|---|---|---|---|
| l | constant | 1/32/1 | 32/1/1 | 32/1/1 |
| l | l | 32/1/1 | 1/32/1 | 32/1/1 |
| l | m(l) | 32/1/1 | 32/1/1 | 1/32/1 |
| constant | constant | 1/1/32 | 1/1/32 | 1/1/32 |
| constant | l | 32/1/1 | 32/1/1 | 32/1/1 |

The row pitch 96 contributes zero to the low five bits. Both `m(l)` and
`l ^ m(l)` visit every bank exactly once. Choosing Y equal to the row's
mask therefore concentrates all distinct X words in one bank for that
layout. Updating one word 32 times remains a separate control.

## Device fixtures

Use mixed unary MI96 with 256 threads. Generate 131,072 or 1,048,576 rows
in groups of 32. For row `r`, use `l = r % 32` and `g = r / 32` with
integer division. Use the table values directly as exact finite floats.
For each constant axis use zero in even groups and 95 in odd groups.
Append one pair `(96,96)` so both minima are zero, both maxima are 96,
and both scales are exactly one. All ordinary values keep their own bin
numbers. The extra pair maps to (95,95). Exclude the partial final group
from the address predictions.

This model counts addresses only. Hardware wave width, atomic scheduling,
other histogram accesses and memory traffic can change elapsed time.
Compare layouts at a fixed walk policy with dense and skewed controls.
Check raw scores, full-family maxima and inclusive hits separately on
each backend before interpreting any device timings.
