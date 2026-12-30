# Does the Clang helper explain the four-lane crossover?

**The short-panel gap largely closed.** Spelling out the four lane calls
removed a helper call from Clang's inner loop and reduced elapsed time
for four draws on two CPU placements. At 8,197 rows, this brought four
lanes close to the original two-lane implementation. Neither placement
showed a consistent four-lane lead over two. At 131,083 rows the two-lane
implementation won every head-to-head comparison against the direct loop.

This is an experimental **host producer** for the MI tag shuffle.
The clocks include dispatch, initial copies, seeding and the complete
construction of four independent draws. They exclude reference checks,
host-to-device copies, scoring and all GPU work. No production dispatch
decision follows from these numbers.

## Matched results

AMD Ryzen AI 9 HX 370, one process at a time. Values are medians in µs
per four draws. Each ratio is the median of eight within-process time
ratios. Above 1 favors direct four. The two-lane arm runs twice. All
arms use the same exact unsigned remainders and draw positions.

| Rows | Compiler | Logical CPU | Original four | Direct four | Original two | Four / direct | Two / direct |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,197 | Clang 22 | 2 | 46.953 | 40.345 | 40.438 | 1.1680 | 1.0063 |
| 8,197 | Clang 22 | 6 | 73.135 | 63.435 | 62.885 | 1.1531 | 0.9922 |
| 8,197 | GCC 15 | 2 | 39.797 | 39.795 | 42.470 | 1.0000 | 1.0664 |
| 8,197 | GCC 15 | 6 | 62.195 | 62.167 | 66.368 | 1.0004 | 1.0664 |
| 131,083 | Clang 22 | 2 | 962.935 | 884.180 | 729.418 | 1.0890 | 0.8266 |
| 131,083 | Clang 22 | 6 | 1,490.535 | 1,364.400 | 1,130.855 | 1.0947 | 0.8262 |
| 131,083 | GCC 15 | 2 | 807.457 | 807.237 | 749.173 | 0.9985 | 0.9263 |
| 131,083 | GCC 15 | 6 | 1,266.277 | 1,262.855 | 1,172.145 | 1.0012 | 0.9316 |

Both original labels use the same function pointer. They test sensitivity
to ordering and measurement noise. With Clang, direct four beat both
labels in all eight workers on both clocks and placements in the primary
short panel. Against the original two it won only 5/8 and 2/8 on the
wall clock. GCC already inlined the original four-lane work. Rewriting
the loop made little difference there, although either four-lane version
performed well on the short panel.

## What changed in the linked loops

Clang's original descending loop calls a nested index-sequence helper
once per bound. The direct version passes the same four constant indices
to the same lane body. The static census, including the helper, changes
from 155 to 125 instructions and 64 to 24 explicit memory operands.
GCC has 109 instructions and 18 such operands in each four-lane loop.
Each four-lane path retains one divide, four unsigned multiplies, twelve
signed multiply instructions and four conditional moves per bound.
These are counts in linked machine code. They cannot measure cache
traffic, retired instructions or cycles attributable to call overhead.
Code placement and register allocation can change at the same time.

The [earlier lane study](../v1.1-mi-shuffle-lanes/README.md) varied the
number of active buffers at fixed arithmetic width. Its [counter follow-up](../v1.1-mi-shuffle-counters/README.md)
found higher L2 miss counts for the larger active set on the tall panel.
The surviving tall-panel gap here is consistent with that result. This
study collected no hardware counters.

## Evidence and limits

- [Protocol](raw/protocol.md), [measured source and invocation](../../../tests/gpu/experiments/host_mi_shuffle_direct.md),
  [all 96 comparisons](raw/results.csv) and [offline replay](REPLAY.md).
- 32 of 34 worker attempts were admitted. Two failed the predeclared
  sibling activity condition. Each was replaced in its original cell
  before looking at its clock values. Their original streams are retained.
- A worker contributes 16 measured calls per arm per size. The two
  clocks share calls and the two sizes share a process. Treat workers
  as the replication units. The machine was shared, CPU occupancy was
  sampled, and clock frequency was free to vary.
- Replaying the packet reproduces the comparison CSV byte for byte,
  checks both linked disassemblies and rejects 47 altered records. The
  [replay guide](REPLAY.md) explains the inherited wrapper label and
  the separate GCC calibration body.
