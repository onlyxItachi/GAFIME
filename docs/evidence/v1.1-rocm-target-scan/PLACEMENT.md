# Host function placement changes upload latency

The [first study](README.md) left the FP32 upload regression
unexplained. In a second crossover we relinked **the same two HM3
object files** four ways, varying the location of the FP32 host
packer inside a fixed section. The slow case followed placement on
this Ryzen AI 9 HX 370 with a Radeon 890M. No production linker
change follows from this result.

## What moved

Only A and E retain their [original meanings](README.md). F now
denotes a relink. The padding is split before and after the 2,679-byte
function. The finite row loop begins at function offset `0x910`.

| Arm | Library | Leading / trailing bytes | FP32 loop | Loop mod 64 | FP32 upload µs | FP64 upload µs |
|---|---|---:|---:|---:|---:|---:|
| A | Base | — | `0x287980` | 0 | 136.95 | 148.21 |
| B | HM3 relink | 0 / 48 | `0x263bd0` | 16 | 168.87 | 179.29 |
| C | HM3 relink | 16 / 32 | `0x263be0` | 32 | 137.02 | 179.29 |
| D | HM3 relink | 32 / 16 | `0x263bf0` | 48 | 137.00 | 178.81 |
| E | HM3 | — | `0x288f10` | 16 | 168.56 | 147.81 |
| F | HM3 relink | 48 / 0 | `0x263c00` | 0 | 136.77 | 179.13 |

For FP32 full upload B/F was 1.234, range 1.193–1.390 across
12 blocks. F was faster in all 12. B/C and B/D were 1.232 and
1.231. Median retired instructions per call rounded to 3,925,278
in all four relinks. B used 866,239 cycles and F 701,855 in
separate counter runs. Median B/F for dense FP32 target update was
1.003. This path bypasses feature packing.

**FP64 cost.** The intervention that created the new section also
moved other code relative to the original HM3 build. Every relink
took longer for full FP64 upload. The original E took 147.81 µs and
the four relinks 178.81–179.29. All five retired about 4.45 million
instructions per call. Only comparisons *between the four relinks*
isolate the intended FP32 placement change.

The separate 78-byte FP64 finite loop was identical in all six
libraries but moved from address modulo 64 of 32 in A and E to 0
in the relinks. In both slow configurations the `pand` instruction
that masks off the sign starts on a 64-byte boundary, 48 bytes into
the FP32 loop and 64 into the FP64 loop. This observation suggests
a more targeted follow-up. The experiment changed the entire FP32
function's position, and did not independently sweep the FP64
function. It cannot identify a particular instruction, cache,
branch predictor, decoder or memory mechanism. No universal
alignment or padding rule is established.

[All timings, paired ratios and PMU values](LAYOUT.md) use the same
two-column API boundaries and aggregation as the first study.
The second study used seeds 301–312. Never pair old and new blocks.

## Binary and sequence controls

- Source `7f7c178c25e5236e092402dedf4e8697669f9d46`, tree
  `90ff5d6b9670750d8942350ebd291631569c7526`. The build used
  the same source tar and compile options as E. The separate
  default rebuild was a layout check only. Its library hash differs
  from E's. E still used the original library bytes.
- The recorded builder checked both object hashes after each link.
  We independently read the four retained files. Their 61-byte
  FP32 loops had SHA-256
  `984b3116a81b9d20eaf4d5336b43eff73bbe58068560efae3f4700cc08923f0f`.
  Export names and function sizes matched. The 201,796-byte `.text`
  sections started at `0x263d70` and differed at only `0x27e1fc`,
  part of the displacement of the jump to the moved packer.
  The four packer functions match after masking 32 RIP-relative
  data displacements and nine direct-call displacements. Every
  corresponding target address is unchanged. No masked field
  overlaps the loop. These statements concern those code regions,
  without assuming identical entire ELF files.
- The same physical probe ran the correctness gate in A, E, B, C,
  D, F order. All 1,152 result rows matched the original study.
  A new run of the 12 counterbalanced six-arm sequences produced
  35,136 timed calls and 576 separate counter groups. The original
  clocks, event triples, sensor samples, guard phases and SHA-256
  identities are in `placement.json.xz`. The 12 timing receipts and
  new gate regenerate their original digests. Its gate SHA-256 is
  `73b9c4da013865d913529ba5e2f92ccb7d0827e4d4d172b943e43af38bb744a5`.
  The source build record contains normalized paths and its original
  digest. The controls remain subject to shared-machine variation.

## Inspect or reproduce

```bash
python3 -IB placement.py
python3 -IB placement.py --table
xz -dc placement.json.xz | python3 -m json.tool
```

The default replay checks the recorded layout, normalized hashes,
displacement arithmetic, gate, ordering, original receipts and
generated table. `python3 -IB placement.py --elf-dir "$directory"`
also checks original library bytes if retained in `0`, `16`,
`32` and `48` subdirectories. It never loads a library. The packet
contains no binaries. A fresh build needs a new identity and cannot
substitute for a retained file.

For a fresh physical comparison use the [source recipe](REPRODUCE.md)
for A, E and the common probe. Preserve the original E library.
Build E once more in a separate scratch directory and obtain the
final link command from `ninja -t commands gafime_rocm_v1` there.
Keep the HIP object files fixed. For each leading byte count use
the exact `build.variants[count].script` text from the placement
archive as a linker script, add `-Wl,-T,/path/to/layout.ld` to the
compiler driver's link command and preserve the result separately.
`build.link` records the original driver arguments with variable
paths. The archive's `programs` field preserves the builder,
measurement script and shell wrapper as inert source.

Verify the measured loop residues and addresses, symbol sizes,
object hashes, exports, instruction bytes and numerical gates on
the fresh outputs. Abort the comparison if they disagree with the
intended treatment. Use new per-arm library directories for B, C,
D **and F**. Remove the first study's `F → A` alias. Run the common
gate with 301, then the recorded six-arm order with `301+i` and the
same timing and PMU protocol under equivalent resource controls.
