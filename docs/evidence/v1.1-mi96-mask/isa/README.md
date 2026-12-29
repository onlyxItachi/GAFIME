# Static kernel comparison on the six tested binaries

The occupancy mask adds three CUDA vote instructions to the inspected
mixed 96-bin function. The compiler reduced the register count from
47 to 42, while the number of decoded instruction lines grew from
1,552 to 1,648. On gfx1150 there were still 52 vector registers per
thread, including the five-input case. These static listings include
alternate paths. They cannot measure executed instructions, hardware
occupancy, memory stalls or latency.

| Target and template | Default | Fixed fold | Residue mask |
| --- | ---: | ---: | ---: |
| sm_89, runtime arity | 1,552 | 1,584 | 1,648 |
| gfx1150, arity 1 | 1,418 | 1,472 | 1,537 |
| gfx1150, arity 2 | 1,454 | 1,508 | 1,574 |
| gfx1150, arity 3 | 1,490 | 1,560 | 1,610 |
| gfx1150, arity 4 | 1,544 | 1,598 | 1,664 |
| gfx1150, arity 5 | 1,567 | 1,621 | 1,687 |

The table counts static instruction lines according to each disassembler.
Compare columns within a row. The target ISAs and code layouts differ.
For the mixed 96-bin functions, CUDA reported 37,940 bytes shared
with zero stack and local bytes. The HIP image reported wave32,
47,896 fixed LDS bytes, zero private bytes and zero vector and scalar
spills. Scalar registers for arities 1–3 rose from 31 to 32. Arities
4 and 5 stayed at 38 and 46 respectively.

## Replay

Run `python3 -IB verify.py` and `python3 -IB checks.py` here. The reader binds
the [capture](isa.json.gz) to the six CMake build manifests and DSO hashes
in the [numerical record](../mask96g1.json.gz), including the extracted
gfx1150 images. The [original extractor](capture.py.txt) hashed CUDA
function disassembly text and AMD encoded instruction words. Among nine
CUDA and thirty HIP functions per build, these fingerprints changed only
for mixed 96-bin functions across the three configurations on each device.
The scope is the listed MI specializations. Other code, other builds and
separately compiled direct-test helpers are outside this comparison.

For an independent extraction, complete the [six-build reproduction](../REPRODUCE.md)
and retain its `work` directory. Put the matching `cuobjdump` on `PATH`,
export `ROCM_PATH` and run `python3 -IB fresh.py "$work"` from this directory.
It copies the six DSOs into private temporary storage, extracts the HIP
images twice to check consistency, and runs the archived parser. Compare
`$work/fresh-isa.json` with the uncompressed original by arm, symbol,
resource and opcode counts. The extractor assumes these targets, symbol
names, disassembler formats and template shapes. A fresh run needs its
own compiler, source and device records. The fresh wrapper labels the
six positions by experiment and leaves source identities unset.
