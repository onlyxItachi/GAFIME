# Linked bootstrap draw loops

This audit reads the installed Linux x86-64 CPython 3.15 extension without
loading it. These two local release-mode builds used Rust 1.100.1, LLVM
23.1.5 and Maturin 1.16.0. A and B identify source revisions.

| Arm | Commit | Wheel SHA-256 from the build receipt |
| --- | --- | --- |
| A | `cef60087efee3b669c21c6e8d2897c52d3aba1fa` | `74e769140ee528f603bfe5e5b618c16e3708324564330cebc297697866ca88b6` |
| B | `56998d4822563cb624663863cabf97be9c72c5b3` | `3b994dcde17688535630df5d808c035f98e821ebf893175c93e12b8290468845` |

[loops.json](loops.json) gives the SHA-256 of each actual extension and
the addresses of the four draw loops' enclosing symbols. `pair32` is the
shared fp32 and mixed gather. `order64` is the mixed and fp64 shared
ordered Spearman reducer. Each has two recorded direct caller links from
Rayon. The other two routines are inlined in the respective Rayon workers.
The audit follows the typed `SelectedCombos` workers.

| Path | Enclosing bytes A → B | A span bytes (instructions) | B overwrite or ordered | B push |
| --- | ---: | ---: | ---: | ---: |
| pair32 | 646 → 1,009 | 113 (31) | 120 (31) | 159 (39) |
| pair64 | 4,267 → 4,749 | 226 (43) | 157 (34) | 253 (51) |
| order32 | 6,218 → 6,186 | 591 (119) | 610 (124) | — |
| order64 | 1,812 → 1,816 | 526 (125) | 542 (129) | — |

All four A draws contain unsigned integer division. B uses one setup
division outside the row loops followed by a high-word product, `imul`
and conditional-move correction at each draw site. The setup remains
within repeat scope. In B, the pair64 return from score processing at
`0x2109ce` branches to `0x210610`, preceding `div` at `0x2106d4`.
The order32 repeat branch at `0x21f9dc` targets `0x21f329`, preceding
`div` at `0x21f4f3`. The two shared callees contain their own setup.
Both B overwrite loops and both ordered loops read the multiplier from
a stack-relative operand. The pair32 push loop uses a register.

A has two conditional edges to vector growth in each paired loop and
zero emitted source bounds branches there. The B overwrite path needs
matching lengths, has no vector growth edge and has one source bounds
branch. The B push path retains both growth edges and gains one source
bounds branch. The separate fallible paired allocation checks precede
the push loop. Ordered spans in both arms retain two label bounds checks,
two count-index checks, two explicit capacity guards and two push guards.
No allocation frequency or branch prediction is inferred from these sites.

Spans are contiguous intervals from the target of the loop-closing
conditional branch through that branch. The ordered case includes its
earlier missing-row backedge. Growth and panic blocks may fall inside
or outside an interval. A push check can itself be the backedge.
These are static counts, including any intervening slow blocks. The
four complete enclosing symbols grew by 817 bytes together. Two include
unrelated worker code. No latency, retired instruction or wheel-size
claim follows.

## Replay

Use Python 3.11+ and GNU nm and objdump (2.46 here). Supply the two
unstripped extension files in A, B order.

```sh
python3 -IBS audit.py "$A" "$B" | cmp - loops.json
objdump -d -C --start-address=0x200fd0 --stop-address=0x201048 "$B"
```

The example decodes B pair32 overwrite. For any path add its half-open
`span` offsets to the enclosing `address`. Instruction locations within
each body are relative to that same address. Direct caller sites in
`calls` are absolute ELF virtual addresses before relocation.

The script checks symbol and call relationships, the SplitMix shift
sequence, division and multiply sites, and the expected conditional
branches. `bounds` follows short exits to `panic_bounds_check`. `push`
tracks exits or fallthrough to `grow_one`. `reserve` locates compares
that skip `finish_grow` inside the ordered loop. These recognizers are
specific to the inspected layouts. Different builds can require manual
disassembly and a new record. A shape mismatch alone cannot establish
a runtime defect.
