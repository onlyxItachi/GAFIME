# MI96 joint histogram layouts

**All three layouts returned the same 387 replies within each backend.**
The 29 December 2026 device run covered 94 cases per build on the
GeForce RTX 4060 Laptop GPU and Radeon 890M. The three CUDA outputs
were byte-identical to one another, as were the three HIP outputs.
Each also matched the corresponding earlier default result, field by
field. The compiled mixed 96-bin functions changed on both devices.

This is a correctness and code generation study. It contains no latency
samples or hardware counter measurements. It gives no basis to choose
a faster layout, enable a default or qualify an installed distribution.

[Reproduction guide](REPRODUCE.md) · [Build records](builds.json) ·
[Static records](isa.json.gz) · [CUDA replies](cuda.jsonl.gz) ·
[HIP replies](rocm.jsonl.gz) · [Identity manifest](manifest.json)

## What the variants change

At revision `df27d2f96643a12623245e03d4f31725e0f011ac` (JL1), the
standalone project in `tests/gpu/experiments/mi96_joint` changes the
storage address of a joint count. With logical index `i = 96*x + y`
and `u = x & 31`, the three addresses are

| Layout | Device definition | Physical word |
|---|---|---|
| Linear | Absent | `i` |
| XOR | `GAFIME_LOCAL_MI96_LAYOUT=1` | `i ^ u` |
| Mix | `GAFIME_LOCAL_MI96_LAYOUT=2` | `i ^ (((u << 1) & 31) ^ ((u >> 4) * 5))` |

Every row starts on a 32-word boundary. Each mask is below 32, so
the address stays in the same segment, with the same X bin. XOR with
the same mask twice restores the original index. Both the atomic update
and subsequent lookup apply that address map. The logical index still
determines thread ownership, traversal order and reduction inputs.

The [reader](replay.py) checks bijectivity, segment membership and
inversion across all 9,216 cells per layout. The six build logs also
recorded a passing `gafime_mi96_layout` host CTest. Its source checks
the physical permutation, ordered occupied streams and a model of
32 banks. Address patterns in that model cannot establish device
conflict rates.

The change targets fixed 96 bins with FP32 storage, binary64 sums and
binary64 results. Each build uses the ordinary walk. CUDA fold and
mask are both OFF, and `GAFIME_ROCM_LOCAL_MI96=off`. The [adjacent
mask study](../v1.1-mi96-mask/README.md) supplies the previously checked
client, schedules and baseline results. JL1 did not enable those
experimental walks.

## Which binaries and functions changed?

The [static capture](logs/j30isa.txt) and [device run](logs/jl30a.txt)
identify the same six library and build-record pairs. The following
are prefixes of the original SHA-256 digests. The complete identities
are in the [build records](builds.json) and [output index](logs/live-sums.txt).

| Target | Layout | Library | Build record | Client output |
|---|---|---|---|---|
| SM89 | Linear | `8e74c738fc5d` | `5c4ff8d3edaf` | `c488d0552efb` |
| SM89 | XOR | `972351c9390d` | `c9c6b2ff5a3c` | `c488d0552efb` |
| SM89 | Mix | `bb29a529a259` | `99e346329e74` | `c488d0552efb` |
| gfx1150 | Linear | `c4e5698c769b` | `595ddc7ae742` | `4709a7b40078` |
| gfx1150 | XOR | `0fd9fda9f0c3` | `a54f2458409d` | `4709a7b40078` |
| gfx1150 | Mix | `0ea85be407e3` | `6cd25497b198` | `4709a7b40078` |

For every pair of layouts the disassembly fingerprint changed for one
of nine selected CUDA functions and five of 30 selected HIP functions.
All six were mixed 96-bin specializations. The table gives decoded
instruction counts and fingerprint prefixes. Compare within each row.

| Target and arity | Linear | XOR | Mix |
|---|---:|---:|---:|
| SM89, runtime | 1,552 · `6916e8017a40` | 1,560 · `059cd2c6fe8d` | 1,528 · `018090ab6e2b` |
| gfx1150, 1 | 1,418 · `a67736d2f6d2` | 1,417 · `bc9ee2e13968` | 1,429 · `26519dd2c935` |
| gfx1150, 2 | 1,454 · `569ad8fdab0e` | 1,454 · `d60e7af289c7` | 1,466 · `858cd0eb6979` |
| gfx1150, 3 | 1,490 · `f49edfa4c557` | 1,505 · `b772e22ef4c0` | 1,501 · `62df6d9a6ef7` |
| gfx1150, 4 | 1,544 · `a48ef39bbff9` | 1,544 · `90a046ca3cfe` | 1,556 · `419b84496d0f` |
| gfx1150, 5 | 1,567 · `797a1486e3fe` | 1,568 · `764437762a41` | 1,580 · `3f9292009b25` |

At HIP arities 2 and 4 the XOR counts equal the linear counts despite
different instruction words. All listed CUDA functions in the table
report 47 registers, 37,940 shared bytes, zero stack and zero local
bytes. The HIP rows report wave32, 47,896 fixed LDS bytes, 52 vector
registers, zero vector and scalar spills and zero private bytes. Scalar
register counts for arities 1 to 5 are 31, 31, 31, 38 and 46.

The linear libraries have different whole-file hashes from the prior
OFF libraries at `cd075088090adb7d467c542f627e9ce7759ac608`. With
the same disassembler hashes, all 39 inspected linear function records
match the [earlier OFF records](../v1.1-mi96-mask/isa/README.md).
The comparison covers only the selected MI templates and includes
alternative paths in each static listing. It cannot identify which
instructions executed, dispatch frequencies or changes elsewhere in
the libraries.

## What the device run checked

Each of six fresh processes loaded a public ABI 1.1 library and ran
the same deterministic command stream. Of 94 initial cases, 84 used
mixed precision with 96 bins, two used mixed precision with 64 bins,
four used FP32 and four used FP64. The stream includes 80 further
target or bin changes. Case counts alone do not establish how often
any specialization ran.

Per layout and device the replies contain 174 score snapshots with
3,539 observed score words, 802 sampled mixed scalar checks and
52 rejection replies. Observation calls checked eager and graph
replay flags and exact words. A long-double scalar diagnostic used a
2 × 10⁻¹³ absolute limit. The largest recorded discrepancies were
3.33 × 10⁻¹⁶ on CUDA and 1.11 × 10⁻¹⁶ on HIP. Only that diagnostic
allows a tolerance.

The 52 three-draw commands and 14 longer exchanges cover 132 schedules
and 396 prefixes. They retain 2,846 separately observed draw words.
The 366 three-draw maxima and 2,268 corresponding p-value words are
client calculations checked against the ABI. The 168 long-exchange
p-value words came directly from eager and graph-requested ABI calls.
A graph request alone cannot establish graph use during significance
testing.

For example, in the 300-row X-major control, the exchanged score was
two binary64 steps lower on CUDA and tied on HIP. All three layouts
preserved the inclusive 20-draw answer of **1/21 on CUDA and 1 on HIP**.
These repeated permutations are engineered arithmetic checks. They
support no statistical inference about association.
