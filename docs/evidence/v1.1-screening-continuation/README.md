# One shuffle stream per generated screening plan

When the width exceeds the unary cap, generation shuffles all feature indices and retains a prefix. Selection then ranks unary candidates, takes at most the requested number, shuffles those indices and proposes higher-order interactions. Two shuffles have a single seeded reference order. Random draws rejected by CPython's bounded sampler advance the state just like accepted draws. Reseeding at selection or advancing by the number of swaps gives a different family.

Previously the planner could recreate the starting state for selection by replaying the full first shuffle without moving the indices. A generated pool and its selection now share a generator through a one-use borrow. Selection finishes while that generator is still live. There is no generator attached to the matrix, report, resident cache or Python object. Independent calls and draws start independently. Supplied pools still use the former reconstruction rule. The bounded cached schedule retains its own lifecycle.

## A decision that depends on this order

The installed test uses 64 rows of balanced Walsh features. Nonconstant columns have exact zero mean. The product of two codes is the column at their bitwise XOR, including the constant column for equal codes. The signed dot product divided by 64 is the correlation for nonconstant columns. The constant pair has score zero. The independent oracle therefore needs only Python's shuffle, integer bit counts, and exact comparisons to predict the order, scores and permutation maxima. It keeps Core's secondary index order and the GPU's stable screening order separate.

* At width 32,768, cap 32 and top 10, interaction 14 is feature 10861. For the recorded 31 draws, its adjusted p-value is 23/32 on Core and 22/32 on the GPUs. Restarting the stream gives 21/32. The decision boundary is 22/32, inclusive.
* The two schedule boundary controls use cap 16,380 and top 4 or 5. All pairs fit in both controls, so a null-only shuffle reset could be invisible. The additional control uses width 8,194, cap 8,193 and top 8,192, one word beyond the combined 64 KiB limit. Only the first 8,191 pairs incident to the shuffled leader and two further pairs fit.
* On both GPU paths, candidate 16,385 is pair (884, 7394), scoring 20/64. The two null maxima are 16/64 and 8/64. Resetting the stream gives 20/64 twice, changing the p-value from 1/3 to 1. Reusing stale selection state across draws gives 16/64 and 20/64, hence 2/3. Core's supplied-pool reference has leader (7159, 65) and maxima 20/64 and 12/64. FP32 stores p-values rounded to binary32.

## Mechanism

For a 32,768-wide pool, cap 32, top 10 and seed `2**130 + 5`, generation followed by selection needs one seed instead of two, 32,776 bounded draws instead of 65,543 and 45,509 MT words instead of 91,007. The first shuffle alone used 45,498 words for 32,767 swaps, with 12,731 rejected draws. These counts describe work in an extracted planner. They say nothing about elapsed latency, other seed lengths or the cost of scoring a candidate. A large share of real analyses use a cached or supplied schedule or pay most of their cost in scoring.

## Installed evidence

Two fresh Linux x86-64 development wheels produced the same 354 reports **per wheel** across four runs. Each arm checked 1,489,866 observed score entries and 2,352 adjusted p-values, counting repeated reports. These totals count candidate entries across calls, including repeated inputs. The runs do not represent that many distinct hypotheses.

| Hardware | Configuration | Reports per wheel |
| --- | --- | ---: |
| Ryzen AI 9 HX 370 | Core, one and two Rayon workers in separate runs | 138 |
| GeForce RTX 4060 Laptop GPU | CUDA sm_89, one host worker | 108 |
| Radeon 890M | ROCm gfx1150, one host worker | 108 |

The installed driver checks nine shapes × FP32, mixed and FP64. It calls eager and compiled analysis and adds requested graph replay on CUDA and ROCm. One control changes and restores a target, checking that replacement clears graph status and that each repeat reproduces the corresponding eager result. Graph status comes from the runtime. The driver checks native metric bytes, candidate IDs and combinations, ranks, active significance rows, permutation decisions, warnings, diagnostics and unmodified inputs. Backend memory readings are excluded from comparison. No physical Metal or cross-platform stack result is implied.

**A** uses `3cee39fc1296963c113774c8704e0c2b18bddf9d`. Only `docs/` and `tests/` differ from integration parent `f7bf04c928f1653bec55d1d010cdcbce1492af8a`. **B** uses `cef60087efee3b669c21c6e8d2897c52d3aba1fa`. The two device libraries were held fixed across wheels. The CUDA build came from A. The ROCm build came from `0210701a9ebd2cd4b6c673b84a2ea31855889e8e`, with unchanged ROCm and common sources. This comparison isolates a change to Rust planning. No new device kernel is needed.

[installed.json](installed.json) records each builder's source, tree, wheel and native extension identities, and each driver's library, environment and result digests. Equal result fields are stored once per run. [verify.py](verify.py) reconstructs the two original JSON output streams and verifies their separate hashes. The installed driver checks the wheel against the loaded Python and extension files and checks the executable mappings of the native libraries. The commit and tree come from the builder's checkout, outside the wheel. The wheels carried the repository's development version string. They are private test builds, distinct from the published Stable artifacts.

Additional checks on B passed 553 Rust tests with 12 ignored. The installed suite without configured accelerator libraries passed 292 and skipped 115. The focused significance, resident and ROCm suites with both libraries configured passed 172 and skipped 18. These selections overlap.

## Stack and copy cost

The first implementation put the 624-word generator into an optional value. Linked code still copied its storage on paths that never generated a pool. The next revision lent the generator to a single selection. The last isolates the alternative shuffle in its own function, avoiding a returned generator and a second reserved state in the caller.

| Commit | Private extension bytes | Local reservation in `prepare_screened_in_order` | 2,520-byte token copies |
| --- | ---: | ---: | ---: |
| A | 3,850,856 | 3,448 | 0 |
| `6729436ad3131429be1ec43bd317fe80540dab19` | 3,852,352 | 9,960 | 3 |
| `7e300f87be9aff0effc20e9c3efc00ac6284de55` | 3,851,280 | 7,080 | 0 |
| B | 3,849,912 | 5,400 | 0 |

These are static counts from linked Linux CPython 3.15 extensions. B trades 1,952 more local bytes during unary scoring for in-place continuation. Selection was previously a separate function reserving 2,520 bytes. B reserves 2,504 bytes in `shuffle_after_unary` only when reconstruction is needed. The seed constructor still copies its own 2,504-byte state. The entries omit register saves, return addresses, descendants and concurrent work. They establish neither peak stack nor latency. Retain the single shared path and reassess for different compilers or targets if stack pressure is observed.

## Reproduce

Run these checks at this revision from the repository root. The standalone probe extracts the pinned planner and generator, inserts three counters and compares every unary and selected ID to CPython. It measures both the unpaired and paired calls in the same instrumented source. Run with Rust 1.100.1 and CPython 3.11 or newer, using an executable temporary directory.

```sh
d=docs/evidence/v1.1-screening-continuation
python3 -IBS "$d/verify.py"
python3 -IBS "$d/replay.py" --root . | cmp "$d/result.csv" -
```

For a physical rerun, build each revision from its own clean tree using `maturin build --release --locked --offline --interpreter "$python"`, an independent Cargo target directory and no extra features. The original offline cache had Maturin 1.16.0, rustc 1.100.1 (LLVM 23.1.5), CPython 3.15.3, Polars 2.2.0 and NumPy 2.5.5. Install each resulting wheel in a separate environment. Keep the same [installed driver](installed.py) for both runs. Supply the source and tree from the corresponding builder and the wheel path, set the requested backend library explicitly, and run from outside the project. Example for CUDA with `driver` set to the absolute path of `installed.py` and `arm` set to `A` or `B`.

```sh
RAYON_NUM_THREADS=1 GAFIME_CUDA_V1_LIB="$cuda_library" \
  "$env/bin/python" -IB "$driver" record --source "$commit" --tree "$tree" \
  --wheel "$wheel" --backend cuda --graph > "$arm.json"
# After recording both arms for the same backend and host worker count
python3 -IBS "$driver" compare A.json B.json
```

Use `--backend rocm --graph` with `GAFIME_ROCM_V1_LIB` for AMD. Use `--backend core` without the graph option or device libraries and repeat with one and two Rayon workers. Keep outputs separate for each comparison. The independent oracle uses little-endian Linux and expects the exact single- and double-precision paths. To inspect the linked code use `nm -C` to find the planning and selection symbols, then `objdump -dC` on those ranges. Sum the prologue subtractions including stack probes and inspect both branches before counting calls or fixed-size copies. Addresses and hashes can change with build paths and compiler versions.
