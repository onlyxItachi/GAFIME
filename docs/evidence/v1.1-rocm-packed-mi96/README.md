# Exact packed histograms for ROCm mixed MI96

**Experimental, local opt-in only.** The measured Radeon 890M used less per-block shared memory for the joint histogram and reductions. The launch and score checks below cover physical gfx1150 wave32. There is no timing result, automatic policy, additional release target or qualification for other GPUs.

## Scope and resource results

The local CMake option `GAFIME_ROCM_LOCAL_PACKED_MI=ON` produces a separately named, separately marked library on Linux with a single gfx1150 target. The build needs the repository [helper](../../../tests/gpu/experiments/rocm_packed_mi96.hpp). Ordinary builds do not include it. A source-only staging tree without that helper refused an explicit opt-in. Other negative controls rejected a different architecture, recipe activation, raw macro value zero, manual recipe combination, wave64 and signed replay.

The physical device reported eight HIP multiprocessors, wave size 32, driver and runtime 71726434. The HIP kernels were built with ROCm 10.2, AMD clang 24.0.0git `bdc35841`, C++23, CMake Release and ordinary floating-point flags. Each block has 256 threads and scores one candidate.

| MI wave mask | Layout | LDS bytes | VGPRs | HIP blocks per multiprocessor | Code bytes, arity 1 / 2 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 (64) | dense | 47,896 | 52 | 2 | 7,924 / 8,116 |
| 1 (64) | packed | 20,256 | 35 | 6 | 10,760 / 11,016 |
| 3 (64 and 96) | dense | 39,960 | 52 | 3 | 9,704 / 9,896 |
| 3 (64 and 96) | packed | 20,448 | 51 | 6 | 11,132 / 11,384 |

The resource columns hold for both mixed arities. ELF metadata reported zero spills and private bytes for these entries. The occupancy column comes from `hipOccupancyMaxActiveBlocksPerMultiprocessor`. It estimates potential residency. It cannot establish concurrent execution, utilization or a speedup. Extra code, barriers, contention between two adjacent bins and the work to derive marginals and apply carries can offset the savings. One useful next comparison is to vary the number of candidates at fixed rows and skew, then the fraction of hot adjacent bins at fixed counts.

**Isolation mattered.** A prototype that moved the whole scorer behind an inline helper changed generated code in existing kernels. Extracting just the correction including its conditional changed 150 of the 256 recorded entries in a default-mode pilot. Keeping that guard at the caller, passing the original wave storage into the extrema helper and sharing the arithmetic separately preserved every existing function's bytes and reported resources. The final before/ordinary comparison also preserved the full device text section in each mask. The opt-in adds two entries, again with all 256 original bodies unchanged. The 19 defined dynamic exports agree across the six libraries. This comparison is specific to these builds and excludes host code equivalence.

## Selection and lifecycle

The typed launcher checks the matrix profile, ABI, device, wave size and row bound. Only mixed precision, arity 1 or 2, effective 96 bins and **1 through 33,554,431 rows** can take the packed route. Row limits are checked before narrowing. Other supported combinations use their ordinary dispatch. The row cutoff has compile-time controls for zero, one, the last admissible row and the first excluded row. The count fixture separately rejects zero, the limit and a population larger than 32 bits before allocation. We did not run a full resident matrix at the cutoff.

Eligibility from matrix construction is fixed for that matrix. The graph key retains effective bins and arity. New descriptors, target replacement and invalidation follow the existing lifecycle. This route shares feature arithmetic, the paired finite filter, storage-precision binning and the typed estimator with ordinary scoring. Mixed uses FP32 pointwise arithmetic including mean conversion, then FP64 for terms and the final statistic. Both passes exclude any pair with a nonfinite value. The same adaptive resolution is used for the entire candidate.

## How the representation works

Let `M = 65,536`. One unsigned 32-bit word stores the count of two adjacent Y bins in the same X row. Each retained sample adds either one or M atomically. Let E and O be the intended even and odd counts. The old value from the atomic identifies both the low-half carry and any full-word wrap. Both flags can be set by a single update.

* Total low carries `K = floor(E/M)`. Total wraps `L = floor((O + K)/M)`. The low half contributes to the high half even when the corresponding odd cell received no samples.
* With final halves u and v, `E = u + M K` and `O = v + M L − K`. A zero raw word can represent nonzero counts. Ignoring the subtraction in O can invent a cell.
* Deferred X and Y marginals begin with unsigned corrections. X adds `(M−1)K + M L`. The even and odd Y corrections are `M K` and `M L − K`. They can wrap modulo 2³² before raw halves are included. Every final mathematical count lies between zero and the admitted population, so the recovered residues are unique.

For N retained samples the sum of all carry and wrap flags is bounded by `floor((N + floor(N/M))/M)`, at most 512. No more than 511 distinct words can produce events because the first event at a word needs at least M samples. The event count can depend on arrival order when both flags coincide. The final counts cannot. One 16-bit token per event fits in 256 words. Each records a word index below 4,608 and two flags. After a barrier, lanes take their own tokens and clear their words. There are 288 groups of 16 words. Three ten-bit cumulative endpoints fit in one word. The 96 directory words and at most 128 words of grouped bytes fit in the same allocation. The grouped scan has a bounded worst case when all events hit one group.

The ledger occupies 20,228 bytes. The non-wave extrema path temporarily uses joint storage before clearing. After all count reads, the same space holds the upper reduction stages. Each lane still visits cells in strides of 256. Right children write disjoint slots for strides 128, 64 and 32. Wave zero then folds in strides 16 through 1. The order of FP64 additions is part of this test.

## A one-bit tie

Take 73,744 rows split into three consecutive groups of 33,520, 3,352 and 36,872. Use Y = (0, 0, 96), P = (0, 96, 2), Q = (0, 4, 96) with each triple expanded by group length. For a supplied-means pair control, multiply by ones with all means set to zero. This isolates the kernel from estimation of the means. Each occupied joint cell identifies Y, and both Y classes are equally frequent. Contributions a, b and c are the respective group frequencies times ln 2. The correction is 1/N and the divisor is ln 2.

P uses lanes (0, 160, 31) and Q uses (0, 128, 255). The dense tree and packed fold evaluate `(a+b)+c` for both. A wave-first reduction forms `(a+c)+b` for P. The [direct comparison](../../../tests/gpu/experiments/rocm_mi96/decisions.hip) linked each opt-in build's actual kernel object. Both arities and masks returned `3fefffd6f8e50687` for both features. The analytical host control raised P by one unit to `3fefffd6f8e50688`. This suffices to break an equality comparison. No p-value change is claimed for this fixture. Keep the wave-first ordering out of execution.

Direct calls also covered signed zeros, tiny inverse-overflow spans, pointwise overflow, infinities and NaNs, constant and missing data, a single retained row, nonzero offsets, poisoned neighboring slots and an extra block.

## Physical verification

* In the count-only fixture both arities ran nine inputs each, with 190,771,112 unit updates total. All 165,888 decoded cells, all marginal entries and all packed words matched independent host counts. The last legal population included 511 distinct event keys and 512 events. Grouped input orders at 131,071 rows needed either one token with two flags or two tokens. The test compares raw data before emitting only compact summaries.
* Each of the four resident ABI comparisons with the debugger used 16 direct/capture/replay trios, seven overwrite recoveries, 39 graph launches and 234 MI host stub hits. The two enabled runs each recorded 32 packed calls per eligible arity. Missing hints, hints 0 and 95, and explicit 96 agreed. The transcript checks both reuse and recapture. The [dispatch fixture](../../../tests/gpu/experiments/rocm_mi96/README.md#verify-dispatch) describes the duplicate metric slots and analytical controls.
* Each of the four HIP payloads in the same development-wheel environment covered 24 configurations, 14 candidates and two distinct targets per configuration. These give 672 independently reconstructed MI scores per arm. Each case also exercised compiled execution with and without graphs, target replacement, restoration, handle closure and retained reports. The captured installed outputs matched exactly after accounting for library identity. The largest absolute differences from the independent global count and log reference were 1.139 × 10⁻⁷ in FP32 and 2.221 × 10⁻¹⁶ in mixed and FP64, rounded upward. The FP32 and FP64 arms and lower effective bin counts are controls. Each arm included 12 permutation rows and six stability rows in mixed. These checks are bounded examples.

## Source and recovery

[Linked receipts](linked.json) include source and tree IDs, library and executable digests, static metadata, HIP attributes and the counter transcript. [Captured results](capture.json.xz) retain a single copy of the matched public reports and the filtered traces with no loader or private workstation paths. The verifier reconstructs each original installed stdout digest using its own library identifier. Rebuild exact source pins to reproduce the measurements. Toolchain and path differences can affect hashes.

* Measured HIP source [c6cb44caa6](https://github.com/onlyxItachi/GAFIME/commit/c6cb44caa636fb6f709c600e3670ff800742e8cf). Later evidence and diagnostics leave product code unchanged.
* Original dense baseline [7e300f87be](https://github.com/onlyxItachi/GAFIME/commit/7e300f87be9aff0effc20e9c3efc00ac6284de55), with the same ROCm and common files as the integration parent.
* Local wheel [cef60087ef](https://github.com/onlyxItachi/GAFIME/commit/cef60087efee3b669c21c6e8d2897c52d3aba1fa). Its Rust and Python sources match the measurement tree. The filename retains the repository's development version. It is an unpublished local build with Maturin 1.16.0, Rust 1.100.1, CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0.

From this revision, run the first check with Python 3.11+ and the second with NumPy 2.5.5 to regenerate the input hashes and histograms. Later changes to production files can invalidate `--sources`. The recorded scripts remain pinned independently.

```sh
d=docs/evidence/v1.1-rocm-packed-mi96
python3 -IBS "$d/verify.py" --sources
python3 -IB "$d/verify.py" --sources --counts
```

See the [hardware procedure](../../../tests/gpu/experiments/rocm_mi96/README.md) for the separate physical steps. Release policy, binary formats, ordinary backend defaults and the public numerical contracts are unchanged.
