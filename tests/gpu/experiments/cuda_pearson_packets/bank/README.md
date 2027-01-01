# CUDA null targets in native Pearson order

Isolated, untimed, finite unary Pearson experiment at GAFIME
`3fa430e4574f223c90c76cd2130e3f2a8de59937`. Its question is whether a
block can reuse each centered feature across 2 or 4 shuffled targets while
preserving every native mixed and FP64 score word and maxT decision. Only
the mixed profile rounds storage to float. Both accumulate and return double.

## Boundary

* Include the production `src/cuda/precision_kernels.cu` once in a standalone
  translation unit. The scalar control recompiles the actual CUDA dispatch
  table. This bypasses the installed library and ABI launcher.
* Use the listed fixtures with finite inputs **and finite moments** in
  one unscaled unary family, one Pearson metric,
  fixed selected rows and implicit bijections. See the launcher in
  `src/cuda/precision_launcher.cu` at lines 953–965, 1678–1710 and 1922–1975.
  Seed 201 and the v2 helper in `src/common/gpu_abi_impl.hpp` shuffle fresh
  copies of the original storage bytes. Every arm uses the same staged bank
  and the same original target moments. Repeated-index gathers can change
  eligibility and moments and are excluded. There is no graph, mutation,
  restoration, selection search, fallback, timing or production change.
* Native feature and target moments, the observed scores and each scalar
  null use the original kernels (lines 275–406 and 486–532). For K=1,2,4
  one grid has w columns by ceil(d/K) groups. A lane visits t, t+256, …
  in row order. Each draw gets its own double FMA chain and 128→1 halving
  tree with the original double finalizer. Inactive tail draws never load
  or store. K=1 controls for the combined launch and specialized output.
* All arms use the native absolute maximum over *all* w descriptors and
  inclusive exceedance kernel on r reports per draw (lines 1449–1500).
  The host replays native T256 rounding, including explicit FMA, cached
  moments, constant axes and clamping. It checks the scalar words, then
  checks every candidate against scalar, every maximum and cumulative
  count against a host scan, and every native plus-one p-value against
  (hits+1)/(draws+1). Exact bits include signed zeros. NaN poison guards
  flank each null output row. Inputs, moments and observations are checked
  again after the four arms. These controls test the specified cases only.

## Build and replay

Use the guarded Linux workstation workflow. Set absolute `CUDA_HOME` and a
fresh absolute `out` directory outside the checkout. Set `KIT` to the
absolute path of this directory's parent and `REPO` to your checkout. Record the actual host
compiler, toolkit, driver and visible GPU mapping. Compile only this source
with the intended SM and strict host arithmetic. For sm_89 in Bash,

```bash
set -euo pipefail
umask 077
ulimit -c 0
kit="${KIT:?}/bank"
cc="${CUDA_HOME:?}/bin/nvcc"
mkdir -m 700 "${out:?}"
git --no-replace-objects -C "${REPO:?}" archive 3fa430e4574f223c90c76cd2130e3f2a8de59937 \
  -- src/common src/cuda | tar xf - -C "$out"
cd "$out"
export TMPDIR="$out"
sha256sum "$cc" "$kit"/{pearson98.cu,control.hpp} \
  src/cuda/{precision_kernels.cu,precision_kernels.cuh,cuda_api.hpp,kernels.cuh,precision_launcher.cu} \
  src/common/{covariance_policy.hpp,gpu_abi_impl.hpp,gafime_gpu_abi.hpp} > "$out/pins"
"$cc" --version > "$out/compiler"
"$cc" --threads 1 -std=c++20 -O3 -DNDEBUG --ftz=false --fmad=true \
  --prec-div=true --prec-sqrt=true --split-compile 1 -I src/common -I src/cuda \
  -arch=sm_89 -Xptxas=-v -Werror=all-warnings \
  -Xcompiler=-Wall,-Wextra,-Werror,-ffp-contract=off \
  "$kit/pearson98.cu" -o "$out/pearson98" > "$out/build" 2>&1
sha256sum -c "$out/pins"
sha256sum "$out/pearson98" > "$out/executable.sha256"
```

Run each mode as a separate guarded process using visible ordinal zero.
Require exit 0, complete rows, and terminal PASS for each selected mode.
`all` combines both in one process if desired.

```bash
"$out/pearson98" check > "$out/check.csv" 2> "$out/check.err"
"$out/pearson98" bank  > "$out/bank.csv"  2> "$out/bank.err"
```

* `check` has 13 cases per profile. Seven hot cases pin original-target
  observations and hits from `docs/evidence/v1.1-pearson-ties/main-cuda.json`.
  In particular, n=15 draw 6 falls one representable step below observed
  with the cached norm. At n=9 the unreported second column supplies the
  sole hit. Draw 1 separates adjacent signed scores. Two n=4 cases exercise
  a rounded tie and a nearby strict miss. Constant, single and ragged
  controls also cover short draws and nonzero descriptor offsets. The
  padding tests kernel indexing only. It is outside the public ABI.
* `bank` has 3 cases per profile. Long narrow 65539×1×1 offers no reuse.
  65539×32×15 has a ragged tail and 4099×64×16 fills every group. The
  wider inputs include a constant, a sign pair, a noisy response and a
  rotation of descriptor order. Sizes are n rows × w columns × d draws.
* `case` records profile, fixture, n, w, d, r, bank bytes and guarded score
  bytes. `observed` and scalar `draw` report raw double words in descriptor
  order, with zero-based draw ID and maximum preceding the null scores.
  `prefix` records inclusive counts. `hot` compares ideal alignment count
  with native hits. `arm` records K (0 for scalar), null score launches,
  null score blocks and corrected p-value words in report order.

## Costs and limits

Only null scoring changes from d launches to one. Each arm retains 2d
max/count kernel launches and d audit copies. Feature loads may fall from
nwd to nw·ceil(d/K) at source level. Target reads and FMA work still scale
as nwd. Shared reductions use 2048K bytes per block. More live accumulators,
fewer blocks and inactive tail reductions can outweigh reuse. No measured
speedup follows from these counts.

For s=4 or 8 bytes, each arm shares an extra nds-byte bank on **both** host
and device, beyond the original target. The largest bank uses 3,932,340
or 7,864,680 bytes per side. Arms run sequentially. Additional device
storage per arm is 8d(w+2) guarded score bytes, 8d bytes for maxima,
4r bytes for counts and 4dr bytes for audit prefixes. The harness also
holds host replay buffers and copies results back. A deployed design
would need a bounded streaming bank, full admission and lifecycle checks,
and a comparison including staging, synchronization and target restoration.
