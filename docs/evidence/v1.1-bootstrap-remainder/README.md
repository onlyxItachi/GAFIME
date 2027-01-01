# Typed Core bootstrap draws

For a sample of `n` rows, the serial reference draws `n` SplitMix64
words and takes each word modulo `n`. Rejection sampling or scaling by
a fraction would select different rows. Even a missing pair consumes its
word before the scorer masks it. The [typed
sampler](../../../crates/gafime-cpu/src/significance.rs) keeps this exact
sequence for both paired values and [rank groups](../v1.1-bootstrap-groups/README.md).

## Proof and cost

Let `B = 2^64`, `d = max(1, n)` and `m = floor((B-1)/d)`. Then
`1 <= B - m*d <= d`, including powers of two. For `0 <= x < B`,

```
0 <= x/d - x*m/B = x*(B - m*d)/(B*d) <= x/B < 1.
```

The high half of the exact 128-bit product is the quotient or one less.
Thus `q*d <= x` fits in u64, as does `r = x - q*d`. Since `r < 2*d`,
subtracting `d` once when `r >= d` gives the exact remainder. The code
never evaluates `2*d`. Truncation to 32 bits before correction would
be wrong even for some 32-bit divisors. For `d = 0xe0000000` and
`x = 2^64-1` the intermediate remainder is `0x15fffffff`.
An empty sample performs no draws. Smaller pointer widths keep the
ordinary remainder. Fisher–Yates and the serial oracle stay unchanged.

On 64-bit Core the new path pays a setup division per sample, then
a wide multiply, a low multiply and a correction per word. Both sample
vectors must already have exactly the requested length for the paired
path to overwrite their initialized elements in lockstep. Otherwise
the worker clears and fallibly prepares both buffers before pushing.
It still validates source lengths first. No new row storage is needed.

## Installed checks

See [linked code, source revisions and wheel hashes](linked.md) and
[per-site counts](results.json). A is an earlier development build with
identical Rust, Python and Core sources to parent
`3fa430e4574f223c90c76cd2130e3f2a8de59937`. The intervening changes
include isolated ROCm work. Neither of these default-feature wheels used
a GPU. B is the first implementation, through the checks at
`432707c6a75cfca32dfa36997d4ed6bccfbdf930`. The
[ordered follow-up](../v1.1-bootstrap-replay/README.md) measures the
subsequent rank overwrite and repeats the public checks. The traces here
apply to A and B only. The inherited package version printed
by these local builds does not identify a published distribution.

* In each of fp32, mixed and fp64, both installed builds and both Rayon
  requests (1 and 2) matched across ten cases with two targets. Each
  cell covered 460 observed rows, 292 stability summaries and 160
  selected permutation rows. This includes signed zeros, ties, masks,
  overflow, one to three inputs per candidate, mixed metric requests,
  cold and compiled reports, replay and target replacement. The eight
  smaller cases used an independent sampled-rank reference for **398
  repeat scores** per cell, compared through their means and deviations.
  The two 16,387-row cases compare installed results across builds.
* A separate debugger panel ran one worker, one candidate, 67 rows,
  four repeats and seed 201. Each precision ran Pearson with Spearman
  and Spearman alone. All six candidate and stability digests matched.
  At the audited draw sites A executed 1,608 divisions. B executed 24
  setup divisions and 1,608 high-word multiplies. For each paired
  profile B took 67 pushes and 201 overwrites per axis. These count
  visits to paths in the installed extension, with instrumentation.
* The linked paired overwrite paths have no growth edges but add a
  source bounds branch. The four enclosing symbols grew by **817 bytes**
  together. Setup, register pressure and branch costs matter for small
  samples. These runs establish exact decisions on the panel and removal
  of per-draw division on this build. They establish no latency gain,
  including for other architectures or compilers. Background paging
  precluded a qualified timing comparison during the trace campaign.

## Reproduce

From this directory run `python3 -IBS verify.py` with Python 3.11+ to
check [the records](records.json.xz) offline. They contain all 12 public
JSON records and the ordered library, case, hit, result and completion
events of each trace. Debugger chatter and local paths are excluded.
This replays the comparisons only. For fresh runs use two clean Linux
x86-64 environments with CPython 3.15.3, NumPy 2.5.5 and Polars 2.2.0.
Build at each recorded source via Maturin 1.16.0 with Rust 1.100.1,
`build --release --locked --offline --interpreter "$PY"`. Install the
resulting wheel into that environment and run outside its checkout.
Set `HERE` to this evidence directory. Use an empty output directory.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1
for profile in fp32 mixed fp64; do
  for workers in 1 2; do
    RAYON_NUM_THREADS=$workers "$PY" -IB "$HERE/../v1.1-bootstrap-groups/boot79.py" \
      --profile "$profile" --wheel "$WHEEL" > "$profile-$ARM-$workers.json"
  done
done
# After both arms, for each profile
python3 -IBS "$HERE/../v1.1-bootstrap-groups/boot79.py" compare mixed-*.json
```

For instruction tracing first reproduce [the static audit](linked.md).
Use the exact A and B extension digests in [loops.json](loops.json).
A relink can move addresses and requires a fresh audit. GDB 17.1
caught the extension load before installing breakpoints relative to
`PyInit_gafime_py`. Repeat for each installed arm, A then B.

```sh
python3 -IBS "$HERE/trace.py" emit "$EXTENSION" > "$ARM.gdb"
RAYON_NUM_THREADS=1 gdb -nx -q -batch -iex 'set auto-load off' \
  -iex 'set debuginfod enabled off' -x "$ARM.gdb" \
  --args "$PY" -IB "$HERE/panel.py" > "$ARM.trace" 2>&1
python3 -IBS "$HERE/trace.py" compare A.trace B.trace | cmp - "$HERE/results.json"
```
