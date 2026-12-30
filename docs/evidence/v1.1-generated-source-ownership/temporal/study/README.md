# Repeating the Core acquisition

The collector, worker and C observer here are byte-for-byte originals.
This public note replaces the historical instructions. The adjacent
`SHA256SUMS` therefore pins a **new** acquisition manifest. Use the
parent directory's `replay.py` for the historical records.

A new collection needs Linux x86-64 glibc, an executable private scratch
directory with no spaces, a C compiler, Git with the full local commits,
Python 3.11+ for the coordinator and the two installed wheels. The study
compiles the observer in temporary storage next to the output. No wheel
builds, distribution archives or workstation scheduler are included.

Use the original installation receipts. The coordinator expects each
`wheel-<first ten commit digits>/` under `$WHEELS` to contain
`env/bin/python`, one `dist/*.whl`, `receipt` and `source.tar.sha256`.
See `study.py` functions `git_receipt` and `installation` for the exact
Git archive and packaging checks. An equivalent rebuild may fail the
artifact pins. A new build or a changed baseline requires a separate study.

From this directory, verify the packet first. Supply absolute paths for
`REPO`, `WHEELS` and a new private `OUT` directory. Run each collection
separately under an exclusive workstation guard with a single pinned CPU,
nice 12 or higher and at least 5 GiB available before each worker. The
script checks those resource conditions but does not acquire a lock.
Do not preload the observer globally. The coordinator sets it only for
the instrumented child and checks file identity.

```bash
set -euo pipefail
umask 077
sha256sum --check --strict SHA256SUMS
pin=$(sha256sum SHA256SUMS | cut -d' ' -f1)
candidate=204dd5c5eeaec4c5f68b6d70887c05d317d0bf34
run=(taskset -c 2 nice -n 12 python3 -IB study.py run --manifest "$pin"
     --repo "$REPO" --wheels "$WHEELS")
"${run[@]}" --file "$OUT/a.json.xz"
"${run[@]}" --candidate "$candidate" --file "$OUT/ab.json.xz"
```

Only accept an observation after the RAW digest, a matching PASS summary
and a clean guard exit. Preserve failed attempts separately. With the
paired RAW digest supplied independently as `RAW`, recheck that new record
using the new manifest. Omit `--repo` to skip live Git checks.

```bash
python3 -IB study.py replay --manifest "$pin" --file "$OUT/ab.json.xz" \
  --candidate "$candidate" --sha256 "$RAW" --repo "$REPO"
```
