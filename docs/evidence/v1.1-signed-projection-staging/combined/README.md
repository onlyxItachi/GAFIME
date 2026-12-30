# Combined host replay

Six S48 pairs repeat the [S46 binary fixture](../README.md) on CUDA and
managed ROCm in fp32, mixed and fp64. Each arm ran fresh plain and traced
installed processes. B is the combined host at
`1b9e925aaad764a068b2d66fa73bc5ce99c95fb8`.
A is `3eb01c68099dfe05b42f2d9979f40df0884cd055`. For the ancestry
check in the archived harness instructions, use B's first parent
`e4b87a83aec339d4b6e616f35d5c68f7e7e62b60`. Only tests and documentation
changed between A and that parent. B's second parent is the earlier S46 B.

Across all six comparisons, the captured public results agree after excluding
the native extension digest. Each traced process made 162 peak queries,
162 executions and 32 target updates, with 130 ranked winners. The marked
descriptor calls fell from 314 to 234 and requested bytes from 14,068 to
10,068. Managed HIP descriptor synchronizations fell from 157 to 117.
CUDA had zero at the instrumented sites. The compute list was populated
at all 24 capture boundaries. The marked sections give no evidence of
isolation, elapsed time or physical bus traffic.

## Verify

Check the external SHA-256 of `SHA256SUMS`, then run here with standard
library Python 3.10 or newer.

```sh
sha256sum --check --strict SHA256SUMS
python3 -IB verify.py
```

The verifier authenticates the parent packet and runs its offline reader.
It treats the archived harness as data. Each S48 trace equals its S46
counterpart byte for byte. Changing only the native digest reproduces the
captured public report. [Capture metadata](captures.json) supplies the
remaining record and harness differences, source and build identities,
and hashes of 25 guard logs and their JSON output lines. The reader checks
the reconstructed bytes against the S48 hashes and matches the proof,
12 capture summaries, six comparisons and six original five-rejection
receipts. Full guard logs and binaries stay private. Offline replay cannot
authenticate the physical device independently.

The reader runs seven negative checks per record (84 total). In a separate
84 comparisons it omits only draw zero's low winner on one signed axis at
a time, keeping the other four draws intact. In every original-target phase
the first tested candidate's p-value falls from 2/6 to 1/6 and the decision
flips at 0.2.
This offline check narrows the original S48 observer's five-draw omission.

Optional `--repo DIR` verifies Git identities, ancestry, fixture and GPU
sources in a checkout retaining the commits. Custodians can add
`--audit S48 RUN` to compare with the original collection and guard logs.
