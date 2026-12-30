# Input ownership during generated feature discovery

How often does a native analysis request another host allocation the size of
its original input? Two studies isolate different parts of the answer.
They count **allocation requests** of a given size. Neither study measures
bytes copied, peak RAM, transfer volume, timing or allocator traffic at
other sizes.

| Study | Input | Change | Measurement |
| --- | --- | --- | --- |
| [Temporal preparation](temporal/README.md) | 8,192 × 65 | Reuse the retained feature owner with a staged target | 390 → 202 matching requests over 210 calls per arm |
| [Screening and decision-path draws](screening/README.md) | 2,048 × 67 | Borrow the screen input, then borrow source features on device-backed null draws | 6 → 3 → 0 matching extension requests during a screened CUDA or ROCm decision-path analysis with three draws |

The second study starts **after** the first change. Each used separate
installed development builds. Compare arms within one study and backend.
The results above do not add together. Screened CUDA calls still had
matching requests outside the extension. Core still constructs resident
columns. In both studies the comparisons checked the recorded public
results, including target replacement and restoration.

## Check the receipts

Use Python with the standard library and LZMA support. From each study
directory, verify the manifest against its SHA-256 below, run
`sha256sum --check --strict SHA256SUMS`, then `python3 -IBS replay.py`.
The readers check the saved records offline. See each study for artifact
identities, controls, exclusions and original acquisition instructions.

| Directory | SHA-256 of `SHA256SUMS` |
| --- | --- |
| temporal | `71632eee5b80d9a6f5f4fd9c6dca9d684394a27883f6f882ad538aefe43cbba2` |
| screening | `0a57046ebc0ce7e4d2f275ec84b07910465e2eb9aac72fa4d5c599ebaba67b8a` |

The [installed lifecycle tests](../../../tests/python/test_v1_generated_target_lifecycle.py)
also check reseeding, Arrow owner release, rejected updates and agreement
with fresh compilation. Core is the default. Setting
`GAFIME_GENERATED_TEST_BACKEND` requests a particular backend. These are
functional checks with separate inputs and no allocation counters.
