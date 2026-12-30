# When 160 bytes dominate a packed Pearson decision

On one RTX 4060 Laptop GPU, having the decision kernel write its 40 group-hit
words directly into mapped host storage beat an asynchronous copy into
pinned storage in **12 of 12 processes** at each width. Both routes
synchronize before the host reads a word. The difference depends on the
amount of work before that read. With 32 columns, the median paired ratio
was 1.20 for per-cell normalization and 1.78 for the integer cutoff.

[All timings and ranges](TIMINGS.md) · [Fixture and measurement protocol](protocol.md) ·
[Build and run the driver](../../../tests/gpu/experiments/pearson_transport.md) ·
[Source at measurement](https://github.com/onlyxItachi/GAFIME/commit/954c62706fd6f02b43ff5eab54abc14a3dacd1e9)

## Cost of returning a single answer

Each request uses 1,024 binary rows, two support classes and the same
20 resident, packed null targets at seed 201. Each draw competes across
every column. The host returns the corrected p-value for X0. These are
microseconds per warm request using the integer cutoff. Each entry is the
median of 12 worker medians, each based on 30 requests.

| Columns | Pageable copy | Pinned copy | Async + fence | Graph + fence | Mapped + fence |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 14.5825 | 14.1475 | 14.1570 | 13.9275 | 7.1475 |
| 32 | 14.8700 | 14.4500 | 14.4845 | 13.9525 | 8.0350 |

The median paired saving from async to mapped was **7.042 µs** at width
8 and **6.2875 µs** at width 32. The narrowest win at width 8 was only
0.130 µs. Ratios and differences are paired within workers before taking
medians. Changing a blocking pinned transfer to an asynchronous copy
followed immediately by a fence gave little benefit. Graph replay saved
roughly 2% relative to async on the cutoff path. Its two nodes reuse fixed
kernel arguments and a captured copy. The clock still includes rebuilding
the host plan to compare with those arguments afterward. It excludes
graph setup and updates. No parameter update was exercised.

The request covers plan preparation, dispatch, result delivery, completion,
validation of 40 hit words, assembly of two masks, their union, population count and binary64
add-one correction. The [linked host assembly](clock.txt.xz) shows calls
at `114ba` and `1210a` to `10200`. The clocks at `1031b`, `1033f` and
`1046f` enclose preparation and the answer call at `1046a`, which performs
the division at `e2f8`. The secondary interval subtracts the plan clock
sample by sample. Neither interval separates launch, kernel and transfer
costs. Mapped writes still move bytes to the host.

## Numerical and system boundaries

At draw 16, X5 falls a single binary64 step below X0 under the recorded
normalization even though the ideal values tie. All five deliveries and
three arithmetic arms must retain the recorded decisions. Native hits were
0 and 6 across the two families. Ideal hits were 1 and 7. This fixture
checks an existing decision rule. It gives no permission to replace public
significance with a different reduction or precision.

Two guarded batches ran six fresh processes each. Width 8 always ran
first. Compare routes within the same width. The fixed inputs and cutoffs
could themselves be cached. Packing, generation, eligibility, upload, setup,
cold allocation, broader discovery and Python work lie outside these
clocks. No evidence here establishes a gain on changing targets or under
a different host mapping policy. The standalone driver changes no defaults.

[Exterior samples](exterior.csv) bracket the workers on a shared laptop.
They measure neither energy nor in-kernel activity. The guard reported no
concurrent compute client at either batch boundary. The worker wrapper
also polled clients but did not record separate query exit codes. Shared
thermal conditions, display activity and host scheduling remain limitations.

## Replay

From this directory in the measured source checkout or one with matching
inputs, use Python 3.11+ with standard library support for XZ.

```sh
sha256sum --check --strict SHA256SUMS
python3 -IB replay.py
```

The [build manifest](build.sha256) identifies the original binaries and
source inputs. [Provenance](provenance.json) records toolchain identities,
guard windows and the raw gate digests. The replay checks the bound Python
sources, regenerates the fixture header, verifies the separate five-route
preflight, then checks all 10,800 requests and 88 contrasts. Use
`--source /path/to/checkout` to supply the matching files. Use `--write`
in a disposable copy to regenerate [absolute times](absolute.csv),
[paired results](ratios.csv) and the Markdown tables. The XZ stream
`workers.jsonl.xz` concatenates 12 original outputs in order, each with
1,135 records. The preflight, memcheck and synccheck streams are separate.
Compute Sanitizer reported zero errors and memcheck reported zero leaked
bytes. Offline checks verify the records and cannot re-execute the GPU.
