# Reproduce the Performance Atlas

The CSV files in `data/` are compact extracts of the original qualification
measurements. They retain units, measurement identity and recorded sample
boundaries. Source hash tables record the input identity without exposing
private Drive links. The chart scripts render from these committed tables and
require no GPU, benchmark execution, or access to the private cache.

```bash
python3.14 -m venv /tmp/gafime-atlas-venv
atlas_python=/tmp/gafime-atlas-venv/bin/python
"$atlas_python" -m pip install -r requirements.txt
export MPLBACKEND=Agg SOURCE_DATE_EPOCH=0
for plot in plot_cuda.py plot_lifecycle.py plot_profiling.py plot_showcase.py; do
  "$atlas_python" "$plot"
done
```

Run this from the `atlas/` directory. SVG is the editable publication format.
The lead PNGs are the GitHub Release images. The renderer uses Matplotlib's
bundled DejaVu Sans and writes editable data separately from the figures.

## Regenerate from the original measurements

The source ledgers give the artifact names, public evidence indexes and
SHA-256s needed to check authenticated downloads. Cache originals outside
Git. Run each extractor with `--help` for the output option. The default
output is `data/`.

| Extractor | Private cache layout | Input ledger |
| --- | --- | --- |
| `extract_cuda.py CACHE` | One directory per `T4`, `L4`, `A100` and `Blackwell` with `records/`, `ab/` (the original `v047_ab/cuda/` subtree), and `DRIVE_SYNC_RECEIPT.json`. L4 also uses `AB_DRIVE_METADATA.json` with the nine A/B records' relative paths, byte lengths and digests. | [CUDA cases and A/B](data/cuda-sources.csv) |
| `extract_lifecycle.py --input-dir CACHE` | Lowercase device directories with `DRIVE_SYNC_RECEIPT.json`, `cuda-cold.json`, the allocation inventory and both environment receipts. | [Environments and cold probes](data/lifecycle-sources.csv) |
| `extract_profiling.py CACHE --rocm-json FILE --metal-log FILE` | Lowercase device directories with the selected Nsight Compute JSON and Nsight Systems SQLite exports and the CUDA wheel resource report. Pass the original local ROCm JSON and official Metal job log separately. | [Profiler and native results](data/profile-sources.csv) |
| `extract_showcase.py CACHE` | `a100/` and `blackwell/` with the listed JSON summaries and original telemetry CSVs. The archived dataset and candidate shards are unnecessary. | [Showcase inputs](data/showcase-sources.json) |

For a v1.1 comparison, use a separate cache and output directory. Match the
input identity, shape, budget and candidate selection before comparing
precisions or phases. Preserve the timer start and stop conditions, record
hardware and software environments, and keep the sample count with each
distribution. The four renderers take a `--data` directory and an output
directory option listed by `--help`.
