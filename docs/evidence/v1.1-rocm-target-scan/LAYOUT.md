# Matched placement measurements

Medians of 12 launches per arm. Each time is in µs and each count is per call.
The PMU measured separate iterations. Loop residues modulo 64 are A 0, B 16, C 32, D 48, E 16 and F 0. Only B, C, D and F are relinks.

| Profile | Operation | Statistic | A | B | C | D | E | F |
|---|---|---|---:|---:|---:|---:|---:|---:|
| FP64 | update dense | µs | 193.82 | 49.39 | 49.25 | 49.28 | 49.33 | 49.30 |
| FP64 | update dense | cycles | 995191 | 253404 | 252681 | 252578 | 253594 | 253278 |
| FP64 | update dense | instructions | 1170010 | 1170063 | 1170063 | 1170063 | 1170063 | 1170063 |
| FP64 | update flat | µs | 192.93 | 22.77 | 22.77 | 22.80 | 22.80 | 22.82 |
| FP64 | update flat | cycles | 995401 | 117194 | 117241 | 117181 | 117444 | 118046 |
| FP64 | update flat | instructions | 1170010 | 152639 | 152639 | 152639 | 152639 | 152639 |
| FP64 | update last | µs | 192.87 | 22.76 | 22.81 | 22.84 | 22.67 | 22.75 |
| FP64 | update last | cycles | 994896 | 117282 | 117689 | 117368 | 116598 | 117875 |
| FP64 | update last | instructions | 1170010 | 152673 | 152673 | 152673 | 152673 | 152673 |
| FP64 | upload dense | µs | 148.21 | 179.29 | 179.29 | 178.81 | 147.81 | 179.13 |
| FP64 | upload dense | cycles | 762968 | 920633 | 919221 | 918742 | 760220 | 919174 |
| FP64 | upload dense | instructions | 4447478 | 4447533 | 4447533 | 4447533 | 4447533 | 4447533 |
| FP32 | update dense | µs | 39.74 | 39.15 | 39.02 | 39.11 | 39.02 | 39.08 |
| FP32 | update dense | cycles | 202875 | 200705 | 199641 | 199808 | 199792 | 199632 |
| FP32 | update dense | instructions | 975451 | 975497 | 975497 | 975497 | 975497 | 975497 |
| FP32 | update flat | µs | 39.58 | 9.80 | 9.60 | 9.64 | 9.73 | 9.68 |
| FP32 | update flat | cycles | 202974 | 49665 | 48881 | 49196 | 49721 | 49468 |
| FP32 | update flat | instructions | 975451 | 77677 | 77677 | 77677 | 77677 | 77677 |
| FP32 | update last | µs | 39.58 | 9.74 | 9.60 | 9.62 | 9.77 | 9.74 |
| FP32 | update last | cycles | 203020 | 49402 | 49061 | 49014 | 49373 | 49461 |
| FP32 | update last | instructions | 975451 | 77707 | 77707 | 77707 | 77707 | 77707 |
| FP32 | upload dense | µs | 136.95 | 168.87 | 137.02 | 137.00 | 168.56 | 136.77 |
| FP32 | upload dense | cycles | 703965 | 866239 | 701271 | 701945 | 864337 | 701855 |
| FP32 | upload dense | instructions | 3925232 | 3925278 | 3925278 | 3925278 | 3925278 | 3925278 |

## Paired wall times

Each cell gives the median numerator/denominator ratio and the count above 1 out of 12.
Above 1 means the denominator arm was faster. Ranges are observed minima and maxima.

| Profile | Operation | B/F | A/E | B/C | B/D | B/E | E/F | A/F | B/F range | A/E range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP64 | update dense | 1.004 (9) | 3.925 (12) | 1.002 (8) | 1.003 (8) | 1.000 (6) | 1.001 (6) | 3.933 (12) | 0.997–1.540 | 3.879–4.051 |
| FP64 | update flat | 0.997 (6) | 8.449 (12) | 1.002 (8) | 1.005 (8) | 0.998 (6) | 0.994 (4) | 8.461 (12) | 0.581–1.119 | 6.575–8.688 |
| FP64 | update last | 0.997 (6) | 8.518 (12) | 0.999 (5) | 0.998 (3) | 1.002 (6) | 0.996 (5) | 8.480 (12) | 0.599–1.012 | 7.597–8.665 |
| FP64 | upload dense | 1.000 (6) | 1.002 (7) | 0.998 (5) | 0.999 (5) | 1.212 (12) | 0.824 (0) | 0.826 (1) | 0.982–1.374 | 0.971–1.317 |
| FP32 | update dense | 1.003 (7) | 1.018 (12) | 1.002 (8) | 0.998 (5) | 1.003 (9) | 0.998 (4) | 1.017 (12) | 0.992–1.288 | 1.006–1.343 |
| FP32 | update flat | 1.007 (7) | 4.077 (12) | 1.027 (9) | 1.008 (7) | 1.011 (7) | 0.994 (5) | 4.086 (12) | 0.529–1.221 | 2.111–4.142 |
| FP32 | update last | 1.000 (6) | 4.051 (12) | 1.022 (9) | 1.013 (10) | 1.004 (6) | 0.994 (4) | 4.051 (12) | 0.871–1.073 | 3.110–4.128 |
| FP32 | upload dense | 1.234 (12) | 0.812 (0) | 1.232 (12) | 1.231 (11) | 1.003 (9) | 1.232 (12) | 1.001 (6) | 1.193–1.390 | 0.712–0.840 |
