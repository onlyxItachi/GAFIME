# Direct ROCm ABI measurements

Medians of 12 launches per arm. Each time is in µs and each count is per call.
The PMU measured separate iterations. Arm F repeats A in a fresh process.

| Profile | Operation | Statistic | A | B | C | D | E | F |
|---|---|---|---:|---:|---:|---:|---:|---:|
| FP64 | update dense | µs | 193.39 | 50.01 | 192.70 | 49.38 | 49.35 | 193.47 |
| FP64 | update dense | cycles | 994363 | 257215 | 994402 | 253095 | 253964 | 996888 |
| FP64 | update dense | instructions | 1170010 | 1170012 | 1170014 | 1170012 | 1170063 | 1170010 |
| FP64 | update flat | µs | 192.80 | 49.98 | 192.03 | 49.32 | 22.70 | 193.30 |
| FP64 | update flat | cycles | 996749 | 257840 | 991271 | 253438 | 117714 | 994941 |
| FP64 | update flat | instructions | 1170010 | 1170012 | 1170014 | 1170012 | 152639 | 1170010 |
| FP64 | update last | µs | 193.09 | 50.06 | 192.05 | 49.14 | 22.71 | 193.06 |
| FP64 | update last | cycles | 995616 | 257502 | 991442 | 252855 | 117323 | 996749 |
| FP64 | update last | instructions | 1170010 | 1170012 | 1170014 | 1170012 | 152673 | 1170010 |
| FP64 | upload dense | µs | 148.28 | 149.06 | 147.59 | 148.16 | 148.16 | 148.47 |
| FP64 | upload dense | cycles | 761464 | 763793 | 760047 | 760363 | 761546 | 764638 |
| FP64 | upload dense | instructions | 4447478 | 4447482 | 4447480 | 4447482 | 4447533 | 4447477 |
| FP32 | update dense | µs | 39.70 | 39.64 | 39.01 | 39.06 | 39.08 | 39.55 |
| FP32 | update dense | cycles | 202694 | 203303 | 199449 | 200038 | 199956 | 202682 |
| FP32 | update dense | instructions | 975451 | 975454 | 975455 | 975454 | 975497 | 975451 |
| FP32 | update flat | µs | 39.53 | 39.70 | 38.86 | 39.02 | 9.70 | 39.45 |
| FP32 | update flat | cycles | 202829 | 203419 | 199472 | 199820 | 49644 | 202393 |
| FP32 | update flat | instructions | 975451 | 975454 | 975455 | 975454 | 77677 | 975451 |
| FP32 | update last | µs | 39.55 | 39.67 | 38.75 | 38.92 | 9.65 | 39.49 |
| FP32 | update last | cycles | 202545 | 203123 | 199414 | 199881 | 49171 | 202862 |
| FP32 | update last | instructions | 975451 | 975454 | 975455 | 975454 | 77707 | 975451 |
| FP32 | upload dense | µs | 137.19 | 137.63 | 136.51 | 136.83 | 168.92 | 137.04 |
| FP32 | upload dense | cycles | 703894 | 704381 | 701753 | 702387 | 866219 | 704632 |
| FP32 | upload dense | instructions | 3925233 | 3925236 | 3925236 | 3925237 | 3925278 | 3925232 |

## Paired wall times

Each cell gives the median numerator/denominator ratio and the count above 1 out of 12.
Above 1 means the denominator arm was faster. Ranges are observed minima and maxima.

| Profile | Operation | A/E | A/F | A/B | C/D | A/C | B/D | D/E | A/E range | A/F range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP64 | update dense | 3.916 (12) | 1.000 (6) | 3.866 (12) | 3.907 (12) | 1.004 (8) | 1.012 (9) | 0.999 (5) | 2.481–3.935 | 0.992–1.002 |
| FP64 | update flat | 8.512 (12) | 0.999 (5) | 3.869 (12) | 3.903 (12) | 1.005 (9) | 1.015 (9) | 2.166 (12) | 8.420–9.351 | 0.960–1.123 |
| FP64 | update last | 8.470 (12) | 1.001 (7) | 3.853 (12) | 3.911 (12) | 1.004 (10) | 1.018 (10) | 2.162 (12) | 7.760–8.809 | 0.995–1.040 |
| FP64 | upload dense | 1.000 (6) | 0.999 (4) | 0.995 (4) | 0.999 (4) | 1.005 (9) | 1.000 (6) | 1.001 (6) | 0.968–1.363 | 0.989–1.012 |
| FP32 | update dense | 1.016 (11) | 1.002 (8) | 1.001 (7) | 0.998 (3) | 1.016 (12) | 1.014 (12) | 1.001 (6) | 0.749–1.363 | 0.996–1.327 |
| FP32 | update flat | 4.093 (12) | 1.003 (8) | 0.998 (6) | 0.994 (1) | 1.018 (12) | 1.017 (11) | 4.028 (12) | 2.847–5.836 | 0.991–1.421 |
| FP32 | update last | 4.101 (12) | 1.001 (7) | 0.997 (4) | 0.995 (2) | 1.019 (12) | 1.018 (11) | 4.061 (12) | 3.997–5.281 | 0.908–1.154 |
| FP32 | upload dense | 0.813 (1) | 1.001 (10) | 0.997 (3) | 0.998 (3) | 1.004 (11) | 1.003 (11) | 0.810 (0) | 0.717–1.278 | 0.985–1.519 |
