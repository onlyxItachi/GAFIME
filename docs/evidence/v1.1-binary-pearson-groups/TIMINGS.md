# GP30S1 paired results

All times are ns. Each arm shows the median of 12 worker medians.
Each ratio and signed difference (left minus right) is formed within
a worker before summarizing across workers. Wins count ratios above 1.

## Single request

| Width | Cell | Group | Cut |
| ---: | ---: | ---: | ---: |
| 8 | 14722.50 | 14567.50 | 14515.00 |
| 32 | 14785.00 | 14612.50 | 14440.00 |

| Width | Ratio | Median | Min | Max | Wins | Ties | Median difference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | cell/group | 1.006536 | 0.972855 | 1.380300 | 9/12 | 0 | +95.00 |
| 8 | group/cut | 1.004797 | 0.983339 | 1.483482 | 7/12 | 1 | +69.75 |
| 8 | cell/cut | 1.013317 | 0.976126 | 2.047649 | 9/12 | 0 | +192.25 |
| 32 | cell/group | 0.999316 | 0.967264 | 1.029706 | 6/12 | 0 | -10.00 |
| 32 | group/cut | 1.009136 | 0.991979 | 1.029886 | 10/12 | 0 | +140.00 |
| 32 | cell/cut | 1.023089 | 0.962061 | 1.038520 | 10/12 | 0 | +335.00 |

## Preparation within request

| Width | Cell | Group | Cut |
| ---: | ---: | ---: | ---: |
| 8 | 30.00 | 25.00 | 40.00 |
| 32 | 25.00 | 22.50 | 37.50 |

| Width | Ratio | Median | Min | Max | Wins | Ties | Median difference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | cell/group | 1.145833 | 0.833333 | 1.250000 | 7/12 | 4 | +5.00 |
| 8 | group/cut | 0.738636 | 0.500000 | 1.000000 | 0/12 | 1 | -10.00 |
| 8 | cell/cut | 0.750000 | 0.625000 | 1.000000 | 0/12 | 3 | -10.00 |
| 32 | cell/group | 1.125000 | 0.666667 | 1.500000 | 6/12 | 2 | +2.50 |
| 32 | group/cut | 0.619048 | 0.500000 | 1.000000 | 0/12 | 1 | -15.00 |
| 32 | cell/cut | 0.690476 | 0.500000 | 0.857143 | 0/12 | 0 | -10.00 |

## CUDA event train divided by 32

| Width | Cell | Group | Cut |
| ---: | ---: | ---: | ---: |
| 8 | 3696.00 | 2368.00 | 2079.00 |
| 32 | 7608.25 | 3472.00 | 3167.50 |

| Width | Ratio | Median | Min | Max | Wins | Ties | Median difference |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | cell/group | 1.555762 | 1.547945 | 1.573333 | 12/12 | 0 | +1314.00 |
| 8 | group/cut | 1.136364 | 1.125898 | 1.151659 | 12/12 | 0 | +288.00 |
| 8 | cell/cut | 1.776752 | 1.745587 | 1.790521 | 12/12 | 0 | +1593.75 |
| 32 | cell/group | 2.197614 | 2.182535 | 2.205595 | 12/12 | 0 | +4130.75 |
| 32 | group/cut | 1.089277 | 1.083519 | 1.103093 | 12/12 | 0 | +288.50 |
| 32 | cell/cut | 2.396333 | 2.380952 | 2.421376 | 12/12 | 0 | +4440.25 |
