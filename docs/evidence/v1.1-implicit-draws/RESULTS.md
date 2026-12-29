# Direct target shuffles on two GPUs

[Scope and interpretation](README.md) · [Reproduction](REPRODUCE.md) · [Follow-up rules](sw29b/PROTOCOL.md)

All times are microseconds. Each time column summarizes one arm. Ratios summarize paired blocks separately, so they need not equal the quotient of these columns. Ratios above one favor B. Launch ranges and A/A controls describe variation. They are descriptive observations on one workstation.

## Cross-device arithmetic

The same 21 eager cases ran on both devices. Counts include repeated stimuli used to check different call boundaries. A and B agreed bit for bit within each backend. These slot counts compare CUDA to ROCm across that matched subset.

| Recorded output | Different bit patterns | Compared slots |
|---|---:|---:|
| Observed scores | 22 | 393 |
| Null maxima | 19 | 137 |
| Corrected p-values | 0 | 390 |
| Repeated or mixed gather maxima | 5 | 72 |
| Repeated or mixed gather p-values | 0 | 357 |

## Initial comparison (sw29a)

This exploratory run used two, three or seven calls per block. Short blocks can magnify isolated stalls. The last column gives the slowest individual call in each A/B arm. The follow-up has its own independent analysis.

### CUDA · RTX 4060 Laptop · 3,888 timed calls

| Case | A | B | A/B | A/B min, max | A/A launches | CPU A/B | Max A / B |
|---|---:|---:|---:|---:|---:|---:|---:|
| complete-graph-mixed | 4802.7 | 5287.3 | 0.929 | 0.776, 1.044 | 1.315, 0.994 | 0.929 | 11232.6 / 9683.7 |
| complete-mixed | 4752.6 | 4714.9 | 1.029 | 0.900, 1.035 | 0.994, 1.024 | 1.029 | 9695.5 / 8824.5 |
| explicit-graph-mixed | 2006.1 | 2028.4 | 0.979 | 0.937, 1.084 | 1.007, 1.067 | 0.980 | 3188.7 / 6949.9 |
| explicit-mixed | 2308.7 | 2070.6 | 1.078 | 0.993, 1.112 | 1.045, 0.982 | 1.078 | 6908.6 / 6200.3 |
| long-graph-mixed | 3199.5 | 2954.0 | 1.104 | 1.033, 1.116 | 0.986, 0.835 | 1.104 | 7805.0 / 6006.6 |
| long-mixed | 3488.1 | 2873.9 | 1.132 | 1.112, 1.160 | 1.001, 0.977 | 1.132 | 7529.6 / 6481.4 |
| minority-graph-mixed | 1779.4 | 1614.7 | 1.102 | 1.101, 1.173 | 0.987, 1.016 | 1.102 | 7078.9 / 6839.2 |
| minority-mixed | 1769.1 | 1601.2 | 1.103 | 1.097, 1.107 | 0.964, 1.044 | 1.103 | 4607.6 / 4258.0 |
| narrow-fp32 | 1987.4 | 1718.2 | 1.138 | 1.096, 1.172 | 1.000, 1.003 | 1.136 | 5631.1 / 6930.2 |
| narrow-fp64 | 2252.1 | 2022.3 | 1.120 | 1.107, 1.132 | 1.043, 1.006 | 1.120 | 7127.0 / 6892.8 |
| narrow-graph-fp32 | 1930.7 | 1683.5 | 1.147 | 1.104, 1.156 | 0.998, 0.964 | 1.147 | 5866.8 / 6504.1 |
| narrow-graph-fp64 | 2213.0 | 2004.3 | 1.106 | 1.100, 1.113 | 0.944, 0.920 | 1.106 | 2791.0 / 7297.2 |
| narrow-graph-mixed | 2356.6 | 2125.4 | 1.114 | 1.068, 1.128 | 0.998, 1.003 | 1.114 | 7090.7 / 6779.0 |
| narrow-mixed | 2291.7 | 2065.1 | 1.112 | 1.027, 1.122 | 0.994, 0.978 | 1.116 | 6754.3 / 6620.9 |
| short-graph-mixed | 110.3 | 107.7 | 1.023 | 1.018, 1.025 | 0.992, 0.993 | 1.023 | 562.1 / 409.5 |
| short-mixed | 127.7 | 125.2 | 1.022 | 1.009, 1.026 | 1.005, 1.001 | 1.022 | 199.9 / 206.9 |
| wide-graph-mixed | 3843.2 | 3677.5 | 1.049 | 1.000, 1.072 | 1.012, 0.999 | 1.049 | 7809.8 / 8070.9 |
| wide-mixed | 3704.8 | 3637.2 | 1.026 | 0.891, 1.199 | 0.923, 0.813 | 1.026 | 7940.9 / 8282.5 |
### ROCm · Radeon 890M · 1,944 timed calls

| Case | A | B | A/B | A/B min, max | A/A launches | CPU A/B | Max A / B |
|---|---:|---:|---:|---:|---:|---:|---:|
| complete-mixed | 9146.0 | 8816.8 | 1.012 | 0.974, 1.056 | 1.036, 1.121 | 1.012 | 12427.3 / 11847.2 |
| explicit-mixed | 3578.5 | 3504.9 | 1.011 | 0.882, 1.098 | 0.948, 1.006 | 1.011 | 5424.6 / 79538.4 |
| long-mixed | 5031.4 | 4636.6 | 1.078 | 1.068, 1.163 | 0.971, 0.887 | 1.078 | 6819.8 / 6664.2 |
| minority-mixed | 2481.3 | 2300.2 | 1.093 | 1.086, 1.098 | 0.987, 0.992 | 1.093 | 4165.0 / 3143.4 |
| narrow-fp32 | 3311.5 | 3065.4 | 1.088 | 1.078, 1.090 | 1.004, 0.995 | 1.089 | 4461.3 / 4284.5 |
| narrow-fp64 | 3783.8 | 3551.0 | 1.066 | 1.023, 1.090 | 0.995, 1.044 | 1.066 | 78720.0 / 13184.9 |
| narrow-mixed | 3637.5 | 3388.9 | 1.073 | 1.070, 1.077 | 0.998, 1.002 | 1.073 | 4229.3 / 4452.6 |
| short-mixed | 103.4 | 101.2 | 1.024 | 1.021, 1.034 | 0.996, 0.995 | 1.024 | 272.0 / 179.5 |
| wide-mixed | 6908.4 | 6592.4 | 1.042 | 0.913, 1.068 | 0.988, 1.156 | 1.042 | 147085.3 / 166555.2 |

## Longer paired blocks (sw29b)

The median and tail screens below follow the [recorded rules](sw29b/PROTOCOL.md). A result marked unclear failed at least one condition for a consistent shift. The CPU column uses the caller thread. The order column splits pooled ratios by which worker ran first, A then B.

### CUDA · RTX 4060 Laptop · 4,536 timed calls

| Case | A | B | A/B | A/B min, max | A/A launches | CPU A/B | Order | Median screen |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| complete-graph-mixed | 4610.6 | 4507.1 | 1.024 | 1.022, 1.041 | 1.035, 0.987 | 1.024 | 1.024, 1.026 | unclear |
| complete-mixed | 4595.5 | 4487.0 | 1.022 | 1.019, 1.033 | 0.987, 1.002 | 1.023 | 1.023, 1.025 | unclear |
| explicit-mixed | 2207.3 | 2021.0 | 1.038 | 1.016, 1.043 | 0.958, 0.919 | 1.039 | 1.038, 1.032 | unclear |
| long-graph-mixed | 3173.3 | 2851.3 | 1.107 | 1.089, 1.128 | 0.943, 0.980 | 1.108 | 1.106, 1.109 | gain |
| minority-graph-mixed | 1792.9 | 1619.1 | 1.105 | 1.100, 1.143 | 0.986, 0.987 | 1.105 | 1.105, 1.108 | gain |
| narrow-mixed | 2287.0 | 2043.6 | 1.120 | 1.115, 1.124 | 0.995, 1.002 | 1.120 | 1.114, 1.121 | gain |
| wide-mixed | 3681.4 | 3559.5 | 1.027 | 1.024, 1.041 | 1.016, 0.999 | 1.027 | 1.028, 1.030 | gain |

Each A/B arm contributes 216 samples per cell. The high count is above 1.5 times that arm’s pooled median. The first-call factor compares the first call with the median of the remaining eight in each block. No samples were dropped.

| Case | Pooled p95 A / B | Max A / B | High A / B | First-call A, B | A/A p95 | Tail alert |
|---|---:|---:|---:|---:|---:|---|
| complete-graph-mixed | 9031.9 / 9001.5 | 9944.2 / 9330.9 | 20 / 19 | 1.025, 1.030 | 8250.3 / 9295.4 | no |
| complete-mixed | 9119.0 / 8174.8 | 9729.1 / 11767.1 | 19 / 18 | 1.024, 1.026 | 9140.3 / 8516.3 | no |
| explicit-mixed | 5772.8 / 6189.7 | 6822.3 / 7051.2 | 37 / 38 | 1.212, 1.218 | 5239.6 / 5358.2 | no |
| long-graph-mixed | 6745.1 / 5845.8 | 7968.9 / 9741.1 | 22 / 18 | 1.075, 1.052 | 6171.4 / 6259.3 | no |
| minority-graph-mixed | 2829.3 / 2273.0 | 6188.6 / 6229.7 | 12 / 9 | 1.052, 1.064 | 4384.8 / 4814.9 | no |
| narrow-mixed | 6211.9 / 5616.9 | 7277.2 / 6997.7 | 27 / 22 | 1.067, 1.055 | 5271.2 / 5524.8 | no |
| wide-mixed | 8031.8 / 8058.3 | 9660.9 / 9501.5 | 28 / 23 | 1.034, 1.033 | 7455.5 / 6221.6 | no |

The four A/B launches have these individual p95 values.

| Case | AB0 A / B | AB1 A / B | AB2 A / B | AB3 A / B |
|---|---:|---:|---:|---:|
| complete-graph-mixed | 8324.6 / 7238.6 | 9036.6 / 9218.9 | 9029.3 / 7113.6 | 9078.6 / 5494.5 |
| complete-mixed | 9141.0 / 9113.6 | 5284.5 / 7089.8 | 9138.1 / 4876.2 | 9221.2 / 8804.4 |
| explicit-mixed | 6522.0 / 6189.7 | 3354.4 / 2741.6 | 5163.6 / 6607.5 | 5301.7 / 4631.6 |
| long-graph-mixed | 3526.7 / 4722.0 | 7147.3 / 5075.6 | 7420.2 / 3290.3 | 6995.7 / 6890.6 |
| minority-graph-mixed | 5704.4 / 3409.4 | 2196.5 / 2022.2 | 2440.7 / 2111.3 | 2604.2 / 2254.0 |
| narrow-mixed | 6645.8 / 6732.8 | 4833.2 / 5824.1 | 7037.8 / 6186.1 | 5830.0 / 3271.3 |
| wide-mixed | 8033.1 / 8092.6 | 4166.5 / 8146.8 | 8811.9 / 8092.7 | 6592.3 / 3827.5 |
### ROCm · Radeon 890M · 3,888 timed calls

| Case | A | B | A/B | A/B min, max | A/A launches | CPU A/B | Order | Median screen |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| complete-mixed | 8380.9 | 8173.9 | 1.021 | 0.987, 1.062 | 0.982, 1.004 | 1.021 | 1.030, 1.013 | unclear |
| explicit-mixed | 3476.7 | 3447.8 | 1.038 | 0.992, 1.064 | 0.963, 1.020 | 1.038 | 0.995, 1.026 | unclear |
| long-mixed | 4919.7 | 4576.7 | 1.065 | 1.053, 1.099 | 1.003, 1.010 | 1.065 | 1.060, 1.083 | gain |
| minority-mixed | 2473.4 | 2289.0 | 1.084 | 1.063, 1.097 | 0.998, 1.023 | 1.084 | 1.088, 1.077 | gain |
| narrow-mixed | 3650.5 | 3385.7 | 1.083 | 1.079, 1.095 | 1.012, 0.985 | 1.084 | 1.085, 1.082 | gain |
| wide-mixed | 6503.9 | 6565.1 | 1.014 | 1.005, 1.030 | 0.962, 1.025 | 1.014 | 1.017, 1.023 | unclear |

Each A/B arm contributes 216 samples per cell. The high count is above 1.5 times that arm’s pooled median. The first-call factor compares the first call with the median of the remaining eight in each block. No samples were dropped.

| Case | Pooled p95 A / B | Max A / B | High A / B | First-call A, B | A/A p95 | Tail alert |
|---|---:|---:|---:|---:|---:|---|
| complete-mixed | 11456.6 / 11017.7 | 12196.8 / 11891.3 | 0 / 0 | 1.027, 1.020 | 13256.2 / 13759.0 | no |
| explicit-mixed | 5177.5 / 4842.4 | 6978.3 / 6342.7 | 9 / 7 | 1.081, 1.087 | 5236.6 / 5055.7 | no |
| long-mixed | 6113.7 / 5566.7 | 18314.0 / 6737.3 | 1 / 0 | 1.078, 1.108 | 8724.5 / 8936.9 | no |
| minority-mixed | 3059.7 / 2858.7 | 3345.5 / 3328.9 | 0 / 0 | 1.022, 1.054 | 3592.8 / 3389.5 | no |
| narrow-mixed | 4343.2 / 3882.8 | 5526.3 / 4625.0 | 1 / 0 | 1.022, 1.021 | 5074.5 / 4976.2 | no |
| wide-mixed | 9323.0 / 8776.9 | 10329.9 / 9553.8 | 2 / 0 | 1.067, 1.033 | 8941.5 / 9177.1 | no |

The four A/B launches have these individual p95 values.

| Case | AB0 A / B | AB1 A / B | AB2 A / B | AB3 A / B |
|---|---:|---:|---:|---:|
| complete-mixed | 11353.3 / 10082.5 | 11434.2 / 11313.4 | 11321.0 / 11095.6 | 11670.2 / 10696.7 |
| explicit-mixed | 5012.1 / 3600.6 | 4779.2 / 5200.1 | 5263.4 / 4644.1 | 6558.3 / 5241.4 |
| long-mixed | 6113.7 / 5479.3 | 5871.3 / 5566.7 | 6174.4 / 5567.2 | 6231.9 / 5805.5 |
| minority-mixed | 3198.4 / 2940.8 | 2837.8 / 2577.7 | 2988.6 / 2765.3 | 3135.1 / 2860.8 |
| narrow-mixed | 4326.1 / 3958.2 | 4130.6 / 3441.6 | 4478.7 / 3936.0 | 4499.5 / 3667.1 |
| wide-mixed | 9323.0 / 8994.2 | 9396.7 / 8768.3 | 9346.2 / 8770.6 | 9262.9 / 8886.9 |
