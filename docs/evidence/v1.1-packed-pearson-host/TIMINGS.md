# D • corrected benchmark

Measured commit `30e6a376144aa580afcd1c23892cd73ad1959b5f`. Full request includes the p-value division.

Each entry is the median of eight worker medians (24 observations apiece), in ns. The independent layout clock times conversion only.

| CPU | Compiler | Width | Cell | Cut | Direct | Stripe | Layout |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | clang | 8 | 860 | 550 | 220 | 190 | 30 |
| 2 | clang | 32 | 3257.5 | 1922.5 | 670 | 490 | 110 |
| 2 | gcc | 8 | 690 | 540 | 270 | 180 | 30 |
| 2 | gcc | 32 | 2520 | 1875 | 880 | 480 | 110 |
| 8 | clang | 8 | 1335 | 860 | 350 | 300 | 50 |
| 8 | clang | 32 | 5100 | 3002.5 | 1060 | 770 | 170 |
| 8 | gcc | 8 | 1085 | 850 | 427.5 | 280 | 50 |
| 8 | gcc | 32 | 4035 | 2950 | 1377.5 | 750 | 170 |

Ratios divide worker medians before summarizing. A plus means the denominator takes less time. Signs follow launch order 0–7. The last ratio adds two independent medians and estimates a single-use layout cost. It does not time a fused operation.

## cut/stripe

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 2.895 | 2.821–2.947 | 8/8 | `++++++++` |
| 2 | clang | 32 | 3.923 | 3.908–3.939 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 3.000 | 3.000–3.056 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 3.906 | 3.816–3.938 | 8/8 | `++++++++` |
| 8 | clang | 8 | 2.867 | 2.820–2.883 | 8/8 | `++++++++` |
| 8 | clang | 32 | 3.912 | 3.864–3.961 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 3.036 | 3.000–3.107 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 3.927 | 3.868–3.960 | 8/8 | `++++++++` |

## cell/cut

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 1.550 | 1.536–1.564 | 8/8 | `++++++++` |
| 2 | clang | 32 | 1.696 | 1.684–1.708 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 1.278 | 1.259–1.327 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 1.348 | 1.340–1.410 | 8/8 | `++++++++` |
| 8 | clang | 8 | 1.552 | 1.538–1.561 | 8/8 | `++++++++` |
| 8 | clang | 32 | 1.697 | 1.689–1.703 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 1.284 | 1.271–1.337 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 1.368 | 1.333–1.408 | 8/8 | `++++++++` |

## cut/direct

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 2.500 | 2.500–2.545 | 8/8 | `++++++++` |
| 2 | clang | 32 | 2.869 | 2.858–2.881 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 2.000 | 1.964–2.037 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 2.131 | 2.043–2.161 | 8/8 | `++++++++` |
| 8 | clang | 8 | 2.464 | 2.403–2.529 | 8/8 | `++++++++` |
| 8 | clang | 32 | 2.840 | 2.821–2.854 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 2.000 | 1.953–2.071 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 2.138 | 2.049–2.168 | 8/8 | `++++++++` |

## direct/stripe

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 1.158 | 1.128–1.158 | 8/8 | `++++++++` |
| 2 | clang | 32 | 1.367 | 1.367–1.367 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 1.500 | 1.500–1.528 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 1.833 | 1.786–1.917 | 8/8 | `++++++++` |
| 8 | clang | 8 | 1.167 | 1.115–1.200 | 8/8 | `++++++++` |
| 8 | clang | 32 | 1.377 | 1.364–1.395 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 1.527 | 1.500–1.536 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 1.830 | 1.815–1.920 | 8/8 | `++++++++` |

## cell/stripe

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 4.500 | 4.410–4.579 | 8/8 | `++++++++` |
| 2 | clang | 32 | 6.648 | 6.633–6.694 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 3.833 | 3.778–4.056 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 5.250 | 5.143–5.542 | 8/8 | `++++++++` |
| 8 | clang | 8 | 4.433 | 4.361–4.500 | 8/8 | `++++++++` |
| 8 | clang | 32 | 6.643 | 6.571–6.724 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 3.875 | 3.821–4.107 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 5.380 | 5.184–5.547 | 8/8 | `++++++++` |

## cut/(stripe+layout)

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 2.500 | 2.444–2.545 | 8/8 | `++++++++` |
| 2 | clang | 32 | 3.213 | 3.192–3.227 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 2.571 | 2.571–2.619 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 3.178 | 3.117–3.214 | 8/8 | `++++++++` |
| 8 | clang | 8 | 2.457 | 2.423–2.471 | 8/8 | `++++++++` |
| 8 | clang | 32 | 3.203 | 3.165–3.237 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 2.576 | 2.545–2.636 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 3.201 | 3.161–3.228 | 8/8 | `++++++++` |

## Selected disassembly

Static instruction sites by symbol, including any compiler clones. `scalar<true>` implements cell, `scalar<false>` cut, `blocked` the stripe request and `stripe` the layout transform. These are static counts only.

| Compiler | Symbol | POPCNT | VPOPCNTQ |
|---|---|---:|---:|
| gcc | `blocked` | 0 | 16 |
| gcc | `direct` | 0 | 2 |
| gcc | `request` | 0 | 0 |
| gcc | `scalar<false>` | 16 | 0 |
| gcc | `scalar<true>` | 16 | 0 |
| gcc | `stripe` | 0 | 0 |
| clang | `blocked` | 0 | 16 |
| clang | `direct` | 0 | 2 |
| clang | `request` | 0 | 0 |
| clang | `scalar<false>` | 16 | 0 |
| clang | `scalar<true>` | 16 | 0 |
| clang | `stripe` | 0 | 0 |
