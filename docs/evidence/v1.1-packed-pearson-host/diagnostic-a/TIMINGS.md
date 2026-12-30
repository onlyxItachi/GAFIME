# A • partial clocks, diagnostic only

Measured commit `2fa522eff6150fe2164151802890d8cbf5d31add`. **Excluded from every D comparison.** Clang postponed p-value division (0x3a43) past the stop clock (0x3a0e). Use these numbers only to diagnose the earlier harness.

Each entry is the median of eight worker medians (24 observations apiece), in ns. The independent layout clock times conversion only.

| CPU | Compiler | Width | Cell | Cut | Direct | Stripe | Layout |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | clang | 8 | 860 | 550 | 215 | 190 | 30 |
| 2 | clang | 32 | 3240 | 1922.5 | 670 | 490 | 110 |
| 2 | gcc | 8 | 695 | 545 | 270 | 180 | 30 |
| 2 | gcc | 32 | 2597.5 | 1880 | 877.5 | 482.5 | 110 |
| 8 | clang | 8 | 1350 | 860 | 340 | 300 | 40 |
| 8 | clang | 32 | 5070 | 3010 | 1052.5 | 760 | 165 |
| 8 | gcc | 8 | 1130 | 860 | 427.5 | 280 | 50 |
| 8 | gcc | 32 | 4155 | 2952.5 | 1370 | 750 | 170 |

Ratios divide worker medians before summarizing. A plus means the denominator takes less time. Signs follow launch order 0–7. The last ratio adds two independent medians and estimates a single-use layout cost. It does not time a fused operation.

## cut/stripe

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 2.895 | 2.868–2.921 | 8/8 | `++++++++` |
| 2 | clang | 32 | 3.923 | 3.508–3.959 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 3.028 | 2.944–3.056 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 3.891 | 3.816–4.098 | 8/8 | `++++++++` |
| 8 | clang | 8 | 2.875 | 2.833–2.966 | 8/8 | `++++++++` |
| 8 | clang | 32 | 3.961 | 3.914–3.974 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 3.071 | 3.000–3.107 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 3.937 | 3.854–3.947 | 8/8 | `++++++++` |

## cell/cut

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 1.562 | 1.545–1.582 | 8/8 | `++++++++` |
| 2 | clang | 32 | 1.681 | 1.603–1.702 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 1.280 | 1.273–1.318 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 1.358 | 1.344–1.415 | 8/8 | `++++++++` |
| 8 | clang | 8 | 1.570 | 1.552–1.570 | 8/8 | `++++++++` |
| 8 | clang | 32 | 1.684 | 1.673–1.704 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 1.314 | 1.286–1.329 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 1.406 | 1.354–1.415 | 8/8 | `++++++++` |

## cut/direct

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 2.560 | 2.477–2.643 | 8/8 | `++++++++` |
| 2 | clang | 32 | 2.866 | 2.536–2.881 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 2.019 | 1.963–2.037 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 2.137 | 1.905–2.161 | 8/8 | `++++++++` |
| 8 | clang | 8 | 2.529 | 2.500–2.559 | 8/8 | `++++++++` |
| 8 | clang | 32 | 2.855 | 2.677–2.867 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 2.023 | 1.953–2.048 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 2.161 | 2.140–2.167 | 8/8 | `++++++++` |

## direct/stripe

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 1.132 | 1.105–1.158 | 8/8 | `++++++++` |
| 2 | clang | 32 | 1.367 | 1.367–1.383 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 1.500 | 1.500–1.500 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 1.812 | 1.804–2.152 | 8/8 | `++++++++` |
| 8 | clang | 8 | 1.133 | 1.133–1.172 | 8/8 | `++++++++` |
| 8 | clang | 32 | 1.385 | 1.382–1.467 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 1.527 | 1.500–1.536 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 1.827 | 1.800–1.827 | 8/8 | `++++++++` |

## cell/stripe

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 4.526 | 4.474–4.579 | 8/8 | `++++++++` |
| 2 | clang | 32 | 6.612 | 5.625–6.653 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 3.861 | 3.778–4.028 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 5.383 | 5.163–5.542 | 8/8 | `++++++++` |
| 8 | clang | 8 | 4.500 | 4.433–4.655 | 8/8 | `++++++++` |
| 8 | clang | 32 | 6.671 | 6.605–6.671 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 4.036 | 3.857–4.036 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 5.540 | 5.219–5.560 | 8/8 | `++++++++` |

## cut/(stripe+layout)

| CPU | Compiler | Width | Median | Range | Wins | Signs |
|---:|---|---:|---:|---:|---:|---|
| 2 | clang | 8 | 2.500 | 2.477–2.523 | 8/8 | `++++++++` |
| 2 | clang | 32 | 3.208 | 2.924–3.254 | 8/8 | `++++++++` |
| 2 | gcc | 8 | 2.595 | 2.524–2.619 | 8/8 | `++++++++` |
| 2 | gcc | 32 | 3.169 | 3.117–3.375 | 8/8 | `++++++++` |
| 8 | clang | 8 | 2.537 | 2.457–2.606 | 8/8 | `++++++++` |
| 8 | clang | 32 | 3.254 | 3.199–3.283 | 8/8 | `++++++++` |
| 8 | gcc | 8 | 2.606 | 2.576–2.703 | 8/8 | `++++++++` |
| 8 | gcc | 32 | 3.209 | 3.146–3.217 | 8/8 | `++++++++` |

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
