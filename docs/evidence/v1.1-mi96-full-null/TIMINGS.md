# TG31 · Fixed-family mixed MI96 permutation requests

All times in ns. For each worker, take eight readings per arm. Compare worker medians in pairs, then summarize eight ratios per panel. A ratio above 1 favors the right-hand arm. Signs follow blocks 0–7 in numerical order. + means above 1, - below, = equal. Ranges include all workers.

The primary comparison is eager/lean_swap on synchronous requests. ABI shuffle time is unavailable. Private shuffle time is inside the request. Graph was requested with no replay confirmation. Arms differ in workspace, transfers, validation and synchronization. No isolated speedup or statistical power inference follows from the ratios.

## Scope and resource controls

The DSO forecast is a device allocation query. Private bytes include labels on every arm, even when unused. They exclude audit and runtime overheads. Pinned bytes cover the private null bank only. Host index generation needs another 8 × rows bytes per draw, released between draws.

| Panel | Rows | Arity | Competitors | Draws | DSO forecast | Private device | Labels | Pinned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 81923 | 1 | 8 | 3 | 2949752 | 4510501 | 905509 | 983076 |
| balanced | 81923 | 1 | 48 | 15 | 16059832 | 25837537 | 5186097 | 4915380 |
| five_tall | 131083 | 5 | 8 | 12 | 8914584 | 17312064 | 2629580 | 6291984 |
| pair_skew | 81923 | 2 | 16 | 8 | 5571832 | 9841740 | 1975656 | 2621536 |
| pair_dense | 81923 | 2 | 48 | 8 | 8194552 | 15100204 | 4609864 | 2621536 |
| five_dense | 81923 | 5 | 48 | 8 | 8195128 | 15100780 | 4609864 | 2621536 |
| five_wide | 8197 | 5 | 240 | 4 | 2143168 | 4341928 | 2096692 | 131152 |
| pair_masked | 81923 | 2 | 48 | 8 | 8194552 | 15100204 | 4609864 | 2621536 |

The 96-bin ABI hint is fixed. The ordinary adaptive planner would choose 32 bins for five_wide and the 8,192-row controls. Larger panels reach the 73,728-row floor for 96 bins. With at most 15 timed draws, even zero hits give a corrected p-value above 0.05.

Untimed controls report candidate 0 only. At both arity 1 and arity 5, adding a hidden competitor tied on draw 0 changes 0/20 to 1/20 hits and 1/21 to 2/21 corrected probability. The three-draw control gives 2/4. Restricting the null maximum to the reported row would miss each tie.

## Host request

Median of worker medians. See absolute.csv for individual ranges.

| Panel | eager | graph | native | grid | recount | lean | grid_swap | lean_swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 1588349.00 | 1600179.00 | 1384778.75 | 997489.00 | 1017291.00 | 1007229.00 | 871639.75 | 881441.75 |
| balanced | 9310815.25 | 9226445.25 | 9048311.50 | 7994980.00 | 7171879.75 | 7242055.75 | 7384218.50 | 6578151.25 |
| five_tall | 13627848.50 | 13494779.75 | 12558271.50 | 6659359.00 | 6080171.50 | 6222797.00 | 6029228.00 | 5302022.50 |
| pair_skew | 4720389.75 | 4685586.25 | 4380788.00 | 3007044.50 | 2525644.25 | 2494680.50 | 2546315.50 | 2156239.00 |
| pair_dense | 6617845.00 | 7080583.75 | 6376172.50 | 6237411.50 | 4650175.25 | 4763393.75 | 5830089.75 | 4483261.50 |
| five_dense | 6692508.00 | 6681155.25 | 6268437.25 | 6419386.50 | 4470671.00 | 4413232.25 | 6096993.00 | 4080887.75 |
| five_wide | 4379049.50 | 4390444.25 | 4277915.00 | 4374539.75 | 3742345.50 | 3745556.25 | 4343838.00 | 3715719.00 |
| pair_masked | 6724475.25 | 7759523.50 | 6422378.75 | 6408756.25 | 4974700.00 | 5028437.50 | 6174074.00 | 4712479.75 |

| Panel | Ratio | Median | Min | Max | >1 | Signs |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| short | eager/lean_swap | 1.804922 | 1.787967 | 1.926758 | 8/8 | `++++++++` |
| short | graph/lean_swap | 1.815411 | 1.790908 | 1.935790 | 8/8 | `++++++++` |
| short | eager/native | 1.147613 | 1.125023 | 1.251038 | 8/8 | `++++++++` |
| short | native/grid | 1.390126 | 1.297853 | 1.507851 | 8/8 | `++++++++` |
| short | grid/recount | 0.980227 | 0.961622 | 1.007108 | 1/8 | `-------+` |
| short | recount/lean | 1.012345 | 1.006649 | 1.015474 | 8/8 | `++++++++` |
| short | grid/grid_swap | 1.144329 | 1.131708 | 1.182012 | 8/8 | `++++++++` |
| short | lean/lean_swap | 1.141193 | 1.129241 | 1.206077 | 8/8 | `++++++++` |
| short | grid_swap/lean_swap | 0.989000 | 0.982571 | 1.004558 | 1/8 | `--+-----` |
| balanced | eager/lean_swap | 1.393842 | 1.329629 | 1.722250 | 8/8 | `++++++++` |
| balanced | graph/lean_swap | 1.395208 | 1.346174 | 1.628789 | 8/8 | `++++++++` |
| balanced | eager/native | 1.056240 | 0.936042 | 1.253614 | 5/8 | `+-++-++-` |
| balanced | native/grid | 1.111400 | 1.034324 | 1.181178 | 8/8 | `++++++++` |
| balanced | grid/recount | 1.115318 | 1.061817 | 1.223559 | 8/8 | `++++++++` |
| balanced | recount/lean | 0.997264 | 0.929276 | 1.027385 | 3/8 | `+--++---` |
| balanced | grid/grid_swap | 1.096200 | 1.051725 | 1.193948 | 8/8 | `++++++++` |
| balanced | lean/lean_swap | 1.098349 | 1.086758 | 1.178058 | 8/8 | `++++++++` |
| balanced | grid_swap/lean_swap | 1.121555 | 1.110697 | 1.123557 | 8/8 | `++++++++` |
| five_tall | eager/lean_swap | 2.507094 | 2.368650 | 2.969061 | 8/8 | `++++++++` |
| five_tall | graph/lean_swap | 2.529367 | 2.262739 | 2.761952 | 8/8 | `++++++++` |
| five_tall | eager/native | 1.030839 | 0.964229 | 1.232882 | 7/8 | `++-+++++` |
| five_tall | native/grid | 1.902253 | 1.809630 | 2.069067 | 8/8 | `++++++++` |
| five_tall | grid/recount | 1.085086 | 1.010104 | 1.175261 | 8/8 | `++++++++` |
| five_tall | recount/lean | 0.994462 | 0.967507 | 1.061423 | 3/8 | `----++-+` |
| five_tall | grid/grid_swap | 1.104625 | 1.070676 | 1.146105 | 8/8 | `++++++++` |
| five_tall | lean/lean_swap | 1.145159 | 1.017523 | 1.208365 | 8/8 | `++++++++` |
| five_tall | grid_swap/lean_swap | 1.117648 | 1.010528 | 1.207318 | 8/8 | `++++++++` |
| pair_skew | eager/lean_swap | 2.164632 | 1.858983 | 2.479693 | 8/8 | `++++++++` |
| pair_skew | graph/lean_swap | 2.159546 | 1.778348 | 2.355380 | 8/8 | `++++++++` |
| pair_skew | eager/native | 1.078267 | 0.878734 | 1.289893 | 6/8 | `++++++--` |
| pair_skew | native/grid | 1.484864 | 1.368859 | 1.835085 | 8/8 | `++++++++` |
| pair_skew | grid/recount | 1.173212 | 1.072193 | 1.278579 | 8/8 | `++++++++` |
| pair_skew | recount/lean | 0.998149 | 0.959235 | 1.070784 | 4/8 | `-+---+++` |
| pair_skew | grid/grid_swap | 1.126597 | 1.034784 | 1.247698 | 8/8 | `++++++++` |
| pair_skew | lean/lean_swap | 1.152456 | 0.988418 | 1.204311 | 7/8 | `+-++++++` |
| pair_skew | grid_swap/lean_swap | 1.188333 | 1.147806 | 1.246345 | 8/8 | `++++++++` |
| pair_dense | eager/lean_swap | 1.522083 | 1.194837 | 1.858760 | 8/8 | `++++++++` |
| pair_dense | graph/lean_swap | 1.545111 | 1.336248 | 1.919476 | 8/8 | `++++++++` |
| pair_dense | eager/native | 1.051876 | 0.989131 | 1.151402 | 7/8 | `+-++++++` |
| pair_dense | native/grid | 1.025477 | 0.880328 | 1.215540 | 6/8 | `--++++++` |
| pair_dense | grid/recount | 1.325655 | 1.234532 | 1.565593 | 8/8 | `++++++++` |
| pair_dense | recount/lean | 0.999024 | 0.768411 | 1.032087 | 3/8 | `---++--+` |
| pair_dense | grid/grid_swap | 1.048816 | 0.979695 | 1.256383 | 7/8 | `++++-+++` |
| pair_dense | lean/lean_swap | 1.072111 | 1.008639 | 1.094478 | 8/8 | `++++++++` |
| pair_dense | grid_swap/lean_swap | 1.338881 | 1.045658 | 1.414995 | 8/8 | `++++++++` |
| five_dense | eager/lean_swap | 1.619684 | 1.512338 | 2.348864 | 8/8 | `++++++++` |
| five_dense | graph/lean_swap | 1.611843 | 1.585799 | 2.283724 | 8/8 | `++++++++` |
| five_dense | eager/native | 1.058563 | 1.035205 | 1.584671 | 8/8 | `++++++++` |
| five_dense | native/grid | 0.981524 | 0.803261 | 0.997871 | 0/8 | `--------` |
| five_dense | grid/recount | 1.433735 | 1.395299 | 1.727444 | 8/8 | `++++++++` |
| five_dense | recount/lean | 1.002862 | 0.873826 | 1.072373 | 5/8 | `+-+++-+-` |
| five_dense | grid/grid_swap | 1.058603 | 1.037799 | 1.241643 | 8/8 | `++++++++` |
| five_dense | lean/lean_swap | 1.080777 | 1.073484 | 1.222456 | 8/8 | `++++++++` |
| five_dense | grid_swap/lean_swap | 1.479957 | 1.460148 | 1.511261 | 8/8 | `++++++++` |
| five_wide | eager/lean_swap | 1.175771 | 1.090847 | 1.678871 | 8/8 | `++++++++` |
| five_wide | graph/lean_swap | 1.179306 | 1.035324 | 1.654837 | 8/8 | `++++++++` |
| five_wide | eager/native | 1.021957 | 0.927660 | 1.521232 | 7/8 | `++++++-+` |
| five_wide | native/grid | 0.982165 | 0.753772 | 1.055112 | 1/8 | `------+-` |
| five_wide | grid/recount | 1.163806 | 1.035625 | 1.520136 | 8/8 | `++++++++` |
| five_wide | recount/lean | 1.004264 | 0.858362 | 1.019768 | 5/8 | `+-+-+++-` |
| five_wide | grid/grid_swap | 1.002618 | 0.843797 | 1.316960 | 6/8 | `++++++--` |
| five_wide | lean/lean_swap | 1.002160 | 0.883242 | 1.382421 | 6/8 | `+++--+++` |
| five_wide | grid_swap/lean_swap | 1.168975 | 1.027475 | 1.662959 | 8/8 | `++++++++` |
| pair_masked | eager/lean_swap | 1.459428 | 1.373352 | 2.125035 | 8/8 | `++++++++` |
| pair_masked | graph/lean_swap | 1.588960 | 1.433362 | 2.121777 | 8/8 | `++++++++` |
| pair_masked | eager/native | 1.056154 | 1.002445 | 1.698090 | 8/8 | `++++++++` |
| pair_masked | native/grid | 1.024486 | 0.782074 | 1.033292 | 5/8 | `-++--+++` |
| pair_masked | grid/recount | 1.253155 | 1.231701 | 1.664477 | 8/8 | `++++++++` |
| pair_masked | recount/lean | 0.995148 | 0.952326 | 1.017474 | 4/8 | `-+-+-+-+` |
| pair_masked | grid/grid_swap | 1.055951 | 0.995514 | 1.361364 | 7/8 | `+++-++++` |
| pair_masked | lean/lean_swap | 1.079623 | 1.012504 | 1.109894 | 8/8 | `++++++++` |
| pair_masked | grid_swap/lean_swap | 1.280434 | 1.152070 | 1.388830 | 8/8 | `++++++++` |

## Nested host shuffle

Median of worker medians. See absolute.csv for individual ranges.

| Panel | native | grid | recount | lean | grid_swap | lean_swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 687712.00 | 688159.50 | 687617.00 | 687759.25 | 564014.50 | 563451.75 |
| balanced | 3499729.00 | 3500027.50 | 3484812.75 | 3520181.50 | 2886730.00 | 2904122.25 |
| five_tall | 4547273.00 | 4562626.50 | 4517618.75 | 4553004.50 | 3852676.00 | 3784411.00 |
| pair_skew | 1863347.75 | 1895000.75 | 1848161.50 | 1867873.75 | 1536171.75 | 1532063.75 |
| pair_dense | 1852279.25 | 1857266.50 | 1849505.50 | 1858041.50 | 1535260.50 | 1554399.00 |
| five_dense | 1860531.00 | 1864580.50 | 1880493.25 | 1853172.75 | 1528951.00 | 1533183.00 |
| five_wide | 88719.75 | 89037.50 | 88560.00 | 89487.25 | 76775.00 | 76327.50 |
| pair_masked | 1855381.50 | 1860080.50 | 1871330.75 | 1875431.25 | 1538004.00 | 1527246.00 |

| Panel | Ratio | Median | Min | Max | >1 | Signs |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| short | native/grid | 1.000287 | 0.992690 | 1.002669 | 5/8 | `++++--+-` |
| short | grid/recount | 1.000115 | 0.974354 | 1.007855 | 4/8 | `+----+++` |
| short | recount/lean | 0.999254 | 0.996281 | 1.005996 | 3/8 | `--+++---` |
| short | grid/grid_swap | 1.221628 | 1.210220 | 1.228624 | 8/8 | `++++++++` |
| short | lean/lean_swap | 1.220479 | 1.212381 | 1.223855 | 8/8 | `++++++++` |
| short | grid_swap/lean_swap | 1.000620 | 0.980782 | 1.002970 | 5/8 | `---+++++` |
| balanced | native/grid | 0.998013 | 0.953084 | 1.027680 | 3/8 | `-+----++` |
| balanced | grid/recount | 1.001932 | 0.968426 | 1.067665 | 5/8 | `+++--+-+` |
| balanced | recount/lean | 0.997057 | 0.976126 | 1.014174 | 2/8 | `----+-+-` |
| balanced | grid/grid_swap | 1.210375 | 1.159935 | 1.302262 | 8/8 | `++++++++` |
| balanced | lean/lean_swap | 1.208896 | 1.146223 | 1.224900 | 8/8 | `++++++++` |
| balanced | grid_swap/lean_swap | 0.996842 | 0.970543 | 1.007654 | 2/8 | `-+-----+` |
| five_tall | native/grid | 0.999921 | 0.956390 | 1.049158 | 4/8 | `--++-++-` |
| five_tall | grid/recount | 1.005506 | 0.959197 | 1.037217 | 6/8 | `+++-+-++` |
| five_tall | recount/lean | 1.000839 | 0.977706 | 1.007185 | 4/8 | `--+-++-+` |
| five_tall | grid/grid_swap | 1.186196 | 1.094649 | 1.229228 | 8/8 | `++++++++` |
| five_tall | lean/lean_swap | 1.194619 | 1.076757 | 1.241548 | 8/8 | `++++++++` |
| five_tall | grid_swap/lean_swap | 1.012429 | 0.876266 | 1.131923 | 5/8 | `--+++-++` |
| pair_skew | native/grid | 0.983141 | 0.935289 | 1.001360 | 1/8 | `---+----` |
| pair_skew | grid/recount | 1.003498 | 0.928314 | 1.076876 | 6/8 | `+-++-+++` |
| pair_skew | recount/lean | 0.995255 | 0.976138 | 1.073959 | 3/8 | `-+--+-+-` |
| pair_skew | grid/grid_swap | 1.213841 | 1.172661 | 1.358682 | 8/8 | `++++++++` |
| pair_skew | lean/lean_swap | 1.214895 | 1.017953 | 1.241329 | 8/8 | `++++++++` |
| pair_skew | grid_swap/lean_swap | 1.001187 | 0.859256 | 1.008235 | 5/8 | `+-+-++-+` |
| pair_dense | native/grid | 0.996024 | 0.936580 | 1.019851 | 2/8 | `--+--+--` |
| pair_dense | grid/recount | 1.004109 | 0.994518 | 1.044793 | 6/8 | `++++-++-` |
| pair_dense | recount/lean | 0.996293 | 0.943725 | 1.008909 | 4/8 | `---+++-+` |
| pair_dense | grid/grid_swap | 1.218714 | 1.188741 | 1.298448 | 8/8 | `++++++++` |
| pair_dense | lean/lean_swap | 1.200214 | 1.166945 | 1.223745 | 8/8 | `++++++++` |
| pair_dense | grid_swap/lean_swap | 0.990819 | 0.923214 | 1.015730 | 2/8 | `---+-+--` |
| five_dense | native/grid | 0.999351 | 0.968261 | 1.014620 | 4/8 | `-++-+-+-` |
| five_dense | grid/recount | 0.997845 | 0.978233 | 1.017206 | 4/8 | `++-+-+--` |
| five_dense | recount/lean | 1.000745 | 0.970423 | 1.026312 | 5/8 | `--+++-++` |
| five_dense | grid/grid_swap | 1.205204 | 1.158393 | 1.234381 | 8/8 | `++++++++` |
| five_dense | lean/lean_swap | 1.208712 | 1.188468 | 1.226470 | 8/8 | `++++++++` |
| five_dense | grid_swap/lean_swap | 1.004639 | 0.991197 | 1.040738 | 5/8 | `-+-++-++` |
| five_wide | native/grid | 0.998885 | 0.982040 | 1.018417 | 3/8 | `+--=+-+-` |
| five_wide | grid/recount | 1.001384 | 0.983108 | 1.016441 | 4/8 | `-+-+-+-+` |
| five_wide | recount/lean | 0.991849 | 0.931358 | 1.000555 | 1/8 | `---+----` |
| five_wide | grid/grid_swap | 1.157634 | 1.094089 | 1.178336 | 8/8 | `++++++++` |
| five_wide | lean/lean_swap | 1.173024 | 1.160975 | 1.208314 | 8/8 | `++++++++` |
| five_wide | grid_swap/lean_swap | 1.002371 | 0.993577 | 1.024458 | 5/8 | `--+++-++` |
| pair_masked | native/grid | 0.987444 | 0.950012 | 1.005882 | 2/8 | `------++` |
| pair_masked | grid/recount | 1.003796 | 0.988921 | 1.040601 | 6/8 | `++-+++-+` |
| pair_masked | recount/lean | 0.998105 | 0.976841 | 1.017951 | 2/8 | `+--+----` |
| pair_masked | grid/grid_swap | 1.213478 | 1.135508 | 1.333421 | 8/8 | `++++++++` |
| pair_masked | lean/lean_swap | 1.213367 | 1.116097 | 1.236996 | 8/8 | `++++++++` |
| pair_masked | grid_swap/lean_swap | 0.996661 | 0.939093 | 1.093478 | 3/8 | `+-+--+--` |

## Individual request extremes

| Panel | Min ns | Block / row / arm | Max ns | Block / row / arm |
| --- | ---: | --- | ---: | --- |
| short | 858620 | 7 / 3 / grid_swap | 5741134 | 2 / 7 / graph |
| balanced | 6353738 | 7 / 1 / lean_swap | 18795910 | 2 / 7 / graph |
| five_tall | 5066427 | 6 / 7 / lean_swap | 21364876 | 6 / 6 / graph |
| pair_skew | 2087068 | 0 / 3 / lean_swap | 9194372 | 4 / 7 / eager |
| pair_dense | 4241988 | 6 / 5 / lean_swap | 12914176 | 2 / 5 / graph |
| five_dense | 4026405 | 0 / 1 / lean_swap | 15932988 | 5 / 3 / graph |
| five_wide | 3679286 | 2 / 3 / lean_swap | 12039260 | 4 / 4 / eager |
| pair_masked | 4519685 | 2 / 1 / lean_swap | 13768929 | 4 / 5 / eager |

## Exterior GPU snapshots

The clock and power data cover 64 before/after pairs. These samples cannot measure energy, in-kernel activity or isolation. Entry gates apply to the guarded block. Utilization can rise within that block.

| Quantity | Min | Median | Max |
| --- | ---: | ---: | ---: |
| Power W | 4.9 | 26.525 | 38.18 |
| SM MHz | 630 | 2640 | 2640 |
| Memory MHz | 810 | 8001 | 8001 |
| Utilization % | 1 | 58 | 98 |
| Temperature °C | 44.15 | 48.395 | 51.04 |
| Used MiB | 558 | 558 | 558 |
