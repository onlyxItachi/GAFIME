# TG33 — Returning complete MI96 draw maxima

Freeze the timing plan in tests/gpu/experiments/cuda_mi_prefix_delivery.md
from 1a1fcf8a1579f45c7d3f6d2c8b95ebb5b13a667e. Require matching check, poisoned control, >0.05,
<=0.05 and independent DSO prefixes under compute-sanitizer memcheck.
Do not use the optional injections as timings. Require first check stdout
c1f04f0c8ecba08039ffab6830e369992360470beef6ff2633678a4b4d0f3720 and build
manifest d875629f40640e86bc92326c260faaae8f8b2594aa99877a1f73da590c8a4a8c.
Keep the same binary, GPU, score DSO and verified source identity for the
whole series. Reuse the TG32B exterior conditions. Require consecutive
quiet samples before and after lease acquisition, NVIDIA utilization
<=25% at entry, no other compute client before and after each worker,
zero increase of system pswpout during a timed block. Reject a block on
failure, permit labelled replacements for interruption before summary.
No selective trimming, filtering by result, or replacing complete
observations. Keep host timestamps, GPU state and activity, RAM and lease
records, current clock receipt and identity of each worker. This is a
shared laptop, sampling cannot prove absence of short transient load.

Primary timing per request is host wall, across the same fixed two target
states. Primary contrast copy/mapped, five_hidden; both state estimates
matter. No average that hides a direction change. Device/copy and
device/mapped more broadly compare the locations and costs of correction.
All six arm orders per fresh worker and two target states, 4 panels in
counterbalanced order across eight blocks. Take the median by arm x state
per worker, plus each sample's shuffle and paired remainder. Report medians
in microseconds, min/max, ratio and matched difference and strict wins
across the eight workers; report A-first and B-first groups separately.
Include all controls, failed attempts and unused exploratory measurements.
No forecast of public latency, significance admission or energy use.
