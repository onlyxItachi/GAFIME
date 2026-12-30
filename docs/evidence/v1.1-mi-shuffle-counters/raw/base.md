# L34A paired host test, preregistered before first timing
Input d1d002acba3160bf5b366dfc3b8ef3b157fd7a23 / 6ff70778afe2acda3fd3b0d79ce43afc4ef52fc6. Source procedure tests/gpu/experiments/host_mi_shuffle_lanes.md.
Study only host shuffles, four draws. No score, runtime dispatch or transfer claim.
Primary paired contrast per CPU and compiler, tile K=512, is the 131083 vs 8197
row difference in the l2_a2/l2_a4 wall ratio, computed per worker first.
Inspect both absolute ratios and absolute times in both cases before interpreting the change.
Secondary scalar controls, same-active lane contrasts and inclusive select2/select4
contrast stay separate as defined in the source. N=2049/K=2048 same-task positions
within the staged same-width groups give A/A controls. Retain even/odd launch
results to diagnose copy order, all rows and both tile sizes, all thread CPU times
and wall gaps. No attribution to a cache level from elapsed time alone.
A finding requires paired direction across fresh processes away from the null
noise and inspection of outliers and pre-copy sensitivity. No post hoc clipping.

Eight independent launches per CPU (2,6), compiler (gcc,clang), tile (512,2048).
At launch j rotate stratum order 0,1,7,2,6,3,5,4 by j modulo 8, mapping
CPU major, then compiler, then K. One fresh pinned process per cell, no overlap.
First cell alone. Multiple bounded cells per lease thereafter. Preserve source and
executable hashes, plan, CPU model, topology, governors, frequencies, wall and
thread values, CPU occupancy, faults and context switches. Performance governor,
no explicit frequency locking, no privileged modifications.
Before starting require shared exclusive guard, available RAM >=7 GiB,
/tmp free >=4.78 GiB, SSD free above 15% plus 0.78 GiB, memory PSI avg10 <=0.2,
no extraneous GPU compute client, pswpout stable and both chosen core and SMT
sibling <=15% busy over at least 350 ms. Recheck before every worker.
Do not inspect rejected timing values for scheduling. Exclude an entire process
for any exit, hash or correctness failure, swapout, major fault, governor drift,
sibling above 15% busy over the worker or process CPU time below 92% of elapsed.
Preserve every attempted raw file and diagnostics, including exclusions.
Only reattempt after retaining evidence and diagnosing any failure. No incomplete
worker or duplicate entry may appear in the admitted roster. Schedule deferred
cells explicitly. Record pswpin deltas, clock snapshots and other domain occupancy
as context. Shared-workstation diagnostic rather than uncontended hardware ceiling.
