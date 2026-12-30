# CUDA mutual information with a retained majority key

**Neither cold-update policy consistently reduced the number of logical
update sites.** Mode 8 used fewer sites on six of 17 full grids, mode 9
on six others, and five tied. Both modes issued the same number of lane
updates on every grid. The experiment preserved the tested scores and
integer tables on an RTX 4060 Laptop GPU. It recorded no elapsed times.

Run the [offline reader](replay.py) and [negative tests](checks.py) here
with Python 3.11 or newer. They use the standard library and local data.

```sh
python3 -IBS replay.py
python3 -IBS checks.py
```

To recreate the measurements, see the [CPU reference](../../../tests/gpu/experiments/mi_carry/HOST.md)
and [standalone CUDA probes](../../../tests/gpu/experiments/mi_carry/DEVICE.md).
[Rebuild results](PROVENANCE.md#rebuilding-the-two-probes) distinguish
identical measurements from executable and disassembly comparisons.

## Which work changed?

A warp reads 32 adjacent rows per round. A finite pair contributes a
joint key. Seventeen agreeing lanes elect a unique key. During the next
16 rounds each lane accumulates hits locally. An incumbent with 17 votes
at the next checkpoint keeps its count. Otherwise the warp flushes its
mass and elects on that same tile. A failed election leaves direct
increments until the next checkpoint. Missing and past-end lanes still
participate in votes and can hold pending updates.

Mode 8 holds one cold key per lane. A collision in any lane drains all
pending slots. A successful confirmation preserves pending keys, so that
round still needs a conflict vote. Mode 9 keeps two 16-bit key-plus-one
slots per lane, immediately increments excess keys, and drains at the
end of each eight-round window and the last partial window.

A **site** counts one nonempty logical warp update. **Lanes** count the
participating logical increments. A leader flushing accumulated hits costs
one site and one lane. For F finite pairs, H hits and E hot flushes,
the lane total is F − H + E. These counters omit other work such as tests,
packing, ballots and finalization. Hardware instructions, contention and
stall costs cannot be inferred from the totals.

## Where the trade-off reverses

The full mixed-precision 96-bin grids have 81,923 rows, 32 features and
276 centered pairs among the first 24 features. Each grid launches one
256-thread block per pair and visits 706,836 nonempty warp rounds. The
five orders of each of uniform, zero90 and zero98 preserve that input's
joint tables. Two more targets alternate on 24- and 32-round schedules.
The [full device log](records/carry-all.csv) retains all 17 grids.

| Input and order | Mode 8 sites | Mode 9 sites | Lanes, both |
| --- | ---: | ---: | ---: |
| zero90, original | 692,319 | 676,295 | 8,088,710 |
| zero90, negative first | 558,879 | 540,181 | 5,862,510 |
| zero98, original | 239,704 | 226,337 | 1,664,612 |
| zero98, negative first | 139,033 | 169,164 | 1,165,885 |
| zero98, middle trap | 181,037 | 212,257 | 2,628,679 |
| rotating24 | 385,824 | 389,068 | 7,949,749 |
| lag32 | 461,689 | 469,737 | 11,315,464 |

Rechecking the majority can also lose against a single election. For
zero98 in original order, the earlier mode 6 used 239,428 sites and
1,663,807 lanes. Mode 8 increased both totals. Reordering the same
pairs negative first raised mode 6 to 691,724 sites and 21,854,366
lanes. The retained majority then reduced both. The [earlier probe](records/warp-all.csv)
and [scalar policies](records/epochs.csv) agree on the six common grids.
The [worst cases](records/worst.csv) select site and lane maxima separately.

Static disassembly also shows extra work. At mixed static 96, the
ordinary, mode 8 and mode 9 functions have 1,552, 2,168 and 2,152 decoded
instructions, respectively. Their reported register counts are 47,
42 and 40, with 37,940 shared bytes each. These are properties of the
compiled functions. The experiment supplies no basis for a speedup,
default change or release qualification.

See [provenance and coverage](PROVENANCE.md) for the three source revisions,
the installed comparison, sanitizer limits and which facts can be replayed.
