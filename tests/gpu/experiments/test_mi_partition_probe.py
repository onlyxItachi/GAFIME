"""CPU-only regression cases for offline MI partition evidence."""

import csv
import io
import json
import unittest

import mi_partition_probe as probe


def example(**updates):
    kernel = "void mutual_info_kernel<float, double, double, 0, 64>(...)"
    row = {
        "ID": 3,
        "Kernel Name": kernel,
        "Host Name": "private-host",
        "CC": "8.9",
        "launch__grid_size": 32,
        "Grid Size": "(32, 1, 1)",
        "launch__block_size": 256,
        "Block Size": "(256, 1, 1)",
        "launch__sm_count": 58,
        "device__attribute_multiprocessor_count": 58,
        "device__attribute_l2_cache_size": 50331648,
        "launch__waves_per_multiprocessor": 0.11,
        "launch__shared_mem_per_block_allocated": 18304,
        "gpu__time_duration.sum": 519200,
    }
    units = {
        "launch__sm_count": "SM",
        "launch__shared_mem_per_block_allocated": "byte/block",
        "gpu__time_duration.sum": "ns",
    }
    for k, n in zip(probe.LIMITS, (24, 5, 5, 6), strict=True):
        row["launch__occupancy_limit_" + k] = n
        units["launch__occupancy_limit_" + k] = "block"
    launch = {
        "kernel_name": kernel,
        "block_size": row["Block Size"],
        "grid_size": row["Grid Size"],
        "duration_seconds": 0.0005192,
    }
    for (name, (field, unit)), n in zip(
        probe.CROSSCHECK.items(), (47, 17204, 0, 16.54, 17.03, 74.15), strict=True
    ):
        launch[name] = row[field] = n
        units[field] = unit
    summary = {
        "runs": {
            "test": {
                "ncu": {
                    "status": "measured",
                    "kernels": [
                        {
                            "kernel_name": kernel,
                            "invocation_count": 1,
                            "launches": [launch],
                        }
                    ],
                }
            }
        }
    }
    row.update(updates)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=row)
    writer.writeheader()
    writer.writerows([units, row])
    return output.getvalue().encode(), json.dumps(summary).encode()


class Geometry(unittest.TestCase):
    def test_measured_and_derived(self):
        result = probe.extract(*example(), "test", 65536, 32 << 20)
        self.assertNotIn("private-host", json.dumps(result))
        self.assertEqual(result["measured"][0]["ns"], 519200)
        plan = result["derived_by_blocks"]["32"]
        self.assertEqual(plan["trial_shards"], 9)
        self.assertEqual(plan["joint_workspace_bytes"], 32 * 64**2 * (8 + 9 * 4))
        self.assertEqual(plan["partial_write_read_bytes"], 32 * 64**2 * 9 * 8)

    def test_mismatch_or_invalid_input_rejected(self):
        for changed in [
            {"launch__cluster_size": 1},
            {"launch__occupancy_limit_unrecognized": 1},
            {"gpu__time_duration.sum": 520000},
            {"launch__sm_count": 108},
            {"launch__occupancy_limit_registers": 0},
            {"launch__waves_per_multiprocessor": 0.21},
            {"launch__shared_mem_per_block_allocated": 15000},
            {"lts__t_sector_hit_rate.pct": "nan"},
            {"Grid Size": "(32, 2, 1)"},
            {"Kernel Name": "different kernel"},
        ]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                probe.extract(*example(**changed), "test", 65536, 32 << 20)
        raw, summary = example()
        for invalid in [
            raw.replace(b'"ns"', b'"ms"').replace(b",ns,", b",ms,"),
            raw + raw.splitlines(True)[-1],
        ]:
            with self.assertRaises(ValueError):
                probe.extract(invalid, summary, "test", 65536, 32 << 20)

    def test_budget_and_no_split(self):
        limits = dict.fromkeys(probe.LIMITS, 5)

        def trial(rows=65536, blocks=32, budget=32 << 20):
            return probe.plan(rows, 64, blocks, 58, limits, budget)

        for args in (dict(budget=1), dict(rows=4096), dict(blocks=276)):
            outcome = trial(**args)
            self.assertEqual(outcome["trial_shards"], 1)
            self.assertEqual(outcome["joint_workspace_bytes"], 0)
        self.assertEqual(trial(budget=32 * 4096 * 16)["trial_shards"], 2)
        with self.assertRaises(ValueError):
            trial(rows=2**32)
        with self.assertRaises(ValueError):
            trial(blocks=0)


if __name__ == "__main__":
    unittest.main()
