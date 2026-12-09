"""Regression tests for finite-budget reporting."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("summary", ROOT / "tools/summarize_first_hit.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)
HEADER = ["seed", "step", "z", "E_z", "is_solution", *summary.COUNTERS, "cum_oracle_total"]

class FirstHitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def chain(self, rows, seed=1, cell="synthetic_img1", method="BBHT-only"):
        path = self.root / "cells" / cell / "raw" / f"chain_history_{method}_seed{seed}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            writer.writerows(rows)
        return path

    def test_exact_budget_hit_counts(self):
        c = summary.read_chain(self.chain([[1, 1, 2, -1, "true", 0, 99, 1, 100]]))
        self.assertEqual(summary.score(c, 100), (1, 100))

    def test_overshooting_hit_is_censored(self):
        c = summary.read_chain(self.chain([[1, 1, 2, -1, "true", 0, 100, 1, 101]]))
        self.assertEqual(summary.score(c, 100), (0, 100))

    def test_counting_only_failure(self):
        c = summary.read_chain(self.chain([[1, 0, -1, "nan", "false", 127, 0, 0, 127]], method="vanilla_Grover"))
        self.assertEqual(summary.score(c, 100), (0, 100))

    def test_incomplete_failure_rejected(self):
        c = summary.read_chain(self.chain([[1, 1, 2, 1, "false", 0, 9, 1, 10]]))
        with self.assertRaisesRegex(ValueError, "Insufficient follow-up"):
            summary.score(c, 100)

    def test_empty_chain_rejected(self):
        with self.assertRaisesRegex(ValueError, "Empty trace"):
            summary.read_chain(self.chain([]))

    def test_counter_sum_checked(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent query counters"):
            summary.read_chain(self.chain([[1, 1, 2, -1, "true", 0, 9, 1, 11]]))

    def test_success_energy_checked(self):
        with self.assertRaisesRegex(ValueError, "Invalid state"):
            summary.read_chain(self.chain([[1, 1, 2, 1, "true", 0, 9, 1, 10]]))

    def test_per_cell_then_equal_cell_weight(self):
        a = self.chain([[1, 1, 2, -1, "true", 0, 9, 1, 10]])
        b = self.chain([[2, 1, 2, -1, "true", 0, 19, 1, 20]], seed=2)
        c = self.chain([[3, 1, 2, 1, "false", 0, 99, 1, 100]], seed=3, cell="synthetic_img2")
        cells, overall = summary.summarize([a, b, c], [100])
        self.assertEqual(len(cells), 2)
        self.assertEqual(overall[0]["asr"], .5)
        self.assertEqual(overall[0]["restricted_mean_queries"], 57.5)

    def test_missing_seed_rejected(self):
        p = self.chain([[1, 1, 2, -1, "true", 0, 9, 1, 10]])
        with self.assertRaisesRegex(ValueError, "Expected 2 seeds"):
            summary.summarize([p], [100], expected_seeds=2)

    def test_decreasing_component_rejected(self):
        p = self.chain([[1, 1, 2, 1, "false", 0, 9, 1, 10],
                        [1, 2, 2, -1, "true", 0, 8, 3, 11]])
        with self.assertRaisesRegex(ValueError, "Non-monotone"):
            summary.read_chain(p)

if __name__ == "__main__":
    unittest.main()
