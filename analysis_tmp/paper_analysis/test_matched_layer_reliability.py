import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from analyse_matched_layer_probes_cka import centered_linear_weight_cka
from analyse_matched_layer_reliability import (
    compare_prepared_cka,
    compare_prepared_svcca,
    comparison_plan,
    prepare_weight_matrix,
    summarize_pair_rows,
)
from svcca_probe_comparison import svcca_similarity


class MatchedLayerReliabilityTests(unittest.TestCase):
    def test_three_initialization_plan_has_balanced_within_target_comparisons(self):
        plan = comparison_plan((42, 6, 24))
        counts = Counter(item["comparison_type"] for item in plan)
        self.assertEqual(
            counts,
            {
                "gt_gt_different_initialization": 3,
                "output_output_different_initialization": 3,
            },
        )
        self.assertEqual(len(plan), 6)
        identities = {
            (
                item["comparison_type"],
                item["initialization_seed_a"],
                item["initialization_seed_b"],
            )
            for item in plan
        }
        self.assertEqual(len(identities), len(plan))
        for item in plan:
            self.assertNotEqual(
                item["initialization_seed_a"], item["initialization_seed_b"]
            )
            expected_target = (
                "gt_probe"
                if item["comparison_type"].startswith("gt_gt")
                else "output_probe"
            )
            self.assertEqual(item["target"], expected_target)

    def test_cached_metrics_match_reference_implementations(self):
        rng = np.random.default_rng(18)
        a = rng.normal(size=(8, 47))
        b = rng.normal(size=(8, 47))
        prepared_a = prepare_weight_matrix(a, requested_k=5)
        prepared_b = prepare_weight_matrix(b, requested_k=5)
        cached_svcca = compare_prepared_svcca(prepared_a, prepared_b)
        reference_svcca = svcca_similarity(a, b, k=5)
        self.assertAlmostEqual(
            cached_svcca["weight_svcca"], reference_svcca["mean_corr"]
        )
        self.assertEqual(cached_svcca["weight_svcca_k"], reference_svcca["k_used"])
        cached_cka = compare_prepared_cka(prepared_a, prepared_b)
        reference_cka = centered_linear_weight_cka(a, b)
        self.assertAlmostEqual(cached_cka["weight_cka"], reference_cka["cka"])
        self.assertAlmostEqual(
            cached_cka["expected_permutation_cka"],
            reference_cka["expected_permutation_cka"],
        )

    def test_summary_reports_descriptive_initialization_reliability(self):
        rows = []
        values = {
            "gt_gt_different_initialization": [0.7, 0.8, 0.9],
            "output_output_different_initialization": [0.6, 0.7, 0.8],
        }
        for comparison_type, metric_values in values.items():
            for value in metric_values:
                rows.append(
                    {
                        "comparison_type": comparison_type,
                        "weight_svcca": value,
                        "weight_cka": value / 2,
                    }
                )
        summary = summarize_pair_rows(rows)
        self.assertEqual(summary["n_initialization_pairs"], 3)
        self.assertAlmostEqual(summary["gt_gt_weight_svcca_mean"], 0.8)
        self.assertAlmostEqual(summary["gt_gt_weight_svcca_sample_sd"], 0.1)
        self.assertAlmostEqual(summary["gt_gt_weight_svcca_min"], 0.7)
        self.assertAlmostEqual(summary["gt_gt_weight_svcca_max"], 0.9)
        self.assertAlmostEqual(summary["output_output_weight_svcca_mean"], 0.7)
        self.assertAlmostEqual(summary["output_output_weight_cka_mean"], 0.35)

    def test_plan_rejects_duplicate_or_single_seed(self):
        with self.assertRaises(ValueError):
            comparison_plan((6,))
        with self.assertRaises(ValueError):
            comparison_plan((6, 6, 24))


if __name__ == "__main__":
    unittest.main()
