import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from analyse_matched_layer_probes_cka import (
    centered_linear_weight_cka,
    compare_weight_cka,
)


class WeightCKATests(unittest.TestCase):
    def test_identical_and_isotropically_scaled_weights_have_unit_cka(self):
        rng = np.random.default_rng(4)
        weights = rng.normal(size=(8, 31))
        self.assertAlmostEqual(centered_linear_weight_cka(weights, weights)["cka"], 1.0)
        self.assertAlmostEqual(centered_linear_weight_cka(weights, -3.5 * weights)["cka"], 1.0)

    def test_hidden_unit_permutation_is_invariant(self):
        rng = np.random.default_rng(5)
        weights = rng.normal(size=(12, 37))
        permuted = weights[rng.permutation(weights.shape[0])]
        self.assertAlmostEqual(centered_linear_weight_cka(weights, permuted)["cka"], 1.0)

    def test_hidden_unit_orthogonal_reparameterization_is_invariant(self):
        rng = np.random.default_rng(8)
        weights = rng.normal(size=(12, 37))
        orthogonal, _ = np.linalg.qr(rng.normal(size=(12, 12)))
        transformed = orthogonal @ weights
        self.assertAlmostEqual(centered_linear_weight_cka(weights, transformed)["cka"], 1.0)

    def test_rank_one_linear_probe_is_well_defined(self):
        a = np.array([[1.0, -1.0, 2.0, -2.0]])
        b = np.array([[2.0, -2.0, 4.0, -4.0]])
        self.assertAlmostEqual(centered_linear_weight_cka(a, b)["cka"], 1.0)

    def test_orthogonal_centered_linear_weights_have_zero_cka(self):
        a = np.array([[1.0, -1.0, 0.0, 0.0]])
        b = np.array([[0.0, 0.0, 1.0, -1.0]])
        self.assertAlmostEqual(centered_linear_weight_cka(a, b)["cka"], 0.0)

    def test_logistic_class_gauge_is_removed_before_cka(self):
        rng = np.random.default_rng(6)
        weights = rng.normal(size=(9, 29))
        gauge = rng.normal(size=(1, 29))
        result = compare_weight_cka(weights, weights + gauge, "logistic")
        self.assertAlmostEqual(result["cka"], 1.0)
        self.assertEqual(result["weight_preprocessing"], "class_mean_centered")

    def test_expected_permutation_cka_matches_exhaustive_average(self):
        a = np.array([[1.0, -2.0, 0.5, 3.0, -1.0], [0.0, 1.0, -1.0, 2.0, -2.0]])
        b = np.array(
            [
                [2.0, 0.5, -1.0, 1.5, -2.0],
                [-1.0, 2.0, 0.0, -0.5, 1.0],
                [0.5, -1.0, 2.5, 0.0, -2.0],
            ]
        )
        result = centered_linear_weight_cka(a, b)
        permutation_scores = [
            centered_linear_weight_cka(a, b[:, permutation])["cka"]
            for permutation in itertools.permutations(range(b.shape[1]))
        ]
        self.assertAlmostEqual(
            result["expected_permutation_cka"], float(np.mean(permutation_scores))
        )
        self.assertAlmostEqual(
            result["cka_adjusted_for_permutation_null"],
            (result["cka"] - result["expected_permutation_cka"])
            / (1.0 - result["expected_permutation_cka"]),
        )

    def test_zero_variance_weights_are_rejected(self):
        weights = np.ones((2, 10))
        with self.assertRaises(ValueError):
            centered_linear_weight_cka(weights, weights)


if __name__ == "__main__":
    unittest.main()
