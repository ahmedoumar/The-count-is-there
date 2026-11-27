import sys
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import svcca_probe_comparison as svcca


class WeightSubspaceSimilarityTests(unittest.TestCase):
    def test_requested_eight_produces_target_architecture_ranks(self):
        rng = np.random.default_rng(7)
        matrices = {
            "linear": rng.normal(size=(1, 32)),
            "circular": rng.normal(size=(2, 32)),
            "logistic": rng.normal(size=(9, 32)),
            "mlp": rng.normal(size=(512, 32)),
        }
        expected = {"linear": 1, "circular": 2, "logistic": 8, "mlp": 8}

        for probe_type, matrix in matrices.items():
            with self.subTest(probe_type=probe_type):
                processed, _ = svcca.preprocess_weight_matrix(matrix, probe_type)
                result = svcca.svcca_similarity(processed, processed, k=8)
                self.assertEqual(result["k_used"], expected[probe_type])
                self.assertAlmostEqual(result["mean_corr"], 1.0, places=12)

    def test_logistic_centering_removes_common_softmax_direction(self):
        rng = np.random.default_rng(11)
        weights = rng.normal(size=(9, 32))
        common_shift = rng.normal(size=(1, 32))
        centered, label = svcca.preprocess_weight_matrix(weights, "logistic")
        shifted, shifted_label = svcca.preprocess_weight_matrix(
            weights + common_shift, "logistic"
        )

        self.assertEqual(label, "class_mean_centered")
        self.assertEqual(shifted_label, "class_mean_centered")
        np.testing.assert_allclose(centered, shifted, rtol=0.0, atol=1e-12)

        result = svcca.svcca_similarity(centered, shifted, k=8)
        self.assertEqual(result["a_svd"]["numerical_rank"], 8)
        self.assertEqual(result["b_svd"]["numerical_rank"], 8)
        self.assertEqual(result["k_used"], 8)
        self.assertAlmostEqual(result["mean_corr"], 1.0, places=12)

    def test_known_identical_and_orthogonal_subspaces(self):
        first_plane = np.eye(4, dtype=np.float64)[:2]
        identical_plane = first_plane.copy()
        orthogonal_plane = np.eye(4, dtype=np.float64)[2:]

        same = svcca.svcca_similarity(first_plane, identical_plane, k=2)
        perpendicular = svcca.svcca_similarity(first_plane, orthogonal_plane, k=2)
        self.assertAlmostEqual(same["mean_corr"], 1.0, places=12)
        self.assertAlmostEqual(perpendicular["mean_corr"], 0.0, places=12)

    def test_numerical_rank_prevents_null_vector_inclusion(self):
        rank_one = np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float64)
        result = svcca.svcca_similarity(rank_one, rank_one, k=8)
        self.assertEqual(result["a_svd"]["numerical_rank"], 1)
        self.assertEqual(result["k_used"], 1)


