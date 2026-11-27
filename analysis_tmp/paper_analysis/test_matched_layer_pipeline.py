import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import analyse_matched_layer_probes as analyse
import train_matched_layer_probes as train


class MatchedLayerPipelineTests(unittest.TestCase):
    def test_eight_layer_schedules_are_fixed_and_exclude_embedding_state(self):
        expected = {
            "InternVL2-1B": [1, 4, 8, 11, 14, 17, 21, 24],
            "InternVL2-4B": [1, 5, 10, 14, 19, 23, 28, 32],
            "Qwen3-VL-2B-Instruct": [1, 5, 9, 13, 16, 20, 24, 28],
            "Qwen3-VL-8B-Instruct": [1, 6, 11, 16, 21, 26, 31, 36],
        }
        for model, layers in expected.items():
            with self.subTest(model=model):
                self.assertEqual(train.selected_layers(model, 8), layers)
                self.assertNotIn(0, layers)

    def test_checkpoint_namespace_is_explicit_and_not_best_selected(self):
        path = train.checkpoint_relative_path(
            6, "InternVL2-1B", "countbench", "logistic", "gt_probe", 17
        )
        self.assertEqual(
            path,
            Path(
                "checkpoints/seed_006/InternVL2-1B/countbench/"
                "logistic/gt_probe/layer_017.pt"
            ),
        )
        self.assertNotIn("best", str(path))

    def test_run_directory_requires_explicit_resume_and_matching_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            args = SimpleNamespace(
                run_dir=run_dir,
                run_id="test_run",
                seeds=(42,),
                models=("InternVL2-1B",),
                datasets=("countbench",),
                probe_types=("linear",),
                num_layers=1,
                epochs=2,
                input_root=Path(temporary) / "inputs",
                fingerprint="stat",
                resume=False,
            )
            initialized, manifest = train.initialize_run(args)
            self.assertEqual(initialized, run_dir.resolve())
            self.assertEqual(manifest["status"], "running")
            with self.assertRaises(FileExistsError):
                train.initialize_run(args)
            args.resume = True
            resumed, resumed_manifest = train.initialize_run(args)
            self.assertEqual(resumed, initialized)
            self.assertEqual(resumed_manifest["experiment"], manifest["experiment"])

    def test_fixed_split_configuration_separates_seed_roles(self):
        args = SimpleNamespace(
            run_id="fixed_split",
            seeds=(6, 24, 42),
            fixed_split_seed=42,
            deterministic=True,
            models=("InternVL2-1B",),
            datasets=("countbench",),
            probe_types=("logistic",),
            num_layers=1,
            epochs=2,
            input_root=Path("inputs"),
            fingerprint="sha256",
        )
        config = train.experiment_config(args)
        self.assertEqual(config["seed_semantics"], "initialization_seed")
        self.assertEqual(config["initialization_seeds"], [6, 24, 42])
        self.assertEqual(config["fixed_split_seed"], 42)
        self.assertTrue(config["deterministic_algorithms"])

    def test_all_probe_types_train_and_expose_expected_weight_rows(self):
        generator = torch.Generator().manual_seed(9)
        x = torch.randn(18, 6, generator=generator)
        y = torch.tensor(list(range(1, 10)) * 2)
        expected_rows = {"linear": 1, "circular": 2, "logistic": 9, "mlp": 512}
        for probe_type, rows in expected_rows.items():
            with self.subTest(probe_type=probe_type):
                probe, loss = train.train_probe(probe_type, x, y, epochs=2, seed=3)
                metrics = train.evaluate(probe_type, probe, x, y)
                payload = {"probe_type": probe_type, "state_dict": probe.state_dict()}
                weights = analyse.extract_weight_matrix(payload)
                self.assertEqual(weights.shape, (rows, 6))
                self.assertTrue(np.isfinite(loss))
                self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)

    def test_analysis_uses_per_probe_ranks_from_manifest(self):
        manifest = {
            "experiment": {
                "weight_subspace_ranks": {
                    "linear": 1,
                    "circular": 2,
                    "logistic": 8,
                    "mlp": 8,
                }
            }
        }
        self.assertEqual(
            analyse.requested_ranks_from_manifest(manifest),
            {"linear": 1, "circular": 2, "logistic": 8, "mlp": 8},
        )
        with self.assertRaises(ValueError):
            analyse.requested_ranks_from_manifest({"experiment": {}})


if __name__ == "__main__":
    unittest.main()
