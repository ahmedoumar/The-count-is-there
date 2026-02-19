import os
import sys
import unittest

sys.path.append(os.path.abspath("arithmetic-error-probing"))

from counting_vlm_backend import (  # noqa: E402
    MODEL_FAMILY_INTERNVL,
    MODEL_FAMILY_QWEN,
    detect_model_family,
)


class TestModelDispatch(unittest.TestCase):
    def test_qwen_family(self):
        self.assertEqual(
            detect_model_family("Qwen/Qwen3-VL-2B-Instruct"),
            MODEL_FAMILY_QWEN,
        )

    def test_internvl_family(self):
        self.assertEqual(
            detect_model_family("OpenGVLab/InternVL2-4B"),
            MODEL_FAMILY_INTERNVL,
        )

    def test_unknown_model_fails_fast(self):
        with self.assertRaises(ValueError):
            detect_model_family("Other/Model")


if __name__ == "__main__":
    unittest.main()
