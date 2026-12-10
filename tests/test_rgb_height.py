"""Geometry and unit checks for height inference on ordinary aerial photos."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imagery import SIZE, infer_rgb_height


class RgbHeightTests(unittest.TestCase):
    def test_rotations_padding_and_metres_follow_the_source_pixels(self):
        rgb = np.zeros((117, 241, 3), dtype="uint8")
        rgb[20:55, 140:200, 0] = 12

        def echo_red(image, variant):
            self.assertEqual(image.shape, (SIZE, SIZE, 3))
            self.assertEqual(variant, "fused")
            return image[..., 0].astype("float32")

        with patch("imagery.infer", side_effect=echo_red) as predict:
            result = infer_rgb_height(rgb)

        self.assertEqual(predict.call_count, 8)
        self.assertEqual(result.shape, (SIZE, SIZE))
        self.assertEqual(result[150, 360], 12)
        self.assertEqual(result[360, 150], 0)
        self.assertAlmostEqual(float(result.mean()), float(rgb[..., 0].mean()), delta=.03)
