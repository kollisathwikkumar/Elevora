"""Geometry and height inference checks on ordinary aerial photos."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imagery import SIZE, infer_rgb_height


class RgbHeightTests(unittest.TestCase):
    def test_rotations_preserve_location_without_border_drop(self):
        rgb = np.full((117, 241, 3), 2, dtype="uint8")
        rgb[20:55, 140:200, 0] = 12

        def smoothed_red(image, variant):
            self.assertEqual(image.shape, (SIZE, SIZE, 3))
            self.assertEqual(variant, "fused")
            return cv2.GaussianBlur(image[..., 0].astype("float32"), (9, 9), 1.5)

        with patch("imagery.infer", side_effect=smoothed_red):
            result = infer_rgb_height(rgb)

        self.assertEqual(result.shape, (SIZE, SIZE))
        self.assertGreater(result[150, 360], 11.5)
        self.assertLess(result[360, 150], 2.5)
        self.assertAlmostEqual(float(result[10, 10]), 2.0, delta=.1)
        self.assertAlmostEqual(float(result.mean()), float(rgb[..., 0].mean()), delta=.15)
