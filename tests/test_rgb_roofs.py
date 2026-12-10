import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgb_roofs import rgb_roof_mask


class RGBRoofTest(unittest.TestCase):
    def test_separate_roofs_and_vegetation(self):
        rgb = np.full((80, 112, 3), [45, 55, 40], dtype="uint8")
        original = np.zeros(rgb.shape[:2], dtype="float32")
        mirrored = np.zeros(rgb.shape[:2], dtype="float32")
        # Each orientation misses half of the left roof so both passes are required.
        original[15:42, 10:49] = .92
        mirrored[38:60, 10:49] = .92
        original[15:60, 58:96] = .92
        mirrored[15:60, 58:96] = .92
        roof_truth = (original > .5) | (mirrored > .5)
        rgb[roof_truth] = [134, 127, 111]
        woody = np.zeros_like(original, dtype=bool)
        woody[23:38, 73:89] = True
        cover = (None, None, None, roof_truth)
        roof = rgb_roof_mask(rgb, [None, original], [None, mirrored], cover, woody)
        self.assertTrue(roof[22, 34])
        self.assertTrue(roof[50, 34])
        self.assertTrue(roof[40, 66])
        self.assertFalse(roof[40, 54])
        self.assertFalse(roof[30, 80])

    def test_wider_context_keeps_a_confirmed_roof_connected(self):
        rgb = np.full((64, 80, 3), [42, 56, 38], dtype="uint8")
        rgb[10:50, 10:68] = [145, 136, 122]
        score = np.zeros(rgb.shape[:2], dtype="float32")
        score[10:50, 10:33] = .9
        score[10:50, 44:68] = .9
        supported = score > .5
        supported[10:50, 33:44] = True
        result = rgb_roof_mask(rgb, [None, score], [None, score], (None, None, None, supported),
                               np.zeros_like(supported))
        self.assertTrue(result[30, 15:63].all())
        self.assertFalse(result[:6, :].any())
        self.assertFalse(result[55:, :].any())
