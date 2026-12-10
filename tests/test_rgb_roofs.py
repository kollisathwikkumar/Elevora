import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgb_roofs import rgb_roof_mask


class RGBRoofTest(unittest.TestCase):
    def test_separate_roofs_and_vegetation(self):
        rgb = np.full((80, 112, 3), [45, 55, 40], dtype="uint8")
        score = np.zeros(rgb.shape[:2], dtype="float32")
        score[15:60, 10:49] = .92
        score[15:60, 58:96] = .92
        rgb[score > .5] = [134, 127, 111]
        woody = np.zeros_like(score, dtype=bool)
        woody[23:38, 73:89] = True
        cover = (None, None, None, score > .5)
        roof = rgb_roof_mask(rgb, [None, score], [None, score], cover, woody)
        self.assertTrue(roof[40, 34])
        self.assertTrue(roof[40, 66])
        self.assertFalse(roof[40, 54])
        self.assertFalse(roof[30, 80])

    def test_wider_context_keeps_a_confirmed_roof_connected(self):
        rgb = np.full((64, 80, 3), 155, dtype="uint8")
        score = np.zeros(rgb.shape[:2], dtype="float32")
        score[10:50, 10:33] = .9
        score[10:50, 44:68] = .9
        supported = score > .5
        supported[10:50, 33:44] = True
        result = rgb_roof_mask(rgb, [None, score], [None, score], (None, None, None, supported),
                               np.zeros_like(supported))
        self.assertTrue(result[30, 15:63].all())
