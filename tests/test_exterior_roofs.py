"""A pitched roof has two visible facets for each ground-level dwelling."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gable_roofs import shadow_direction, valley_dividers


class GableRoofTests(unittest.TestCase):
    def setUp(self):
        self.roof = np.zeros((170, 345), dtype=bool)
        self.roof[42:122, 52:292] = True
        self.rgb = np.full(self.roof.shape + (3,), 155, dtype=np.uint8)
        for x in range(52, 292, 40):
            self.rgb[42:122, x:x+20] = 165
            self.rgb[42:122, x+20:x+40] = 75
        self.rgb[42:122, 292:318] = 65  # Cast shadow on the east side.
        self.party_walls = np.arange(92, 292, 40)

    def test_valleys_align_with_ground_partitions(self):
        for x in self.party_walls:
            self.rgb[122:146, x-1:x+2] = 68
        shadow = shadow_direction(self.rgb, self.roof)
        self.assertIsNotNone(shadow)
        self.assertGreater(shadow[0], .8)
        lines = valley_dividers(self.rgb, self.roof, shadow)
        locations = sorted((start[0]+end[0])/2 for start,end in lines)
        np.testing.assert_allclose(locations, self.party_walls, atol=2)
        self.assertEqual(valley_dividers(self.rgb, self.roof, -shadow), [])

    def test_repeated_facets_without_exterior_partitions(self):
        shadow = shadow_direction(self.rgb, self.roof)
        self.assertIsNotNone(shadow)
        self.assertEqual(valley_dividers(self.rgb, self.roof, shadow), [])


if __name__ == "__main__":
    unittest.main()
