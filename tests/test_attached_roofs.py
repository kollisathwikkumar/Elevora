"""Guard against confusing repeated rooftop fixtures with individual buildings."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yard_boundaries import yard_dividers


class AttachedRoofTests(unittest.TestCase):
    def setUp(self):
        self.roof = np.zeros((170, 420), dtype=bool)
        self.roof[35:125, 15:405] = True
        self.rgb = np.full(self.roof.shape + (3,), 50, dtype="uint8")
        self.rgb[self.roof] = 110
        self.positions = range(30, 405, 55)

    def _add_yard_fences(self, image, positions=None):
        for x in (self.positions if positions is None else positions):
            cv2.line(image, (x, 126), (x, 166), (130, 130, 130), 2)

    def test_continuous_roof_with_repeated_fixtures_and_sparse_fences(self):
        for fixture in ("skylights", "panels", "ribs"):
            with self.subTest(fixture=fixture):
                image = self.rgb.copy()
                # Two isolated fences give non-zero yard signal so correlation & support checks run and reject < 3 bays.
                self._add_yard_fences(image, positions=(85, 195))
                for x in self.positions:
                    if fixture == "skylights":
                        cv2.rectangle(image, (x, 60), (x+22, 100), (180, 180, 195), -1)
                    elif fixture == "panels":
                        for y in (49, 79, 99):
                            cv2.rectangle(image, (x, y), (x+29, y+12), (50, 55, 70), -1)
                    else:
                        cv2.line(image, (x, 36), (x, 123), (102, 102, 102), 2)
                self.assertEqual(yard_dividers(image, self.roof), [])

    def test_recurring_seams_need_visible_yard_boundaries(self):
        for x in self.positions:
            cv2.line(self.rgb, (x, 36), (x, 123), (100, 100, 100), 2)
            cv2.rectangle(self.rgb, (x+18, 65), (x+27, 82), (180, 180, 180), -1)
        self.assertEqual(yard_dividers(self.rgb, self.roof), [])
        self._add_yard_fences(self.rgb)
        dividers = yard_dividers(self.rgb, self.roof)
        locations = sorted((first[0]+second[0])/2 for first, second in dividers)
        np.testing.assert_allclose(locations, list(self.positions)[1:], atol=3)


if __name__ == "__main__":
    unittest.main()
