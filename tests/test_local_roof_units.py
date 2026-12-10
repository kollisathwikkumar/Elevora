"""Regression cases for local ridge proposals inside a merged residential roof mask."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_roof_units import roof_unit_proposals


class LocalRoofUnitTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((220, 360, 3), 55, dtype="uint8")
        self.roof = np.zeros(self.rgb.shape[:2], dtype=bool)
        self.roof[65:133, 30:330] = True
        self.rgb[65:98, 30:330] = (130, 127, 123)
        self.rgb[98:133, 30:330] = (93, 91, 85)
        for start in range(30, 330, 50):
            cv2.rectangle(self.rgb, (start+9, 72), (start+14, 78), (194, 185, 174), -1)
            cv2.rectangle(self.rgb, (start+29, 115), (start+36, 121), (65, 66, 71), -1)

    def test_fixtures_on_one_long_roof(self):
        self.assertEqual(roof_unit_proposals(self.rgb, self.roof), [])

    def test_individual_roofs_with_divided_gardens(self):
        for boundary in range(80, 330, 50):
            cv2.line(self.rgb, (boundary, 134), (boundary, 157), (121, 118, 113), 2)
        # Part of the garden strip was merged into the semantic roof.
        self.roof[133:155, 30:135] = True
        units = roof_unit_proposals(self.rgb, self.roof)
        centres = sorted(float(unit[:, 0].mean()) for unit in units)
        np.testing.assert_allclose(centres, np.arange(55, 330, 50), atol=3)
        self.assertTrue(all(unit[:, 1].max() <= 136 for unit in units))

    def test_ridge_ending_before_physical_roof_end(self):
        # Clear gable over the first 220 px transitioning into a flat uniform annex beyond x=250.
        image = self.rgb.copy()
        image[65:133, 250:330] = (112, 110, 104)
        for boundary in range(80, 330, 50):
            cv2.line(image, (boundary, 134), (boundary, 157), (121, 118, 113), 2)
        units = roof_unit_proposals(image, self.roof)
        self.assertEqual(units, [])

    def test_repeated_strip_inside_a_single_roof(self):
        for boundary in range(80, 330, 50):
            cv2.line(self.rgb, (boundary, 134), (boundary, 157), (121, 118, 113), 2)
        self.roof[133:170, 30:330] = True
        self.assertEqual(roof_unit_proposals(self.rgb, self.roof), [])

    def test_one_pixel_wide_image(self):
        self.assertEqual(roof_unit_proposals(self.rgb[:, :1], self.roof[:, :1]), [])


if __name__ == "__main__":
    unittest.main()
