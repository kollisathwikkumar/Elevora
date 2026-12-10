import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import scene_land_cover
from scene_objects import building_at, building_outlines
from solver import SIZE


class ImageOnlyObjectTests(unittest.TestCase):
    def test_local_rows_require_the_selected_mode(self):
        roof = np.zeros((96, 96), bool)
        roof[15:75, 10:85] = True
        rgb = np.zeros((96, 96, 3), "uint8")
        proposals = [np.array([[a, 15], [b, 15], [b, 74], [a, 74]])
                     for a, b in [(10, 47), (47, 84)]]
        with patch("scene_objects.roof_unit_proposals", return_value=proposals) as local:
            standard, _ = building_outlines(roof, roof.astype(float), analysis_rgb=rgb)
            local.assert_not_called()
            rows, _ = building_outlines(roof, roof.astype(float), analysis_rgb=rgb, local_rows=True)
            local.assert_called_once()
        self.assertEqual(len(standard), 1)
        self.assertEqual(len(rows), 2)

    def test_shared_boundary_has_no_ground_gap_and_separate_heights(self):
        roof = np.zeros((96, 96), bool)
        roof[10:76, 8:87] = True
        roof[22:32, 19:29] = False
        rgb = np.zeros((48, 96, 3), "uint8")
        heights = np.where(np.indices(roof.shape)[1] < 50, 6., 12.)
        baseline, base_overlay = building_outlines(roof, heights, heights, keep_outlines=True)
        with patch("scene_objects.yard_dividers", return_value=[[(50, -100), (50, 180)]]) as detect:
            units, overlay = building_outlines(roof, heights, heights, keep_outlines=True, analysis_rgb=rgb)
        self.assertEqual(detect.call_args.args[1].shape, rgb.shape[:2])
        self.assertEqual(len(baseline), 1)
        self.assertEqual(len(units), 2)
        np.testing.assert_array_equal(overlay, base_overlay)
        self.assertIsNone(building_at(units, 24, 27))
        self.assertEqual(building_at(units, 45, 45)["estimated_height_m"], 6)
        self.assertEqual(building_at(units, 55, 45)["estimated_height_m"], 12)
        poly_a = Polygon(units[0]["rings"][0])
        poly_b = Polygon(units[1]["rings"][0])
        self.assertTrue(poly_a.touches(poly_b))
        self.assertGreater(poly_a.boundary.intersection(poly_b.boundary).length, 50)

    def test_veto_cut_that_isolates_a_sliver(self):
        roof = np.zeros((64, 96), bool)
        roof[10:46, 8:87] = True
        rgb = np.zeros((*roof.shape, 3), "uint8")
        with patch("scene_objects.yard_dividers", return_value=[[(9, -9), (9, 90)]]):
            units, _ = building_outlines(roof, roof.astype(float), analysis_rgb=rgb)
        self.assertEqual(len(units), 1)

    def test_rectangular_upload_preserves_roof_shape_during_segmentation(self):
        photo = np.zeros((128, 256, 3), dtype="uint8")
        photo[54:74, 108:128] = 255
        scene = SimpleNamespace(fit=None, texture=photo, rgb=cv2.resize(photo, (512, 512)))
        seen = []

        def segment(image):
            seen.append(image)
            roof = image[..., 0] > 128
            probabilities = np.zeros((13, *roof.shape), dtype="float32")
            probabilities[1] = roof
            probabilities[3] = ~roof
            return probabilities

        with patch("canopy.segment", segment):
            *_, mask = scene_land_cover(scene)
        self.assertEqual(seen[0].shape[:2], (256, SIZE))
        y, x = np.nonzero(seen[0][..., 0] > 128)
        self.assertEqual(np.ptp(x), np.ptp(y))
        self.assertEqual(mask.shape, (SIZE, SIZE))
        self.assertTrue(mask[SIZE // 2, 236])
        self.assertFalse(mask[120, 236])

    def test_weak_height_keeps_outline_and_ground_texture(self):
        roof = np.zeros((64, 64), dtype=bool)
        roof[10:50, 10:50] = True
        prior = np.where(roof, .06, 0.)
        buildings, painted = building_outlines(roof, prior, prior, keep_outlines=True)
        self.assertEqual(len(buildings), 1)
        self.assertIsNone(buildings[0]["estimated_height_m"])
        self.assertIsNone(buildings[0]["height"])
        self.assertFalse(painted.any())
