"""Exercise the whole-row fallback and a row covering only part of a roof block."""
import sys
import unittest
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scene_objects import local_unit_partition


class LocalRowPartitionTests(unittest.TestCase):
    def test_partial_row_preserves_courtyard_and_shared_edges(self):
        outer = box(10, 10, 160, 130)
        courtyard = box(35, 61, 101, 109)
        rings = [np.asarray(p.exterior.coords)[:-1].astype("int32") for p in (outer, courtyard)]
        proposals = [box(10,10,60,44), box(60,10,115,44), box(115,10,160,44)]
        result = local_unit_partition(rings, (180,180), proposals)
        pieces = [Polygon(r[0], r[1:]) for r in result]
        self.assertEqual(len(pieces), 4)
        self.assertTrue(unary_union(pieces).equals(outer.difference(courtyard)))
        self.assertEqual(sum(p.area for p in pieces), outer.area-courtyard.area)
        self.assertTrue(all(any(p.touches(q) for j, q in enumerate(pieces) if i != j) for i, p in enumerate(pieces)))

    def test_neighbour_proposal_cannot_force_a_cut(self):
        roof = box(20, 20, 70, 75)
        rings = [np.asarray(roof.exterior.coords)[:-1].astype("int32")]
        requested = [box(20,20,48,75), box(66,20,101,75)]
        parts = local_unit_partition(rings, (128,128), requested)
        self.assertEqual(len(parts), 1)
        self.assertTrue(Polygon(parts[0][0]).equals(roof))

    def test_eave_ribbon_is_rejoined_to_a_neighbour(self):
        roof = box(10, 10, 160, 70)
        rings = [np.asarray(roof.exterior.coords)[:-1].astype("int32")]
        proposals = [box(10, 12.1, 95, 70), box(95, 12.1, 160, 70)]
        parts = local_unit_partition(rings, (180, 180), proposals)
        geometry = [Polygon(p[0], p[1:]) for p in parts]
        self.assertEqual(len(geometry), 2)
        self.assertTrue(unary_union(geometry).equals(roof))
