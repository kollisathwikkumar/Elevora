"""Automated regression and security tests for Elevora."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import rasterio
from rasterio.crs import CRS
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as elev_app
from imagery import metric_window, rgb_image
from solver import BLOCK, MetricFit, SIZE, block_mean, kriging
from study.reconstruction import COARSE_SIDE
from scene_objects import scene_objects


def _synthetic_score(_rgb, _variant="small"):
    yy, xx = np.mgrid[:SIZE, :SIZE].astype("float32")
    score = yy / SIZE + 0.5 * xx / SIZE
    score[100:300, 100:300] += 1.0
    return score


def make_png_bytes(width=128, height=128):
    arr = np.full((height, width, 3), 110, dtype=np.uint8)
    arr[24:96, 24:96] = [190, 95, 80]
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def make_metric_geotiffs(rotated=False, crs="EPSG:32631", coarse_cells=16):
    bounds = (500000.0, 5000000.0, 500000.0 + coarse_cells * 32.0, 5000000.0 + coarse_cells * 32.0)
    rgb_buf = MemoryFile()
    transform = from_bounds(*bounds, 512, 512)
    if rotated:
        transform = transform @ rasterio.Affine.rotation(5.0)
    rng = np.random.default_rng(7)
    rgb_data = rng.integers(40, 210, size=(3, 512, 512), dtype="uint8")
    with rgb_buf.open(
        driver="GTiff", width=512, height=512, count=3, dtype="uint8", crs=CRS.from_string(crs), transform=transform
    ) as ds:
        ds.write(rgb_data)

    dsm_buf = MemoryFile()
    dsm_data = np.full((coarse_cells, coarse_cells), 12.0, dtype="float32")
    dsm_data[4:10, 4:10] = 20.0
    dsm_transform = from_bounds(*bounds, coarse_cells, coarse_cells)
    with dsm_buf.open(
        driver="GTiff", width=coarse_cells, height=coarse_cells, count=1, dtype="float32",
        crs=CRS.from_string(crs), transform=dsm_transform
    ) as ds:
        ds.write(dsm_data, 1)

    return rgb_buf.read(), dsm_buf.read()


class ElevoraTestSuite(unittest.TestCase):
    def setUp(self):
        self.client = elev_app.app.test_client()

    def test_security_headers_and_health(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("X-Frame-Options"), "SAMEORIGIN")
        self.assertEqual(res.headers.get("Referrer-Policy"), "same-origin")
        self.assertIn("sha256-", res.headers.get("Content-Security-Policy", ""))

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        body = health.get_json()
        self.assertEqual(body["application"], "elevation-studio")
        self.assertEqual(body["name"], "elevora")

    def test_csrf_cross_origin_post_rejected(self):
        res = self.client.post("/api/scene", headers={"Origin": "https://evil.example"})
        self.assertEqual(res.status_code, 403)
        res2 = self.client.post("/api/scene", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(res2.status_code, 403)

    def test_rgb_image_handles_16bit_and_rejects_empty(self):
        with self.assertRaises(ValueError):
            rgb_image(b"")

        arr16 = np.linspace(1000, 4000, 64 * 64, dtype="uint16").reshape(64, 64)
        buf = io.BytesIO()
        Image.fromarray(arr16).save(buf, format="TIFF")
        rgb, (w, h), tex = rgb_image(buf.getvalue())
        self.assertEqual((w, h), (64, 64))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertLess(int(rgb.min()), 20)
        self.assertGreater(int(rgb.max()), 235)
        self.assertEqual(tex.shape, (64, 64, 3))

    def test_metric_window_validation(self):
        rgb_ok, dsm_ok = make_metric_geotiffs()
        rgb, coarse, geo, _ = metric_window(rgb_ok, dsm_ok)
        self.assertEqual(rgb.shape, (SIZE, SIZE, 3))
        self.assertEqual(coarse.shape, (COARSE_SIDE, COARSE_SIDE))
        self.assertTrue(geo["metres"])
        self.assertEqual(geo["crs"], "EPSG:32631")
        self.assertEqual(geo["bounds"], [500000.0, 5000000.0, 500512.0, 5000512.0])
        self.assertEqual(float(coarse.min()), 12.0)
        self.assertEqual(float(coarse.max()), 20.0)

        rgb_rot, dsm_rot = make_metric_geotiffs(rotated=True)
        with self.assertRaises(ValueError):
            metric_window(rgb_rot, dsm_rot)

        rgb_deg, dsm_deg = make_metric_geotiffs(crs="EPSG:4326")
        with self.assertRaises(ValueError):
            metric_window(rgb_deg, dsm_deg)

        rgb_small, dsm_small = make_metric_geotiffs(coarse_cells=12)
        with self.assertRaises(ValueError):
            metric_window(rgb_small, dsm_small)

    def test_land_cover_classes_reach_distinct_scene_layers(self):
        from canopy import LandCover, vegetation_masks

        rgb = np.full((64, 64, 3), [50, 130, 50], dtype="uint8")
        rgb[:, :16] = [45, 115, 45]
        probabilities = np.zeros((13, 64, 64), dtype="float32")
        probabilities[10] = 1
        for region, cls in [(np.s_[6:22, 8:24], 6), (np.s_[36:44, 34:42], 8)]:
            probabilities[10][region] = 0
            probabilities[cls][region] = 1
        seen_mirrored = []

        def fake_segment(img):
            seen_mirrored.append(img)
            return probabilities[:, :, ::-1]

        with patch("canopy.segment", side_effect=fake_segment):
            trees, shrubs, grass = vegetation_masks(rgb, probabilities)
        self.assertEqual(len(seen_mirrored), 1)
        np.testing.assert_array_equal(seen_mirrored[0], rgb[:, ::-1])

        footprints = np.zeros((64, 64), dtype="int32")
        footprints[48:60, 10:26] = 1
        relief = trees.astype(float) * 10 + shrubs * 2 + (footprints > 0) * 6
        cover = LandCover(trees, grass, grass, footprints > 0)
        obj, removed = scene_objects(rgb, cover, trees, relief, shrubs, grass, footprints=footprints)
        self.assertEqual([tree["height"] for tree in obj["trees"]], [10])
        self.assertEqual([shrub["height"] for shrub in obj["shrubs"]], [2])
        self.assertEqual(obj["grass_fraction"], float(np.mean(grass & (footprints == 0))))
        np.testing.assert_array_equal(removed, trees | shrubs | (footprints > 0))

    def test_building_edges_follow_two_roofs_across_a_raised_gap(self):
        roof = np.zeros((96, 96), bool)
        roof[12:80, 12:46] = True
        roof[12:80, 50:83] = True
        roof[30:48, 21:37] = False  # visible courtyard
        rgb = np.full((*roof.shape, 3), 45, dtype=np.uint8)
        rgb[roof] = (180, 145, 135)
        from scipy.ndimage import binary_erosion, binary_dilation
        seeds = binary_erosion(roof, iterations=2)
        relief = binary_dilation(roof, iterations=5).astype(float)
        empty = np.zeros_like(roof)
        objects, outline = scene_objects(rgb, (empty, empty, empty, seeds), empty, relief)
        self.assertEqual(len(objects["buildings"]), 2)
        self.assertEqual(sorted(len(b["rings"]) for b in objects["buildings"]), [1, 2])
        iou = np.sum(roof & outline.astype(bool)) / np.sum(roof | outline.astype(bool))
        self.assertGreater(iou, .97)

    def test_context_reconnects_split_roof_without_creating_isolated_building(self):
        from unittest.mock import patch
        from canopy import roof_cover
        from scene_objects import building_at

        rgb = np.full((96, 96, 3), 120, dtype="uint8")
        native = np.zeros((13, 96, 96), dtype="float32")
        native[3] = 1
        native[1, 20:70, 12:32] = 1
        native[1, 20:70, 42:62] = 1
        native[3] -= native[1]
        overview = np.zeros((13, 48, 48), dtype="float32")
        overview[1, 10:35, 6:31] = 1
        overview[1, 38:46, 38:46] = 1
        seen = []

        def fake_overview(img):
            seen.append(img.shape)
            return overview

        with patch("canopy.segment", side_effect=fake_overview):
            cover = roof_cover(rgb, native, native)
        self.assertEqual(seen, [(48, 48, 3)])
        self.assertTrue(cover[3][40, 36])
        self.assertFalse(cover[3][84, 84])
        height = np.where(cover[3], 6., 0.)
        height[23:30, 16:24] = 12.
        objects, _ = scene_objects(rgb, cover, np.zeros_like(height, dtype=bool), height)
        buildings = objects["buildings"]
        self.assertEqual(len(buildings), 1)
        self.assertEqual(building_at(buildings, 36, 40)['height'], 6.)
        self.assertIsNone(building_at(buildings, 84, 84))

    def test_touching_mapped_roofs_keep_ids_heights_and_courtyard(self):
        from scene_objects import mapped_buildings, building_at
        ids = np.zeros((64, 64), dtype="int32")
        ids[8:56, 8:32] = 1
        ids[8:56, 32:56] = 2
        ids[20:30, 15:25] = 0
        height = np.choose(ids, [0., 5., 9.])
        height[8:22, 32:56] = 17.
        buildings, _ = mapped_buildings(ids, height)
        self.assertEqual([b["footprint_id"] for b in buildings], [1, 2])
        self.assertEqual(building_at(buildings, 26, 42)['height'], 5.)
        self.assertEqual(building_at(buildings, 45, 12)['height'], 9.)
        self.assertIsNone(building_at(buildings, 20, 24))
        canopy = ids == 2
        buildings, painted = mapped_buildings(ids, height, canopy, ids == 1)
        self.assertIsNone(building_at(buildings, 45, 12)["height"])
        self.assertEqual(painted[12, 45], 0)

    def test_solver_and_atprk_zero_nugget_resilience(self):
        rng = np.random.default_rng(123)
        score = rng.uniform(0, 10, (SIZE, SIZE)).astype("float32")
        score[100:240, 100:240] += 6.0
        coarse = np.full((COARSE_SIDE, COARSE_SIDE), 15.0)
        coarse[4:9, 4:9] = 22.0
        fit = MetricFit(score, coarse)
        witness, audit_info = fit.audit(fit.pairs[0], 2.0)
        self.assertEqual(audit_info["status"], "feasible")
        self.assertLess(audit_info["base"]["residual"], 1e-8)
        self.assertLess(audit_info["alternative"]["residual"], 1e-8)
        self.assertLessEqual(audit_info["alternative"]["contrast"], 2.0 + 1e-6)
        self.assertIsNotNone(witness)

        controls, _ = fit.controls()
        self.assertEqual(set(controls), {"Bilinear", "Terrain only", "One gain", "Four gains · nominal", "ATPRK"})

        # Synthetic smooth residual field that can trigger near-zero nugget
        y_smooth = np.add.outer(np.linspace(0, 5, COARSE_SIDE), np.linspace(0, 3, COARSE_SIDE))
        pred, stats = kriging().predict(score, y_smooth)
        self.assertEqual(pred.shape, (SIZE - 2 * BLOCK, SIZE - 2 * BLOCK))
        self.assertTrue(np.isfinite(pred).all())
        self.assertLess(float(np.abs(block_mean(pred) - y_smooth).max()), 1e-5)
        self.assertGreaterEqual(stats["coarse_nugget"], 0.0)

    def test_end_to_end_metric_scene_and_exports(self):
        rgb_bytes, dsm_bytes = make_metric_geotiffs()
        with patch("imagery.infer", side_effect=_synthetic_score):
            res = self.client.post(
                "/api/scene",
                data={"image": (io.BytesIO(rgb_bytes), "tile.tif"), "coarse": (io.BytesIO(dsm_bytes), "dsm.tif")},
                content_type="multipart/form-data",
            )
        self.assertEqual(res.status_code, 200, res.get_data(as_text=True))
        scene = res.get_json()
        sid = scene["id"]
        self.assertTrue(scene["metric"])
        self.assertEqual(scene["measurements"]["coarse_count"], COARSE_SIDE * COARSE_SIDE)
        self.assertEqual(scene["measurements"]["working_size"], [SIZE, SIZE])
        self.assertNotIn("score_percentiles", scene["measurements"])

        roof_pt = self.client.get(f"/api/scene/{sid}/point?row=200&col=200").get_json()
        yard_pt = self.client.get(f"/api/scene/{sid}/point?row=40&col=40").get_json()
        self.assertGreater(roof_pt["elevation"], yard_pt["elevation"])
        self.assertIsNone(roof_pt["above_ground"])

        ctrl = self.client.post(f"/api/scene/{sid}/controls")
        self.assertEqual(ctrl.status_code, 200)
        ctrl_json = ctrl.get_json()
        for view in ("Bilinear", "Terrain only", "One gain", "Four gains · nominal", "ATPRK"):
            self.assertIn(view, ctrl_json["views"])
        self.assertIn("coarse_nugget", ctrl_json["control_parameters"])

        img = self.client.get(f"/api/scene/{sid}/image/base")
        self.assertEqual(img.status_code, 200)
        self.assertEqual(img.mimetype, "image/png")

        h = self.client.get(f"/api/scene/{sid}/height/base?detail=native")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.headers.get("X-Grid-Side"), str(SIZE))
        native_heights = np.frombuffer(h.data, dtype="<f4")
        self.assertEqual(native_heights.size, SIZE * SIZE)
        self.assertTrue(np.isfinite(native_heights).all())

        exp = self.client.get(f"/api/scene/{sid}/export/base")
        self.assertEqual(exp.status_code, 200)
        self.assertIn("elevation-base.tif", exp.headers.get("Content-Disposition", ""))
        with MemoryFile(exp.data) as mem, mem.open() as ds:
            self.assertEqual((ds.width, ds.height), (SIZE, SIZE))
            self.assertEqual(ds.crs.to_string(), "EPSG:32631")

        bad_exp = self.client.get(f"/api/scene/{sid}/export/above-ground")
        self.assertEqual(bad_exp.status_code, 404)

        z = self.client.get(f"/api/scene/{sid}/meshes.zip")
        self.assertEqual(z.status_code, 200)
        with ZipFile(io.BytesIO(z.data)) as archive:
            names = set(archive.namelist())
            self.assertTrue({"aerial.png", "surface.mtl", "base.obj"}.issubset(names))
            obj_text = archive.read("base.obj").decode("utf-8")
            self.assertIn("v ", obj_text)
            self.assertIn("f ", obj_text)

    def test_relative_upload_rejects_invalid_and_succeeds_valid(self):
        bad = self.client.post(
            "/api/scene",
            data={"image": (io.BytesIO(b"not an image"), "bad.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad.status_code, 400)

        with patch("imagery.infer", side_effect=_synthetic_score), patch("imagery.infer_rgb_height", side_effect=_synthetic_score):
            ok = self.client.post(
                "/api/scene",
                data={"image": (io.BytesIO(make_png_bytes(144, 96)), "sample.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(ok.status_code, 200)
        scene = ok.get_json()
        self.assertFalse(scene["metric"])
        self.assertIsNone(scene["audit"])
        path = "/api/scene/" + scene["id"] + "/point"
        self.assertEqual(self.client.get(path + "?row=512&col=0").status_code, 400)
        self.assertEqual(self.client.get(path + "?row=1").status_code, 400)
        high_pt = self.client.get(path + "?row=200&col=200").get_json()
        low_pt = self.client.get(path + "?row=0&col=0").get_json()
        self.assertIsNone(high_pt["elevation"])
        self.assertGreater(high_pt["depth_rank"], low_pt["depth_rank"])
        stats = scene["measurements"]
        self.assertEqual(stats["source_size"], [144, 96])
        self.assertEqual(stats["working_size"], [SIZE, SIZE])
        self.assertNotIn("coarse_count", stats)
        p5, p95 = stats["score_percentiles"]
        self.assertLess(p5, p95)


if __name__ == "__main__":
    unittest.main()
