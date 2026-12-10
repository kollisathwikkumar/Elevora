"""Local web application for the elevation reconstruction study."""
from collections import OrderedDict
from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import re
from threading import Lock
from urllib.parse import urlparse
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

# Both bundled inference paths use PyTorch.
os.environ.setdefault("USE_TF", "0")

from flask import Flask, abort, jsonify, request, send_file
import numpy as np
from PIL import Image, UnidentifiedImageError
from waitress import serve

from canopy import above_ground, foliage_layer, roof_cover, preview, segment, vegetation_masks
from scene_objects import building_at, scene_objects
from imagery import DEPTH_MODELS, FUSED_MODEL, footprint_grid, geotiff, infer, infer_rgb_height, metric_window, rgb_image, terrain_grid
from rgb_roofs import rgb_roof_mask
from solver import BLOCK, COUNT, MetricFit, SIZE, STUDY, query_stats, ranks

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder="web", static_url_path="/web")
app.config["MAX_CONTENT_LENGTH"] = 140 * 1024**2
sessions = OrderedDict()
sessions_lock = Lock()
PALETTE = np.array([[14, 29, 58], [28, 59, 95], [32, 103, 129], [49, 145, 150],
                    [128, 182, 156], [210, 214, 161], [250, 237, 187]], dtype=float)
EXPORTABLE_VIEWS = frozenset({"rank", "base", "alternative", "coarse", "Bilinear",
                              "Terrain only", "One gain", "Four gains · nominal", "ATPRK"})
CSP = (
    "default-src 'self'; "
    "script-src 'self' 'sha256-ylCFcgb7+7TmAYl3Fvb/KKLYr2beZ3f+hKmKp8MzVg8='; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob: https://assets.21st.dev; "
    "media-src 'self' https://assets.21st.dev; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'self'"
)


@dataclass
class Scene:
    name: str
    rgb: np.ndarray
    score: np.ndarray
    geo: dict
    coarse: np.ndarray | None = None
    texture: np.ndarray | None = None
    source_size: tuple[int, int] | None = None
    depth_variant: str = "small"
    footprints: np.ndarray | None = None
    terrain: np.ndarray | None = None
    rgb_roof_mode: str = "surroundings"
    lock: Lock = field(default_factory=Lock)

    def __post_init__(self):
        if self.texture is None:
            self.texture = self.rgb
        self.fit = MetricFit(self.score, self.coarse) if self.coarse is not None else None
        self.rank = self.fit.rank if self.fit else ranks(self.score)
        self.pair = None
        self.audit = None
        self.controls = None
        self.canopy = None
        self.foliage = None
        self.objects = None
        self.filled = None
        self.ground = None
        self.images = {}
        self.revision = 0
        self.views = {"rank": self.rank}
        rows, cols = self.rank.shape
        self.measurements = {"working_size": [cols, rows]}
        if self.fit:
            self.measurements["coarse_count"] = int(self.coarse.size)
            self.views["base"] = self.fit.base
            self.views["coarse"] = np.pad(
                np.repeat(np.repeat(self.coarse, BLOCK, axis=0), BLOCK, axis=1),
                BLOCK, constant_values=np.nan,
            )
            self.set_audit(self.fit.pairs[0], 2.)
            core = self.fit.base[32:-32, 32:-32]
            finite = core[np.isfinite(core)]
            self.scale = list(map(float, np.percentile(finite, [1, 99]))) if finite.size else [0.0, 1.0]
            if not np.isfinite(self.scale).all() or self.scale[0] >= self.scale[1]:
                center = self.scale[0] if np.isfinite(self.scale[0]) else 0.0
                self.scale = [center - 1.0, center + 1.0]
        else:
            finite = self.score[np.isfinite(self.score)]
            self.measurements["source_size"] = self.source_size
            self.measurements["score_percentiles"] = (
                np.percentile(finite, [5, 95]).tolist() if finite.size else None
            )

    def set_audit(self, pair, cap):
        self.pair = pair
        alternative, detail = self.fit.audit(pair, cap)
        self.audit = {**detail, "pair": [list(map(int, point)) for point in pair], "cap": cap}
        self.views.pop("alternative", None)
        self.views.pop("difference", None)
        self.images.pop("alternative", None)
        self.images.pop("difference", None)
        if alternative is not None:
            self.views["alternative"] = alternative
            self.views["difference"] = alternative - self.fit.base
        self.revision += 1

    def summary(self, sid):
        pairs = [list(map(list, pair)) for pair in self.fit.pairs] if self.fit else []
        canopy = None
        if self.canopy is not None:
            canopy = {"tree_fraction": float(self.canopy.mean()),
                      "filled_fraction": float(self.filled.mean()),
                      "unresolved_fraction": float((self.canopy & ~self.filled).mean())}
            if self.pair:
                stats = query_stats(self.canopy, self.pair)
                canopy["pair_fractions"] = [stats["high"], stats["low"]]
        checkpoint, revision = DEPTH_MODELS[self.depth_variant]
        return {"id": sid, "name": self.name, "metric": self.fit is not None, "geo": self.geo,
                "depth_model": {"variant": self.depth_variant, "checkpoint": checkpoint, "revision": revision},
                "rgb_roof_mode": self.rgb_roof_mode if self.fit is None else None,
                "audit": self.audit, "pairs": pairs,
                "scale": self.scale if self.fit else [0, 1], "views": list(self.views),
                "revision": self.revision, "canopy": canopy, "ground": self.ground,
                "measurements": self.measurements}


def register(scene):
    sid = uuid4().hex
    with sessions_lock:
        sessions[sid] = scene
        if len(sessions) > 6:
            sessions.popitem(last=False)
    return jsonify(scene.summary(sid))


def get_scene(sid):
    with sessions_lock:
        if sid not in sessions:
            abort(404, "This local session expired. Load the scene again.")
        sessions.move_to_end(sid)
        return sessions[sid]


@app.before_request
def verify_same_origin():
    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return None
    sec_fetch = request.headers.get("Sec-Fetch-Site")
    if sec_fetch and sec_fetch not in {"same-origin", "same-site", "none"}:
        abort(403, "Cross-site requests are not allowed.")
    origin = request.headers.get("Origin") or request.headers.get("Referer")
    if origin:
        parsed = urlparse(origin)
        if parsed.scheme not in {"http", "https"} or parsed.netloc != request.host:
            abort(403, "Cross-origin requests are not allowed.")
    return None


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("Content-Security-Policy", CSP)
    return response


@app.errorhandler(ValueError)
@app.errorhandler(np.linalg.LinAlgError)
def bad_input(error):
    return jsonify(error=str(error)), 400


@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(413)
def http_error(error):
    return jsonify(error=error.description), error.code


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/health")
def health():
    return jsonify(application="elevation-studio", name="elevora", paper_grid=SIZE)


@app.post("/api/scene")
def upload():
    image = request.files.get("image")
    coarse_file = request.files.get("coarse")
    roof_mode = request.form.get("rgb_roof_mode", "surroundings")
    if roof_mode not in {"continuous", "surroundings", "local_rows"}:
        raise ValueError("Choose an available roof outline mode.")
    variant = request.form.get("depth_model", "auto")
    if variant == "auto":
        variant = "fused" if not coarse_file and FUSED_MODEL.is_file() else "small"
    if variant not in DEPTH_MODELS:
        raise ValueError("Choose an available depth model.")
    if not image or not image.filename:
        raise ValueError("Choose an aerial image first.")
    payload = image.read()
    if not payload:
        raise ValueError("The selected image file is empty.")
    coarse = None
    footprints = terrain = None
    footprints_file = request.files.get("footprints")
    terrain_file = request.files.get("terrain")
    source_size = None
    if coarse_file and coarse_file.filename:
        coarse_payload = coarse_file.read()
        if not coarse_payload:
            raise ValueError("The selected coarse DSM file is empty.")
        rgb, coarse, geo, texture = metric_window(payload, coarse_payload)
        if footprints_file:
            footprints = footprint_grid(footprints_file.read(), geo)
        if terrain_file:
            terrain = terrain_grid(terrain_file.read(), geo)
        input_rgb = rgb
    else:
        if footprints_file or terrain_file:
            raise ValueError("Add an RGB GeoTIFF and coarse DSM to align mapped footprints or terrain.")
        try:
            input_rgb, source_size, texture = rgb_image(payload)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError, MemoryError) as error:
            raise ValueError("Use a readable PNG, JPEG, WebP or TIFF image.") from error
        rgb = np.asarray(Image.fromarray(input_rgb).resize((SIZE, SIZE), Image.Resampling.LANCZOS))
        width, height = source_size
        geo = {"width": 1., "depth": height/width, "metres": False, "crs": None}
    try:
        score = infer_rgb_height(input_rgb) if coarse is None and variant == "fused" else infer(input_rgb, variant)
    except (OSError, RuntimeError, MemoryError) as error:
        app.logger.exception("Frozen inference failed")
        return jsonify(error="The frozen model could not run. Check the local server log and model cache."), 503
    return register(Scene(Path(image.filename).stem, rgb, score, geo, coarse, texture=texture,
                          source_size=source_size, depth_variant=variant, footprints=footprints, terrain=terrain,
                          rgb_roof_mode=roof_mode))


@app.post("/api/scene/<sid>/audit")
def audit(sid):
    scene = get_scene(sid)
    body = request.get_json(silent=True) or {}
    if not scene.fit:
        raise ValueError("Load a coarse DSM to audit metric contrasts.")
    points = body.get("pair")
    if (not isinstance(points, list) or len(points) != 2 or
        any(not isinstance(pt, list) or len(pt) != 2 or
            any(type(n) is not int or not 0 <= n < COUNT for n in pt) for pt in points)
        or points[0] == points[1]):
        raise ValueError("Choose two distinct regions within the observation area.")
    try:
        cap = float(body.get("cap"))
    except (ValueError, TypeError) as error:
        raise ValueError("Enter a contrast cap in metres.") from error
    if not np.isfinite(cap) or not 0 <= cap <= 10000:
        raise ValueError("The contrast cap must be between 0 and 10,000 metres.")
    with scene.lock:
        scene.set_audit(points, cap)
        return jsonify(scene.summary(sid))


@app.post("/api/scene/<sid>/controls")
def controls(sid):
    scene = get_scene(sid)
    if not scene.fit:
        raise ValueError("Metric controls require coarse elevation measurements.")
    with scene.lock:
        if scene.controls is None:
            values, scene.controls = scene.fit.controls()
            scene.views.update(values)
        summary = scene.summary(sid)
        summary["control_parameters"] = scene.controls
        return jsonify(summary)


def roof_analysis_image(scene):
    if scene.fit is not None or scene.texture.shape[0] == scene.texture.shape[1]:
        return scene.rgb
    h, w = scene.texture.shape[:2]
    factor = SIZE / max(h, w)
    size = max(1, round(w*factor)), max(1, round(h*factor))
    return np.asarray(Image.fromarray(scene.texture).resize(size, Image.Resampling.LANCZOS))


def scene_land_cover(scene, image=None):
    """Detect in image coordinates, then map masks onto the square numerical grid."""
    if image is None:
        image = roof_analysis_image(scene)
    crop = None
    if image.shape[:2] != scene.rgb.shape[:2]:
        rows, cols = image.shape[:2]
        # SegFormer needs a short edge of at least 32 px. Ordinary rectangular
        # images can be segmented directly without inventing reflected neighbours.
        extra_y, extra_x = max(0, 32-rows), max(0, 32-cols)
        y, x = extra_y//2, extra_x//2
        image = np.pad(image, ((y, extra_y-y), (x, extra_x-x), (0, 0)), mode="reflect")
        crop = np.s_[y:y+rows, x:x+cols]
    original = segment(image)
    mirrored = segment(image[:, ::-1])[:, :, ::-1]
    pixel_size = max(scene.geo["width"], scene.geo["depth"]) / SIZE if scene.fit else None
    cover = roof_cover(image, original, mirrored, pixel_size)
    trees, shrubs, grass = vegetation_masks(image, original, mirrored)
    foliage = trees | shrubs
    cover = (foliage, cover[1] & ~foliage, *cover[2:])
    roofs = None if scene.fit else rgb_roof_mask(image, original, mirrored, cover, foliage)
    if crop is not None:
        def restore(grid):
            image = Image.fromarray(grid[crop])
            resample = Image.Resampling.NEAREST if grid.dtype == bool else Image.Resampling.BILINEAR
            return np.asarray(image.resize((SIZE, SIZE), resample))
        cover = tuple(restore(grid) for grid in cover)
        trees, shrubs, grass, roofs = map(restore, (trees, shrubs, grass, roofs))
    return cover, trees, shrubs, grass, roofs


@app.post("/api/scene/<sid>/canopy")
@app.post("/api/scene/<sid>/ground")
def inspect_land_cover(sid):
    scene = get_scene(sid)
    with scene.lock:
        if scene.canopy is None:
            key = "base" if scene.fit else "rank"
            try:
                analysis_rgb = roof_analysis_image(scene)
                cover, trees, shrubs, grass, roof_mask = scene_land_cover(scene, analysis_rgb)
                seam_rgb = analysis_rgb if scene.rgb_roof_mode != "continuous" else None
                local_rows = scene.fit is None and scene.rgb_roof_mode == "local_rows"
                foliage = trees | shrubs
                result, detected, filled = preview(scene.views[key], cover)
                values = scene.fit.base if scene.fit else scene.score
                prior = None
                if scene.terrain is not None:
                    grounded = np.maximum(0., values - scene.terrain)
                    details = {"source": "Supplied bare-earth DTM", "ground_fraction": float(cover[1].mean())}
                elif scene.fit is None and scene.depth_variant == "fused":
                    # The checkpoint already predicts height above ground. Subtracting
                    # another ground field can erase vegetation across a wooded tile.
                    height = np.maximum(0., values)
                    prior = height
                    grounded = height / max(1e-8, float(height.max()))
                    details = {"ground_fraction": float(cover[1].mean()),
                               "source": "FusedSeg-HE image-only height prior"}
                else:
                    grounded, details = above_ground(values, cover, scene.fit is not None)
                if grounded is not None:
                    scene.foliage = foliage_layer(scene.rgb, foliage, cover, grounded)
                    scene.objects, scene.object_mask = scene_objects(scene.rgb, cover, trees, grounded, shrubs, grass,
                                                                     footprints=scene.footprints,
                                                                     roof_mask=roof_mask, height_prior=prior,
                                                                     analysis_rgb=seam_rgb, local_rows=local_rows)
                elif roof_mask is not None:
                    # RGB outlines can still be inspected when a relative backbone
                    # cannot establish a visible-ground reference.
                    empty = np.zeros_like(values)
                    scene.objects, scene.object_mask = scene_objects(scene.rgb, cover, trees, empty, shrubs, grass,
                                                                     roof_mask=roof_mask, analysis_rgb=seam_rgb,
                                                                     local_rows=local_rows)
                if roof_mask is not None:
                    roofs = scene.objects["buildings"]
                    details["roof_count"] = len(roofs)
                    if seam_rgb is not None:
                        groups = [r["attached_group"] for r in roofs if "attached_group" in r]
                        details["inferred_dividers"] = len(groups) - len(set(groups))
                    if prior is not None:
                        heights = [r["estimated_height_m"] for r in roofs if r.get("estimated_height_m") is not None]
                        details["roof_heights_m"] = {"count": len(heights), "median": float(np.median(heights)) if heights else None}
            except (OSError, RuntimeError) as error:
                app.logger.exception("Land-cover inspection failed")
                return jsonify(error="Ground and canopy inspection could not run. Check the checkpoint cache or retry."), 503
            scene.canopy, scene.filled = detected, filled
            scene.ground = details
            if grounded is not None:
                scene.views["above-ground"] = grounded
            scene.views["canopy-preview"] = result
            scene.revision += 1
        return jsonify(scene.summary(sid))


@app.get("/api/scene/<sid>/foliage")
def foliage(sid):
    scene = get_scene(sid)
    with scene.lock:
        if scene.foliage is None:
            abort(404, "This scene has no ground-relative vegetation layer.")
        return app.response_class(scene.foliage.tobytes(), mimetype="application/octet-stream")


@app.get("/api/scene/<sid>/objects")
def objects(sid):
    scene = get_scene(sid)
    with scene.lock:
        if scene.objects is None:
            abort(404, "No local ground reference is available.")
        return jsonify(scene.objects)


def canopy_image(scene, texture=False):
    if scene.canopy is None:
        abort(404, "Run canopy inspection first.")
    if texture:
        colors = Image.fromarray(scene.texture).copy()
        for mask, tint in ((scene.filled, (65, 173, 170)), (scene.canopy & ~scene.filled, (239, 173, 99))):
            opacity = Image.fromarray(mask.astype("uint8") * 184).resize(colors.size, Image.Resampling.NEAREST)
            colors.paste(tint, (0, 0, *colors.size), opacity)
        return np.asarray(colors)
    colors = scene.rgb.astype(float)
    alpha = .64
    colors[scene.filled] = (1-alpha)*colors[scene.filled] + alpha*np.array([65, 173, 170])
    unresolved = scene.canopy & ~scene.filled
    colors[unresolved] = .28*colors[unresolved] + .72*np.array([239, 173, 99])
    return colors.round().astype("uint8")


def paint(scene, key):
    if key == "roof-outlines" and scene.objects is not None:
        import cv2
        photo = scene.rgb.copy()
        for roof in scene.objects["buildings"]:
            rings = [np.rint(r).astype("int32") for r in roof["rings"]]
            cv2.polylines(photo, rings, True, (25, 30, 34), 3, cv2.LINE_AA)
            cv2.polylines(photo, rings, True, (255, 222, 103), 1, cv2.LINE_AA)
        return photo
    if key == "object-ground" and scene.objects is not None:
        import cv2
        mask = cv2.dilate(scene.object_mask, np.ones((5,5), dtype="uint8"))
        if not mask.any():
            return scene.texture
        try:
            filled = cv2.inpaint(scene.rgb, mask, 4, cv2.INPAINT_TELEA)
        except cv2.error:
            return scene.texture
        photo = Image.fromarray(scene.texture).copy()
        photo.paste(Image.fromarray(filled).resize(photo.size, Image.Resampling.BILINEAR),
                    mask=Image.fromarray(mask*255).resize(photo.size, Image.Resampling.BILINEAR))
        return np.asarray(photo)
    if key == "texture":
        return scene.texture
    if key == "rgb":
        return scene.rgb
    if key in {"canopy-mask", "canopy-texture"}:
        return canopy_image(scene, key == "canopy-texture")
    if key not in scene.views:
        abort(404, "This view is unavailable for the current scene.")
    grid = scene.views[key]
    if key == "difference":
        finite_abs = np.abs(grid[np.isfinite(grid)])
        high = max(float(np.percentile(finite_abs, 99)), .01) if finite_abs.size else .01
        scale = (-high, high)
        palette = np.array([[30, 58, 187], [233, 237, 238], [151, 48, 19]])
    else:
        relative = key == "rank" or not scene.fit
        scale = (0, 1) if relative else scene.scale
        palette = PALETTE
    valid = np.isfinite(grid)
    span = max(float(scale[1] - scale[0]), 1e-12)
    values = np.clip((np.where(valid, grid, scale[0])-scale[0]) / span, 0, 1)
    colors = np.stack([np.interp(values, np.linspace(0, 1, len(palette)), palette[:, i])
                       for i in range(3)], axis=-1).astype("uint8")
    colors[~valid] = [20, 28, 39]
    return colors


def png(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return stream.getvalue()


@app.get("/api/scene/<sid>/image/<key>")
def image(sid, key):
    scene = get_scene(sid)
    with scene.lock:
        if key not in scene.images:
            scene.images[key] = png(paint(scene, key))
        return send_file(io.BytesIO(scene.images[key]), mimetype="image/png", max_age=3600)


@app.get("/api/scene/<sid>/height/<key>")
def height(sid, key):
    scene = get_scene(sid)
    with scene.lock:
        grid = scene.views.get(key)
        if grid is None or key in {"coarse", "difference"}:
            abort(404, "This view has no usable mesh.")
        if key == "ATPRK":
            grid = np.pad(grid[32:-32, 32:-32], 32, mode="edge")
        if not np.isfinite(grid).any():
            raise ValueError("There are no supported elevations for this preview.")
        relative = key == "rank" or not scene.fit
        if relative or key == "above-ground":
            origin = 0.
        else:
            # Shared display datum for metric surfaces. The independent base sits below it.
            surfaces = (value for name, value in scene.views.items()
                        if name not in {"rank", "difference", "coarse", "above-ground"}
                        and np.isfinite(value).any())
            origin = min(float(np.nanmin(value)) for value in surfaces)
        if request.args.get("detail") == "native":
            # Subtract in double precision before packing. NaN retains NoData.
            response = app.response_class((grid-origin).astype("<f4").tobytes(), mimetype="application/octet-stream")
            response.headers["X-Grid-Side"] = str(SIZE)
            response.headers["X-Height-Origin"] = str(origin)
            return response
        sample_indices = np.linspace(0, SIZE-1, 121).round().astype(int)
        mesh = grid[np.ix_(sample_indices, sample_indices)]
        valid = np.isfinite(mesh)
        return jsonify(side=len(mesh), height=np.where(valid, mesh, origin).round(6).ravel().tolist(),
                       origin=origin, valid=valid.ravel().tolist() if not valid.all() else None)


@app.get("/api/scene/<sid>/point")
def point_reading(sid):
    scene = get_scene(sid)
    row = request.args.get("row", type=int)
    col = request.args.get("col", type=int)
    rows, cols = scene.rank.shape
    if row is None or col is None or not (0 <= row < rows and 0 <= col < cols):
        raise ValueError("Choose a pixel inside the reconstruction grid.")
    with scene.lock:
        def sample(key):
            grid = scene.views.get(key)
            if grid is None or not np.isfinite(grid[row, col]):
                return None
            return float(grid[row, col])

        roof = building_at(scene.objects["buildings"], col, row) if scene.objects else None
        pixel_estimate = None
        if scene.fit is None and scene.depth_variant == "fused":
            value = float(scene.score[row, col])
            if np.isfinite(value) and value > .1:
                pixel_estimate = value
        return jsonify(row=row, col=col, metric=scene.fit is not None,
                       elevation=sample("base"), depth_rank=sample("rank"),
                       modeled_roof_height=roof["height"] if roof else None,
                       estimated_height_m=roof.get("estimated_height_m") if roof else None,
                       rgb_surface_height_m=pixel_estimate,
                       roof_height_unavailable=roof.get("unavailable_reason") if roof else None,
                       roof_obscured=bool(roof and roof["height"] is None and roof.get("footprint_id") is not None),
                       above_ground=sample("above-ground"))


@app.get("/api/scene/<sid>/export/<key>")
def export_grid(sid, key):
    scene = get_scene(sid)
    with scene.lock:
        if key not in EXPORTABLE_VIEWS or key not in scene.views:
            abort(404, "That raster is unavailable.")
        encoded = geotiff(scene.views[key], scene.geo, relative=key == "rank")
    safe_key = re.sub(r"[^A-Za-z0-9_-]+", "-", key).strip("-") or "raster"
    return send_file(io.BytesIO(encoded), mimetype="image/tiff", as_attachment=True,
                     download_name=f"elevation-{safe_key}.tif")


@app.get("/api/scene/<sid>/audit.json")
def export_audit(sid):
    scene = get_scene(sid)
    with scene.lock:
        summary = scene.summary(sid)
    response = jsonify(summary)
    response.headers["Content-Disposition"] = 'attachment; filename="elevation-audit.json"'
    return response


@app.get("/api/scene/<sid>/meshes.zip")
def meshes(sid):
    scene = get_scene(sid)
    output = io.BytesIO()
    with scene.lock, ZipFile(output, "w", ZIP_DEFLATED) as archive:
        origin = scene.scale[0] if scene.fit else 0.
        keys = [key for key in ("base", "alternative") if key in scene.views] if scene.fit else ["rank"]
        steps = np.linspace(0, SIZE-1, 121).round().astype(int)
        knots = steps / (SIZE-1)
        archive.writestr("aerial.png", png(scene.texture))
        archive.writestr("surface.mtl", "newmtl aerial\nKd 1 1 1\nmap_Kd aerial.png\n")
        archive.writestr("README.txt", f"Y is up. Add {origin:.9f} to vertex Y to recover the vertical origin. "
                         "Use the full raster for area-average verification. Image-only coordinates are relative.\n")
        for key in keys:
            grid = scene.views[key]
            lines = ["mtllib surface.mtl", "usemtl aerial"]
            lines.extend(f"v {x*scene.geo['width']:.7f} {grid[r,c]-origin:.8f} {z*scene.geo['depth']:.7f}"
                         for r, z in zip(steps, knots) for c, x in zip(steps, knots))
            lines.extend(f"vt {x:.7f} {1-z:.7f}" for z in knots for x in knots)
            n = len(steps)
            for i in range(n-1):
                for j in range(n-1):
                    a = i*n+j+1
                    b, c, d = a+1, a+n, a+n+1
                    lines.extend(f"f {u}/{u} {v}/{v} {w}/{w}" for u, v, w in ((a,c,b),(b,c,d)))
            archive.writestr(f"{key}.obj", "\n".join(lines) + "\n")
    output.seek(0)
    return send_file(output, mimetype="application/zip", as_attachment=True,
                     download_name="elevation-meshes.zip")


@app.get("/api/paper")
def paper():
    return send_file(STUDY / "manuscript.pdf", mimetype="application/pdf")


@app.get("/api/study-files")
def study_files():
    return send_file(STUDY / "Study source and results.zip", as_attachment=True)


if __name__ == "__main__":
    port = int(os.environ.get("ELEVATION_STUDIO_PORT", "8765"))
    print(f"Elevora · http://127.0.0.1:{port}/", flush=True)
    serve(app, host="127.0.0.1", port=port, threads=4, max_request_body_size=app.config["MAX_CONTENT_LENGTH"])
