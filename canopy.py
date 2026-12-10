"""Frozen aerial land cover and a conservative canopy-reduced preview."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import NamedTuple
from urllib.request import urlopen

import numpy as np
import cv2
from scipy.ndimage import binary_dilation, binary_propagation, distance_transform_edt, gaussian_filter

from cache_paths import CACHE_ROOT
from study.reconstruction import BLOCK

REPO = "https://huggingface.co/alanoix/segformer_b0_flair_one"
REVISION = "ce3f996fd63489f9f9f40d1aea740e3fb9c3f90c"
FILES = {
    "config.json": "8875cec7d5ddf42ded1ace67839177739d319297da1f1efb07d1d7527f352f7e",
    "pytorch_model.bin": "5ea2c324b8dd46e471880a80710ee22607e143023bf3d3d489fdfb932105607a",
}
GROUND = [2, 3, 4, 10, 11, 12]  # pervious, impervious, soil, herbaceous, crops, plowed
LOCK = Lock()
BACKEND = None


class LandCover(NamedTuple):
    canopy: np.ndarray
    anchors: np.ndarray
    ground: np.ndarray
    structures: np.ndarray


def checkpoint_file(name):
    cache = CACHE_ROOT / "canopy"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / name
    expected = FILES[name]
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
        return path
    with urlopen(f"{REPO}/resolve/{REVISION}/{name}", timeout=35) as reply:
        data = reply.read(24 * 1024 * 1024)
    if sha256(data).hexdigest() != expected:
        raise OSError(f"Canopy checkpoint integrity check failed for {name}.")
    with NamedTemporaryFile(dir=cache, delete=False) as temporary:
        temporary.write(data)
    Path(temporary.name).replace(path)
    return path


def segment(rgb):
    global BACKEND
    with LOCK:
        if BACKEND is None:
            import torch
            from transformers import SegformerForSemanticSegmentation

            config_path = checkpoint_file("config.json")
            checkpoint_file("pytorch_model.bin")
            model = SegformerForSemanticSegmentation.from_pretrained(str(config_path.parent), local_files_only=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            BACKEND = torch, model.eval().to(device), device
        torch, model, device = BACKEND
        with torch.inference_mode():
            pixels = np.asarray(rgb, dtype="float32") / 255
            means = np.array([.485, .456, .406], dtype="float32")
            scales = np.array([.229, .224, .225], dtype="float32")
            pixels = ((pixels-means)/scales).transpose(2, 0, 1).copy()
            logits = model(pixel_values=torch.from_numpy(pixels)[None].to(device)).logits
            resized = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear",
                                                      align_corners=False)
            return resized.softmax(dim=1)[0].cpu().numpy()


def land_cover(probabilities):
    tree = probabilities[6] + probabilities[7]
    building = probabilities[1]
    ground = probabilities[GROUND].sum(axis=0)
    canopy = (tree >= .5) & (building < .25)
    anchors = (~canopy) & (tree < .17) & (building < .2) & (ground >= .65)
    structures = (building >= .45) & (building >= ground)
    return LandCover(canopy, anchors, ground, structures)


def roof_cover(rgb, original, mirrored, pixel_size=None):
    """Use a wider field of view to reconnect sections of the same roof."""
    # At survey resolutions close to the 20 cm training imagery, another
    # downsampling pass can collapse a row of small buildings into one roof.
    if pixel_size is not None and pixel_size >= .15:
        return land_cover(original)
    canopy, anchors, ground, seeds = land_cover((original + mirrored) * .5)
    if not seeds.any():
        return LandCover(canopy, anchors, ground, seeds)
    height, width = seeds.shape
    overview = cv2.resize(rgb, (max(32, width//2), max(32, height//2)), interpolation=cv2.INTER_AREA)
    probability = cv2.resize(segment(overview)[1], (width, height), interpolation=cv2.INTER_LINEAR)
    candidates = (probability >= .65) & ~canopy
    # Require native-scale evidence in each overview region. An isolated
    # coarse prediction cannot introduce a new building.
    count, regions = cv2.connectedComponents(candidates.astype("uint8"))
    area = np.bincount(regions.ravel(), minlength=count)
    overlap = np.bincount(regions[seeds], minlength=count)
    # The wide-context pass is for large fragmented roofs. Separate small
    # houses can collapse into a single patch at half resolution.
    _, native = cv2.connectedComponents(seeds.astype("uint8"))
    supported = np.zeros(count, dtype=bool)
    for idx in np.flatnonzero((area >= .025 * seeds.size) & (overlap >= .18 * area)):
        if idx == 0:
            continue
        pieces = np.bincount(native[regions == idx])[1:]
        supported[idx] = np.count_nonzero(pieces >= max(24, .015 * area[idx])) >= 2
    supported[0] = False
    roofs = seeds | supported[regions]
    return LandCover(canopy, anchors & ~roofs, ground, roofs)


def vegetation_masks(rgb, probabilities, mirrored=None):
    """Average tree evidence across two orientations; admit shrubs by agreement."""
    if mirrored is None:
        mirrored = segment(rgb[:, ::-1])[:, :, ::-1]
    trees = .5 * (probabilities[6:8].sum(axis=0) + mirrored[6:8].sum(axis=0))
    brush = np.minimum(probabilities[8], mirrored[8])
    roof = np.maximum(probabilities[1], mirrored[1])
    grass = .5 * (probabilities[10:12].sum(axis=0) + mirrored[10:12].sum(axis=0))
    eligible = (roof < .15) & (grass < .40)
    red, green, blue = rgb.astype("float32").transpose(2, 0, 1)
    green_edge = green > .52 * (red + blue)
    trees = eligible & (trees >= .50)
    shrub_centres = eligible & (brush >= .65) & green_edge
    shrub_edges = eligible & (brush >= .40) & green_edge
    shrubs = binary_propagation(shrub_centres, mask=shrub_edges) & ~trees
    herbaceous = np.minimum(probabilities[10], mirrored[10]) >= .50
    return trees, shrubs, herbaceous & (roof < .15) & ~trees & ~shrubs


def foliage_layer(rgb, footprint, cover, relief):
    """Build a display layer. RGB is inferred ground tone; alpha stores footprint,
    local ground support and visible crown-sample bits (1, 2 and 4)."""
    _, anchors, confidence, _ = cover
    result = np.zeros((*relief.shape, 4), dtype="uint8")
    if not footprint.any():
        return result

    # Infer ground appearance only from nearby ground evidence outside the crowns.
    ground = np.where(anchors & ~footprint, confidence, 0.)
    def local(values):
        return gaussian_filter(values, sigma=8, radius=24, mode="constant")
    support = local(ground)
    supported = footprint & (support > .10)
    for band in range(3):
        totals = local(ground * rgb[..., band])
        result[..., band][supported] = np.rint(totals[supported] / support[supported]).clip(0, 255)

    # A monocular raster often tapers smoothly to zero across a crown boundary.
    # Only draw elevated samples supported locally as crown tops. Never raise one.
    mass = local(footprint.astype("float32"))
    crown_mean = local(np.where(footprint, relief, 0.)) / np.maximum(mass, 1e-6)
    floor = max(1e-8, .005 * np.percentile(relief, 99))
    raised = footprint & (crown_mean > floor)
    tops = raised & (relief > np.maximum(floor, .55 * crown_mean))
    result[..., 3] = raised.astype("uint8") + 2*(supported & raised).astype("uint8") + 4*tops.astype("uint8")
    return result


def preview(grid, cover):
    """Replace supported tree pixels only. Leave poorly supported canopy as NoData."""
    canopy, anchors, ground, _ = cover
    weights = np.where(anchors & ~canopy, ground, 0.)
    # Only draw from nearby non-building, non-canopy land-cover evidence.
    # Both a finite radius and minimum support matter along a large woodland edge.
    support = gaussian_filter(weights, sigma=6, radius=18, mode="constant")
    numerator = gaussian_filter(grid * weights, sigma=6, radius=18, mode="constant")
    filled = canopy & (support >= .12)
    unresolved = canopy & ~filled
    result = grid.copy()
    result[filled] = numerator[filled] / support[filled]
    result[unresolved] = np.nan
    return result, canopy, filled


def above_ground(values, cover, metric):
    """Subtract an estimated ground field without cutting the source surface into masks."""
    canopy, anchors, confidence, structures = cover
    objects = canopy | structures
    # Ground labels near object edges can include fragments of a roof or canopy.
    anchors = anchors & ~binary_dilation(objects, iterations=3)
    rows, columns = values.shape
    block = BLOCK
    samples = []
    for row in range(0, rows, block):
        for column in range(0, columns, block):
            window = np.s_[row:row+block, column:column+block]
            y, x = np.nonzero(anchors[window])
            if len(y) >= 20:
                samples.append((np.median(x)+column, np.median(y)+row,
                                np.median(values[window][y, x])))
    if len(samples) < 4:
        return None, {"reason": "Too little visible ground to estimate above-ground relief."}
    x, y, z = np.array(samples).T
    design = np.column_stack((np.ones(len(z)), x/columns, y/rows))
    if np.linalg.matrix_rank(design) < 3:
        return None, {"reason": "Visible ground is too narrowly distributed for a ground reference."}
    weights = np.ones_like(z)
    for _ in range(5):
        coeff = np.linalg.lstsq(design * weights[:, None], z * weights, rcond=None)[0]
        residual = z - design @ coeff
        centre = np.median(residual)
        width = max(1e-8, 2.5 * np.median(np.abs(residual-centre)))
        weights = np.sqrt(np.minimum(1., width/np.maximum(np.abs(residual-centre), 1e-8)))
    y, x = np.ogrid[:rows, :columns]
    trend = coeff[0] + coeff[1] * x/columns + coeff[2] * y/rows
    offset = values - trend
    ground_offsets = offset[anchors]
    centre = np.median(ground_offsets)
    deviation = np.median(np.abs(ground_offsets-centre))
    lower, upper = np.percentile(values, [5, 95])
    scale = max(float(upper-lower), 1e-8)
    # Limit the influence of ground labels that contain an elevated object.
    limit = max(5. * deviation, .02 * scale)
    error = offset-centre
    consistent = np.abs(error) <= limit
    weights = np.where(anchors & consistent, confidence, 0.)
    support = gaussian_filter(weights, sigma=20, radius=60, mode="constant")
    local = gaussian_filter(weights * error, sigma=20, radius=60, mode="constant")
    # Blend to the robust scene-wide trend as local support runs out. The same
    # raster stays connected across roofs, sparse ground and class boundaries.
    ground = trend + centre + local / (support + .035)
    height = np.maximum(0., values-ground)
    ground_height = height[anchors & consistent]
    noise = max(1e-8, min(.04 * scale, float(np.percentile(ground_height, 80))))
    relief = height * np.clip(height/noise-1., 0., 1.)
    if not metric:
        relief /= max(scale, float(relief.max()))
    limited = (distance_transform_edt(weights == 0) > 56) | (support < .025)
    return relief, {"ground_fraction": float(anchors.mean()),
                    "weak_ground_fraction": float((objects & limited).mean())}
