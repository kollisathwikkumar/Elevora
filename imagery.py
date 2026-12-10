"""Decode aerial imagery, preserve the observation support, and run frozen inference."""
import io
import json
import os
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image, ImageOps
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.env import set_proj_data_search_path
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.features import rasterize
from rasterio.fill import fillnodata
from rasterio.warp import reproject, transform_geom
from rasterio.windows import Window, from_bounds as source_window

from cache_paths import FUSED_MODEL, FUSED_REVISION, huggingface_cache_dir as cache_dir
from study.reconstruction import COARSE_SIDE, SIZE

DEPTH_MODELS = {
    "fused": ("Furkangultekin/FusedHE (DFC2023)", FUSED_REVISION),
    "small": ("depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99"),
    "base": ("depth-anything/Depth-Anything-V2-Base-hf", "b1958afc87fb45a9e3746cb387596094de553ed8"),
}
TEXTURE_LIMIT = 4096
WINDOW_CELLS = COARSE_SIDE + 2
Image.MAX_IMAGE_PIXELS = 80_000_000
model_lock = Lock()
backend = None

# Use the wheel's matching PROJ database when it is bundled. Other Windows GIS
# installations can set a machine-level PROJ_LIB for an incompatible version.
wheel_proj = Path(rasterio.__file__).parent / "proj_data"
if (wheel_proj / "proj.db").is_file():
    os.environ["PROJ_DATA"] = str(wheel_proj)
    os.environ["PROJ_LIB"] = str(wheel_proj)
    set_proj_data_search_path(str(wheel_proj))


def _percentile_bounds(arr):
    finite = arr[np.isfinite(arr)]
    return np.percentile(finite, [1, 99]) if finite.size else (0.0, 1.0)


def _scale_uint8(arr, low, high):
    return np.clip((np.where(np.isfinite(arr), arr, low) - low) * (255.0 / max(float(high - low), 1e-6)), 0, 255).astype("uint8")


def fused_score(rgb, torch, model, device):
    # The published inference loader reads OpenCV colour order and scales by 255.
    pixels = torch.from_numpy(np.ascontiguousarray(rgb[..., ::-1])).permute(2, 0, 1)
    image = pixels[None].to(device=device, dtype=torch.float32) / 255.
    h, w = rgb.shape[:2]
    image = torch.nn.functional.pad(image, (0, max(0, SIZE - w), 0, max(0, SIZE - h)))
    height, width = image.shape[-2:]
    sums = image.new_zeros((height, width))
    counts = torch.zeros_like(sums)

    def starts(length):
        return [*range(0, length - SIZE, 312), length - SIZE]

    for y in starts(height):
        for x in starts(width):
            window = (slice(y, y + SIZE), slice(x, x + SIZE))
            result = model(image[..., window[0], window[1]])[0, 0]
            sums[window] += result
            counts[window] += 1
    score = (sums[:h, :w] / counts[:h, :w])[None, None]
    return torch.nn.functional.interpolate(score, size=(SIZE, SIZE), mode="bilinear",
                                           align_corners=False)[0, 0].cpu().numpy()


def infer(rgb, variant="small"):
    global backend
    with model_lock:
        if backend is None or backend[0] != variant:
            import torch

            backend = None
            checkpoint, revision = DEPTH_MODELS[variant]
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if variant == "fused":
                if not FUSED_MODEL.is_file():
                    raise ValueError("Prepare the optional checkpoint first with python prepare_fused.py (see README).")
                processor = None
                model = torch.jit.load(str(FUSED_MODEL), map_location=device).eval()
            else:
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation

                options = {"revision": revision, "cache_dir": cache_dir()}
                processor = AutoImageProcessor.from_pretrained(checkpoint, **options)
                model = AutoModelForDepthEstimation.from_pretrained(checkpoint, **options).to(device).eval()
            backend = (variant, torch, processor, model, device)
        _, torch, processor, model, device = backend
        with torch.inference_mode():
            if variant == "fused":
                return fused_score(rgb, torch, model, device)
            batch = processor(images=rgb, return_tensors="pt").to(device)
            score = model(**batch).predicted_depth[:, None]
            score = torch.nn.functional.interpolate(
                score, size=(SIZE, SIZE), mode="bicubic", align_corners=False
            )
        return score[0, 0].cpu().numpy()


def infer_rgb_height(rgb):
    """Estimate metres above ground from aerial RGB using the frozen FusedSeg-HE prior."""
    height, width = rgb.shape[:2]
    accumulated = np.zeros((SIZE, SIZE), dtype="float32")
    # Resample by image extent so resizing the same PNG does not redefine the
    # apparent scene scale. The two context sizes cover different roof sizes.
    for long_edge in (160, 256):
        factor = long_edge / max(height, width)
        rows = max(1, round(height * factor))
        cols = max(1, round(width * factor))
        interpolation = cv2.INTER_AREA if factor <= 1 else cv2.INTER_LINEAR
        view = cv2.resize(rgb, (cols, rows), interpolation=interpolation)
        top, left = (SIZE - rows) // 2, (SIZE - cols) // 2
        tile = cv2.copyMakeBorder(view, top, SIZE-rows-top, left, SIZE-cols-left,
                                  cv2.BORDER_REFLECT_101)
        # The native estimator responds differently to the orientation of a roof
        # and its shadows. Align each predicted field before averaging heights.
        for turns in range(4):
            prediction = infer(np.rot90(tile, turns), "fused")
            aligned = np.rot90(prediction, -turns)
            interior = aligned[top:top+rows, left:left+cols]
            accumulated += cv2.resize(interior, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return accumulated / 8


def rgb_image(payload):
    if not payload:
        raise ValueError("Use a readable PNG, JPEG, WebP or TIFF image.")
    with Image.open(io.BytesIO(payload)) as source:
        if source.width * source.height > 80_000_000:
            raise ValueError("Use an image smaller than 80 megapixels.")
        transposed = ImageOps.exif_transpose(source)
        if transposed.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
            arr = np.asarray(transposed, dtype="float32")
            low, high = _percentile_bounds(arr)
            image = Image.fromarray(_scale_uint8(arr, low, high), mode="L").convert("RGB")
        else:
            image = transposed.convert("RGB")
        # Infer from the original aspect ratio. The working grid samples the entire image.
        width, height = image.size
        texture = image.copy()
        texture.thumbnail((TEXTURE_LIMIT, TEXTURE_LIMIT), Image.Resampling.LANCZOS)
        image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        return np.array(image), (width, height), np.asarray(texture)


def projected(crs):
    return bool(crs and crs.is_projected and crs.linear_units_factor[1] == 1.0)


def footprint_grid(payload, geo):
    """Rasterize XY outlines only. Feature properties and vertex elevations are unused."""
    try:
        document = json.loads(payload)
        if document["type"] != "FeatureCollection":
            raise ValueError()
        source = document.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
        features = []
        for index, feature in enumerate(document["features"], 1):
            geometry = feature["geometry"]
            if geometry["type"] not in {"Polygon", "MultiPolygon"}:
                raise ValueError()
            features.append((transform_geom(source, geo["crs"], geometry), index))
        if not features:
            raise ValueError()
        grid = rasterize(features, out_shape=(SIZE, SIZE), dtype="int32",
                         transform=from_bounds(*geo["bounds"], SIZE, SIZE))
    except (ValueError, TypeError, KeyError, AttributeError, RasterioError) as error:
        raise ValueError("Use a GeoJSON FeatureCollection of building polygons with a valid CRS.") from error
    if not grid.any():
        raise ValueError("The building footprints do not intersect the selected reconstruction window.")
    return grid


def terrain_grid(payload, geo):
    target = np.full((SIZE, SIZE), np.nan, dtype="float32")
    try:
        with MemoryFile(payload) as mem, mem.open() as src:
            if src.driver != "GTiff" or src.count != 1 or not src.crs:
                raise ValueError("Use a georeferenced, single-band bare-earth GeoTIFF.")
            reproject(rasterio.band(src, 1), target, dst_crs=geo["crs"],
                      dst_transform=from_bounds(*geo["bounds"], SIZE, SIZE),
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
            target = target * src.scales[0] + src.offsets[0]
    except RasterioError as error:
        raise ValueError("The bare-earth terrain GeoTIFF could not be read.") from error
    valid = np.isfinite(target)
    if not valid.all():
        if valid.mean() < .25:
            raise ValueError("Too little bare-earth terrain coverage in the selected window.")
        # Survey DTMs can omit ground hidden under roofs. Limit interpolation
        # to one quarter of the displayed window, never across an entire scene.
        target = fillnodata(target, mask=valid.astype("uint8"), max_search_distance=SIZE//4)
        if not np.isfinite(target).all():
            raise ValueError("A gap in the terrain exceeds the supported interpolation distance.")
    return target


def metric_window(rgb_bytes, coarse_bytes):
    try:
        with MemoryFile(rgb_bytes) as rgb_file, MemoryFile(coarse_bytes) as dsm_file:
            with rgb_file.open() as rgb, dsm_file.open() as dsm:
                return read_window(rgb, dsm)
    except (RasterioError, MemoryError) as error:
        raise ValueError("Metric mode requires an RGB GeoTIFF and a coarse DSM GeoTIFF.") from error


def read_window(rgb, dsm):
    if rgb.driver != "GTiff" or dsm.driver != "GTiff" or rgb.count < 3 or dsm.count != 1:
        raise ValueError("Use a three-band RGB GeoTIFF and a single-band coarse DSM GeoTIFF.")
    if rgb.crs != dsm.crs or not projected(dsm.crs):
        raise ValueError("Both GeoTIFFs must use the same projected CRS in metres.")
    for ds in (rgb, dsm):
        t = ds.transform
        if t.a <= 0 or t.e >= 0 or abs(t.b) > 1e-9 or abs(t.d) > 1e-9:
            raise ValueError("Both rasters must be north-up without rotation.")
    win = source_window(*rgb.bounds, transform=dsm.transform)
    r0 = max(0, int(np.ceil(win.row_off - 1e-8)))
    c0 = max(0, int(np.ceil(win.col_off - 1e-8)))
    r1 = min(dsm.height, int(np.floor(win.row_off + win.height + 1e-8)))
    c1 = min(dsm.width, int(np.floor(win.col_off + win.width + 1e-8)))
    if min(r1 - r0, c1 - c0) < WINDOW_CELLS:
        raise ValueError(f"The overlap must cover at least {WINDOW_CELLS} × {WINDOW_CELLS} complete coarse DSM cells.")
    window = Window((c0 + c1 - WINDOW_CELLS) // 2, (r0 + r1 - WINDOW_CELLS) // 2, WINDOW_CELLS, WINDOW_CELLS)
    elevations = dsm.read(1, window=window, masked=True).astype("float64")
    elevations = (elevations * dsm.scales[0] + dsm.offsets[0]).filled(np.nan)
    coarse = elevations[1:-1, 1:-1]
    if not np.isfinite(coarse).all():
        raise ValueError(f"The selected window contains missing values in its {COARSE_SIDE} × {COARSE_SIDE} interior.")
    bounds = dsm.window_bounds(window)
    transform = from_bounds(*bounds, SIZE, SIZE)
    source = source_window(*bounds, transform=rgb.transform)
    factor = min(1., TEXTURE_LIMIT / max(source.width, source.height))
    tw, th = (max(1, round(length * factor)) for length in (source.width, source.height))
    texture = np.empty((th, tw, 3), dtype="uint8")
    bands = []
    for index in (1, 2, 3):
        band = np.full((SIZE, SIZE), np.nan, dtype="float32")
        reproject(rasterio.band(rgb, index), band, dst_transform=transform,
                  dst_crs=dsm.crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        if not np.isfinite(band).all():
            raise ValueError("The selected window contains missing RGB pixels.")
        detail = rgb.read(index, window=source, out_shape=(th, tw), resampling=Resampling.bilinear)
        if rgb.dtypes[index-1] != "uint8":
            low, high = _percentile_bounds(band)
            band_u8 = _scale_uint8(band, low, high)
            detail_u8 = _scale_uint8(detail.astype("float32"), low, high)
        else:
            band_u8 = band.clip(0, 255).astype("uint8")
            detail_u8 = np.clip(detail, 0, 255).astype("uint8")
        texture[..., index-1] = detail_u8
        bands.append(band_u8)
    return np.stack(bands, axis=-1), coarse, {
        "crs": dsm.crs.to_string(), "bounds": list(bounds),
        "width": float(bounds[2]-bounds[0]), "depth": float(bounds[3]-bounds[1]),
        "metres": True,
    }, texture


def geotiff(grid, geo, relative=False):
    profile = dict(driver="GTiff", width=SIZE, height=SIZE, count=1, dtype="float64",
                   compress="deflate", nodata=np.nan)
    if geo.get("bounds"):
        profile.update(crs=CRS.from_string(geo["crs"]), transform=from_bounds(*geo["bounds"], SIZE, SIZE))
    with MemoryFile() as mem:
        import warnings
        from rasterio.errors import NotGeoreferencedWarning
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
            with mem.open(**profile) as dataset:
                dataset.write(grid.astype("float64"), 1)
                dataset.set_band_unit(1, "relative rank" if relative else "m")
        return mem.read()
