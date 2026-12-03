"""Decode aerial imagery, preserve the observation support, and run frozen inference."""
import io
import os
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds as source_window

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
SIZE = 512
TEXTURE_LIMIT = 4096
Image.MAX_IMAGE_PIXELS = 80_000_000
model_lock = Lock()
backend = None

# Use the wheel's matching PROJ database when it is bundled. Other Windows GIS
# installations can set a machine-level PROJ_LIB for an incompatible version.
wheel_proj = Path(rasterio.__file__).parent / "proj_data"
if (wheel_proj / "proj.db").is_file():
    os.environ["PROJ_DATA"] = str(wheel_proj)
    os.environ["PROJ_LIB"] = str(wheel_proj)


def cache_dir():
    drive = Path("D:/")
    return str(drive / "ElevationStudioCache" / "huggingface" / "hub") if drive.exists() else None


def infer(rgb):
    global backend
    with model_lock:
        if backend is None:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            device = "cuda" if torch.cuda.is_available() else "cpu"
            options = {"revision": REVISION, "cache_dir": cache_dir()}
            processor = AutoImageProcessor.from_pretrained(MODEL, **options)
            model = AutoModelForDepthEstimation.from_pretrained(MODEL, **options).to(device).eval()
            backend = (torch, processor, model, device)
        torch, processor, model, device = backend
        with torch.inference_mode():
            batch = processor(images=rgb, return_tensors="pt").to(device)
            score = model(**batch).predicted_depth[:, None]
            score = torch.nn.functional.interpolate(
                score, size=(SIZE, SIZE), mode="bicubic", align_corners=False
            )
        return score[0, 0].cpu().numpy()


def rgb_image(payload):
    if not payload:
        raise ValueError("Use a readable PNG, JPEG, WebP or TIFF image.")
    with Image.open(io.BytesIO(payload)) as source:
        if source.width * source.height > 80_000_000:
            raise ValueError("Use an image smaller than 80 megapixels.")
        transposed = ImageOps.exif_transpose(source)
        if transposed.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
            arr = np.asarray(transposed, dtype="float32")
            finite = arr[np.isfinite(arr)]
            low, high = np.percentile(finite, [1, 99]) if finite.size else (0.0, 1.0)
            scaled = np.clip((np.where(np.isfinite(arr), arr, low) - low) * (255.0 / max(float(high - low), 1e-6)), 0, 255).astype("uint8")
            image = Image.fromarray(scaled, mode="L").convert("RGB")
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
    if min(r1-r0, c1-c0) < 16:
        raise ValueError("The overlap must cover at least 16 × 16 complete coarse DSM cells.")
    window = Window((c0+c1-16)//2, (r0+r1-16)//2, 16, 16)
    elevations = dsm.read(1, window=window, masked=True).astype("float64")
    elevations = (elevations * dsm.scales[0] + dsm.offsets[0]).filled(np.nan)
    coarse = elevations[1:-1, 1:-1]
    if not np.isfinite(coarse).all():
        raise ValueError("The selected window contains missing values in its 14 × 14 interior.")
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
            low, high = np.percentile(band, [1, 99])
            band = (band-low) * (255/max(high-low, 1e-6))
            detail = (detail.astype("float32")-low) * (255/max(high-low, 1e-6))
        texture[..., index-1] = np.clip(detail, 0, 255)
        bands.append(band.clip(0, 255).astype("uint8"))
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
    elif geo.get("metres"):
        profile.update(transform=from_bounds(0, 0, geo["width"], geo["depth"], SIZE, SIZE))
    with MemoryFile() as mem:
        import warnings
        from rasterio.errors import NotGeoreferencedWarning
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
            with mem.open(**profile) as dataset:
                dataset.write(grid.astype("float64"), 1)
                dataset.set_band_unit(1, "relative rank" if relative else "m")
        return mem.read()
