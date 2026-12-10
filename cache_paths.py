"""Shared local cache paths for frozen checkpoints and server logs."""
import os
from pathlib import Path

DRIVE_D = Path("D:/")
CACHE_ROOT = (DRIVE_D if DRIVE_D.exists() else Path(os.environ.get("LOCALAPPDATA", Path.home()))) / "ElevationStudioCache"
FUSED_REVISION = "ad62e800158ce36076095da26740040acd00a773"
FUSED_MODEL = CACHE_ROOT / "FusedSegHE-dfc2023-v1.pt"


def huggingface_cache_dir():
    """Return the Hugging Face cache override on Windows D: drives when present."""
    return str(CACHE_ROOT / "huggingface" / "hub") if DRIVE_D.exists() else None
