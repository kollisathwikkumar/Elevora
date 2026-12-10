"""Prepare the optional research-only FusedSeg-HE checkpoint for local inference."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.request import urlopen

REVISION = "ad62e800158ce36076095da26740040acd00a773"
CHECKSUM = "84a45cf56cedde2c0e6205bd260d53d9bf24c5a5b288b9cb8981c2c15735cb8d"
ROOT = (Path("D:/") if Path("D:/").exists() else Path(os.getenv("LOCALAPPDATA", Path.home()))) / "ElevationStudioCache"
MODEL = ROOT / "FusedSegHE-dfc2023-v1.pt"


def prepare():
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    ROOT.mkdir(parents=True, exist_ok=True)
    weights = ROOT / "FusedSegHE.ckpt"
    with TemporaryDirectory(dir=ROOT) as work:
        temp = Path(work)
        if not weights.exists():
            url = "https://drive.usercontent.google.com/download?id=1k9LQGtRbdBAwXsgm-WvDfauNcLK9k7w2&export=download&confirm=t"
            with urlopen(url, timeout=120) as response, (temp / weights.name).open("wb") as out:
                shutil.copyfileobj(response, out)
            candidate = temp / weights.name
        else:
            candidate = weights
        with candidate.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKSUM:
                raise ValueError("FusedSeg-HE checksum mismatch: " + str(candidate))
        if candidate != weights:
            candidate.replace(weights)
        source = temp / "upstream"
        subprocess.run(["git", "clone", "-q", "https://github.com/Furkangultekin/FusedHE", str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "checkout", "-q", REVISION], check=True)
        # The pinned architecture imports MMCV for optional training-time initialization.
        # Our local inference copy loads the complete trained state directly.
        for path in (source / "models").glob("*.py"):
            code = path.read_text(encoding="utf-8")
            path.write_text(code.replace("from mmcv.runner import load_checkpoint", ""), encoding="utf-8")
        sys.path.insert(0, str(source))
        from models.model import DepthHead, FusedDecoder, FusedEncoder

        args = SimpleNamespace(pre_trained=False, in_channel_ffb=[2048,1024,512,256],
                               out_channel_ffb=[512,320,128,64], in_channel_decoderb=[1024,640,256],
                               out_channel_decoderb=[640,256,128], out_decoder=64)

        class HeightHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = FusedEncoder(args)
                self.decoder = FusedDecoder(args)
                self.depth_head = DepthHead(64)

            def forward(self, image):
                return self.depth_head(self.decoder(self.encoder(image))) * 185.

        model = HeightHead().eval()
        state = torch.load(weights, weights_only=True, map_location="cpu", mmap=True)
        model.load_state_dict({k:v for k,v in state.items() if not k.startswith("segment_head.")}, strict=True)
        with torch.inference_mode():
            sample = torch.rand(1, 3, 512, 512)
            traced = torch.jit.trace(model, sample, check_trace=False)
            torch.testing.assert_close(traced(sample), model(sample))
            traced.save(str(temp / MODEL.name))
        (temp / MODEL.name).replace(MODEL)
    print("Prepared", MODEL)


if __name__ == "__main__":
    prepare()
