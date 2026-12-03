"""Start the local server with logs and open its browser interface."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

URL = "http://127.0.0.1:8765/"
ROOT = Path(__file__).resolve().parent
DRIVE_D = Path("D:/")
CACHE = (DRIVE_D if DRIVE_D.exists() else Path(os.environ.get("LOCALAPPDATA", Path.home()))) / "ElevationStudioCache"


def online():
    try:
        with urlopen(URL + "api/health", timeout=.6) as response:
            return json.load(response).get("application") == "elevation-studio"
    except (URLError, OSError, ValueError, AttributeError):
        return False


def default_hf_home():
    if "HF_HOME" in os.environ:
        return os.environ["HF_HOME"]
    user_cache = Path.home() / ".cache" / "huggingface"
    if not DRIVE_D.exists() and user_cache.exists():
        return str(user_cache)
    return str(CACHE / "huggingface")


def main():
    if not online():
        logs = CACHE / "server"
        logs.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "HF_HOME": default_hf_home(),
               "HF_HUB_DISABLE_XET": os.environ.get("HF_HUB_DISABLE_XET", "1"),
               "OPENBLAS_NUM_THREADS": "1", "ELEVATION_STUDIO_PORT": "8765"}
        with (logs / "stdout.log").open("ab") as stdout, (logs / "stderr.log").open("ab") as stderr:
            process = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT, env=env, stdout=stdout,
                                       stderr=stderr, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + 15
        while not online():
            if process.poll() is not None or time.monotonic() > deadline:
                print(f"Elevora could not start. See {logs / 'stderr.log'}.")
                print("Install dependencies with: python -m pip install -r requirements.txt")
                return 1
            time.sleep(.3)
    print(URL)
    webbrowser.open(URL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
