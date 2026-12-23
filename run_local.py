"""Run the whole project on your own computer, one step at a time.

    python run_local.py setup      install everything into .venv and check the GPU
    python run_local.py app        open the demo app
    python run_local.py data       download EchoNet-Dynamic (needs approved access)
    python run_local.py check      short trial run: finds a batch size and estimates the time
    python run_local.py train      train all three models (continues after a stop)
    python run_local.py evaluate   score the models and draw the figures
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
DATA, RUNS, LOCAL = ROOT / "data", ROOT / "runs", ROOT / "runs" / "local.json"
ZIP_NAME = "EchoNet-Dynamic.zip"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
TRAIN_VIDEOS, EPOCHS, BATCH = 7465, 20, 16


def run(*args, capture=False):
    """Run a command with the project's own Python. Returns (exit code, output)."""
    process = subprocess.Popen([str(PYTHON), *map(str, args)], cwd=ROOT, text=True, encoding="utf-8",
                               errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                               stdout=subprocess.PIPE if capture else None,
                               stderr=subprocess.STDOUT if capture else None)
    lines = []
    if capture:
        for line in process.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    return process.wait(), "".join(lines)


def must(*args):
    if run(*args)[0]:
        sys.exit("\nThat step failed. The error is above.")


def need_setup():
    if not PYTHON.exists():
        sys.exit("Run the setup step first.")


def stay_awake():
    """Ask Windows not to sleep while this script is running."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def find_data():
    found = next(DATA.glob("EchoNet-Dynamic/**/FileList.csv"), None)
    if found is None:
        sys.exit("EchoNet-Dynamic is not here yet. Run the data step first.")
    return found.parent


def setup():
    if not PYTHON.exists():
        print("Creating .venv", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(ROOT / ".venv")], check=True)
    must("-m", "pip", "install", "-q", "--upgrade", "pip")
    if shutil.which("nvidia-smi"):
        print("NVIDIA card found. Installing PyTorch for it (a download of several GB).", flush=True)
        must("-m", "pip", "install", "torch", "torchvision", "--index-url", TORCH_INDEX)
    must("-m", "pip", "install", "-r", "requirements.txt", "redivis")
    must("-m", "pytest", "-q")
    must("-c", "import torch; ok = torch.cuda.is_available(); print('GPU: ' + torch.cuda.get_device_name() + "
               "f', {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB' if ok "
               "else 'No usable GPU. The app will run, but training needs one.')")


def data():
    need_setup()
    target = DATA / "EchoNet-Dynamic"
    if (target / ".done").exists():
        return print("The dataset is already here.")
    DATA.mkdir(exist_ok=True)
    archive = next((f for f in (DATA / ZIP_NAME, Path.home() / "Downloads" / ZIP_NAME)
                    if f.exists() and zipfile.is_zipfile(f)), None)
    needed = 9 if archive else 17
    if shutil.disk_usage(DATA).free < needed * 2**30:
        sys.exit(f"This needs {needed} GB of free disk space.")
    stay_awake()
    if archive:
        print(f"Using {archive}", flush=True)
    else:
        archive = DATA / ZIP_NAME
        print("Downloading 7 GB. The first time, follow the sign-in link printed here.", flush=True)
        must("-c", "import redivis, sys; t = redivis.table('aimi.echonet_dynamic:66s1:v1_0.echonet:fjdn'); "
                   "t.file('EchoNet-Dynamic.zip').download(sys.argv[1], overwrite=True)", archive)
    print("Unpacking", flush=True)
    shutil.unpack_archive(archive, target)
    (target / ".done").touch()
    if archive.parent == DATA:
        archive.unlink()
    else:
        print(f"You can now delete {archive} to free up space.")
    print("Dataset ready.")


def clip_settings():
    """Cards under 6 GB get 16 frames per clip instead of 32. Taking every 4th frame instead
    of every 2nd covers about the same stretch of the heartbeat for half the work."""
    code = "import torch; print(torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0)"
    memory = int(run("-c", code, capture=True)[1].split()[-1])
    return (16, 4) if memory < 6 * 2**30 else (32, 2)


def check():
    need_setup()
    root = find_data()
    stay_awake()
    length, period = clip_settings()
    print(f"Using {length} frames per clip, taking every {period}th frame" if period > 2
          else f"Using {length} frames per clip", flush=True)
    for batch in (16, 8, 4, 2):
        print(f"\nTrying batch size {batch}", flush=True)
        out = RUNS / "check"
        code, text = run("-m", "echoef.train", "--data", root, "--model", "video", "--out", out,
                         "--epochs", 1, "--limit", 200, "--batch", batch,
                         "--length", length, "--period", period,
                         "--accumulate", BATCH // batch, capture=True)
        if code == 0:
            break
        if "out of memory" not in text.lower():
            sys.exit("\nThe trial run failed. The error is above.")
        print("Not enough graphics memory for that size.")
    else:
        sys.exit("\nThis graphics card does not have enough memory for the video model.")
    seconds = float(re.search(r"\((\d+)s\)", text).group(1))
    LOCAL.write_text(json.dumps(dict(batch=batch, length=length, period=period)))
    # The trial reads 200 training and 200 validation videos. This leans pessimistic.
    hours = seconds / 200 * TRAIN_VIDEOS * EPOCHS / 3600
    print(f"\nBatch size {batch} works. Video model: up to about {math.ceil(hours)} hours for {EPOCHS} epochs.")
    print("You can stop and continue later. Progress is saved after each epoch.")


def train():
    need_setup()
    root = find_data()
    if not LOCAL.exists():
        sys.exit("Run the check step first.")
    local = json.loads(LOCAL.read_text())
    batch = local["batch"]
    stay_awake()
    for name in ("video", "frame"):
        must("-m", "echoef.train", "--data", root, "--model", name, "--out", RUNS / name, "--resume",
             "--epochs", EPOCHS, "--batch", batch, "--accumulate", BATCH // batch,
             "--length", local["length"], "--period", local["period"])
    if not (RUNS / "seg" / "best.pt").exists():
        must("-m", "echoef.segment", "--data", root, "--out", RUNS / "seg")


def evaluate():
    need_setup()
    stay_awake()
    must("-m", "echoef.evaluate", "--data", find_data(), "--out", ROOT / "results", "--runs",
         f"video={RUNS / 'video' / 'best.pt'}", f"frame={RUNS / 'frame' / 'best.pt'}")


def app():
    need_setup()
    run("-m", "streamlit", "run", "app.py")


if __name__ == "__main__":
    steps = dict(setup=setup, app=app, data=data, check=check, train=train, evaluate=evaluate)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=steps)
    try:
        steps[p.parse_args().step]()
    except KeyboardInterrupt:
        sys.exit("\nStopped.")
