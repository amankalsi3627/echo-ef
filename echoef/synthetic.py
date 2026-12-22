"""Fake echo-like videos in the EchoNet-Dynamic layout, for testing the code.

These are drawings, not medical images. Chamber size is random and independent of EF,
so a single frame says little about EF by design. Never report scores on them as results.

    python -m echoef.synthetic --out data/synthetic --n 300
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def make_video(ef, rng, frames=96, fps=50):
    """Return (video, tracings). The cavity is an ellipsoid, volume ~ width^2 * length."""
    yy, xx = np.mgrid[:112, :112].astype(np.float32)
    cx, cy = 56 + rng.uniform(-6, 6), 58 + rng.uniform(-5, 5)
    a0, b0 = rng.uniform(13, 21), rng.uniform(24, 32)
    beat, phase = rng.uniform(32, 56), rng.uniform(0, 2 * np.pi)
    noise, gain = rng.uniform(0.15, 0.45), rng.uniform(0.7, 1.2)
    dy = yy - 4
    sector = (np.abs(xx - 56) < 0.75 * dy + 3) & (np.hypot(xx - 56, dy) < 104)
    contraction = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frames) / beat + phase)
    video, axes = [], []
    for c in contraction:
        scale = (1 - ef / 100 * c) ** (1 / 3)
        a, b = a0 * scale, b0 * scale
        r = np.hypot((xx - cx) / a, (yy - cy) / b)
        wall = np.exp(-(((r - 1.22) / 0.16) ** 2))
        image = 18 + 40 * (r > 1.3) + 150 * wall
        speckle = cv2.GaussianBlur(rng.normal(0, 1, (112, 112)).astype(np.float32), (3, 3), 0.8)
        image = image * gain * (1 + noise * 2 * speckle) * sector
        video.append(np.clip(image, 0, 255).astype(np.uint8))
        axes.append((a, b))
    traces = []
    for f in (int(contraction.argmin()), int(contraction.argmax())):  # full, then emptied
        a, b = axes[f]
        traces.append((cx, cy - b, cx, cy + b, f))
        for t in np.linspace(-0.98, 0.98, 20):
            half = a * np.sqrt(1 - t**2)
            traces.append((cx - half, cy + t * b, cx + half, cy + t * b, f))
    return np.stack(video), traces


def make_dataset(out, n=300, seed=0):
    out, rng = Path(out), np.random.default_rng(seed)
    (out / "Videos").mkdir(parents=True, exist_ok=True)
    files, tracings = [], []
    for i in range(n):
        ef, name = float(rng.uniform(15, 75)), f"FAKE{i:05d}"
        video, traces = make_video(ef, rng)
        writer = cv2.VideoWriter(
            str(out / "Videos" / f"{name}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 50, (112, 112)
        )
        for frame in video:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        writer.release()
        split = "TRAIN" if i < 0.6 * n else "VAL" if i < 0.8 * n else "TEST"
        files.append((name, ef, 112, 112, 50, len(video), split))
        tracings += [(f"{name}.avi", *t) for t in traces]
    cols = ["FileName", "EF", "FrameHeight", "FrameWidth", "FPS", "NumberOfFrames", "Split"]
    pd.DataFrame(files, columns=cols).to_csv(out / "FileList.csv", index=False)
    cols = ["FileName", "X1", "Y1", "X2", "Y2", "Frame"]
    pd.DataFrame(tracings, columns=cols).to_csv(out / "VolumeTracings.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=300)
    args = p.parse_args()
    make_dataset(args.out, args.n)
    print(f"Wrote {args.n} fake videos to {args.out}")
