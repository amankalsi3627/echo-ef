"""Reading EchoNet-Dynamic (or the synthetic stand-in, which uses the same layout)."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

SIZE = 112


def read_video(path):
    """Return a grayscale video as uint8, shape (time, height, width)."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != (SIZE, SIZE):
            gray = cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        frames.append(gray)
    cap.release()
    if not frames:
        raise ValueError(f"Could not read any frames from {path}")
    return np.stack(frames)


def in_calibration_half(name):
    """Stable 50/50 split of VAL by filename: one half picks the checkpoint, the
    other half calibrates the intervals. Using the same videos for both would make
    the intervals look better than they are."""
    return hashlib.md5(name.encode()).digest()[0] % 2 == 0


def load_table(root, split):
    """split is TRAIN, VAL, TEST, VAL_SELECT or VAL_CALIB."""
    table = pd.read_csv(Path(root) / "FileList.csv")
    table["FileName"] = table["FileName"].astype(str).str.replace(".avi", "", regex=False)
    table["Split"] = table["Split"].str.upper()
    table = table[table["Split"] == split.split("_")[0]]
    if split.startswith("VAL_"):
        calib = table["FileName"].map(in_calibration_half)
        table = table[calib if split == "VAL_CALIB" else ~calib]
    exists = table["FileName"].map(lambda n: (Path(root) / "Videos" / f"{n}.avi").exists())
    if (~exists).any():
        print(f"Warning: {split}: skipping {(~exists).sum()} videos missing on disk")
    table = table[exists].reset_index(drop=True)
    if table.empty:
        raise ValueError(f"No {split} videos found under {root}")
    return table


def pixel_stats(root, max_videos=200):
    """Mean and std of pixel values, from training videos only."""
    names = load_table(root, "TRAIN")["FileName"]
    names = names.sample(min(max_videos, len(names)), random_state=0)
    n = total = squares = 0.0
    for name in names:
        x = read_video(Path(root) / "Videos" / f"{name}.avi").astype(np.float64)
        n, total, squares = n + x.size, total + x.sum(), squares + (x**2).sum()
    mean = total / n
    return float(mean), float(np.sqrt(squares / n - mean**2))


def clip_indices(n_frames, length, period, start):
    """Frame numbers for one clip. Short videos repeat their last frame."""
    return np.minimum(start + period * np.arange(length), n_frames - 1)


def clip_starts(n_frames, length, period, clips):
    """Evenly spaced clip starts, for testing."""
    last = max(n_frames - 1 - (length - 1) * period, 0)
    return np.unique(np.linspace(0, last, clips).round().astype(int))


def to_tensor(clip, mean, std):
    """uint8 (T,H,W) -> float (3,T,H,W). Three channels because of Kinetics weights."""
    x = (torch.from_numpy(np.ascontiguousarray(clip)).float() - mean) / std
    return x.unsqueeze(0).expand(3, -1, -1, -1)


class EchoDataset(Dataset):
    """One random clip per video, with its ejection fraction."""

    def __init__(self, root, split, mean, std, length=32, period=2, augment=False, limit=None):
        self.root, self.table = Path(root), load_table(root, split)
        if limit:
            self.table = self.table.iloc[:limit]
        self.mean, self.std = mean, std
        self.length, self.period, self.augment = length, period, augment

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        row = self.table.iloc[i]
        video = read_video(self.root / "Videos" / f"{row.FileName}.avi")
        last = max(len(video) - 1 - (self.length - 1) * self.period, 0)
        # torch's generator is seeded differently in each worker; numpy's may not be.
        start = int(torch.randint(last + 1, (1,))) if self.augment else last // 2
        clip = video[clip_indices(len(video), self.length, self.period, start)]
        if self.augment:  # small shift. No flips: left/right is anatomically meaningful.
            pad = 12
            clip = np.pad(clip, ((0, 0), (pad, pad), (pad, pad)))
            dy, dx = torch.randint(2 * pad + 1, (2,)).tolist()
            clip = clip[:, dy : dy + SIZE, dx : dx + SIZE]
        return to_tensor(clip, self.mean, self.std).contiguous(), torch.tensor(float(row.EF))


def tracing_mask(rows):
    """Turn one frame's tracing into a mask. The first line is the long axis; the
    others are chords, so left ends down and right ends back up make the outline."""
    r = rows[1:]
    x = np.concatenate([r[:, 0], r[::-1, 2]])
    y = np.concatenate([r[:, 1], r[::-1, 3]])
    mask = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillPoly(mask, [np.stack([x, y], 1).round().astype(np.int32)], 1)
    return mask


class TracingDataset(Dataset):
    """Single frames with an expert outline of the left ventricle."""

    def __init__(self, root, split, mean, std, limit=None):
        self.root, self.mean, self.std = Path(root), mean, std
        names = set(load_table(root, split)["FileName"])
        traces = pd.read_csv(self.root / "VolumeTracings.csv")
        traces["FileName"] = traces["FileName"].astype(str).str.replace(".avi", "", regex=False)
        traces = traces[traces["FileName"].isin(names)]
        self.items = [
            (name, int(frame), g[["X1", "Y1", "X2", "Y2"]].to_numpy(float))
            for (name, frame), g in traces.groupby(["FileName", "Frame"], sort=False)
        ][:limit]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, frame, rows = self.items[i]
        video = read_video(self.root / "Videos" / f"{name}.avi")
        x = (torch.from_numpy(video[min(frame, len(video) - 1)]).float() - self.mean) / self.std
        return x[None], torch.from_numpy(tracing_mask(rows)).float()[None]
