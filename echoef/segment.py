"""Train the left-ventricle outline model used by the demo.

    python -m echoef.segment --data data/EchoNet-Dynamic --out runs/seg
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import TracingDataset, pixel_stats
from .models import UNet


def dice(a, b):
    return 2 * (a * b).sum((1, 2, 3)) / (a.sum((1, 2, 3)) + b.sum((1, 2, 3)) + 1e-6)


def score(model, loader, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([dice((model(x.to(device)) > 0).float().cpu(), y) for x, y in loader]).mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mean, std = pixel_stats(args.data)

    def loader(split, shuffle=False):
        data = TracingDataset(args.data, split, mean, std, args.limit)
        return DataLoader(data, args.batch, shuffle=shuffle, num_workers=args.workers)

    train, val = loader("TRAIN", True), loader("VAL")
    model, best = UNet().to(device), -1.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, args.epochs * len(train))
    for epoch in range(args.epochs):
        model.train()
        for x, y in train:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            overlap = dice(logits.sigmoid(), y).mean()
            loss = F.binary_cross_entropy_with_logits(logits, y) + 1 - overlap
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        val_dice = score(model, val, device)
        print(f"epoch {epoch + 1}  val Dice {val_dice:.3f}", flush=True)
        if val_dice > best:
            best = val_dice
            torch.save(dict(model=model.state_dict(), mean=mean, std=std), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["model"])
    print(f"Test Dice {score(model, loader('TEST'), device):.3f}")


if __name__ == "__main__":
    main()
