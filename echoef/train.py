"""Train an EF model. Re-run the same command with --resume after a disconnect.

    python -m echoef.train --data data/EchoNet-Dynamic --model video --out runs/video
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import EchoDataset, pixel_stats
from .models import beta_nll, build


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="video", choices=["video", "frame", "tiny-video", "tiny-frame"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=1,
                   help="add up gradients over N batches, for GPUs with little memory")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--length", type=int, default=32, help="frames per clip")
    p.add_argument("--period", type=int, default=2, help="keep every Nth frame")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, help="use only the first N videos per split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


@torch.no_grad()
def validate(model, loader, device, amp):
    model.eval()
    errors = []
    for x, y in loader:
        with torch.autocast(device, enabled=amp):
            mean, _ = model(x.to(device))
        errors.append((mean.cpu() - y).abs())
    return torch.cat(errors).mean().item()


def main():
    args = parse()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = False
    if device == "cuda":
        # GTX 16-series cards produce NaNs in half precision, so they use full precision.
        amp = "GTX 16" not in torch.cuda.get_device_name()
        # Fail when the card is full. Windows would otherwise spill into slow system memory.
        torch.cuda.set_per_process_memory_fraction(0.95)
    elif not args.model.startswith("tiny"):
        print("Warning: no GPU found. This will be very slow.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    state = None
    if args.resume and (out / "last.pt").exists():
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    mean, std = (state["mean"], state["std"]) if state else pixel_stats(args.data)
    clip = dict(length=args.length, period=args.period, limit=args.limit)
    train_set = EchoDataset(args.data, "TRAIN", mean, std, augment=True, **clip)
    val_set = EchoDataset(args.data, "VAL_SELECT", mean, std, **clip)
    load = dict(batch_size=args.batch, num_workers=args.workers, pin_memory=device == "cuda")
    train_loader = DataLoader(train_set, shuffle=True, drop_last=len(train_set) > args.batch, **load)
    val_loader = DataLoader(val_set, **load)

    model = build(args.model, not args.no_pretrained and state is None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * math.ceil(len(train_loader) / args.accumulate)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    first, best = 0, float("inf")
    if state:
        if (state["epochs"], state["name"], state["steps"]) != (args.epochs, args.model, steps):
            raise SystemExit("--resume needs the same settings as the first run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        first, best = state["epoch"] + 1, state["best"]
        print(f"Resuming at epoch {first + 1}")
    else:
        (out / "args.json").write_text(json.dumps(vars(args), indent=2))
        with open(out / "log.csv", "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_mae", "val_mae", "seconds"])

    for epoch in range(first, args.epochs):
        model.train()
        began, loss_sum, abs_sum, n = time.time(), 0.0, 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device, enabled=amp):
                mu, logvar = model(x)
            loss = beta_nll(mu, logvar, y)
            if not torch.isfinite(loss):
                raise SystemExit("The loss is not a finite number. Stopping.")
            scaler.scale(loss / args.accumulate).backward()
            if (i + 1) % args.accumulate == 0 or i + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.item() * len(y)
            abs_sum += (mu.detach() - y).abs().sum().item()
            n += len(y)
        val_mae = validate(model, val_loader, device, amp)
        row = [epoch + 1, loss_sum / n, abs_sum / n, val_mae, time.time() - began]
        with open(out / "log.csv", "a", newline="") as f:
            csv.writer(f).writerow([round(v, 4) for v in row])
        print("epoch {}  loss {:.3f}  train MAE {:.2f}  val MAE {:.2f}  ({:.0f}s)".format(*row), flush=True)

        saved = dict(name=args.model, model=model.state_dict(), mean=mean, std=std,
                     length=args.length, period=args.period, epoch=epoch, val_mae=val_mae)
        if val_mae < best:
            best = val_mae
            torch.save(saved, out / "best.pt")
        torch.save(dict(saved, best=best, epochs=args.epochs, steps=steps, optimizer=optimizer.state_dict(),
                        schedule=schedule.state_dict(), scaler=scaler.state_dict()), out / "last.pt")
    print(f"Best val MAE {best:.2f}. Saved to {out / 'best.pt'}")


if __name__ == "__main__":
    main()
