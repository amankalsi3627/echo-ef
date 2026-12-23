"""Does the adult model still work on children, and do its ranges still hold?

    python -m echoef.children download    fetch EchoNet-Pediatric (needs approved access)
    python -m echoef.children test        score the adult model on it, without retraining

The plan was fixed before looking at any result: folds 0-2 may be used to recalibrate the
ranges, and folds 3-9 are only for testing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import read_video
from .evaluate import BLUE, GRAY, ORANGE, plt, style, summarize
from .predict import Predictor
from .recalibrate import CUT, by_group_ranges, shared_ranges

TABLE = "aimi.echonet_pediatric:1ca5:v1_0.pediatric_echo_avi:0e16"
FOLDER = "pediatric_echo_avi/A4C"  # the same camera view the model was trained on
SIZES, DRAWS = (25, 50, 100, 200, 400), 200


def download(root):
    import redivis
    root.mkdir(parents=True, exist_ok=True)
    print("Downloading. The first time, follow the sign-in link printed here.", flush=True)
    folder = redivis.table(TABLE).to_directory().get(FOLDER)
    if folder is None:
        raise SystemExit(f"Could not find {FOLDER} in the dataset")
    folder.download(root, overwrite=True)
    print(f"Done: {len(list((root / 'Videos').glob('*.avi')))} videos")


def predict(root, model):
    table = pd.read_csv(root / "FileList.csv")
    predictor, rows, skipped = Predictor(model), [], 0
    for i, r in enumerate(table.itertuples(), 1):
        try:
            video = read_video(root / "Videos" / r.FileName)
        except ValueError:
            skipped += 1
            continue
        ef, sigma = predictor(video)
        rows.append(dict(file=r.FileName, ef=float(r.EF), pred=ef, sigma=sigma, age=r.Age, fold=int(r.Split)))
        if i % 250 == 0:
            print(f"{i} of {len(table)} videos", flush=True)
    if skipped > 0.02 * len(table):
        raise SystemExit(f"{skipped} videos are missing or unreadable. Run the download step again.")
    print(f"Skipped {skipped} unreadable videos")
    return pd.DataFrame(rows)


def coverage(calib, test, method):
    low, high = method(calib, test)
    low, high = low.clip(0, 100), high.clip(0, 100)
    hit, weak = (test.ef >= low) & (test.ef <= high), test.ef < CUT
    return dict(coverage_all=hit.mean(), coverage_below_50=hit[weak].mean(),
                coverage_50_up=hit[~weak].mean(), width=(high - low).mean())


def group_table(df):
    df = df.assign(error=df.pred - df.ef, abs_error=(df.pred - df.ef).abs())
    age = pd.cut(df.age, [-1, 1, 5, 11, 18], labels=["age 0-1", "age 2-5", "age 6-11", "age 12-18"])
    weak = pd.Series(np.where(df.ef < CUT, "EF below 50", "EF 50 and above"), df.index)
    parts = [df.groupby(g, observed=True).agg(videos=("ef", "size"), MAE=("abs_error", "mean"),
                                              bias=("error", "mean")) for g in (weak, age)]
    return pd.concat(parts).round(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["download", "test"])
    p.add_argument("--data", default="data/EchoNet-Pediatric")
    p.add_argument("--model", default="runs/video/best.pt")
    p.add_argument("--adults", default="results/predictions_video_calib.csv")
    p.add_argument("--out", default="results/children")
    args = p.parse_args()
    root, out = Path(args.data), Path(args.out)
    if args.step == "download":
        return download(root)

    out.mkdir(parents=True, exist_ok=True)
    saved = out / "predictions.csv"
    if not saved.exists():
        predict(root, args.model).to_csv(saved, index=False)
    children, adults = pd.read_csv(saved), pd.read_csv(args.adults)
    pool, test = children[children.fold <= 2], children[children.fold > 2].reset_index(drop=True)
    methods = {"one width for all": shared_ranges, "width by true EF group": by_group_ranges}
    report = dict(n_test=len(test), n_test_below_50=int((test.ef < CUT).sum()), n_pool=len(pool),
                  accuracy=summarize(test),
                  ranges_set_on_adults={k: coverage(adults, test, m) for k, m in methods.items()},
                  ranges_set_on_children={k: coverage(pool, test, m) for k, m in methods.items()})

    rng, curve = np.random.default_rng(0), []
    for n in [s for s in SIZES if s <= len(pool)]:
        runs = pd.DataFrame([coverage(pool.iloc[rng.choice(len(pool), n, replace=False)], test, shared_ranges)
                             for _ in range(DRAWS)])
        curve.append(dict(videos=n, coverage=runs.coverage_all.mean(), low=runs.coverage_all.quantile(0.05),
                          high=runs.coverage_all.quantile(0.95), width=runs.width.mean()))
    report["by_number_of_children"] = curve
    report = json.loads(json.dumps(report, default=float), parse_float=lambda v: round(float(v), 3))
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    groups = group_table(test)
    groups.to_csv(out / "groups.csv")

    curve = pd.DataFrame(curve)
    fig, a = plt.subplots(figsize=(5.8, 3.8))
    a.axhline(90, color=GRAY, lw=1, ls="--")
    a.axhline(100 * report["ranges_set_on_adults"]["one width for all"]["coverage_all"], color=ORANGE,
              lw=2, label="Ranges set on adults")
    a.fill_between(curve.videos, 100 * curve.low, 100 * curve.high, color=BLUE, alpha=0.18, lw=0)
    a.plot(curve.videos, 100 * curve.coverage, color=BLUE, lw=2, marker="o", label="Reset with children")
    a.legend(frameon=False, loc="lower right")
    style(a, "How many children's videos reset the ranges?", "Children's videos used", "Ranges that hold (%)")
    fig.tight_layout(), fig.savefig(out / "recalibration.png", dpi=150)
    print(json.dumps(report, indent=2))
    print(groups.to_string())


if __name__ == "__main__":
    main()
