"""Confusion matrices for spotting reduced EF (below 50) on the test set.

    python -m echoef.confusion

Shown at two cut-offs: calling a heart weak when the predicted EF is below 50, and a more
cautious cut-off chosen on the calibration videos so that about 90% of weak hearts are caught.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import INK, plt
from .recalibrate import CUT


def counts(df, cutoff):
    weak, flagged = df.ef < CUT, df.pred < cutoff
    caught, missed = int((weak & flagged).sum()), int((weak & ~flagged).sum())
    alarm, clear = int((~weak & flagged).sum()), int((~weak & ~flagged).sum())
    return dict(cutoff=round(float(cutoff), 1), caught=caught, missed=missed, false_alarm=alarm, clear=clear,
                sensitivity=caught / (caught + missed), specificity=clear / (clear + alarm),
                precision=caught / max(caught + alarm, 1), accuracy=(caught + clear) / len(df))


def cautious_cutoff(calib, catch=0.9):
    """Predicted EF below which `catch` of the weak calibration hearts fall."""
    return float(np.quantile(calib.pred[calib.ef < CUT], catch))


def draw(results, path):
    fig, axes = plt.subplots(1, len(results), figsize=(4.7 * len(results), 4.3))
    for ax, c in zip(np.atleast_1d(axes), results):
        grid = np.array([[c["caught"], c["missed"]], [c["false_alarm"], c["clear"]]])
        share = grid / grid.sum(1, keepdims=True)
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        words = [["caught", "missed"], ["false alarm", "correct"]]
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{grid[i, j]}\n{words[i][j]}\n{share[i, j]:.0%}", ha="center", va="center",
                        fontsize=11, color="white" if share[i, j] > 0.55 else INK)
        ax.set_xticks([0, 1], ["Weak", "Normal"])
        ax.set_yticks([0, 1], ["Weak", "Normal"])
        ax.set_xlabel("Model says"), ax.set_ylabel("Measured by doctors")
        ax.set_title(f"Weak if predicted EF is below {c['cutoff']:g}", loc="left", fontsize=11, color=INK)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(), fig.savefig(path, dpi=150), plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--name", default="video")
    args = p.parse_args()
    out = Path(args.results)
    test = pd.read_csv(out / f"predictions_{args.name}.csv")
    calib = pd.read_csv(out / f"predictions_{args.name}_calib.csv")
    results = [counts(test, CUT), counts(test, cautious_cutoff(calib))]
    draw(results, out / "confusion.png")
    results = [{k: round(v, 3) for k, v in r.items()} for r in results]
    (out / "confusion.json").write_text(json.dumps(results, indent=2))
    print(pd.DataFrame(results).T.to_string(header=False))


if __name__ == "__main__":
    main()
