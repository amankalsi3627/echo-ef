"""Make the 90% ranges hold for weak hearts too, without retraining.

    python -m echoef.recalibrate --data data/EchoNet-Dynamic/EchoNet-Dynamic

One shared width works on average but misses too many hearts with EF below 50. Here each
group gets its own width, set from calibration videos of that group. At prediction time the
true group is unknown, so every EF value is tested against the width of the group that value
belongs to, and the range covers all values that pass. This is label-conditional conformal
prediction (Vovk, 2012).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import conformal_factor, predict_split
from .predict import Predictor

CUT = 50  # EF below this counts as reduced


def shared_ranges(calib, test):
    q = conformal_factor(calib)
    return test.pred - q * test.sigma, test.pred + q * test.sigma


def by_prediction_ranges(calib, test):
    """Separate widths by predicted EF: the obvious fix, kept as a comparison."""
    q_low = conformal_factor(calib[calib.pred < CUT])
    q_high = conformal_factor(calib[calib.pred >= CUT])
    half = np.where(test.pred < CUT, q_low, q_high) * test.sigma
    return test.pred - half, test.pred + half


def by_group_ranges(calib, test):
    """Separate widths by true EF group. Returns the span of all values that pass."""
    q_low = conformal_factor(calib[calib.ef < CUT])
    q_high = conformal_factor(calib[calib.ef >= CUT])
    low_a, low_b = test.pred - q_low * test.sigma, np.minimum(test.pred + q_low * test.sigma, CUT)
    high_a, high_b = np.maximum(test.pred - q_high * test.sigma, CUT), test.pred + q_high * test.sigma
    low_ok, high_ok = low_a < CUT, high_b >= CUT
    return (pd.Series(np.where(low_ok, low_a, high_a), test.index),
            pd.Series(np.where(high_ok, high_b, low_b), test.index))


METHODS = {"one width for all": shared_ranges, "width by predicted EF": by_prediction_ranges,
           "width by true EF group": by_group_ranges}


def compare(calib, test):
    rows = []
    for name, method in METHODS.items():
        low, high = method(calib, test)
        low, high = low.clip(0, 100), high.clip(0, 100)
        hit = (test.ef >= low) & (test.ef <= high)
        weak = test.ef < CUT
        rows.append(dict(method=name, coverage_all=hit.mean(), coverage_below_50=hit[weak].mean(),
                         coverage_50_up=hit[~weak].mean(), width_all=(high - low).mean(),
                         width_below_50=(high - low)[weak].mean(), width_50_up=(high - low)[~weak].mean()))
    return pd.DataFrame(rows).set_index("method")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="runs/video/best.pt")
    p.add_argument("--results", default="results", help="folder written by echoef.evaluate")
    p.add_argument("--name", default="video")
    args = p.parse_args()
    out = Path(args.results)
    test = pd.read_csv(out / f"predictions_{args.name}.csv")
    saved = out / f"predictions_{args.name}_calib.csv"
    if not saved.exists():
        print("Running the model on the calibration videos. This takes a few minutes.", flush=True)
        predict_split(Predictor(args.model), args.data, "VAL_CALIB", 5).to_csv(saved, index=False)
    calib = pd.read_csv(saved)
    print(f"Calibration videos: {len(calib)}, of which {(calib.ef < CUT).sum()} have EF below {CUT}")
    table = compare(calib, test)
    (out / "recalibration.json").write_text(json.dumps(table.round(3).to_dict("index"), indent=2))
    print(table.round(3).T.to_string())


if __name__ == "__main__":
    main()
