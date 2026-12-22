"""Score models on the test set and draw the figures for the README.

    python -m echoef.evaluate --data data/EchoNet-Dynamic \\
        --runs video=runs/video/best.pt frame=runs/frame/best.pt --out results
The first run listed is the main model; the others are compared with it.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

from .data import load_table, read_video
from .predict import Predictor

INK, GRAY, BLUE, ORANGE = "#1f2933", "#8a94a0", "#2563a8", "#d9722b"


def predict_split(predictor, root, split, clips, limit=None):
    rows = []
    table = load_table(root, split)
    for r in (table.iloc[:limit] if limit else table).itertuples():
        video = read_video(Path(root) / "Videos" / f"{r.FileName}.avi")
        ef, sigma = predictor(video, clips)
        lit = video[video > 10]
        rows.append(dict(file=r.FileName, ef=float(r.EF), pred=ef, sigma=sigma, frames=len(video),
                         contrast=float(lit.std()) if lit.size else 0.0))
    return pd.DataFrame(rows)


def conformal_factor(calib, level=0.9):
    """How many sigmas wide the interval must be to cover `level` of unseen cases
    (split conformal prediction)."""
    scores = np.sort(np.abs(calib.ef - calib.pred) / calib.sigma)
    rank = int(np.ceil((len(scores) + 1) * level))
    return float("inf") if rank > len(scores) else float(scores[rank - 1])


def bootstrap(fn, n, reps=2000):
    rng = np.random.default_rng(0)
    values = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    return [round(float(v), 3) for v in np.nanpercentile(values, [2.5, 97.5])]


def summarize(df):
    y, p = df.ef.to_numpy(), df.pred.to_numpy()
    low = y < 50

    def auc(i):
        return roc_auc_score(low[i], -p[i]) if 0 < low[i].sum() < len(i) else np.nan

    metrics = {
        "MAE": lambda i: np.abs(y[i] - p[i]).mean(),
        "RMSE": lambda i: np.sqrt(((y[i] - p[i]) ** 2).mean()),
        "R2": lambda i: r2_score(y[i], p[i]),
        "AUC_EF_below_50": auc,
    }
    everyone = np.arange(len(y))
    return {k: dict(value=round(float(f(everyone)), 3), ci95=bootstrap(f, len(y))) for k, f in metrics.items()}


def by_group(df):
    df = df.assign(error=(df.pred - df.ef), abs_error=(df.pred - df.ef).abs())
    groups = {
        "EF": pd.cut(df.ef, [0, 30, 40, 50, 60, 101], right=False,
                     labels=["under 30", "30-39", "40-49", "50-59", "60 and over"]),
        "Image contrast": pd.qcut(df.contrast, 3, labels=["low", "middle", "high"]),
        "Predicted uncertainty": pd.qcut(df.sigma.rank(method="first"), 3, labels=["low", "middle", "high"]),
    }
    parts = []
    for name, g in groups.items():
        t = df.groupby(g, observed=True).agg(n=("ef", "size"), MAE=("abs_error", "mean"),
                                            bias=("error", "mean"), coverage=("covered", "mean"))
        parts.append(t.rename_axis("group").reset_index().assign(by=name))
    return pd.concat(parts)[["by", "group", "n", "MAE", "bias", "coverage"]].round(3)


def style(ax, title, x, y):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(x), ax.set_ylabel(y)
    ax.spines[["top", "right"]].set_visible(False)


def figures(main, tables, groups, out):
    fig, ax = plt.subplots(1, len(tables), figsize=(4.6 * len(tables), 4.4), squeeze=False)
    for a, (name, df) in zip(ax[0], tables.items()):
        a.plot([10, 90], [10, 90], color=GRAY, lw=1)
        a.scatter(df.ef, df.pred, s=14, alpha=0.5, color=BLUE if name == main else ORANGE, lw=0)
        style(a, f"{name}: MAE {(df.ef - df.pred).abs().mean():.1f}", "Measured EF (%)", "Predicted EF (%)")
        a.set(xlim=(5, 90), ylim=(5, 90), aspect="equal")
    fig.tight_layout(), fig.savefig(out / "scatter.png", dpi=150), plt.close(fig)

    df = tables[main]
    error = (df.ef - df.pred).abs().to_numpy()[np.argsort(df.sigma.to_numpy())]
    kept = np.arange(1, len(error) + 1)
    referred = 100 * (1 - kept / len(error))
    show = kept >= max(10, len(error) // 10)
    fig, a = plt.subplots(figsize=(5.4, 3.8))
    a.plot(referred[show], (np.cumsum(error) / kept)[show], color=BLUE, lw=2)
    a.axhline(error.mean(), color=GRAY, lw=1, ls="--")
    a.set_ylim(0)
    style(a, "Referring the least certain scans to a doctor", "Scans referred (%)", "MAE on the rest")
    fig.tight_layout(), fig.savefig(out / "referral.png", dpi=150), plt.close(fig)

    g = groups[groups.by == "EF"]
    fig, a = plt.subplots(figsize=(5.4, 3.8))
    bars = a.bar(g.group.astype(str), g.MAE, color=BLUE, width=0.65)
    a.bar_label(bars, [f"n={n}" for n in g.n], fontsize=9, color=INK, padding=2)
    style(a, "Error by true ejection fraction", "Measured EF (%)", "MAE")
    fig.tight_layout(), fig.savefig(out / "error_by_ef.png", dpi=150), plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--runs", nargs="+", required=True, help="name=checkpoint")
    p.add_argument("--out", default="results")
    p.add_argument("--clips", type=int, default=5)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tables, report = {}, {}
    runs = dict(r.split("=", 1) for r in args.runs)
    main_name = next(iter(runs))
    for name, path in runs.items():
        predictor = Predictor(path)
        calib = predict_split(predictor, args.data, "VAL_CALIB", args.clips, args.limit)
        test = predict_split(predictor, args.data, "TEST", args.clips, args.limit)
        q = conformal_factor(calib)
        test["low"], test["high"] = test.pred - q * test.sigma, test.pred + q * test.sigma
        test["covered"] = test.ef.between(test.low, test.high)
        test.to_csv(out / f"predictions_{name}.csv", index=False)
        tables[name] = test
        report[name] = dict(n_test=len(test), **summarize(test), interval=dict(
            target=0.9, coverage=round(float(test.covered.mean()), 3),
            mean_half_width=round(float((q * test.sigma).mean()), 2), sigma_factor=round(q, 3)))
        if name == main_name:
            (out / "calibration.json").write_text(json.dumps(dict(sigma_factor=q, level=0.9,
                refer_sigma=float(calib.sigma.quantile(0.8)))))

    best = tables[main_name]
    for name, df in tables.items():
        if name != main_name:  # same patients, so compare them pair by pair
            gain = ((df.pred - df.ef).abs() - (best.pred - best.ef).abs()).to_numpy()
            report[name][f"extra_MAE_vs_{main_name}"] = dict(
                value=round(float(gain.mean()), 3), ci95=bootstrap(lambda i: gain[i].mean(), len(gain)))
    groups = by_group(best)
    groups.to_csv(out / "error_groups.csv", index=False)
    worst = best.assign(abs_error=(best.pred - best.ef).abs()).nlargest(20, "abs_error")
    worst.round(2).to_csv(out / "worst_cases.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    figures(main_name, tables, groups, out)
    print(json.dumps(report, indent=2))
    print(groups.to_string(index=False))


if __name__ == "__main__":
    main()
