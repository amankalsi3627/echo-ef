import numpy as np
import pandas as pd

from echoef.recalibrate import compare


def sample(n, seed):
    """A model that pulls weak hearts toward the average, as the real one does."""
    rng = np.random.default_rng(seed)
    ef = np.where(rng.random(n) < 0.22, rng.uniform(15, 50, n), rng.uniform(50, 75, n))
    pred = ef + np.where(ef < 50, 4, -1) + rng.normal(0, 4, n)
    return pd.DataFrame(dict(ef=ef, pred=pred, sigma=rng.uniform(3.5, 4.5, n)))


def test_each_group_reaches_its_target():
    table = compare(sample(4000, 0), sample(20000, 1))
    assert table.loc["one width for all", "coverage_below_50"] < 0.85
    fixed = table.loc["width by true EF group"]
    assert fixed.coverage_below_50 > 0.88 and fixed.coverage_50_up > 0.88
