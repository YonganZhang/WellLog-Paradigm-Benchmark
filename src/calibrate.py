"""Train-only conditional information screening in bits, with within-bin nulls."""
import numpy as np
import pandas as pd

from loader import FEATURES, TARGET

LENGTHS = (8, 16, 32, 50, 64, 96, 128)


def quartile(x):
    return np.searchsorted(np.unique(np.quantile(x, [.25, .5, .75])), x)


def cmi(y, past, now):
    # I(Y_t ; X_{t-k} | X_t), within one well, empirical base-2 entropy.
    xyz = np.bincount(16*y + 4*past + now, minlength=64).reshape(4, 4, 4)
    nz = xyz > 0
    ratio = (xyz * xyz.sum((0, 1))) / np.maximum(
        xyz.sum(0, keepdims=True) * xyz.sum(1, keepdims=True), 1)
    return np.sum(xyz[nz] * np.log2(ratio[nz])) / len(y)


def screen(train, fold):
    records = []
    for well, w in train.groupby("WELL", sort=True):
        rng = np.random.default_rng(2026)
        seg = w.segment.to_numpy()
        eligible = np.flatnonzero(seg[127:] == seg[:-127]) + 127
        y = w[TARGET].to_numpy()
        for col in FEATURES:
            x = w[col].to_numpy()
            t = eligible[np.all(np.isfinite(x[eligible[:, None] - np.array((0,) + tuple(n-1 for n in LENGTHS))]), axis=1)]
            if len(t) < 256:
                continue
            yt, xt = quartile(y[t]), quartile(x[t])
            # Same endpoints for all lengths. Bias diagnostic, not a significance test.
            shuffled = []
            for _ in range(5):
                null = yt.copy()
                for b in np.unique(xt):
                    null[xt == b] = rng.permutation(yt[xt == b])
                shuffled.append(null)
            for n in LENGTHS:
                past = quartile(x[t - n + 1])
                info = cmi(yt, past, xt)
                null = np.mean([cmi(v, past, xt) for v in shuffled])
                records.append(dict(fold=fold, well=well, feature=col, length=n, lag=n-1,
                                    samples=len(t), bits=info, null_bits=null, corrected=info-null))
    table = pd.DataFrame(records)
    if set(table.well) != set(train.WELL) or set(table.feature) != set(FEATURES):
        raise ValueError("CMI lacks training well or channel coverage")
    # Equal weight per feature within a well, then per well. Prefer short near-maxima.
    score = table.groupby(["length", "well"]).corrected.mean().groupby(level=0).mean()
    if score.max() <= 0:
        raise ValueError("No positive conditional information")
    length = int(score.index[score >= .95 * score.max()].min())
    return length, table, score.reset_index().assign(fold=fold, selected=score.index == length)
