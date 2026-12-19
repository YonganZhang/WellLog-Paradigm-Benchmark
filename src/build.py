"""Build five locked development folds from the verified training split."""
import json
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold

from acquire import RAW, ROOT, digest, validate
from calibrate import screen
from loader import CACHE, FEATURES, TARGET, starts
from quality import BOUNDS, LITH, LOGS, REPORT, STEP, cohort


def distribution(frame, values, fold, split, stage):
    records = []
    for i, c in enumerate(LOGS):
        a = values[:, i]
        obs = a[np.isfinite(a)]
        if not len(obs):
            raise ValueError(f"Dormant channel in whole {split} fold {fold}: {c}")
        q = np.quantile(obs, [.01, .5, .99])
        records.append(dict(fold=fold, split=split, stage=stage, column=c, n=len(obs),
                            missing=len(frame)-len(obs), mean=obs.mean(), std=obs.std(),
                            min=obs.min(), p01=q[0], median=q[1], p99=q[2], max=obs.max()))
    return records


def variation(frame):
    return frame.groupby("segment")[TARGET].diff().abs().groupby(frame.segment).transform(
        lambda x: x.rolling(9, min_periods=9).mean())


def eval_tags(frame, thresholds):
    # Offline diagnostics only. Never pass truth-derived tags to the model or sampler.
    var = variation(frame)
    width = (frame.CALI - frame.BS).where(frame.BS.gt(0))
    return dict(
        lithology=frame[LITH].to_numpy(np.int32),
        variation=np.select([var.isna(), var <= thresholds["v25"], var >= thresholds["v75"]],
                            [-1, 0, 2], default=1).astype(np.int8),
        enlarged=np.where(width.isna(), -1, width > 1.).astype(np.int8),
        low_density=frame.RHOB.le(thresholds["rho10"]).to_numpy(np.int8),
        partial=frame[list(FEATURES)].isna().any(axis=1).to_numpy(np.int8))


def main():
    t0 = time.perf_counter()
    CACHE.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    validate()
    all_rows, nan, invalid = cohort()
    ids = all_rows.well_id.to_numpy()
    cv = GroupKFold(n_splits=5)
    groups = [np.unique(ids[i]) for _, i in cv.split(ids, groups=all_rows.WELL)]
    if not np.array_equal(np.sort(np.concatenate(groups)), np.unique(ids)):
        raise ValueError("Test groups are not a partition")
    meta = dict(allow_test=False, target=TARGET, features=FEATURES, step_m=STEP, bounds=BOUNDS,
                source=json.loads((RAW / "sources.json").read_text()),
                versions=dict(python=platform.python_version(), pandas=pd.__version__,
                              numpy=np.__version__, sklearn=sklearn.__version__),
                rows=len(all_rows), folds=[])
    # A label-free partition manifest can be used to reconstruct the frozen split
    # later. There is no test prediction or test feature cache in P0.
    test_fold = np.full(len(ids), -1, dtype=np.int8)
    for i, wells in enumerate(groups):
        test_fold[np.isin(ids, wells)] = i
    if (test_fold < 0).any():
        raise ValueError("Unassigned sample")
    manifest = CACHE / "partitions.npz"
    np.savez(manifest, source_id=all_rows.source_id.to_numpy(), well_id=ids,
             segment=all_rows.segment.to_numpy(), test_fold=test_fold, val_fold=(test_fold-1) % 5)
    meta["partitions_sha256"] = digest(manifest)
    distributions, counts, details, scores = [], [], [], []
    for fold, test in enumerate(groups):
        val = groups[(fold + 1) % 5]
        train = np.setdiff1d(np.unique(ids), np.r_[test, val])
        info = dict(fold=fold, sha256={}, eval_sha256={})
        for split, wells in (("train", train), ("val", val), ("test", test)):
            sub = all_rows[np.isin(ids, wells)]
            info[split] = dict(ids=wells.tolist(), wells=sorted(sub.WELL.unique().tolist()), rows=len(sub))
        dev = all_rows[np.isin(ids, train)]
        # Estimate only within this fold. Test rows never enter any estimator.
        length, detail, summary = screen(dev, fold)
        details.append(detail)
        scores.append(summary)
        info["length"] = length
        mean = dev[LOGS].mean().to_numpy()
        scale = dev[LOGS].std(ddof=0).to_numpy()
        if not np.isfinite(mean + scale).all() or np.any(scale <= 0):
            raise ValueError("Unusable training scaler")
        v = variation(dev)
        cuts = dict(v25=v.quantile(.25), v75=v.quantile(.75), rho10=dev.RHOB.quantile(.1))
        info["eval_thresholds"] = cuts
        info["scaler"] = dict(order=LOGS, mean=mean.tolist(), scale=scale.tolist())
        for split in ("train", "val"):
            frame = all_rows[np.isin(ids, info[split]["ids"])]
            raw = frame[LOGS].to_numpy()
            z = (raw - mean) / scale
            for stage, values in (("physical", raw), ("z", z)):
                distributions.extend(distribution(frame, values, fold, split, stage))
            idx = frame.index.to_numpy()
            active = ~(nan[idx] | invalid[idx])
            if not np.array_equal(active, np.isfinite(z)) or not active[:, 0].all():
                raise ValueError("Mask mismatch")
            data = dict(x=np.where(active[:, 1:], z[:, 1:], 0.).astype(np.float32),
                        y=z[:, 0].astype(np.float32), active=active[:, 1:],
                        raw_nan=nan[idx, 1:], qc_invalid=invalid[idx, 1:],
                        source_id=frame.source_id.to_numpy(), md=frame.DEPTH_MD.to_numpy(),
                        segment=frame.segment.to_numpy(np.int32), well_id=frame.well_id.to_numpy(np.int16),
                        mean=mean, scale=scale)
            path = CACHE / f"fold-{fold}-{split}.npz"
            np.savez(path, **data)
            info["sha256"][split] = digest(path)
            tags = eval_tags(frame, cuts)
            tagpath = CACHE / f"eval-only-{fold}-{split}.npz"
            np.savez(tagpath, source_id=data["source_id"], **tags)
            info["eval_sha256"][split] = digest(tagpath)
            ends = starts(data["segment"], length) + length - 1
            info[split]["windows"] = len(ends)
            for axis, values in tags.items():
                for label, n in zip(*np.unique(values[ends], return_counts=True)):
                    counts.append(dict(fold=fold, split=split, axis=axis, label=label, endpoints=n))
        meta["folds"].append(info)
        print(f"Fold {fold} length {length}, held out {info['test']['wells']}", flush=True)
    pd.DataFrame(distributions).to_csv(REPORT / "distributions.csv", index=False)
    pd.DataFrame(counts).to_csv(REPORT / "slice-counts.csv", index=False)
    pd.concat(details).to_csv(REPORT / "cmi-by-well.csv", index=False)
    pd.concat(scores).to_csv(REPORT / "cmi.csv", index=False)
    meta["code_sha256"] = {p.name: digest(p) for p in sorted(ROOT.glob("*.py"))}
    (CACHE / "folds.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(f"Build {time.perf_counter()-t0:.2f} s")


if __name__ == "__main__":
    main()
