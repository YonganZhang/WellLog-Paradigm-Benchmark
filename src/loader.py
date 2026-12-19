"""NumPy-only, development-only loader. No test access exists in this phase."""
import hashlib
import json
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent / "cache"
FEATURES = ("DTC", "NPHI", "GR", "PEF", "CALI", "SP", "RDEP")
TARGET = "RHOB"


def starts(segment, length, stride=1):
    """Segment IDs must designate unique contiguous spans, including well boundaries."""
    if type(length) is not int or type(stride) is not int or min(length, stride) < 1:
        raise ValueError("length and stride must be positive integers")
    edges = np.r_[0, np.flatnonzero(np.diff(segment)) + 1, len(segment)]
    return np.concatenate([np.arange(a, b - length + 1, stride, dtype=np.int64)
                           for a, b in zip(edges[:-1], edges[1:])])


def load_fold(fold, split="train", *, allow_test=False, length=None, stride=1):
    """Each record is a depth sample. Use starts to take windows lazily."""
    if allow_test is not False or type(split) is not str or split not in ("train", "val"):
        raise PermissionError("P0 allows train and val only, with allow_test=False")
    if type(fold) is not int or not 0 <= fold < 5:
        raise ValueError("fold must be an integer from 0 to 4")
    meta = json.loads((CACHE / "folds.json").read_text())["folds"][fold]
    path = CACHE / f"fold-{fold}-{split}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"][split]:
        raise ValueError("Cache digest mismatch")
    with np.load(path, allow_pickle=False) as archive:
        batch = {k: archive[k] for k in archive.files}
    if sorted(np.unique(batch["well_id"]).tolist()) != sorted(meta[split]["ids"]):
        raise ValueError("Unexpected wells")
    if np.intersect1d(batch["well_id"], meta["test"]["ids"]).size:
        raise PermissionError("Held-out well detected")
    if length is None:
        length = meta["length"]
    batch["length"] = length
    batch["starts"] = starts(batch["segment"], length, stride)
    if not batch["starts"].size:
        raise ValueError("No eligible windows")
    return batch
