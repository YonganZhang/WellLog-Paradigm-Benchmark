"""Measure end-to-end fold reads, verification and construction of one minibatch."""
import time

t0 = time.perf_counter()
import json
import numpy as np
from loader import load_fold

timings = []
for fold in range(5):
    start = time.perf_counter()
    for split in ("train", "val"):
        batch = load_fold(fold, split)
        index = batch["starts"][:64, None] + np.arange(batch["length"])
        assert np.isfinite(batch["x"][index]).all()
        assert np.isfinite(batch["y"][index]).all()
    timings.append(time.perf_counter() - start)
elapsed = time.perf_counter() - t0
print(json.dumps(dict(seconds_with_numpy_import=elapsed, per_fold=timings, numpy=np.__version__)))
if elapsed > 10:
    raise SystemExit("Cache startup exceeded 10 seconds")
