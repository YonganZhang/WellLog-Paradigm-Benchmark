"""Source inspection, cohort definition and split-independent quality control."""
import re
import zipfile

import numpy as np
import pandas as pd

from acquire import RAW, ROOT
from loader import FEATURES, TARGET

REPORT = ROOT / "reports"
LOGS = [TARGET, *FEATURES]
LITH = "FORCE_2020_LITHOFACIES_LITHOLOGY"
STEP = .152
TOL = .001
UNITS = dict(DEPT="m", RHOB="g/cm3", DTC="us/ft", GR="gAPI", NPHI="m3/m3",
             SP="mV", PEF="b/e", CALI="in", RDEP="ohm.m")
# Conservative study eligibility bounds. No clipping, no exclusion based on residuals.
BOUNDS = dict(RHOB=(1., 4.), DTC=(30., 350.), NPHI=(-.15, 1.), GR=(0., 1500.),
              PEF=(.01, 500.), CALI=(2., 40.), SP=(-800., 800.), RDEP=(.001, 1e5))


def breaks(frame):
    return frame.WELL.ne(frame.WELL.shift()) | ((frame.DEPTH_MD.diff() - STEP).abs() > TOL)


def longest(ok, gap):
    index = np.flatnonzero(ok)
    if not index.size:
        return 0
    boundaries = np.flatnonzero((np.diff(index) != 1) | gap.to_numpy()[index[1:]]) + 1
    return int(np.diff(np.r_[0, boundaries, index.size]).max())


def las_audit(raw, names):
    checks, units = [], []
    with zipfile.ZipFile(RAW / "las.zip") as z:
        files = {p.split("/")[-1]: p for p in z.namelist()}
        for name in names:
            path = files[name.replace("/", "_") + ".las"]
            header, contents = z.read(path).decode("latin1").replace("\r", "").split("~Ascii")
            uwi = re.search(r"UWI\.\s*(.*?)\s*:", header).group(1)
            if uwi != name:
                raise ValueError((uwi, name))
            curves = header.split("~Curve")[1].split("~Parameter")[0]
            mapping = dict(re.findall(r"^(\S+)\s+\.(\S+)\s+:", curves, re.M))
            if any(mapping.get(c) != unit for c, unit in UNITS.items()):
                raise ValueError((name, mapping))
            step = float(re.search(r"STEP\s*\.m\s+(\S+)", header).group(1))
            if abs(step - STEP) > TOL:
                raise ValueError((name, step))
            units.append(dict(WELL=name, member=path, step_m=step, **{k: mapping[k] for k in UNITS},
                              BS=mapping.get("BS", "unknown")))
            values = np.fromstring(contents, sep=" ").reshape(-1, len(mapping))
            ix = {k: i for i, k in enumerate(mapping)}
            g = raw.loc[raw.WELL.eq(name)].dropna(subset=LOGS)
            sample = g.iloc[np.linspace(0, len(g)-1, 5, dtype=int)]
            for row in sample.itertuples():
                j = np.argmin(abs(values[:, ix["DEPT"]] - row.DEPTH_MD))
                rec = dict(WELL=name, csv_line=row.source_id+2, md=row.DEPTH_MD,
                           las_dept=values[j, ix["DEPT"]], las_md=values[j, ix["DEPTH_MD"]])
                rec["depth_ok"] = max(abs(rec[k]-row.DEPTH_MD) for k in ("las_dept", "las_md")) <= .002
                for c in LOGS:
                    rec["csv_"+c], rec["las_"+c] = getattr(row, c), values[j, ix[c]]
                rec["logs_ok"] = all(np.isclose(rec["csv_"+c], rec["las_"+c], rtol=1e-5, atol=1e-5)
                                     for c in LOGS)
                checks.append(rec)
    table = pd.DataFrame(checks)
    table.to_csv(REPORT / "raw-checks.csv", index=False)
    pd.DataFrame(units).to_csv(REPORT / "las-units.csv", index=False)
    if not table[["depth_ok", "logs_ok"]].all().all():
        raise ValueError(table.loc[~(table.depth_ok & table.logs_ok), ["WELL", "md", "las_dept", "las_md", "logs_ok"]])


def cohort():
    raw = pd.read_csv(RAW / "train.csv", sep=";", usecols=["WELL", "DEPTH_MD", *LOGS, "BS", LITH])
    if len(raw) != 1170511 or raw.WELL.nunique() != 98 or raw.WELL.isna().any():
        raise ValueError("Unexpected training roster")
    raw["source_id"] = np.arange(len(raw))
    raw = raw.sort_values(["WELL", "DEPTH_MD"]).reset_index(drop=True)
    duplicate = raw.duplicated(["WELL", "DEPTH_MD"], keep=False)
    clean = raw.copy()
    quality = []
    for col, (lo, hi) in BOUNDS.items():
        bad = raw[col].notna() & ~raw[col].between(lo, hi)
        clean.loc[bad, col] = np.nan
        quality.append(pd.DataFrame(dict(WELL=raw.WELL, curve=col, nan=raw[col].isna(),
                                         invalid=bad)).groupby(["WELL", "curve"]).sum().reset_index())
    qc = pd.concat(quality)
    qc.to_csv(REPORT / "masked-by-well.csv", index=False)
    ok = clean[LOGS].notna().all(axis=1)
    # Missing target is never interpolated. Permit a single missing predictor, with explicit mask.
    usable = clean.RHOB.notna() & (clean[list(FEATURES)].notna().sum(axis=1) >= 6)
    depth_ok = np.isfinite(clean.DEPTH_MD) & ~duplicate
    stats = []
    for well, g in clean.groupby("WELL"):
        idx = g.index
        full = ok.loc[idx] & depth_ok.loc[idx]
        stats.append(dict(WELL=well, raw_rows=len(g), complete=int(full.sum()), joint=full.mean(),
                          longest_complete=longest(full, breaks(g)), duplicated_md=int(duplicate.loc[idx].sum()),
                          **{c+"_coverage": g[c].notna().mean() for c in LOGS}))
    summary = pd.DataFrame(stats).sort_values(["joint", "WELL"], ascending=[False, True])
    chosen = summary.query("joint >= .50 and longest_complete >= 2048").head(20).WELL.tolist()
    if not 15 <= len(chosen) <= 20:
        raise ValueError(summary.head(25))
    eligible = clean.loc[clean.WELL.isin(chosen) & usable & depth_ok].copy()
    # Fail closed on any exact duplicate observed input vector across different wells,
    # ignoring depth and including partial vectors. Also catch duplicate rows after float32 conversion.
    for dtype in [np.float64, np.float32]:
        x = eligible[list(FEATURES)].astype(dtype)
        collisions = x.duplicated(keep=False)
        if collisions.any():
            same = x[collisions].assign(well=eligible.loc[collisions, "WELL"])
            if (same.groupby(list(FEATURES), dropna=False).well.nunique() > 1).any():
                raise ValueError("Identical input vector found across wells")
    eligible["segment"] = breaks(eligible).cumsum()
    eligible = eligible.loc[eligible.groupby("segment").WELL.transform("size") >= 128].copy()
    eligible["well_id"] = eligible.WELL.map({w:i for i,w in enumerate(sorted(chosen))})
    eligible = eligible.reset_index(drop=True)
    if eligible.WELL.nunique() != len(chosen):
        raise ValueError("No continuous data for a selected well")
    summary["selected"] = summary.WELL.isin(chosen)
    for k, v in {"kept": eligible.groupby("WELL").size(), "segments": eligible.groupby("WELL").segment.nunique(),
                 "md_min_m": eligible.groupby("WELL").DEPTH_MD.min(),
                 "md_max_m": eligible.groupby("WELL").DEPTH_MD.max()}.items():
        summary[k] = summary.WELL.map(v)
    summary.to_csv(REPORT / "wells.csv", index=False)
    print(summary.query("selected")[["WELL", "raw_rows", "joint", "longest_complete", "kept"]].to_string(index=False))
    las_audit(raw, chosen)
    ids = eligible.source_id.to_numpy()
    original = raw.set_index("source_id").loc[ids, LOGS]
    return eligible, original.isna().to_numpy(), original.notna().to_numpy() & eligible[LOGS].isna().to_numpy()
