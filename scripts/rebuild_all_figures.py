"""
Self-contained publication-grade SPEJ revision figure generator (Fig. 2 - Fig. 7)
strictly driven by untouched outer-test FORCE 2020 and Espírito Santo CSVs.

Visual standards:
- SCI Muted Dark Rose-Red & Cold Gray-Blue palette
- Pure Times New Roman / STIX math, pure black (#000000) normal-weight labels
- Unparenthesized bold lowercase panel letters (a, b, c, ...)
- Zero in-plot titles; 350 DPI PNG + vector PDF exports
- Fully portable across both _revision/ and _public_repo/ (no external helper imports)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from matplotlib import font_manager

# Locate data and output directories cleanly whether invoked from _revision/ or _public_repo/scripts/
HERE = Path(__file__).resolve().parent
if (HERE / "results" / "outer_test_core_metrics.csv").exists():
    DATA_DIR = HERE / "results"
    OUT = HERE / "figures"
elif (HERE.parent / "results" / "outer_test_core_metrics.csv").exists():
    DATA_DIR = HERE.parent / "results"
    OUT = HERE.parent / "figures"
elif (HERE.parent / "spej_revision_force2020/phase6_dual_basin/outer_test_eval/outer_test_core_metrics.csv").exists():
    DATA_DIR = HERE.parent / "spej_revision_force2020/phase6_dual_basin/outer_test_eval"
    OUT = HERE / "figures"
else:
    raise FileNotFoundError("Cannot locate outer_test_core_metrics.csv relative to script path.")
OUT.mkdir(parents=True, exist_ok=True)

# Register local Times New Roman / Liberation Serif fallback cleanly if available
for font_dir in [
    Path("/usr/share/fonts"),
    Path("/mnt/data/yongan-admin-2/.local/share/fonts"),
    Path("/mnt/data/yongan-admin-2/.texmf-polyu/fonts"),
]:
    if font_dir.exists():
        for ext in ("*.ttf", "*.otf"):
            for fp in font_dir.rglob(ext):
                if any(k in fp.name.lower() for k in ("times", "termes", "liberationserif")):
                    try:
                        font_manager.fontManager.addfont(str(fp))
                    except Exception:
                        pass

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "text.color": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "axes.linewidth": 0.65,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Unified SCI Muted Dark Rose-Red · Dust Pink · Cold Gray-Blue Palette
C_INK   = "#162830"   # deep slate ink (observed curves / dark accents)
C_BASE  = "#5882A6"   # cold gray-blue (Reg-Terminal A / baseline)
C_BASEL = "#A4BED1"   # soft ice blue (secondary fill)
C_PROP  = "#B8525A"   # SCI muted dark rose-red (Overlap C / primary highlight)
C_PROPL = "#DE9698"   # soft lotus pink (IQR whisker)
C_SAGE  = "#5E9680"   # sage green (SwiGLU / sandstone contrast)
C_PLUM  = "#8E7CA6"   # smoky lavender (XGBoost centered/overlap / BiLSTM sensitivity)
C_GRAY  = "#C8D1D7"   # cool light gray (subtle fills)
C_NEUT  = "#F7F4EE"   # warm neutral center for diverging heatmap

DL_BACKBONES = ["RNN", "GRU", "LSTM", "BiLSTM", "Transformer", "Informer", "Reformer"]

print("[1/7] Loading untouched outer-test CSV tables...")
core_df = pd.read_csv(DATA_DIR / "outer_test_core_metrics.csv")
well_df = pd.read_csv(DATA_DIR / "outer_test_well_level.csv")
pair_df = pd.read_csv(DATA_DIR / "outer_test_paired_stats.csv")
pred_df = pd.read_csv(DATA_DIR / "outer_test_well7_predictions.csv")
shap_df = pd.read_csv(DATA_DIR / "outer_test_shapley_5curves.csv")
low_df  = pd.read_csv(DATA_DIR / "outer_test_low_density_18wells.csv")

zoom_windows = [(1950.0, 2050.0), (2800.0, 2900.0), (3550.0, 3650.0)]

def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=350, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

def get_well_vals(model, code, metric):
    sub = well_df[(well_df["target"] == "RHOB") & (well_df["model"] == model) & (well_df["code"] == code)]
    return sub.sort_values("well")[metric].values

# ======================================================================
# Fig. 2 — Horizontal Multi-Family Dumbbell + 18-Well IQR (Untouched Outer Test)
# Includes XGBoost (centered) #1, overlap, point, SwiGLU, RF, LinearSVR, Ridge, Gardner
# ======================================================================
print("[2/7] Generating Fig. 2 (outer-test multi-family accuracy hierarchy)...")
GROUPS = [
    ("Self-Attention", [
        ("Transformer", ("Transformer", "A"), ("Transformer", "C")),
        ("Reformer",    ("Reformer",    "A"), ("Reformer",    "C")),
        ("Informer",    ("Informer",    "A"), ("Informer",    "C")),
    ]),
    ("Recurrent", [
        ("LSTM",   ("LSTM",   "A"), ("LSTM",   "C")),
        ("GRU",    ("GRU",    "A"), ("GRU",    "C")),
        ("RNN",    ("RNN",    "A"), ("RNN",    "C")),
        ("BiLSTM", ("BiLSTM", "A"), ("BiLSTM", "C")),
    ]),
    ("Pointwise & Tree", [
        ("XGBoost (centered)", ("XGBoost",   "centered"), None),
        ("XGBoost (overlap)",  ("XGBoost",   "overlap"),  None),
        ("XGBoost (point)",    ("XGBoost",   "point"),    None),
        ("SwiGLU (point)",     ("SwiGLU",    "point"),    None),
        ("RF",                 ("RF",        "point"),    None),
        ("LinearSVR",          ("LinearSVR", "point"),    None),
        ("Ridge",              ("Ridge",     "point"),    None),
    ]),
]

row_items = []
y_cursor = 0.0
for g_idx, (g_name, members) in enumerate(GROUPS):
    row_items.append(("header", g_name, y_cursor, g_idx))
    y_cursor -= 0.90
    for lbl, base_spec, ovl_spec in members:
        row_items.append(("model", (lbl, base_spec, ovl_spec), y_cursor, g_idx))
        y_cursor -= 1.0
    y_cursor -= 0.35

ymin_raw = min(r[2] for r in row_items)
row_items = [(t, v, y - ymin_raw + 0.6, g) for t, v, y, g in row_items]
ymax_plot = max(r[2] for r in row_items) + 0.6

gardner_row = core_df[(core_df["model"] == "Gardner") & (core_df["code"] == "point")].iloc[0]
METRICS_2 = [
    ("rmse", r"RMSE (g/cm$^3$)", (0.082, 0.146), float(gardner_row["rmse"]), True),
    ("r2",   r"$R^2$",           (0.45,  0.86),  float(gardner_row["r2"]),   False),
    ("mae",  r"MAE (g/cm$^3$)",  (0.060, 0.114), float(gardner_row["mae"]),  True),
]

band_ranges = {}
for t, v, y, g in row_items:
    if t == "model":
        band_ranges.setdefault(g, []).append(y)

fig, axes = plt.subplots(1, 3, figsize=(7.5, 5.7), sharey=True)
fig.subplots_adjust(wspace=0.14, left=0.22, right=0.985, top=0.885, bottom=0.10)

for col_i, (mcol, xlabel, xlim, ref_val, lower_better) in enumerate(METRICS_2):
    ax = axes[col_i]
    for g, ys in band_ranges.items():
        if g % 2 == 1:
            ax.axhspan(min(ys) - 0.48, max(ys) + 0.48, color="#F3F5F7", zorder=0)

    if xlim[0] < ref_val < xlim[1]:
        ax.axvline(ref_val, color="#6E7B85", ls="--", lw=0.85, zorder=1)
        ax.text(ref_val - 0.0015 if col_i != 1 else ref_val + 0.008, ymax_plot - 0.25,
                "Gardner", fontsize=7.2, style="italic", color="#000000",
                ha="right" if col_i != 1 else "left", va="top")

    ax.grid(axis="x", color="#E5E8EC", linewidth=0.45, zorder=0)

    for t, v, y, g in row_items:
        if t == "header":
            if col_i == 0:
                ax.text(-0.04, y, v, transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=8.0, style="italic", color="#000000")
            continue

        lbl, (bmod, bcode), ovl_spec = v
        vals_b = get_well_vals(bmod, bcode, mcol)
        mb = float(np.mean(vals_b))
        q25_b, q75_b = np.percentile(vals_b, [25, 75])

        if ovl_spec is not None:
            omod, ocode = ovl_spec
            vals_o = get_well_vals(omod, ocode, mcol)
            mo = float(np.mean(vals_o))
            q25_o, q75_o = np.percentile(vals_o, [25, 75])
            ax.plot([q25_o, q75_o], [y, y], color=C_PROPL, lw=2.3, alpha=0.55, solid_capstyle="round", zorder=2)
            improved = (mo < mb) if lower_better else (mo > mb)
            seg_c = C_PROP if improved else C_PLUM
            ax.plot([mb, mo], [y, y], color=seg_c, lw=1.45, zorder=3)
            # Slight vertical offset when markers nearly coincide so both stay legible
            dy = 0.10 if abs(mo - mb) < (xlim[1] - xlim[0]) * 0.012 else 0.0
            ax.scatter([mb], [y - dy], s=30, color=C_BASE, edgecolor="#000000", linewidth=0.45, marker="o", zorder=4)
            ax.scatter([mo], [y + dy], s=36, color=C_PROP, edgecolor="#000000", linewidth=0.45, marker="D", zorder=5)
        else:
            ax.plot([q25_b, q75_b], [y, y], color=C_GRAY, lw=2.3, alpha=0.75, solid_capstyle="round", zorder=2)
            if "SwiGLU" in lbl:
                mc, mk = C_SAGE, "s"
            elif "centered" in lbl or "overlap" in lbl:
                mc, mk = C_PLUM, "^"
            else:
                mc, mk = "#7B9AB6", "o"
            ax.scatter([mb], [y], s=34, color=mc, edgecolor="#000000", linewidth=0.45, marker=mk, zorder=4)

    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, ymax_plot)
    ax.set_xlabel(xlabel, fontsize=8.5, color="#000000")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7.5, colors="#000000")
    ax.text(-0.08 if col_i > 0 else -0.18, 1.025, chr(97 + col_i),
            transform=ax.transAxes, fontsize=10.5, fontweight="bold", color="#000000", va="bottom", ha="left")

model_ys = [y for t, v, y, g in row_items if t == "model"]
model_lbls = [v[0] for t, v, y, g in row_items if t == "model"]
axes[0].set_yticks(model_ys)
axes[0].set_yticklabels(model_lbls, fontsize=8.0, color="#000000")
axes[0].tick_params(axis="y", length=0)
for ax in axes[1:]:
    ax.tick_params(axis="y", length=0)

leg_handles = [
    Line2D([0], [0], marker="D", color="none", markerfacecolor=C_PROP, markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.6, label="Dense overlap (C)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BASE, markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.4, label="Reg-Terminal (A)"),
    Line2D([0], [0], marker="^", color="none", markerfacecolor=C_PLUM, markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.8, label="XGBoost (window)"),
    Line2D([0], [0], marker="s", color="none", markerfacecolor=C_SAGE, markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.2, label="SwiGLU (point)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor="#7B9AB6", markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.2, label="Point classical ML"),
    Line2D([0], [0], color=C_PROPL, lw=2.5, alpha=0.65, label="18-well IQR"),
]
fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.58, 0.985),
           ncol=3, frameon=False, fontsize=7.5, handletextpad=0.4, columnspacing=1.2)
save_fig(fig, "Fig2_metrics_bar")

# ======================================================================
# Fig. 3 — Depth-resolved 7x3 zoom on Untouched Outer-Fold Well 7
# ======================================================================
print("[3/7] Generating Fig. 3 (outer-test Well 7 7x3 depth zoom)...")
Z_COLORS = [C_BASE, C_SAGE, C_PLUM]
y_lo = float(np.percentile(pred_df["True"], 0.5) - 0.10)
y_hi = float(np.percentile(pred_df["True"], 99.5) + 0.10)

fig = plt.figure(figsize=(8.6, 9.8))
outer = GridSpec(1, 2, width_ratios=[0.88, 3.42], wspace=0.22,
                 top=0.94, bottom=0.055, left=0.075, right=0.985)
gs_main = outer[0, 0]
gs_right = GridSpecFromSubplotSpec(len(DL_BACKBONES), 3, subplot_spec=outer[0, 1],
                                   wspace=0.15, hspace=0.26)
ax_main = fig.add_subplot(gs_main)

# Break cleanly across the two unsampled borehole depth gaps (>0.5 m)
_d3 = pred_df["DEPTH"].values
_y3 = pred_df["True"].values
_gap_idx3 = np.where(np.diff(_d3) > 0.5)[0] + 1
_d3_plot = np.insert(_d3.astype(float), _gap_idx3, np.nan)
_y3_plot = np.insert(_y3.astype(float), _gap_idx3, np.nan)
ax_main.plot(_y3_plot, _d3_plot, color=C_INK, lw=0.52, alpha=0.88, zorder=2)
ax_main.invert_yaxis()
ax_main.set_xlabel(r"RHOB (g/cm$^3$)", fontsize=8.5, color="#000000")
ax_main.set_ylabel("Measured Depth (m)", fontsize=9.0, color="#000000")
ax_main.set_xlim(y_lo, y_hi)

for k, ((zs, ze), zc) in enumerate(zip(zoom_windows, Z_COLORS)):
    ax_main.add_patch(Rectangle((y_lo, zs), y_hi - y_lo, ze - zs, lw=1.2, edgecolor=zc, facecolor=zc, alpha=0.10, zorder=4))
    ax_main.add_patch(Rectangle((y_lo, zs), y_hi - y_lo, ze - zs, lw=1.2, edgecolor=zc, facecolor="none", ls="--", zorder=5))
    ax_main.text(y_lo + 0.04, (zs + ze) / 2, f"Z{k+1}", color="#000000", fontsize=8.3,
                 va="center", ha="left", bbox=dict(facecolor="white", edgecolor=zc, boxstyle="round,pad=0.18", lw=0.85))
ax_main.tick_params(labelsize=7.5, colors="#000000")
ax_main.text(-0.28, 1.015, "a", transform=ax_main.transAxes, fontweight="bold", fontsize=10.5, color="#000000")

for i, bb in enumerate(DL_BACKBONES):
    for j, ((zs, ze), zc) in enumerate(zip(zoom_windows, Z_COLORS)):
        ax = fig.add_subplot(gs_right[i, j])
        zdf = pred_df[(pred_df["DEPTH"] >= zs) & (pred_df["DEPTH"] <= ze)]
        ax.plot(zdf["DEPTH"], zdf["True"],      color=C_INK,  lw=1.15, ls="--", alpha=0.58, zorder=2)
        ax.plot(zdf["DEPTH"], zdf[f"{bb}_A"],   color=C_BASE, lw=0.85, alpha=0.88, zorder=3)
        ax.plot(zdf["DEPTH"], zdf[f"{bb}_C"],   color=C_PROP, lw=1.00, alpha=0.96, zorder=4)
        ax.set_xlim(zs, ze)
        if i == 0:
            ax.text(0.5, 1.08, f"Z{j+1} ({int(zs)}–{int(ze)} m)", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=8.5, color="#000000")
            if j == 0:
                ax.text(-0.20, 1.08, "b", transform=ax.transAxes, fontweight="bold", fontsize=10.5, color="#000000", va="bottom")
        if i < len(DL_BACKBONES) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Depth (m)", fontsize=8.0, color="#000000")
        if j == 0:
            ax.set_ylabel(bb, fontsize=8.3, color="#000000")
        ax.tick_params(labelsize=7.0, colors="#000000")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

# Dedicated vertical unit label for panel b
fig.text(0.268, 0.50, r"Bulk Density RHOB (g/cm$^3$)", va="center", rotation="vertical", fontsize=8.8, color="#000000")

handles3 = [
    Line2D([0], [0], color=C_INK,  lw=1.2, ls="--", alpha=0.7, label="Observed RHOB"),
    Line2D([0], [0], color=C_BASE, lw=1.1, label="Reg-Terminal (A)"),
    Line2D([0], [0], color=C_PROP, lw=1.2, label="Dense overlap (C)"),
]
fig.legend(handles=handles3, loc="upper center", bbox_to_anchor=(0.56, 0.992), ncol=3, frameon=False, fontsize=8.5)
save_fig(fig, "Fig3_curve_fitting")

# ======================================================================
# Fig. 4 — 3x3 Hexbin Crossplots on Untouched Outer-Fold Well 7
# Row 1: LinearSVR, RF, XGBoost (centered) — strongest classical comparator!
# Row 2: GRU, Informer, Transformer (Reg-Terminal A)
# Row 3: GRU, Informer, Transformer (Dense Overlap C)
# ======================================================================
print("[4/7] Generating Fig. 4 (outer-test Well 7 3x3 hexbin crossplots)...")
GRID4 = [
    ["LinearSVR_point", "RF_point",    "XGBoost_centered"],
    ["GRU_A",           "Informer_A",  "Transformer_A"],
    ["GRU_C",           "Informer_C",  "Transformer_C"],
]
LABELS4 = [
    ["LinearSVR", "RF", "XGBoost (centered)"],
    ["GRU",       "Informer", "Transformer"],
    ["GRU",       "Informer", "Transformer"],
]
ROW_LABELS4 = ["Classical ML", "Reg-Terminal (A)", "Dense Overlap (C)"]
VMIN, VMAX = 1.90, 2.75
y_true = pred_df["True"].values
sci_cmap = mcolors.LinearSegmentedColormap.from_list(
    "sci_density", ["#EEF2F6", "#A4BED1", "#5882A6", "#8E7CA6", "#B8525A", "#162830"]
)

# Compute shared max hexbin count across all 9 panels for faithful visual comparison
_all_counts = []
for _row in GRID4:
    for _mcol in _row:
        _fig_tmp, _ax_tmp = plt.subplots()
        _hb_tmp = _ax_tmp.hexbin(y_true, pred_df[_mcol].values, gridsize=44, mincnt=1, extent=(VMIN, VMAX, VMIN, VMAX))
        _all_counts.append(float(_hb_tmp.get_array().max()))
        plt.close(_fig_tmp)
SHARED_VMAX = max(_all_counts)

fig, axes = plt.subplots(3, 3, figsize=(7.4, 7.6), sharex=True, sharey=True)
fig.subplots_adjust(left=0.16, right=0.91, top=0.955, bottom=0.075, wspace=0.11, hspace=0.16)

for i, row in enumerate(GRID4):
    for j, mcol in enumerate(row):
        ax = axes[i, j]
        y_p = pred_df[mcol].values
        ax.hexbin(y_true, y_p, gridsize=44, cmap=sci_cmap, mincnt=1, vmin=1, vmax=SHARED_VMAX,
                  extent=(VMIN, VMAX, VMIN, VMAX), linewidths=0)
        ax.plot([VMIN, VMAX], [VMIN, VMAX], color="#000000", ls="--", lw=0.75, alpha=0.7)
        ax.text(0.05, 0.94, LABELS4[i][j], transform=ax.transAxes, ha="left", va="top",
                fontsize=7.8, color="#000000",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="none"))
        ax.set_xlim(VMIN, VMAX); ax.set_ylim(VMIN, VMAX)
        ax.tick_params(labelsize=7.5, colors="#000000")
        if j == 0:
            ax.text(-0.50, 0.5, ROW_LABELS4[i], transform=ax.transAxes, fontsize=8.8,
                    color="#000000", rotation=90, va="center", ha="center")
            ax.text(-0.22, 1.02, chr(97 + i), transform=ax.transAxes, fontweight="bold", fontsize=10.5, color="#000000")

fig.text(0.545, 0.015, r"Observed RHOB (g/cm$^3$)", ha="center", fontsize=9.5, color="#000000")
fig.text(0.088, 0.515, r"Predicted RHOB (g/cm$^3$)", va="center", rotation="vertical", fontsize=9.5, color="#000000")
cbar_ax = fig.add_axes([0.93, 0.30, 0.015, 0.40])
cb = fig.colorbar(axes[0, 0].collections[0], cax=cbar_ax)
cb.set_label("Count", fontsize=8.5, color="#000000")
cb.ax.tick_params(labelsize=7.5, colors="#000000")
save_fig(fig, "Fig4_scatter")

# ======================================================================
# Fig. 5 — Dual-Contrast Paired Bootstrap 95% CI Forest Plot (Untouched Outer Test)
# Panel a: Same-checkpoint Overlap vs. Terminal (C - B) — universal gain!
# Panel b: Full-window Overlap vs. Separate Reg-Terminal (C - A) — honest outer-test parity!
# Negative values = Overlap C lowers RMSE (shaded rose region)
# ======================================================================
print("[5/7] Generating Fig. 5 (dual-contrast C-B and C-A 18-well 95% bootstrap forest plot)...")
order5 = ["Transformer", "Informer", "Reformer", "LSTM", "GRU", "RNN", "BiLSTM", "Equal7"]
labels5 = ["Transformer", "Informer", "Reformer", "LSTM", "GRU", "RNN", "BiLSTM", "7-Model Mean"]
y5 = np.arange(len(order5))[::-1].astype(float)
y5[-1] -= 0.35  # visual gap above 7-model summary row

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.9), sharey=True)
fig.subplots_adjust(wspace=0.14, left=0.16, right=0.98, top=0.86, bottom=0.16)

for p_idx, (contrast, xlim, xlabel) in enumerate([
    ("C-B", (-4.2, 5.6), r"Same-Checkpoint $\Delta\mathrm{RMSE}_{C-B}$ ($\times 10^{-3}$ g/cm$^3$)"),
    ("C-A", (-7.5, 14.5), r"Cross-Arm $\Delta\mathrm{RMSE}_{C-A}$ ($\times 10^{-3}$ g/cm$^3$)"),
]):
    ax = axes[p_idx]
    ax.axvline(0.0, color="#000000", ls="--", lw=0.75, zorder=1)
    ax.axvspan(xlim[0], 0.0, color="#F8F1F2", alpha=0.60, zorder=0)
    ax.axhline(y5[-1] + 0.68, color="#C8D1D7", ls=":", lw=0.75, zorder=1)
    ax.grid(axis="x", color="#E5E8EC", lw=0.45, zorder=0)

    for yi, mod in zip(y5, order5):
        row = pair_df[(pair_df["target"] == "RHOB") & (pair_df["model"] == mod) & (pair_df["contrast"] == contrast)].iloc[0]
        dm = float(row["delta"]) * 1000.0
        lo = float(row["ci_low"]) * 1000.0
        hi = float(row["ci_high"]) * 1000.0
        wins = int(row["wins"])

        if hi < 0:
            col = C_PROP
        elif lo > 0:
            col = C_PLUM
        else:
            col = C_BASE
        mk = "s" if mod == "Equal7" else "D"
        sz = 48 if mod == "Equal7" else 40
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.8 if mod == "Equal7" else 1.5, solid_capstyle="round", zorder=2)
        ax.scatter([dm], [yi], s=sz, color=col, edgecolor="#000000", lw=0.48, marker=mk, zorder=3)
        if p_idx == 0:
            ax.text(hi + 0.18, yi, f"{dm:+.2f} ({wins}/18)", va="center", ha="left", fontsize=7.0, color="#000000")
        else:
            ax.text(hi + 0.28, yi, f"{dm:+.2f}", va="center", ha="left", fontsize=7.0, color="#000000")

    ax.set_xlim(*xlim)
    ax.set_ylim(y5[-1] - 0.65, y5[0] + 0.65)
    ax.set_xlabel(xlabel, fontsize=8.2, color="#000000")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7.5, colors="#000000")
    ax.text(-0.18 if p_idx == 0 else -0.07, 1.04, chr(97 + p_idx),
            transform=ax.transAxes, fontweight="bold", fontsize=10.5, color="#000000")

axes[0].set_yticks(y5)
axes[0].set_yticklabels(labels5, fontsize=8.3, color="#000000")
axes[1].tick_params(axis="y", length=0)

leg5 = [
    Line2D([0], [0], color=C_PROP, marker="D", markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.4, lw=1.6, label="Overlap reduces RMSE (95% CI < 0)"),
    Line2D([0], [0], color=C_BASE, marker="D", markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.4, lw=1.6, label="Near parity (95% CI spans 0)"),
    Line2D([0], [0], color=C_PLUM, marker="D", markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.4, lw=1.6, label="Higher RMSE (95% CI > 0)"),
]
fig.legend(handles=leg5, loc="upper center", bbox_to_anchor=(0.56, 0.99), ncol=3, frameon=False, fontsize=7.3, columnspacing=1.0)
save_fig(fig, "Fig5_paradigm_comparison")

# ======================================================================
# Fig. 6 — Depth-resolved Spatial Localization on Untouched Outer-Fold Well 7
# ======================================================================
print("[6/7] Generating Fig. 6 (outer-test Well 7 depth-resolved residual a-e)...")
MODELS6 = ["GRU", "Informer", "Transformer"]
d = pred_df["DEPTH"].values
true = pred_df["True"].values
STEP = 0.152
ROLLN = int(round(20.0 / STEP)) + 1

def plab6(ax, letter, x=-0.05, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", color="#000000", va="bottom", ha="right")

fig = plt.figure(figsize=(8.4, 6.8))
outer = gridspec.GridSpec(2, 1, height_ratios=[1.12, 1.38], hspace=0.34,
                          left=0.10, right=0.89, top=0.935, bottom=0.085)

gsX = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.0, 1.0], hspace=0.14)
axA = fig.add_subplot(gsX[0])
axB = fig.add_subplot(gsX[1], sharex=axA)

seg_id = (pd.Series(d).diff().fillna(0.0) > 0.5).cumsum()
dd = pd.Series(d).diff()
den_delta = pd.Series(true).diff().abs()
grad = (den_delta / dd).where(dd <= STEP * 1.3)
variation = grad.groupby(seg_id).transform(lambda s: s.rolling(ROLLN, center=True, min_periods=ROLLN // 2).mean()).values
gap_idx6 = np.where(np.diff(d) > 0.5)[0] + 1
d6_brk = np.insert(d.astype(float), gap_idx6, np.nan)
var6_brk = np.insert(variation.astype(float), gap_idx6, np.nan)

axA.plot(d6_brk, var6_brk, color=C_INK, lw=0.8)
axA.fill_between(d6_brk, 0, var6_brk, color=C_BASEL, alpha=0.35, lw=0)
axA.set_ylabel("Local RHOB gradient\n(g cm$^{-3}$ m$^{-1}$)", fontsize=8.3, color="#000000")
axA.set_ylim(bottom=0)
axA.tick_params(labelbottom=False, labelsize=7.5, colors="#000000")
axA.spines[["top", "right"]].set_visible(False)
plab6(axA, "a")

wins = []
for m in MODELS6:
    er = (pred_df[f"{m}_A"] - true).abs()
    ei = (pred_df[f"{m}_C"] - true).abs()
    w = (ei < er).astype(float).groupby(seg_id).transform(lambda s: s.rolling(ROLLN, center=True, min_periods=ROLLN // 2).mean()).values
    wins.append(w)
wmat = np.vstack(wins)
cmap6 = mcolors.LinearSegmentedColormap.from_list("sci_ri", [C_BASE, C_NEUT, C_PROP])
norm6 = mcolors.TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
for sid in seg_id.unique():
    mask_s = (seg_id.values == sid)
    ds = d[mask_s]
    if len(ds) < 2:
        continue
    edges_s = np.r_[ds[0] - STEP / 2, (ds[:-1] + ds[1:]) / 2, ds[-1] + STEP / 2]
    mesh = axB.pcolormesh(edges_s, np.arange(len(MODELS6) + 1), wmat[:, mask_s], cmap=cmap6, norm=norm6, shading="flat", rasterized=True)
axB.set_yticks(np.arange(len(MODELS6)) + 0.5)
axB.set_yticklabels(MODELS6, fontsize=8.2, color="#000000")
axB.set_ylim(0, len(MODELS6))
axB.set_xlabel("Measured Depth (m)", fontsize=8.5, color="#000000")
axB.set_ylabel("Model", fontsize=8.5, color="#000000")
axB.set_xlim(d[0], d[-1])
axB.tick_params(labelsize=7.5, colors="#000000")
axB.spines[["top", "right"]].set_visible(False)
plab6(axB, "b")

cbar = fig.colorbar(mesh, ax=[axA, axB], fraction=0.022, pad=0.015)
cbar.set_ticks([0, 0.5, 1.0])
cbar.set_label("Overlap win fraction (20 m)", fontsize=8.2, color="#000000")
cbar.ax.tick_params(labelsize=7.5, colors="#000000")

gsC2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.16)
for c, m in enumerate(MODELS6):
    ax = fig.add_subplot(gsC2[c])
    er = np.abs(pred_df[f"{m}_A"].values - true)
    ei = np.abs(pred_df[f"{m}_C"].values - true)
    adv = pd.Series(er - ei).groupby(seg_id).transform(lambda s: s.rolling(60, center=True, min_periods=1).mean()).values
    ax.axhspan(zoom_windows[2][0], zoom_windows[2][1], color="#F4E4D8", alpha=0.85, zorder=0)
    ax.axvline(0, color="#000000", lw=0.65, ls="--", zorder=1)
    for sid in seg_id.unique():
        mask_s = (seg_id.values == sid)
        ds = d[mask_s]; adv_s = adv[mask_s]
        ax.fill_betweenx(ds, 0, adv_s, where=adv_s >= 0, color=C_PROP, alpha=0.84, lw=0, zorder=2)
        ax.fill_betweenx(ds, 0, adv_s, where=adv_s < 0,  color=C_BASE, alpha=0.72, lw=0, zorder=2)
    ax.set_ylim(d.max(), d.min())
    lim = max(0.03, float(np.nanpercentile(np.abs(adv), 99)) * 1.2)
    ax.set_xlim(-lim, lim)
    ax.text(0.5, 1.03, m, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.0, color="#000000")
    ax.set_xlabel(r"$|e_{A}|-|e_{C}|$ (g/cm$^3$)", fontsize=8.2, color="#000000")
    if c == 0:
        ax.set_ylabel("Measured Depth (m)", fontsize=8.5, color="#000000")
    else:
        ax.tick_params(labelleft=False)
    ax.tick_params(labelsize=7.5, colors="#000000")
    ax.spines[["top", "right"]].set_visible(False)
    plab6(ax, chr(ord("c") + c))

leg6 = [
    Patch(facecolor=C_PROP, alpha=0.84, label="Dense overlap (C) advantage (> 0)"),
    Patch(facecolor=C_BASE, alpha=0.72, label="Reg-Terminal (A) advantage (< 0)"),
    Patch(facecolor="#F4E4D8", label="Deep high-variation zone Z3"),
]
fig.legend(handles=leg6, loc="upper center", bbox_to_anchor=(0.50, 0.992), ncol=3, frameon=False, fontsize=8.0)
save_fig(fig, "Fig6_residual_depth")

# ======================================================================
# Fig. 7 — 2x3 Synthesis:
#   (a) Cross-Basin Regime Trajectory (FORCE outer-test -> Brazil Zero-Shot -> Brazil Local CV)
#   (b) Exact 32-Coalition 5-Curve Grouped Shapley Attributions (XGBoost & SwiGLU)
#   (c) 17-Well Low-Density Sandstone vs. 18-Well All Low-Density RMSE (Outer Test)
#   (d-f) Outer-Test Well 7 Z1-Z3 Zoomed Waveforms (Transformer A vs. C vs. XGBoost centered)
# ======================================================================
print("[7/7] Generating Fig. 7 (dual-basin, 5-curve Shapley, sandstone tail, and Well 7 Z1-Z3)...")
fig = plt.figure(figsize=(9.6, 6.7))
gs7 = gridspec.GridSpec(2, 3, height_ratios=[1.15, 1.0], wspace=0.34, hspace=0.45,
                        left=0.075, right=0.985, top=0.94, bottom=0.115)

# (a) Cross-Basin Regime Trajectory (outer-test FORCE + sealed Brazil zero-shot + local CV)
ax = fig.add_subplot(gs7[0, 0])
rx = np.array([0, 1, 2])
r_lbls = ["FORCE 2020\nOuter CV", "Espírito Santo\nZero-Shot", "Espírito Santo\nLocal CV"]
t_force = float(core_df[(core_df["model"] == "Transformer") & (core_df["code"] == "C")]["rmse"].iloc[0])
g_force = float(core_df[(core_df["model"] == "GRU")         & (core_df["code"] == "C")]["rmse"].iloc[0])
s_force = float(core_df[(core_df["model"] == "SwiGLU")      & (core_df["code"] == "point")]["rmse"].iloc[0])
x_force = float(core_df[(core_df["model"] == "XGBoost")     & (core_df["code"] == "centered")]["rmse"].iloc[0])
# Load Brazil zero-shot and local summary CSVs directly when available
_ext_dir = DATA_DIR / "external18"
if not _ext_dir.exists():
    _ext_dir = DATA_DIR.parent / "v2" / "external18"
_zdf = pd.read_csv(_ext_dir / "zero-Summary.csv")
_ldf = pd.read_csv(_ext_dir / "local-Summary.csv")
def _get_br(df, mod, arm, rdt):
    return float(df[(df["inputs"] == 5) & (df["t"] == 128) & (df["model"] == mod) & (df["arm"] == arm) & (df["readout"] == rdt)]["rmse"].iloc[0])

series7 = [
    ("Transformer (C)",    [t_force, _get_br(_zdf, "Transformer", "Reg-Seq2Seq", "overlap"), _get_br(_ldf, "Transformer", "Reg-Seq2Seq", "overlap")], C_PROP, "D", "-"),
    ("GRU (C)",            [g_force, _get_br(_zdf, "GRU",         "Reg-Seq2Seq", "overlap"), _get_br(_ldf, "GRU",         "Reg-Seq2Seq", "overlap")], C_BASE, "o", "-"),
    ("SwiGLU (point)",     [s_force, _get_br(_zdf, "SwiGLU",      "point",       "point"),   _get_br(_ldf, "SwiGLU",      "point",       "point")],   C_SAGE, "s", "--"),
    ("XGBoost (centered)", [x_force, _get_br(_zdf, "XGBoost",     "centered",    "point"),   _get_br(_ldf, "XGBoost",     "centered",    "point")],   C_PLUM, "^", "-."),
]
ax.grid(axis="y", color="#E5E8EC", lw=0.45, zorder=0)
for name, vals, col, mk, ls in series7:
    ax.plot(rx, vals, color=col, ls=ls, lw=1.55, marker=mk, markersize=5.2,
            markeredgecolor="#000000", markeredgewidth=0.45, label=name, zorder=3)
ax.set_xticks(rx); ax.set_xticklabels(r_lbls, fontsize=7.3, color="#000000")
ax.set_xlim(-0.25, 2.25); ax.set_ylim(0.071, 0.111)
ax.set_ylabel(r"18-Well RMSE (g/cm$^3$)", fontsize=8.5, color="#000000")
ax.legend(frameon=False, fontsize=6.7, ncol=1, loc="lower left", handlelength=1.8)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.tick_params(labelsize=7.5, colors="#000000")
ax.text(-0.22, 1.05, "a", transform=ax.transAxes, fontweight="bold", fontsize=10.5, color="#000000")

# (b) Exact 32-Coalition 5-Curve Grouped Shapley Attributions
ax = fig.add_subplot(gs7[0, 1])
curves = ["DTC", "NPHI", "RDEP", "PEF", "CALI"]
# Sort by XGBoost overlap share descending
xgb_sh = shap_df[(shap_df["model"] == "XGBoost") & (shap_df["context"] == "overlap")].set_index("curve")["share"] * 100.0
swi_sh = shap_df[(shap_df["model"] == "SwiGLU")  & (shap_df["context"] == "point")].set_index("curve")["share"] * 100.0
curves_ord = ["DTC", "RDEP", "NPHI", "PEF", "CALI"]
yb = np.arange(len(curves_ord))[::-1].astype(float)
ax.grid(axis="x", color="#E5E8EC", lw=0.45, zorder=0)
for yi, cv in zip(yb, curves_ord):
    vx = float(xgb_sh.loc[cv])
    vs = float(swi_sh.loc[cv])
    ax.plot([0, vx], [yi + 0.16, yi + 0.16], color=C_PLUM, lw=2.1, zorder=2)
    ax.scatter([vx], [yi + 0.16], s=40, color=C_PLUM, edgecolor="#000000", lw=0.45, marker="^", zorder=3)
    ax.text(vx + 1.2, yi + 0.16, f"{vx:.1f}%", va="center", ha="left", fontsize=6.8, color="#000000")
    ax.plot([0, vs], [yi - 0.16, yi - 0.16], color=C_SAGE, lw=2.1, zorder=2)
    ax.scatter([vs], [yi - 0.16], s=36, color=C_SAGE, edgecolor="#000000", lw=0.45, marker="s", zorder=3)
    ax.text(vs + 1.2, yi - 0.16, f"{vs:.1f}%", va="center", ha="left", fontsize=6.8, color="#000000")
ax.set_yticks(yb); ax.set_yticklabels(curves_ord, fontsize=8.0, color="#000000")
ax.set_xlim(0, 70.0)
ax.set_xlabel("Grouped Shapley Share (%)", fontsize=8.2, color="#000000")
leg7b = [
    Line2D([0], [0], color=C_PLUM, marker="^", markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.2, lw=1.6, label="XGBoost (overlap)"),
    Line2D([0], [0], color=C_SAGE, marker="s", markeredgecolor="#000000", markeredgewidth=0.45, markersize=4.8, lw=1.6, label="SwiGLU (point)"),
]
ax.legend(handles=leg7b, frameon=False, fontsize=6.8, loc="lower right")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.tick_params(labelsize=7.5, colors="#000000")
ax.text(-0.22, 1.05, "b", transform=ax.transAxes, fontweight="bold", fontsize=10.5, color="#000000")

# (c) Low-Density Tail (<2.20 g/cm3): 17-Well Sandstone Macro vs. 18-Well All-Lithology Macro
ax = fig.add_subplot(gs7[0, 2])
ld_specs = [
    ("Transformer (C)",    "Transformer", "C"),
    ("LSTM (A)",           "LSTM",        "A"),
    ("GRU (C)",            "GRU",         "C"),
    ("Transformer (A)",    "Transformer", "A"),
    ("SwiGLU (point)",     "SwiGLU",      "point"),
    ("XGBoost (centered)", "XGBoost",     "centered"),
]
yc = np.arange(len(ld_specs))[::-1].astype(float)
ax.grid(axis="x", color="#E5E8EC", lw=0.45, zorder=0)
for yi, (lbl, mod, cd) in zip(yc, ld_specs):
    r_sand = float(low_df[(low_df["scope"] == "well_macro") & (low_df["zone"] == "low") & (low_df["lithology"] == "sandstone") & (low_df["model"] == mod) & (low_df["code"] == cd)]["rmse"].iloc[0])
    r_all  = float(low_df[(low_df["scope"] == "well_macro") & (low_df["zone"] == "low") & (low_df["lithology"] == "all")       & (low_df["model"] == mod) & (low_df["code"] == cd)]["rmse"].iloc[0])
    ax.plot([r_all, r_sand], [yi, yi], color="#8E9AA4", lw=1.4, zorder=2)
    ax.scatter([r_all],  [yi], s=36, color=C_BASE, edgecolor="#000000", lw=0.45, marker="o", zorder=3)
    ax.scatter([r_sand], [yi], s=42, color=C_PROP, edgecolor="#000000", lw=0.45, marker="D", zorder=4)
ax.set_yticks(yc); ax.set_yticklabels([s[0] for s in ld_specs], fontsize=7.4, color="#000000")
ax.set_xlim(0.119, 0.151)
ax.set_ylim(-1.45, len(ld_specs) - 0.45)
ax.set_xlabel(r"Low-RHOB RMSE (g/cm$^3$)", fontsize=8.2, color="#000000")
leg7c = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BASE, markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.0, label="All low-RHOB (18 wells)"),
    Line2D([0], [0], marker="D", color="none", markerfacecolor=C_PROP, markeredgecolor="#000000", markeredgewidth=0.45, markersize=5.2, label="Sandstone (17 wells)"),
]
ax.legend(handles=leg7c, frameon=False, fontsize=6.6, loc="lower left", bbox_to_anchor=(0.0, 0.0))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.tick_params(labelsize=7.5, colors="#000000")
ax.text(-0.30, 1.05, "c", transform=ax.transAxes, fontweight="bold", fontsize=10.5, color="#000000")

# (d-f) Outer-Test Well 7 Z1-Z3 Zoomed Local Waveforms
z_titles = ["Z1 (1950–2050 m)", "Z2 (2800–2900 m)", "Z3 (3550–3650 m)"]
for idx_z, ((zs, ze), zt) in enumerate(zip(zoom_windows, z_titles)):
    ax = fig.add_subplot(gs7[1, idx_z])
    zdf = pred_df[(pred_df["DEPTH"] >= zs) & (pred_df["DEPTH"] <= ze)]
    ax.grid(axis="y", color="#E5E8EC", lw=0.45, zorder=0)
    ax.plot(zdf["DEPTH"], zdf["True"],             color=C_INK,  lw=1.20, ls="--", alpha=0.62, zorder=2)
    ax.plot(zdf["DEPTH"], zdf["XGBoost_centered"], color=C_PLUM, lw=0.85, ls="-.", alpha=0.85, zorder=3)
    ax.plot(zdf["DEPTH"], zdf["Transformer_A"],    color=C_BASE, lw=0.90, alpha=0.85, zorder=4)
    ax.plot(zdf["DEPTH"], zdf["Transformer_C"],    color=C_PROP, lw=1.10, alpha=0.96, zorder=5)
    ax.set_xlim(zs, ze)
    ax.text(0.5, 1.03, zt, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.4, color="#000000")
    ax.set_xlabel("Measured Depth (m)", fontsize=8.2, color="#000000")
    if idx_z == 0:
        ax.set_ylabel(r"RHOB (g/cm$^3$)", fontsize=8.5, color="#000000")
    ax.tick_params(labelsize=7.5, colors="#000000")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.text(-0.20 if idx_z == 0 else -0.14, 1.05, chr(ord("d") + idx_z),
            transform=ax.transAxes, fontweight="bold", fontsize=10.5, color="#000000")

leg7_bot = [
    Line2D([0], [0], color=C_INK,  lw=1.25, ls="--", alpha=0.70, label="Observed RHOB"),
    Line2D([0], [0], color=C_PLUM, lw=1.05, ls="-.", label="XGBoost (centered)"),
    Line2D([0], [0], color=C_BASE, lw=1.15, label="Transformer Reg-Terminal (A)"),
    Line2D([0], [0], color=C_PROP, lw=1.25, label="Transformer Dense Overlap (C)"),
]
fig.legend(handles=leg7_bot, loc="lower center", bbox_to_anchor=(0.52, 0.008), ncol=4, frameon=False, fontsize=7.6, columnspacing=1.0)
save_fig(fig, "Fig7_dual_basin_sensitivity")
print("ALL 6 OUTER-TEST FIGURES REBUILT SUCCESSFULLY AT 350 DPI!")
