"""
Publication-grade SPEJ revision figures (Fig. 2 - Fig. 7) strictly following
research-sci-plot (SCI Muted Dark Rose-Red & Cold Gray-Blue temperature palette,
100% pure Times New Roman, pure black #000000 normal-weight labels, unparenthesized
bold lowercase panel letters a/b/c, zero in-plot titles, diverse visual encodings
across figures — zero repetitive bar-chart walls!).

Original Fig. 1 (Fig1_framework.png / Fig1_framework_author.pdf) is preserved untouched.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT
REV = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))
import contract
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'TeX Gyre Termes', 'Liberation Serif'],
    'mathtext.fontset': 'stix',
    'axes.edgecolor': '#000000',
    'axes.labelcolor': '#000000',
    'text.color': '#000000',
    'xtick.color': '#000000',
    'ytick.color': '#000000',
    'axes.linewidth': 0.65,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Unified SCI Muted Dark Rose-Red · Dust Pink · Cold Gray-Blue Palette (唯一真源)
C_INK   = '#162830'   # deep slate ink (observed curves / dark accents)
C_BASE  = '#5882A6'   # cold gray-blue (Reg-Terminal / baseline / T=50)
C_BASEL = '#A4BED1'   # soft ice blue (secondary baseline / light fill)
C_PROP  = '#B8525A'   # SCI muted dark rose-red (Dense Overlap / primary proposed)
C_PROPL = '#DE9698'   # soft lotus pink (secondary fill)
C_SAGE  = '#5E9680'   # sage green (SwiGLU / positive delta)
C_PLUM  = '#8E7CA6'   # smoky lavender (XGBoost / secondary comparator)
C_GRAY  = '#C8D1D7'   # cool light gray (reference bands / subtle fills)
C_NEUT  = '#F7F4EE'   # warm neutral center for diverging heatmap

DL_BACKBONES = ['RNN', 'GRU', 'LSTM', 'BiLSTM', 'Transformer', 'Informer', 'Reformer']

# ======================================================================
# 1. Exact 18-well physical-unit metrics (per-well table for all models)
# ======================================================================
WELL_CACHE = REV / "well_level_all_models.csv"
if WELL_CACHE.exists() and (REV / "well7_predictions_force2020.csv").exists():
    print("[1/7] Loading cached 18-well per-well physical metrics & Well 7 predictions...")
    wdf = pd.read_csv(WELL_CACHE)
    pred_df = pd.read_csv(REV / "well7_predictions_force2020.csv")
else:
    print("[1/7] Computing exact 18-well physical-unit R2 / MAE / RMSE for every model...")
    fold_data = {}
    for f in range(5):
        b = contract.load_fold(f, "val", allow_test=False)
        idx_map = {int(s): i for i, s in enumerate(b['source_id'])}
        fold_data[f] = (b, idx_map, float(b['mean'][0]), float(b['scale'][0]))

    def eval_well_metrics(model, arm, key, seeds=(42, 43, 44), is_cpu=False, ctx='point'):
        well_seeds = {}
        for f in range(5):
            b, idx_map, mu, sc = fold_data[f]
            for s in seeds:
                if is_cpu:
                    if model == 'RF':
                        p = V2 / f"runs/FORCE_RHOB_RF_point_t128_f{f}_s{s}_d_i1_lr0.001_e0_point/predictions.npz"
                    elif model == 'XGBoost':
                        p = V2 / f"runs/FORCE_RHOB_XGBoost_point_t128_f{f}_s42_d_i1_lr0.001_e0_{ctx}/predictions.npz"
                    else:
                        p = V2 / f"runs/FORCE_RHOB_{model}_point_t128_f{f}_s42_d_i1_lr0.001_e0_point/predictions.npz"
                else:
                    p = V2 / f"runs/FORCE_RHOB_{model}_{arm}_t128_f{f}_s{s}_d_i1_lr0.001_e40/predictions.npz"
                npz = np.load(p)
                rows = np.array([idx_map[int(sid)] for sid in npz['source']])
                yt_all = b['y'][rows] * sc + mu
                yp_all = npz[key] * sc + mu
                wells = b['well_id'][rows]
                for w in np.unique(wells):
                    m = wells == w
                    yt, yp = yt_all[m], yp_all[m]
                    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
                    mae = float(np.mean(np.abs(yt - yp)))
                    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
                    r2 = 1.0 - float(np.sum((yt - yp) ** 2)) / ss_tot if ss_tot > 0 else np.nan
                    well_seeds.setdefault(int(w), []).append((r2, mae, rmse))
        out = []
        for w, lst in sorted(well_seeds.items()):
            arr = np.array(lst)
            out.append(dict(well=w, R2=arr[:, 0].mean(), MAE=arr[:, 1].mean(), RMSE=arr[:, 2].mean()))
        return out

    recs = []
    specs = [
        ('Gardner', 'point', 'point', (42,), True, 'point', 'Gardner'),
        ('LinearSVR', 'point', 'point', (42,), True, 'point', 'LinearSVR'),
        ('RF', 'point', 'point', (42, 43, 44), True, 'point', 'RF'),
        ('XGBoost', 'point', 'point', (42,), True, 'point', 'XGBoost_point'),
        ('XGBoost', 'point', 'point', (42,), True, 'overlap', 'XGBoost_overlap'),
        ('SwiGLU', 'point', 'point', (42, 43, 44), False, 'point', 'SwiGLU'),
    ]
    for bb in DL_BACKBONES:
        specs.append((bb, 'Reg-Terminal', 'terminal', (42, 43, 44), False, 'seq', f'{bb}_Reg'))
        specs.append((bb, 'Imp-Masked', 'overlap', (42, 43, 44), False, 'seq', f'{bb}_Imp'))
        specs.append((bb, 'Reg-Seq2Seq', 'terminal', (42, 43, 44), False, 'seq', f'{bb}_SeqTerm'))
    for mod, arm, key, sds, is_cpu, ctx, tag in specs:
        for row in eval_well_metrics(mod, arm, key, seeds=sds, is_cpu=is_cpu, ctx=ctx):
            row['Model'] = tag
            recs.append(row)
    wdf = pd.DataFrame(recs)
    wdf.to_csv(WELL_CACHE, index=False)
    pred_df = pd.read_csv(REV / "well7_predictions_force2020.csv")

dmin, dmax = float(pred_df['DEPTH'].min()), float(pred_df['DEPTH'].max())
zoom_windows = [(1950.0, 2050.0), (2800.0, 2900.0), (3550.0, 3650.0)]

def save_fig(fig, stem, check_caption=True):
    fs.normalize_fonts(fig)
    if check_caption:
        fs.assert_no_caption_text(fig)
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches='tight', facecolor='white')
    plt.close(fig)

# ======================================================================
# Fig. 2 — REDESIGNED per grouped-model-comparison.md!
# Horizontal multi-family Cleveland dumbbell + 18-well IQR intervals
# Panels a (RMSE), b (R2), c (MAE) — NO rotated bars, NO truncated bar jungle!
# ======================================================================
print("[2/7] Generating redesigned Fig. 2 (horizontal grouped family dumbbell + 18-well spread)...")
# Layout rows top-to-bottom (higher y = top)
GROUPS = [
    ("Self-Attention", [
        ("Transformer", "Transformer_Reg", "Transformer_Imp"),
        ("Informer",    "Informer_Reg",    "Informer_Imp"),
        ("Reformer",    "Reformer_Reg",    "Reformer_Imp"),
    ]),
    ("Recurrent", [
        ("GRU",    "GRU_Reg",    "GRU_Imp"),
        ("RNN",    "RNN_Reg",    "RNN_Imp"),
        ("LSTM",   "LSTM_Reg",   "LSTM_Imp"),
        ("BiLSTM", "BiLSTM_Reg", "BiLSTM_Imp"),
    ]),
    ("Pointwise & Tree", [
        ("XGBoost (overlap)", "XGBoost_overlap", None),
        ("SwiGLU (point)",    "SwiGLU",          None),
        ("XGBoost (point)",   "XGBoost_point",   None),
        ("RF",                "RF",              None),
        ("LinearSVR",         "LinearSVR",       None),
    ]),
]

# Assign y coordinates with a blank header row between families
row_items = []
y_cursor = 0
for g_idx, (g_name, members) in enumerate(GROUPS):
    row_items.append(("header", g_name, y_cursor, g_idx))
    y_cursor -= 0.92
    for lbl, m_base, m_ovl in members:
        row_items.append(("model", (lbl, m_base, m_ovl), y_cursor, g_idx))
        y_cursor -= 1.0
    y_cursor -= 0.35

# Shift y so bottom is 0
ymin_raw = min(r[2] for r in row_items)
row_items = [(t, v, y - ymin_raw + 0.6, g) for t, v, y, g in row_items]
ymax_plot = max(r[2] for r in row_items) + 0.6

gardner_rmse = wdf[wdf.Model == 'Gardner']['RMSE'].mean()
gardner_r2   = wdf[wdf.Model == 'Gardner']['R2'].mean()
gardner_mae  = wdf[wdf.Model == 'Gardner']['MAE'].mean()

fig, axes = plt.subplots(1, 3, figsize=(7.4, 5.2), sharey=True)
fig.subplots_adjust(wspace=0.14, left=0.21, right=0.98, top=0.88, bottom=0.11)

METRICS_2 = [
    ("RMSE", r"RMSE (g/cm$^3$)", (0.082, 0.146), gardner_rmse, True),
    ("R2",   r"$R^2$",           (0.46,  0.86),  gardner_r2,   False),
    ("MAE",  r"MAE (g/cm$^3$)",  (0.060, 0.114), gardner_mae,  True),
]

# Alternating soft gray shading for middle family
band_ranges = {}
for t, v, y, g in row_items:
    if t == "model":
        band_ranges.setdefault(g, []).append(y)

for col_i, (mcol, xlabel, xlim, ref_val, lower_better) in enumerate(METRICS_2):
    ax = axes[col_i]
    # Subtle alternating family background band
    for g, ys in band_ranges.items():
        if g % 2 == 1:
            ax.axhspan(min(ys) - 0.48, max(ys) + 0.48, color='#F3F5F7', zorder=0)

    # Neutral dashed Gardner reference line (only if within x-range)
    if xlim[0] < ref_val < xlim[1]:
        ax.axvline(ref_val, color='#6E7B85', ls='--', lw=0.85, zorder=1)
        ax.text(ref_val - 0.0015 if col_i != 1 else ref_val + 0.006, ymax_plot - 0.25,
                'Gardner', fontsize=7, style='italic', color='#000000',
                ha='right' if col_i != 1 else 'left', va='top')

    # Subtle vertical gridlines for reading precision
    ax.grid(axis='x', color='#E5E8EC', linewidth=0.45, zorder=0)

    for t, v, y, g in row_items:
        if t == "header":
            if col_i == 0:
                ax.text(-0.04, y, v, transform=ax.get_yaxis_transform(),
                        ha='right', va='center', fontsize=8, style='italic', color='#000000')
            continue

        lbl, m_base, m_ovl = v
        vals_b = wdf[wdf.Model == m_base][mcol].values
        mb = float(np.mean(vals_b))
        q25_b, q75_b = np.percentile(vals_b, [25, 75])

        if m_ovl is not None:
            vals_o = wdf[wdf.Model == m_ovl][mcol].values
            mo = float(np.mean(vals_o))
            q25_o, q75_o = np.percentile(vals_o, [25, 75])
            # Draw soft IQR whisker behind overlap diamond
            ax.plot([q25_o, q75_o], [y, y], color=C_PROPL, lw=2.3, alpha=0.55, solid_capstyle='round', zorder=2)
            # Draw connecting shift segment between Reg-Terminal and Dense Overlap
            improved = (mo < mb) if lower_better else (mo > mb)
            seg_c = C_PROP if improved else '#7C6896'
            ax.plot([mb, mo], [y, y], color=seg_c, lw=1.45, zorder=3)
            # Markers
            ax.scatter([mb], [y], s=32, color=C_BASE, edgecolor='#000000', linewidth=0.45, marker='o', zorder=4)
            ax.scatter([mo], [y], s=38, color=C_PROP, edgecolor='#000000', linewidth=0.45, marker='D', zorder=5)
        else:
            # Pointwise / Tree baseline
            ax.plot([q25_b, q75_b], [y, y], color=C_GRAY, lw=2.3, alpha=0.75, solid_capstyle='round', zorder=2)
            mc = C_SAGE if 'SwiGLU' in lbl else (C_PLUM if 'overlap' in lbl else '#7B9AB6')
            mk = 's' if 'SwiGLU' in lbl else ('^' if 'overlap' in lbl else 'o')
            ax.scatter([mb], [y], s=34, color=mc, edgecolor='#000000', linewidth=0.45, marker=mk, zorder=4)

    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, ymax_plot)
    ax.set_xlabel(xlabel, fontsize=8.5, color='#000000')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=7.5, colors='#000000')
    ax.text(-0.08 if col_i > 0 else -0.18, 1.03, chr(97 + col_i),
            transform=ax.transAxes, fontsize=10.5, fontweight='bold', color='#000000', va='bottom', ha='left')

# Set Y tick labels strictly on left axis, pure black normal weight
model_ys = [y for t, v, y, g in row_items if t == "model"]
model_lbls = [v[0] for t, v, y, g in row_items if t == "model"]
axes[0].set_yticks(model_ys)
axes[0].set_yticklabels(model_lbls, fontsize=8, color='#000000', fontweight='normal')
axes[0].tick_params(axis='y', length=0)
for ax in axes[1:]:
    ax.tick_params(axis='y', length=0)

# Clean top legend outside axes
leg_handles = [
    Line2D([0], [0], marker='D', color='none', markerfacecolor=C_PROP, markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.8, label='Dense overlap'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor=C_BASE, markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.5, label='Reg-Terminal'),
    Line2D([0], [0], marker='s', color='none', markerfacecolor=C_SAGE, markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.3, label='SwiGLU'),
    Line2D([0], [0], marker='^', color='none', markerfacecolor=C_PLUM, markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.8, label='XGBoost (overlap)'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor='#7B9AB6', markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.3, label='Classical ML'),
    Line2D([0], [0], color=C_PROPL, lw=2.6, alpha=0.65, label='18-well IQR'),
]
fig.legend(handles=leg_handles, loc='upper center', bbox_to_anchor=(0.57, 0.985),
           ncol=6, frameon=False, fontsize=7.5, handletextpad=0.4, columnspacing=1.0)
save_fig(fig, 'Fig2_metrics_bar')

# ======================================================================
# Fig. 3 — Depth-resolved 7x3 zoom (harmonized to SCI Muted Palette + Times New Roman)
# ======================================================================
print("[3/7] Generating harmonized Fig. 3 (4-col 7x3 depth zoom, SCI palette + TNR)...")
Z_COLORS = [C_BASE, C_SAGE, C_PLUM]
y_lo, y_hi = float(np.percentile(pred_df['True'], 0.5) - 0.1), float(np.percentile(pred_df['True'], 99.5) + 0.1)

fig = plt.figure(figsize=(8.6, 9.8))
outer = GridSpec(1, 2, width_ratios=[0.85, 3.45], wspace=0.19,
                 top=0.94, bottom=0.055, left=0.072, right=0.985)
gs_main = outer[0, 0]
gs_right = GridSpecFromSubplotSpec(len(DL_BACKBONES), 3, subplot_spec=outer[0, 1],
                                   wspace=0.15, hspace=0.26)
ax_main = fig.add_subplot(gs_main)
ax_main.plot(pred_df['True'], pred_df['DEPTH'], color=C_INK, lw=0.52, alpha=0.88, zorder=2)
ax_main.invert_yaxis()
ax_main.set_xlabel(r'RHOB (g/cm$^3$)', fontsize=8.5, color='#000000')
ax_main.set_ylabel('Measured Depth (m)', fontsize=9, color='#000000')
ax_main.set_xlim(y_lo, y_hi)

for k, ((zs, ze), zc) in enumerate(zip(zoom_windows, Z_COLORS)):
    rect = Rectangle((y_lo, zs), y_hi - y_lo, ze - zs, linewidth=1.25, edgecolor=zc,
                     facecolor=zc, alpha=0.10, zorder=4)
    ax_main.add_patch(rect)
    rect_b = Rectangle((y_lo, zs), y_hi - y_lo, ze - zs, linewidth=1.25, edgecolor=zc,
                       facecolor='none', linestyle='--', zorder=5)
    ax_main.add_patch(rect_b)
    ax_main.text(y_lo + 0.04, (zs + ze) / 2, f'Z{k+1}', color='#000000', fontsize=8.5,
                 va='center', ha='left', bbox=dict(facecolor='white', edgecolor=zc, boxstyle='round,pad=0.2', linewidth=0.9))
ax_main.tick_params(labelsize=7.5, colors='#000000')
ax_main.text(-0.28, 1.015, 'a', transform=ax_main.transAxes, fontweight='bold', fontsize=10.5, color='#000000')

for i, bb in enumerate(DL_BACKBONES):
    for j, ((zs, ze), zc) in enumerate(zip(zoom_windows, Z_COLORS)):
        ax = fig.add_subplot(gs_right[i, j])
        zdf = pred_df[(pred_df['DEPTH'] >= zs) & (pred_df['DEPTH'] <= ze)]
        ax.plot(zdf['DEPTH'], zdf['True'], color=C_INK, lw=1.15, ls='--', alpha=0.58, zorder=2)
        ax.plot(zdf['DEPTH'], zdf[f'{bb}_Reg'], color=C_BASE, lw=0.85, alpha=0.88, zorder=3)
        ax.plot(zdf['DEPTH'], zdf[f'{bb}_Imp'], color=C_PROP, lw=1.0, alpha=0.96, zorder=4)
        ax.set_xlim(zs, ze)
        if i == 0:
            ax.text(0.5, 1.08, f'Z{j+1} ({int(zs)}–{int(ze)} m)', transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=8.5, color='#000000')
            if j == 0:
                ax.text(-0.18, 1.08, 'b', transform=ax.transAxes, fontweight='bold', fontsize=10.5, color='#000000', va='bottom')
        if i < len(DL_BACKBONES) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('Depth (m)', fontsize=8, color='#000000')
        if j == 0:
            ax.set_ylabel(bb, fontsize=8.5, color='#000000', fontweight='normal')
        ax.tick_params(labelsize=7, colors='#000000')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

handles3 = [
    Line2D([0], [0], color=C_INK, lw=1.2, ls='--', alpha=0.7, label='Observed RHOB'),
    Line2D([0], [0], color=C_BASE, lw=1.1, label='Reg-Terminal'),
    Line2D([0], [0], color=C_PROP, lw=1.2, label='Dense overlap'),
]
fig.legend(handles=handles3, loc='upper center', bbox_to_anchor=(0.56, 0.992), ncol=3, frameon=False, fontsize=8.5)
save_fig(fig, 'Fig3_curve_fitting')

# ======================================================================
# Fig. 4 — 3x3 Hexbin Crossplots (harmonized to SCI temperature colormap + TNR)
# ======================================================================
print("[4/7] Generating harmonized Fig. 4 (3x3 hexbin, SCI palette + TNR)...")
GRID4 = [
    ['LinearSVR', 'RF', 'XGBoost'],
    ['GRU_Reg', 'Informer_Reg', 'Transformer_Reg'],
    ['GRU_Imp', 'Informer_Imp', 'Transformer_Imp'],
]
LABELS4 = [
    ['LinearSVR', 'RF', 'XGBoost'],
    ['GRU', 'Informer', 'Transformer'],
    ['GRU', 'Informer', 'Transformer'],
]
ROW_LABELS4 = ['Pointwise ML', 'Reg-Terminal', 'Dense Overlap']
VMIN, VMAX = 1.90, 2.75
y_true = pred_df['True'].values
sci_cmap = mcolors.LinearSegmentedColormap.from_list(
    'sci_density', ['#EEF2F6', '#A4BED1', '#5882A6', '#8E7CA6', '#B8525A', '#162830']
)

fig, axes = plt.subplots(3, 3, figsize=(7.4, 7.6), sharex=True, sharey=True)
fig.subplots_adjust(left=0.16, right=0.91, top=0.955, bottom=0.075, wspace=0.11, hspace=0.16)

for i, row in enumerate(GRID4):
    for j, mcol in enumerate(row):
        ax = axes[i, j]
        y_p = pred_df[mcol].values
        hb = ax.hexbin(y_true, y_p, gridsize=44, cmap=sci_cmap, mincnt=1,
                       extent=(VMIN, VMAX, VMIN, VMAX), linewidths=0)
        ax.plot([VMIN, VMAX], [VMIN, VMAX], color='#000000', ls='--', lw=0.75, alpha=0.7)
        ax.text(0.05, 0.94, LABELS4[i][j], transform=ax.transAxes, ha='left', va='top',
                fontsize=8, color='#000000',
                bbox=dict(boxstyle='round,pad=0.18', facecolor='white', alpha=0.88, edgecolor='none'))
        ax.set_xlim(VMIN, VMAX); ax.set_ylim(VMIN, VMAX)
        ax.tick_params(labelsize=7.5, colors='#000000')
        if j == 0:
            ax.text(-0.50, 0.5, ROW_LABELS4[i], transform=ax.transAxes, fontsize=8.8,
                    color='#000000', rotation=90, va='center', ha='center')
            ax.text(-0.22, 1.02, chr(97 + i), transform=ax.transAxes, fontweight='bold', fontsize=10.5, color='#000000')

fig.text(0.545, 0.015, r'Observed RHOB (g/cm$^3$)', ha='center', fontsize=9.5, color='#000000')
fig.text(0.088, 0.515, r'Predicted RHOB (g/cm$^3$)', va='center', rotation='vertical', fontsize=9.5, color='#000000')
cbar_ax = fig.add_axes([0.93, 0.30, 0.015, 0.40])
cb = fig.colorbar(axes[0, 0].collections[0], cax=cbar_ax)
cb.set_label('Count', fontsize=8.5, color='#000000')
cb.ax.tick_params(labelsize=7.5, colors='#000000')
save_fig(fig, 'Fig4_scatter')

# ======================================================================
# Fig. 5 — REDESIGNED!
# Panel a: Horizontal Paired Dumbbell (Dense terminal vs Dense overlap)
# Panel b: Bootstrap 95% CI Forest Plot (paired RMSE reduction across 18 wells)
# ======================================================================
print("[5/7] Generating redesigned Fig. 5 (paired dumbbell + 18-well 95% bootstrap forest plot)...")
rng = np.random.default_rng(42)
order5 = ['Transformer', 'Informer', 'Reformer', 'LSTM', 'RNN', 'GRU', 'BiLSTM']
term_m, ovl_m, d_mean, d_lo, d_hi, wins_n = [], [], [], [], [], []
for bb in order5:
    t_s = wdf[wdf.Model == f'{bb}_SeqTerm'].sort_values('well')['RMSE'].values
    o_s = wdf[wdf.Model == f'{bb}_Imp'].sort_values('well')['RMSE'].values
    diff = (t_s - o_s) * 1000.0  # positive = overlap improves (reduces RMSE)
    boot = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(10000)])
    term_m.append(t_s.mean()); ovl_m.append(o_s.mean())
    d_mean.append(diff.mean())
    d_lo.append(np.percentile(boot, 2.5)); d_hi.append(np.percentile(boot, 97.5))
    wins_n.append(int((diff > 0).sum()))

y5 = np.arange(len(order5))[::-1]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
fig.subplots_adjust(wspace=0.18, left=0.14, right=0.97, top=0.87, bottom=0.15)

# Panel a: Paired Dumbbell on identical dense checkpoints
ax = axes[0]
ax.axvline(0.10171, color='#6E7B85', ls='--', lw=0.85, zorder=1)
ax.text(0.10185, len(order5) - 0.55, 'XGBoost\n(point)', fontsize=7, style='italic', color='#000000', va='top')
ax.grid(axis='x', color='#E5E8EC', lw=0.45, zorder=0)
for yi, tm, om in zip(y5, term_m, ovl_m):
    c_line = C_PROP if om < tm else C_PLUM
    ax.plot([tm, om], [yi, yi], color=c_line, lw=1.7, zorder=2)
    ax.scatter([tm], [yi], s=38, color=C_BASE, edgecolor='#000000', lw=0.45, marker='o', zorder=3)
    ax.scatter([om], [yi], s=44, color=C_PROP, edgecolor='#000000', lw=0.45, marker='D', zorder=4)
ax.set_yticks(y5); ax.set_yticklabels(order5, fontsize=8.5, color='#000000')
ax.set_xlim(0.0972, 0.1058)
ax.set_xlabel(r'18-Well RMSE (g/cm$^3$)', fontsize=8.5, color='#000000')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=7.5, colors='#000000')
ax.text(-0.18, 1.04, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10.5, color='#000000')

# Panel b: 18-Well Paired Bootstrap 95% CI Forest Plot
ax = axes[1]
ax.axvline(0.0, color='#000000', ls='--', lw=0.75, zorder=1)
ax.axvspan(0.0, 3.2, color='#F8F1F2', alpha=0.55, zorder=0)
ax.grid(axis='x', color='#E5E8EC', lw=0.45, zorder=0)
for yi, dm, lo, hi in zip(y5, d_mean, d_lo, d_hi):
    sig_pos = lo > 0
    col = C_PROP if sig_pos else (C_SAGE if dm > 0 else C_PLUM)
    ax.plot([lo, hi], [yi, yi], color=col, lw=1.7, solid_capstyle='round', zorder=2)
    ax.scatter([dm], [yi], s=44, color=col, edgecolor='#000000', lw=0.45, marker='D', zorder=3)
    txt_x = hi + 0.12 if dm >= 0 else hi + 0.12
    ax.text(txt_x, yi, f'{dm:+.2f}', va='center', ha='left', fontsize=7.2, color='#000000')
ax.set_xlim(-6.6, 3.35)
ax.set_xlabel(r'Overlap RMSE Reduction ($\times 10^{-3}$ g/cm$^3$, 95% CI)', fontsize=8.5, color='#000000')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=7.5, colors='#000000')
ax.tick_params(axis='y', length=0)
ax.text(-0.08, 1.04, 'b', transform=ax.transAxes, fontweight='bold', fontsize=10.5, color='#000000')

leg5 = [
    Line2D([0], [0], marker='o', color='none', markerfacecolor=C_BASE, markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.5, label='Dense terminal readout'),
    Line2D([0], [0], marker='D', color='none', markerfacecolor=C_PROP, markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.8, label='Dense overlap readout'),
    Line2D([0], [0], color=C_PROP, lw=1.8, label='Significant gain (95% CI > 0)'),
    Line2D([0], [0], color=C_PLUM, lw=1.8, label='Terminal-selection sensitivity'),
]
fig.legend(handles=leg5, loc='upper center', bbox_to_anchor=(0.54, 0.99), ncol=4, frameon=False, fontsize=7.3, columnspacing=1.0)
save_fig(fig, 'Fig5_paradigm_comparison')

# ======================================================================
# Fig. 6 — Composite depth residual (harmonized to SCI palette + TNR, clean no-title)
# ======================================================================
print("[6/7] Generating harmonized Fig. 6 (depth-resolved residual composite, SCI palette + TNR)...")
MODELS6 = ["GRU", "Informer", "Transformer"]
d = pred_df["DEPTH"].values; true = pred_df["True"].values
STEP = 0.152; ROLLN = int(round(20.0 / STEP)) + 1

def plab6(ax, letter, x=-0.05, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", color="#000000", va="bottom", ha="right")

fig = plt.figure(figsize=(8.2, 13.8))
outer = gridspec.GridSpec(3, 1, height_ratios=[1.15, 1.35, 2.40], hspace=0.28,
                          left=0.10, right=0.89, top=0.965, bottom=0.045)

gsX = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.0, 1.0], hspace=0.12)
axA = fig.add_subplot(gsX[0]); axB = fig.add_subplot(gsX[1], sharex=axA)
dd = pd.Series(d).diff(); den_delta = pd.Series(true).diff().abs()
grad = (den_delta / dd).where(dd <= STEP * 1.3)
variation = grad.rolling(ROLLN, center=True, min_periods=ROLLN // 2).mean().values
axA.plot(d, variation, color=C_INK, lw=0.75)
axA.fill_between(d, 0, variation, color=C_BASEL, alpha=0.35, lw=0)
axA.set_ylabel("Local RHOB gradient\n(g cm$^{-3}$ m$^{-1}$)", fontsize=8.2, color="#000000")
axA.set_ylim(bottom=0); axA.tick_params(labelbottom=False, labelsize=7.5, colors="#000000")
axA.spines[["top", "right"]].set_visible(False); plab6(axA, "a")

wins = []
for m in MODELS6:
    er = (pred_df[f"{m}_Reg"] - true).abs(); ei = (pred_df[f"{m}_Imp"] - true).abs()
    w = (ei < er).astype(float).rolling(ROLLN, center=True, min_periods=ROLLN // 2).mean().values
    wins.append(w)
wmat = np.vstack(wins)
cmap6 = mcolors.LinearSegmentedColormap.from_list("sci_ri", [C_BASE, C_NEUT, C_PROP])
norm6 = mcolors.TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
edges = np.r_[d[0] - STEP/2, (d[:-1] + d[1:]) / 2, d[-1] + STEP/2]
mesh = axB.pcolormesh(edges, np.arange(len(MODELS6) + 1), wmat, cmap=cmap6, norm=norm6, shading="flat", rasterized=True)
axB.set_yticks(np.arange(len(MODELS6)) + 0.5); axB.set_yticklabels(MODELS6, fontsize=8, color="#000000")
axB.set_ylim(0, len(MODELS6)); axB.set_xlabel("Measured Depth (m)", fontsize=8.5, color="#000000")
axB.set_ylabel("Backbone", fontsize=8.5, color="#000000"); axB.set_xlim(d[0], d[-1])
axB.tick_params(labelsize=7.5, colors="#000000"); axB.spines[["top", "right"]].set_visible(False); plab6(axB, "b")
cbar = fig.colorbar(mesh, ax=[axA, axB], fraction=0.022, pad=0.015)
cbar.set_ticks([0, 0.5, 1.0]); cbar.set_label("Overlap win fraction (20 m)", fontsize=8, color="#000000")
cbar.ax.tick_params(labelsize=7.5, colors="#000000")

gsC2 = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.14)
for c, m in enumerate(MODELS6):
    ax = fig.add_subplot(gsC2[c])
    er = np.abs(pred_df[f"{m}_Reg"].values - true); ei = np.abs(pred_df[f"{m}_Imp"].values - true)
    adv = pd.Series(er - ei).rolling(60, center=True, min_periods=1).mean().values
    ax.axhspan(zoom_windows[2][0], zoom_windows[2][1], color="#F4E4D8", alpha=0.85, zorder=0)
    ax.axvline(0, color="#000000", lw=0.65, ls="--", zorder=1)
    ax.fill_betweenx(d, 0, adv, where=adv >= 0, color=C_PROP, alpha=0.82, lw=0, zorder=2)
    ax.fill_betweenx(d, 0, adv, where=adv < 0, color=C_BASE, alpha=0.72, lw=0, zorder=2)
    ax.set_ylim(d.max(), d.min())
    lim = max(0.03, float(np.nanpercentile(np.abs(adv), 99)) * 1.2)
    ax.set_xlim(-lim, lim)
    ax.text(0.5, 1.02, m, transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color="#000000")
    ax.set_xlabel(r"$|e_{\mathrm{Reg}}|-|e_{\mathrm{Overlap}}|$ (g/cm$^3$)", fontsize=7.8, color="#000000")
    if c == 0: ax.set_ylabel("Measured Depth (m)", fontsize=8.5, color="#000000")
    else: ax.tick_params(labelleft=False)
    ax.tick_params(labelsize=7.5, colors="#000000"); ax.spines[["top", "right"]].set_visible(False)
    plab6(ax, chr(ord("c") + c))

gsC1 = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=outer[2], wspace=0.16, hspace=0.22)
idx_let = ord("f")
for r, m in enumerate(MODELS6):
    for c, (zs, ze) in enumerate(zoom_windows):
        ax = fig.add_subplot(gsC1[r, c])
        zdf = pred_df[(pred_df['DEPTH'] >= zs) & (pred_df['DEPTH'] <= ze)]
        ax.plot(zdf['DEPTH'], zdf['True'], color=C_INK, lw=1.15, ls='--', alpha=0.58)
        ax.plot(zdf['DEPTH'], zdf[f'{m}_Reg'], color=C_BASE, lw=0.85, alpha=0.88)
        ax.plot(zdf['DEPTH'], zdf[f'{m}_Imp'], color=C_PROP, lw=1.0, alpha=0.96)
        ax.set_xlim(zs, ze)
        if r == 0:
            ax.text(0.5, 1.04, f"Z{c+1} ({int(zs)}–{int(ze)} m)", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=8.5, color="#000000")
        if r == 2: ax.set_xlabel("Depth (m)", fontsize=8, color="#000000")
        else: ax.tick_params(labelbottom=False)
        if c == 0: ax.set_ylabel(f"{m}\nRHOB (g/cm$^3$)", fontsize=8, labelpad=5, color="#000000")
        ax.tick_params(labelsize=7, colors="#000000"); ax.spines[["top", "right"]].set_visible(False)
        plab6(ax, chr(idx_let)); idx_let += 1

leg6 = [
    Line2D([0], [0], color=C_INK, lw=1.2, ls='--', alpha=0.7, label='Observed RHOB'),
    Line2D([0], [0], color=C_BASE, lw=1.2, label='Reg-Terminal'),
    Line2D([0], [0], color=C_PROP, lw=1.2, label='Dense overlap'),
]
fig.legend(handles=leg6, loc='upper center', bbox_to_anchor=(0.50, 0.992), ncol=3, frameon=False, fontsize=8.2)
save_fig(fig, 'Fig6_residual_depth')

# ======================================================================
# Fig. 7 — REDESIGNED! Three distinct modern visual encodings (NO 3 bar charts!)
# Panel a: Cross-Basin Regime Trajectory (slope/crossing plot)
# Panel b: Horizontal Ablation Lollipop (delta RMSE vs Full 5-log baseline)
# Panel c: Horizontal Paired Dumbbell (T=50 vs T=128 window shift)
# ======================================================================
print("[7/7] Generating redesigned Fig. 7 (regime trajectory + ablation lollipop + window dumbbell)...")
fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.5))
fig.subplots_adjust(wspace=0.38, left=0.075, right=0.985, top=0.86, bottom=0.18)

# (a) Cross-Basin Deployment Regime Trajectory (rank crossing immediately visible!)
ax = axes[0]
rx = np.array([0, 1, 2])
r_lbls = ['FORCE 2020\nMarine CV', 'Espírito Santo\nZero-Shot', 'Espírito Santo\nLocal CV']
series7 = [
    ('Transformer', [0.09810, 0.09268, 0.07712], C_PROP, 'D', '-'),
    ('GRU',         [0.09962, 0.08794, 0.07553], C_BASE, 'o', '-'),
    ('SwiGLU',      [0.10127, 0.08486, 0.07600], C_SAGE, 's', '--'),
    ('XGBoost',     [0.09868, 0.08505, 0.07634], C_PLUM, '^', '-.'),
]
ax.grid(axis='y', color='#E5E8EC', lw=0.45, zorder=0)
for name, vals, col, mk, ls in series7:
    ax.plot(rx, vals, color=col, ls=ls, lw=1.55, marker=mk, markersize=5.5,
            markeredgecolor='#000000', markeredgewidth=0.45, label=name, zorder=3)
ax.set_xticks(rx); ax.set_xticklabels(r_lbls, fontsize=7.5, color='#000000')
ax.set_xlim(-0.25, 2.25); ax.set_ylim(0.072, 0.1045)
ax.set_ylabel(r'18-Well RMSE (g/cm$^3$)', fontsize=8.5, color='#000000')
ax.legend(frameon=False, fontsize=7.2, ncol=2, loc='lower left', handlelength=1.8, columnspacing=0.9)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=7.5, colors='#000000')
ax.text(-0.20, 1.05, 'a', transform=ax.transAxes, fontweight='bold', fontsize=10.5, color='#000000')

# (b) Horizontal Ablation Lollipop (Delta RMSE relative to Full 5-log GRU overlap 0.09972)
ax = axes[1]
ab_lbls = ['Drop PEF', 'Drop CALI', 'LR = 0.002', 'Stride = 8', 'LR = 0.0005']
ab_delt = [5.39, 2.00, 0.48, 0.45, 0.15]  # in 1e-3 g/cm3 (positive = worse)
ab_cols = [C_PROP, '#D67E7D', C_BASE, C_BASE, C_BASEL]
yb = np.arange(len(ab_lbls))[::-1]
ax.axvline(0.0, color='#000000', ls='--', lw=0.75, zorder=1)
ax.grid(axis='x', color='#E5E8EC', lw=0.45, zorder=0)
for yi, dv, col in zip(yb, ab_delt, ab_cols):
    ax.plot([0, dv], [yi, yi], color=col, lw=2.0, zorder=2)
    ax.scatter([dv], [yi], s=46, color=col, edgecolor='#000000', lw=0.45, marker='o', zorder=3)
    ax.text(dv + 0.18, yi, f'+{dv:.2f}', va='center', ha='left', fontsize=7.3, color='#000000')
ax.set_yticks(yb); ax.set_yticklabels(ab_lbls, fontsize=8, color='#000000')
ax.set_xlim(-0.3, 6.75)
ax.set_xlabel(r'RMSE Increase vs. Full 5-Log ($\times 10^{-3}$ g/cm$^3$)', fontsize=8, color='#000000')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=7.5, colors='#000000')
ax.text(-0.26, 1.05, 'b', transform=ax.transAxes, fontweight='bold', fontsize=10.5, color='#000000')

# (c) Horizontal Paired Dumbbell (Window length T=50 vs T=128)
ax = axes[2]
wl_lbls = ['Transformer\noverlap', 'Transformer\ncenter', 'GRU\noverlap', 'GRU\nterminal']
v50  = [0.09958, 0.09999, 0.10024, 0.10023]
v128 = [0.09810, 0.09938, 0.09962, 0.09969]
yc = np.arange(len(wl_lbls))[::-1]
ax.grid(axis='x', color='#E5E8EC', lw=0.45, zorder=0)
for yi, a50, a128 in zip(yc, v50, v128):
    ax.plot([a128, a50], [yi, yi], color=C_PROP, lw=1.8, zorder=2)
    ax.scatter([a50],  [yi], s=40, color=C_BASE, edgecolor='#000000', lw=0.45, marker='o', zorder=3)
    ax.scatter([a128], [yi], s=46, color=C_PROP, edgecolor='#000000', lw=0.45, marker='D', zorder=4)
ax.set_yticks(yc); ax.set_yticklabels(wl_lbls, fontsize=7.8, color='#000000')
ax.set_xlim(0.0976, 0.10065)
ax.set_xlabel(r'18-Well RMSE (g/cm$^3$)', fontsize=8.5, color='#000000')
leg7c = [
    Line2D([0], [0], marker='o', color='none', markerfacecolor=C_BASE, markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.2, label='T = 50 (7.6 m)'),
    Line2D([0], [0], marker='D', color='none', markerfacecolor=C_PROP, markeredgecolor='#000000', markeredgewidth=0.45, markersize=5.4, label='T = 128 (19.3 m)'),
]
ax.legend(handles=leg7c, frameon=False, fontsize=7.2, loc='lower left')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(labelsize=7.5, colors='#000000')
ax.text(-0.26, 1.05, 'c', transform=ax.transAxes, fontweight='bold', fontsize=10.5, color='#000000')

save_fig(fig, 'Fig7_dual_basin_sensitivity')
print("ALL 6 REDESIGNED SCI-PLOT FIGURES PASSED ASSERT_NO_CAPTION_TEXT & NORMALIZE_FONTS!")
