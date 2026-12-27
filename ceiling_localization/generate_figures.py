"""Generate the figures and LaTeX tables from the evaluation CSVs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results_root", type=Path, required=True,
                    help="Folder with standard_single_frame, cross_device and height_variation (each also with _qahf), seq5_qahf and pf_qahf")
parser.add_argument("--data_root", type=Path, required=True, help="Preprocessed dataset root")
args = parser.parse_args()

BASE = args.results_root
DATA = args.data_root
OUT = BASE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

METHODS_ORDER = ["superpoint+lightglue", "aliked+lightglue", "disk+lightglue", "orb+classic", "qahf"]
LABELS = {
    "superpoint+lightglue": "SuperPoint+LightGlue",
    "aliked+lightglue": "ALIKED+LightGlue",
    "disk+lightglue": "DISK+LightGlue",
    "orb+classic": "ORB+Classic",
    "qahf": "QAHF",
}
COLORS = {
    "superpoint+lightglue": "#1f77b4",
    "aliked+lightglue": "#ff7f0e",
    "disk+lightglue": "#2ca02c",
    "orb+classic": "#d62728",
    "qahf": "#9467bd",
}
# Compact multi-line x labels for bar charts (one text column wide)
BAR_XTICKS = {
    "superpoint+lightglue": "SuperPoint\n+LightGlue",
    "aliked+lightglue": "ALIKED\n+LightGlue",
    "disk+lightglue": "DISK\n+LightGlue",
    "orb+classic": "ORB\n+Classic",
    "qahf": "QAHF",
}
# Single-line y-axis labels for dense layouts (heatmap / horizontal charts)
METHOD_SHORT = {
    "superpoint+lightglue": "SuperPoint + LightGlue",
    "aliked+lightglue": "ALIKED + LightGlue",
    "disk+lightglue": "DISK + LightGlue",
    "orb+classic": "ORB + Classic",
    "qahf": "QAHF",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


def _load_csv(path: Path) -> List[Dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _sf(v, d=None):
    try:
        s = str(v).strip()
        return float(s) if s else d
    except Exception:
        return d


def _load_gray_to_rgb(path: Path) -> np.ndarray:
    """Read grayscale ceiling image as RGB via buffer (Windows unicode paths)."""
    p = Path(path)
    if not p.exists():
        return np.zeros((240, 320, 3), dtype=np.uint8)
    buf = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((240, 320, 3), dtype=np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def _blend_query_reference(query_rgb: np.ndarray, ref_rgb: np.ndarray, alpha: float = 0.52) -> np.ndarray:
    """Pseudo–correspondence overlay: intensity blend (query warm, ref cool tint)."""
    if query_rgb.size == 0 or ref_rgb.size == 0:
        return query_rgb
    h, w = query_rgb.shape[:2]
    ref_r = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_AREA)
    q = query_rgb.astype(np.float32)
    r = ref_r.astype(np.float32)
    # Slight channel tint so blend reads as overlay in print
    r[:, :, 0] *= 0.92
    r[:, :, 2] *= 1.06
    out = cv2.addWeighted(q, alpha, r, 1.0 - alpha, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _bold_min(vals, fmt=".3f", lower_better=True):
    numeric = [(i, v) for i, v in enumerate(vals) if v is not None]
    if not numeric:
        return ["--" for _ in vals]
    best = min(numeric, key=lambda x: x[1]) if lower_better else max(numeric, key=lambda x: x[1])
    out = []
    for i, v in enumerate(vals):
        s = f"{v:{fmt}}" if v is not None else "--"
        if i == best[0]:
            s = r"\textbf{" + s + "}"
        out.append(s)
    return out


def _pct_bold(vals, fmt=".1f", lower_better=False):
    return _bold_min(vals, fmt=fmt, lower_better=lower_better)

# ──────────────────────────────────────────────────────────────
#  LOAD DATA
# ──────────────────────────────────────────────────────────────
ssf_single = _load_csv(BASE / "standard_single_frame" / "per_query_all.csv")
ssf_qahf   = _load_csv(BASE / "standard_single_frame_qahf" / "per_query_qahf.csv")

cd_single = _load_csv(BASE / "cross_device" / "cross_device_per_query.csv")
cd_qahf   = _load_csv(BASE / "cross_device_qahf" / "cross_device_per_query.csv")

hv_single = _load_csv(BASE / "height_variation" / "height_per_query.csv")
hv_qahf   = _load_csv(BASE / "height_variation_qahf" / "height_per_query.csv")

hv_level_single = _load_csv(BASE / "height_variation" / "height_summary_by_level.csv")
hv_level_qahf   = _load_csv(BASE / "height_variation_qahf" / "height_summary_by_level.csv")

seq5_compare = _load_csv(BASE / "seq5_qahf" / "seq5_single_vs_fusion.csv")
pf_summary   = _load_csv(BASE / "pf_qahf" / "pf_summary_by_combo.csv")
pf_seq       = _load_csv(BASE / "pf_qahf" / "pf_per_sequence_compare.csv")
pf_frames    = _load_csv(BASE / "pf_qahf" / "pf_per_frame_compare.csv")
seq5_frames  = _load_csv(BASE / "seq5_qahf" / "seq5_per_frame.csv")

ssf_corridor_single = _load_csv(BASE / "standard_single_frame" / "summary_by_combo_corridor.csv")
ssf_corridor_qahf   = _load_csv(BASE / "standard_single_frame_qahf" / "summary_qahf_corridor.csv")

def _unify_row(r):
    """Normalize column names across different eval scripts."""
    if "abs_err_m" not in r and "abs_error_m" in r:
        r["abs_err_m"] = r["abs_error_m"]
    if "best_avg_conf" not in r and "best_avg_confidence" in r:
        r["best_avg_conf"] = r["best_avg_confidence"]
    if "total_ms" not in r and "processing_latency_ms" in r:
        r["total_ms"] = r["processing_latency_ms"]
    if "dist_est_m" not in r and "pred_distance_m" in r:
        r["dist_est_m"] = r["pred_distance_m"]
    return r

ssf_single = [_unify_row(r) for r in ssf_single]
ssf_qahf   = [_unify_row(r) for r in ssf_qahf]
ssf_all    = ssf_single + ssf_qahf

cd_single = [_unify_row(r) for r in cd_single]
cd_qahf = [_unify_row(r) for r in cd_qahf]
cd_all = cd_single + cd_qahf

hv_single = [_unify_row(r) for r in hv_single]
hv_qahf = [_unify_row(r) for r in hv_qahf]
hv_all = hv_single + hv_qahf


def _group_by(rows, key):
    d = {}
    for r in rows:
        k = r[key]
        d.setdefault(k, []).append(r)
    return d


def _metrics(rows):
    errs = np.array([float(r["abs_err_m"]) for r in rows if _sf(r.get("abs_err_m")) is not None])
    n = len(errs)
    if n == 0:
        return {}
    return {
        "n": n,
        "acc_b": sum(1 for r in rows if str(r.get("correct_building","0"))=="1")/len(rows)*100,
        "acc_c": sum(1 for r in rows if str(r.get("correct_corridor","0"))=="1")/len(rows)*100,
        "mae": float(np.mean(errs)),
        "medae": float(np.median(errs)),
        "p90": float(np.percentile(errs, 90)),
        "acc1": float(np.mean(errs<=1)*100),
        "acc2": float(np.mean(errs<=2)*100),
        "acc5": float(np.mean(errs<=5)*100),
        "avg_inl": float(np.mean([float(r.get("best_inliers",0)) for r in rows])),
        "avg_conf": float(np.mean([float(r.get("best_avg_conf",0)) for r in rows])),
        "tms": float(np.mean([float(r.get("total_ms",0)) for r in rows])),
    }


def _cond_group(building: str) -> str:
    if building == "JWCentre":
        return "high_ceiling"
    if building == "CMEB2F5":
        return "low_texture_low_ceiling"
    return "normal_corridor"


def _cond_group_rows(rows: List[Dict], cond: str) -> List[Dict]:
    """Filter per-query rows by scene condition (from gt_building)."""
    return [r for r in rows if _cond_group(str(r.get("gt_building", "") or "")) == cond]


def _bar_series_for_combos(rows: List[Dict], metric_key: str) -> List[float]:
    by_c = _group_by(rows, "combo")
    vals: List[float] = []
    for c in METHODS_ORDER:
        m = _metrics(by_c.get(c, []))
        if m and metric_key in m:
            vals.append(float(m[metric_key]))
        else:
            vals.append(float("nan"))
    return vals


def _draw_method_compare_bars(
    ax,
    rows: List[Dict],
    *,
    metric_key: str,
    ylabel: str,
    title: str,
    higher_better: bool,
) -> None:
    x = np.arange(len(METHODS_ORDER), dtype=float)
    vals = np.asarray(_bar_series_for_combos(rows, metric_key), dtype=float)
    colors = [COLORS[c] for c in METHODS_ORDER]
    bars = ax.bar(x, vals, color=colors, edgecolor="#333333", linewidth=0.45, zorder=2)
    for i, c in enumerate(METHODS_ORDER):
        if c == "qahf":
            bars[i].set_edgecolor("#1a1a1a")
            bars[i].set_linewidth(1.25)
    ax.set_xticks(x)
    ax.set_xticklabels([BAR_XTICKS[c] for c in METHODS_ORDER], fontsize=7.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", linewidth=0.45, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    finite = vals[np.isfinite(vals)]
    if finite.size:
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        if higher_better:
            pad = max(3.0, (hi - lo) * 0.08) if hi > lo else 2.0
            ax.set_ylim(0, min(100, hi + pad))
        else:
            pad = max(0.15, (hi - lo) * 0.12) if hi > lo else 0.5
            ax.set_ylim(0, hi + pad)


def _normalize_columns_higher_is_better(matrix: np.ndarray, lower_better_cols: tuple[int, ...]) -> np.ndarray:
    """Per-column min–max to [0,1], 1 = best. `lower_better_cols` use inverted scale (e.g. MAE)."""
    out = np.full_like(matrix, np.nan, dtype=float)
    for j in range(matrix.shape[1]):
        col = matrix[:, j].astype(float)
        mask = np.isfinite(col)
        if not np.any(mask):
            continue
        vmin, vmax = float(np.nanmin(col[mask])), float(np.nanmax(col[mask]))
        if vmax <= vmin:
            out[mask, j] = 1.0
            continue
        if j in lower_better_cols:
            out[mask, j] = (vmax - col[mask]) / (vmax - vmin)
        else:
            out[mask, j] = (col[mask] - vmin) / (vmax - vmin)
    return out


# Single-line x labels for multi-panel figures (avoids stacked tick + supxlabel overlap)
HEATMAP_XTICKS_COMPACT = ["MAE (m)", "Corr. acc. (%)", "≤2 m (%)"]
HEATMAP_XTICKS_DEFAULT = ["MAE (m)", "Corridor acc.\n(%)", "≤2 m acc.\n(%)"]


def _draw_method_metric_heatmap(
    ax,
    rows: List[Dict],
    *,
    title: Optional[str] = None,
    show_colorbar: bool = True,
    show_yticklabels: bool = True,
    show_xticklabels: bool = True,
    xtick_labels: Optional[List[str]] = None,
    xlabel: Optional[str] = None,
    cell_fontsize: float = 9.5,
    tick_fontsize: float = 9.0,
):
    """5×3 heatmap: methods × (MAE, corridor acc, ≤2 m acc). Plain text labels (no LaTeX). Returns imshow artist."""
    mae = np.asarray(_bar_series_for_combos(rows, "mae"), dtype=float)
    acc_c = np.asarray(_bar_series_for_combos(rows, "acc_c"), dtype=float)
    acc2 = np.asarray(_bar_series_for_combos(rows, "acc2"), dtype=float)
    data = np.column_stack([mae, acc_c, acc2])
    norm = _normalize_columns_higher_is_better(data, lower_better_cols=(0,))
    im = ax.imshow(norm, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    n_rows, n_cols = data.shape
    for i in range(n_rows):
        for j in range(n_cols):
            v = data[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "—", ha="center", va="center", fontsize=cell_fontsize, color="#444444")
                continue
            nv = float(norm[i, j]) if np.isfinite(norm[i, j]) else 0.5
            txt = f"{v:.2f}" if j == 0 else f"{v:.1f}"
            tcol = "#f8f8f8" if nv < 0.38 else "#1a1a1a"
            ax.text(j, i, txt, ha="center", va="center", fontsize=cell_fontsize, color=tcol, fontweight="normal")
    q_row = METHODS_ORDER.index("qahf")
    ax.add_patch(
        Rectangle(
            (-0.5, q_row - 0.5),
            n_cols,
            1.0,
            fill=False,
            edgecolor="#2d2d2d",
            linewidth=2.4,
            zorder=10,
        )
    )
    ax.set_xticks(np.arange(n_cols))
    if show_xticklabels:
        xl = xtick_labels if xtick_labels is not None else HEATMAP_XTICKS_DEFAULT
        ax.set_xticklabels(xl, fontsize=tick_fontsize)
        # Slightly more gap between heatmap and x labels when labels are single-line (multi-panel)
        if xtick_labels is not None:
            ax.tick_params(axis="x", pad=5)
    else:
        ax.set_xticklabels([])
    ax.set_yticks(np.arange(n_rows))
    if show_yticklabels:
        ax.set_yticklabels([METHOD_SHORT[c] for c in METHODS_ORDER], fontsize=tick_fontsize)
    else:
        ax.set_yticklabels([])
    ax.tick_params(axis="both", length=0)
    if title:
        ax.set_title(title, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5)
    if show_colorbar:
        cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("Relative score (per column, higher = better)", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)
    ax.grid(False)
    return im


# ──────────────────────────────────────────────────────────────
#  Bar charts: the four methods and QAHF
# ──────────────────────────────────────────────────────────────
print("[*] Method comparison (bar charts)...")

fig_b1, axes_b1 = plt.subplots(2, 2, figsize=(6.8, 5.2), constrained_layout=True)
_draw_method_compare_bars(
    axes_b1[0, 0],
    ssf_all,
    metric_key="mae",
    ylabel="MAE (m)",
    title="(a) Standard single-frame — mean absolute error",
    higher_better=False,
)
_draw_method_compare_bars(
    axes_b1[0, 1],
    ssf_all,
    metric_key="acc_c",
    ylabel="Corridor accuracy (%)",
    title="(b) Standard single-frame — corridor hit rate",
    higher_better=True,
)
_draw_method_compare_bars(
    axes_b1[1, 0],
    cd_all,
    metric_key="mae",
    ylabel="MAE (m)",
    title="(c) Cross-device — mean absolute error",
    higher_better=False,
)
_draw_method_compare_bars(
    axes_b1[1, 1],
    cd_all,
    metric_key="acc_c",
    ylabel="Corridor accuracy (%)",
    title="(d) Cross-device — corridor hit rate",
    higher_better=True,
)
fig_b1.savefig(OUT / "bars_standard_and_cross_device.pdf")
fig_b1.savefig(OUT / "bars_standard_and_cross_device.png")
plt.close(fig_b1)

fig_b2, axes_b2 = plt.subplots(1, 2, figsize=(6.8, 2.85), constrained_layout=True)
_draw_method_compare_bars(
    axes_b2[0],
    hv_all,
    metric_key="mae",
    ylabel="MAE (m)",
    title="(a) Height variation — mean absolute error",
    higher_better=False,
)
_draw_method_compare_bars(
    axes_b2[1],
    hv_all,
    metric_key="acc_c",
    ylabel="Corridor accuracy (%)",
    title="(b) Height variation — corridor hit rate",
    higher_better=True,
)
fig_b2.savefig(OUT / "bars_height_variation.pdf")
fig_b2.savefig(OUT / "bars_height_variation.png")
plt.close(fig_b2)

# Optional: Acc@2m-only figure (distance-centred headline metric)
fig_b3, axes_b3 = plt.subplots(1, 2, figsize=(6.8, 2.85), constrained_layout=True)
_draw_method_compare_bars(
    axes_b3[0],
    ssf_all,
    metric_key="acc2",
    ylabel=r"Share with error $\leq$2 m (%)",
    title=r"(a) Standard single-frame — $\leq$2 m accuracy",
    higher_better=True,
)
_draw_method_compare_bars(
    axes_b3[1],
    cd_all,
    metric_key="acc2",
    ylabel=r"Share with error $\leq$2 m (%)",
    title=r"(b) Cross-device — $\leq$2 m accuracy",
    higher_better=True,
)
fig_b3.savefig(OUT / "bars_within_2m.pdf")
fig_b3.savefig(OUT / "bars_within_2m.png")
plt.close(fig_b3)

# QAHF and the four methods in one heatmap (methods × metrics)
print("[*] QAHF vs baselines (SSF heatmap)...")
fig_qvf, ax_qvf = plt.subplots(1, 1, figsize=(6.2, 4.25), constrained_layout=True)
_draw_method_metric_heatmap(
    ax_qvf,
    ssf_all,
    title="QAHF vs. baseline pipelines — standard single-frame",
    xlabel="Metrics (standard single-frame split)",
    show_colorbar=True,
)
fig_qvf.savefig(OUT / "heatmap_methods.pdf")
fig_qvf.savefig(OUT / "heatmap_methods.png")
plt.close(fig_qvf)

# Four challenging conditions — 2×2 heatmaps (same metrics as SSF figure)
print("[*] Four-condition heatmap grid...")
cd_high = _cond_group_rows(cd_all, "high_ceiling")
cd_lowtex = _cond_group_rows(cd_all, "low_texture_low_ceiling")
fig4c, axes4c = plt.subplots(2, 2, figsize=(11.6, 8.35), layout="constrained")
try:
    fig4c.get_layout_engine().set(h_pad=0.5, w_pad=0.35)
except Exception:
    pass
_tfs = 7.5
_cf = 7.8
# All panels: show metric labels under each subplot (no supxlabel — was overlapping bottom row)
panels4 = [
    (axes4c[0, 0], cd_high, "(a) High ceiling", True),
    (axes4c[0, 1], cd_lowtex, "(b) Low-texture / low ceiling", False),
    (axes4c[1, 0], hv_all, "(c) Height variation", True),
    (axes4c[1, 1], cd_all, "(d) Cross-device", False),
]
ims4 = []
for ax, chunk, ttl, show_y in panels4:
    im = _draw_method_metric_heatmap(
        ax,
        chunk,
        title=ttl,
        show_colorbar=False,
        show_yticklabels=show_y,
        show_xticklabels=True,
        xtick_labels=HEATMAP_XTICKS_COMPACT,
        cell_fontsize=_cf,
        tick_fontsize=_tfs,
    )
    ims4.append(im)
cbar4 = fig4c.colorbar(ims4[0], ax=axes4c.ravel().tolist(), fraction=0.022, pad=0.03, shrink=0.82)
cbar4.set_label("Relative score (higher = better, per column per panel)", fontsize=8.5)
cbar4.ax.tick_params(labelsize=8)
fig4c.savefig(OUT / "heatmap_four_conditions.pdf")
fig4c.savefig(OUT / "heatmap_four_conditions.png")
plt.close(fig4c)

# Cross-device test split by scene condition (same aggregation as the LaTeX table)
CONDITIONS = [
    ("normal_corridor", "Normal corridor\n($n{=}38$)"),
    ("high_ceiling", "High ceiling\n($n{=}7$)"),
    ("low_texture_low_ceiling", "Low texture /\nlow ceiling\n($n{=}6$)"),
]
CONDITION_ROWS = [
    ("mae", "MAE (m)"),
    ("medae", "MedAE (m)"),
    ("acc_c", "Corridor acc. (%)"),
    ("acc2", r"Acc$\leq$2\,m (\%)"),
    ("acc5", r"Acc$\leq$5\,m (\%)"),
]


def _bars_condition_column(ax, chunk: List[Dict], metric: str, ylog: bool) -> np.ndarray:
    vals = np.asarray(_bar_series_for_combos(chunk, metric), dtype=float)
    x = np.arange(len(METHODS_ORDER), dtype=float)
    bars = ax.bar(
        x,
        vals,
        color=[COLORS[c] for c in METHODS_ORDER],
        edgecolor="#333333",
        linewidth=0.4,
        zorder=2,
    )
    for i, c in enumerate(METHODS_ORDER):
        if c == "qahf":
            bars[i].set_edgecolor("#1a1a1a")
            bars[i].set_linewidth(1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([BAR_XTICKS[c] for c in METHODS_ORDER], fontsize=6.5)
    if ylog:
        ax.set_yscale("log")
        pos = vals[np.isfinite(vals) & (vals > 0)]
        bot = float(np.nanmin(pos)) * 0.85 if pos.size else 10.0
        top = float(np.nanmax(pos)) * 1.15 if pos.size else 2000.0
        ax.set_ylim(max(8.0, bot), max(top, 20.0))
    ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    return vals


print("[*] Condition summary (bar grid)...")
n_rows = len(CONDITION_ROWS) + 1
fig_conditions, axes_conditions = plt.subplots(n_rows, 3, figsize=(10.8, 12.0), constrained_layout=True)
chunks_order: List[List[Dict]] = []
for grp, _title in CONDITIONS:
    chunks_order.append([r for r in cd_all if _cond_group(r.get("gt_building", "")) == grp])
for r_i, (mkey, ylab) in enumerate(CONDITION_ROWS):
    row_vals = []
    for c_i in range(3):
        v = _bars_condition_column(axes_conditions[r_i, c_i], chunks_order[c_i], mkey, False)
        row_vals.append(v[np.isfinite(v)])
    merged = np.concatenate(row_vals) if row_vals else np.array([])
    yhi = float(np.max(merged)) * 1.12 if merged.size else 1.0
    if mkey in ("acc_c", "acc2", "acc5"):
        for c_i in range(3):
            axes_conditions[r_i, c_i].set_ylim(0, min(105.0, yhi + 5))
    else:
        for c_i in range(3):
            axes_conditions[r_i, c_i].set_ylim(0, yhi)
    for c_i in range(3):
        if r_i == 0:
            axes_conditions[r_i, c_i].set_title(CONDITIONS[c_i][1], fontsize=9)
        axes_conditions[r_i, c_i].set_ylabel(ylab if c_i == 0 else "")
latency_i = len(CONDITION_ROWS)
for c_i in range(3):
    _bars_condition_column(axes_conditions[latency_i, c_i], chunks_order[c_i], "tms", True)
    axes_conditions[latency_i, c_i].set_ylabel("Latency (ms)\n(log scale)" if c_i == 0 else "")
fig_conditions.savefig(OUT / "bars_by_ceiling_type.pdf")
fig_conditions.savefig(OUT / "bars_by_ceiling_type.png")
plt.close(fig_conditions)

# ──────────────────────────────────────────────────────────────
#  Cumulative error
# ──────────────────────────────────────────────────────────────
print("[1/8] CDF plot...")
fig, ax = plt.subplots(figsize=(5.5, 3.5))
by_combo = _group_by(ssf_all, "combo")
for combo in METHODS_ORDER:
    rows = by_combo.get(combo, [])
    errs = sorted([float(r["abs_err_m"]) for r in rows if _sf(r.get("abs_err_m")) is not None])
    if not errs:
        continue
    cdf_y = np.arange(1, len(errs)+1) / len(errs)
    ax.plot(errs, cdf_y, label=LABELS[combo], color=COLORS[combo], linewidth=1.4)
ax.set_xlabel("Absolute Error (m)")
ax.set_ylabel("Cumulative Proportion")
ax.set_xlim(0, 30)
ax.set_ylim(0, 1.02)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
ax.axhline(0.5, color="grey", ls="--", lw=0.6, alpha=0.5)
ax.axhline(0.9, color="grey", ls="--", lw=0.6, alpha=0.5)
ax.axvline(2, color="grey", ls=":", lw=0.6, alpha=0.5)
ax.axvline(5, color="grey", ls=":", lw=0.6, alpha=0.5)
ax.legend(loc="lower right", framealpha=0.9)
ax.set_title("Absolute Error CDF — Standard Single-Frame Split", fontsize=9)
fig.savefig(OUT / "error_cdf.pdf")
fig.savefig(OUT / "error_cdf.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────
#  Heatmap by corridor
# ──────────────────────────────────────────────────────────────
print("[2/8] Heatmap...")
# Build corridor-wise MAE from per-query data instead (more reliable)
from collections import defaultdict as _dd
_corr_errs = _dd(list)
for r in ssf_all:
    c = r.get("combo", "")
    bld = r.get("gt_building", "")
    cor = r.get("gt_corridor", "")
    err = _sf(r.get("abs_err_m"))
    if err is not None and c in METHODS_ORDER and bld and cor:
        _corr_errs[(c, f"{bld}/{cor}")].append(err)
corr_data = {k: float(np.mean(v)) for k, v in _corr_errs.items()}

corridors_set = sorted({k[1] for k in corr_data.keys()})
methods_set = [m for m in METHODS_ORDER if any((m, c) in corr_data for c in corridors_set)]
matrix = np.full((len(methods_set), len(corridors_set)), np.nan)
for i, m in enumerate(methods_set):
    for j, c in enumerate(corridors_set):
        v = corr_data.get((m, c))
        if v is not None:
            matrix[i, j] = v

fig, ax = plt.subplots(figsize=(6.9, 3.45))
im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=min(15, np.nanmax(matrix)*1.1))
ax.set_xticks(range(len(corridors_set)))
ax.set_xticklabels(corridors_set, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(methods_set)))
ax.set_yticklabels([LABELS[m] for m in methods_set], fontsize=10)
for i in range(len(methods_set)):
    for j in range(len(corridors_set)):
        v = matrix[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 8 else "black")
ax.set_title("Corridor-wise MAE — Standard Single-Frame Split", fontsize=11, pad=6)
fig.subplots_adjust(left=0.17, right=0.88, top=0.90, bottom=0.19)
cbar = fig.colorbar(im, ax=ax, shrink=0.98, pad=0.01, fraction=0.04)
cbar.set_label("MAE (m)", fontsize=11)
cbar.ax.tick_params(labelsize=10)
fig.savefig(OUT / "heatmap_by_corridor.pdf")
fig.savefig(OUT / "heatmap_by_corridor.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────
#  Trajectory of one walk
# ──────────────────────────────────────────────────────────────
print("[3/8] PF trajectory...")
pf_em = [r for r in pf_frames if r.get("building")=="EMBuilding" and r.get("corridor")=="C2" and r.get("sequence_id")=="PF_A"]
if pf_em:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    indices = [int(r.get("frame_index", i+1)) for i, r in enumerate(pf_em)]
    gt    = [_sf(r.get("gt_eval_m")) for r in pf_em]
    raw   = [_sf(r.get("single_dist_est_m")) for r in pf_em]
    pf_d  = [_sf(r.get("pf_dist_est_m")) for r in pf_em]
    ax1.plot(indices, gt, "k--", lw=1.2, label="GT (interp)")
    ax1.plot(indices, raw, "o-", ms=3, lw=0.9, color="#d62728", alpha=0.7, label="Single-frame (QAHF)")
    ax1.plot(indices, pf_d, "s-", ms=3, lw=1.1, color="#9467bd", label="PF-smoothed")
    ax1.set_ylabel("Distance (m)")
    ax1.legend(fontsize=7, loc="upper left")
    ax1.set_title("(a) Distance trajectory — EMBuilding/C2/PF_A", fontsize=8.5)
    raw_j = [_sf(r.get("single_jump_m")) for r in pf_em]
    pf_j  = [_sf(r.get("pf_jump_m")) for r in pf_em]
    idx_j = indices[1:]
    raw_j_v = [v if v is not None else 0 for v in raw_j[1:]]
    pf_j_v  = [v if v is not None else 0 for v in pf_j[1:]]
    if len(raw_j) > len(idx_j):
        raw_j_v = raw_j_v[:len(idx_j)]
        pf_j_v = pf_j_v[:len(idx_j)]
    w = 0.35
    ax2.bar([x - w/2 for x in idx_j[:len(raw_j_v)]], raw_j_v, w, label="Single-frame jump", color="#d62728", alpha=0.6)
    ax2.bar([x + w/2 for x in idx_j[:len(pf_j_v)]], pf_j_v, w, label="PF jump", color="#9467bd", alpha=0.7)
    ax2.axhline(2.5, ls="--", color="grey", lw=0.7, alpha=0.6)
    ax2.set_xlabel("Frame index")
    ax2.set_ylabel("Jump (m)")
    ax2.legend(fontsize=7)
    ax2.set_title("(b) Frame-to-frame jumps", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "walk_trajectory.pdf")
    fig.savefig(OUT / "walk_trajectory.png")
    plt.close(fig)

# ──────────────────────────────────────────────────────────────
#  Short sequences
# ──────────────────────────────────────────────────────────────
print("[4/8] Seq5 cases...")
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3))
for ax_i, (bld, cor, sid, title) in enumerate([
    ("EMBuilding", "C1", "Seq5_A", "(a) Hard: EMBuilding/C1/Seq5_A"),
    ("Grid", "C1", "Seq5_A", "(b) Easy: Grid/C1/Seq5_A"),
]):
    ax = axes[ax_i]
    frames = [r for r in seq5_frames if r.get("building")==bld and r.get("corridor")==cor and r.get("sequence_id")==sid]
    if not frames:
        ax.set_title(title + " [no data]", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        continue
    idx = list(range(1, len(frames)+1))
    gt_c = _sf(frames[0].get("gt_seq_center_m"))
    dists = [_sf(r.get("dist_est_m")) for r in frames]
    ax.plot(idx, dists, "o-", ms=4, lw=1, color="#9467bd", label="QAHF pred")
    if gt_c is not None:
        ax.axhline(gt_c, ls="--", color="k", lw=1, label=f"GT center={gt_c:.1f} m")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Distance (m)")
    ax.legend(fontsize=6.5)
    ax.set_title(title, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "short_sequence_cases.pdf")
fig.savefig(OUT / "short_sequence_cases.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────
#  Examples at other heights and with the other phone
# ──────────────────────────────────────────────────────────────
print("[5/8] Height / cross-device representative images...")
panels = [
    ("(a) Height-variation: EM_C2_hH_01", DATA / "EMBuilding" / "C2" / "Test" / "EM_C2_hH_01.jpg"),
    ("(b) Mixed-device: EM_C2_test_10", DATA / "EMBuilding" / "C2" / "Test" / "EM_C2_test_10.jpg"),
]
fig, axes = plt.subplots(1, 2, figsize=(6, 2.8))
for ax, (subtitle, img_path) in zip(axes, panels):
    img = _load_gray_to_rgb(img_path)
    ax.imshow(img)
    ax.set_title(subtitle, fontsize=8)
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "height_and_device_cases.pdf")
fig.savefig(OUT / "height_and_device_cases.png")
plt.close(fig)

# ──────────────────────────────────────────────────────────────
#  Examples: 3 columns (cases) × 3 rows (query / reference / blend)
# ──────────────────────────────────────────────────────────────
print("[6/8] Examples...")
example_cases = [
    # Col 1–2: SuperPoint+LightGlue top-1 ref; Col 3: QAHF top-1 ref (rescue case)
    {"stem": "EM_C1_test_02", "rel": Path("EMBuilding/C1/Test/EM_C1_test_02.jpg"), "combo": "superpoint+lightglue"},
    {"stem": "JN_C1_test_01", "rel": Path("JNBuilding/C1/Test/JN_C1_test_01.jpg"), "combo": "superpoint+lightglue"},
    {"stem": "CME_C1_test_05", "rel": Path("CMEB2F5/C1/Test/CME_C1_test_05.jpg"), "combo": "qahf"},
]

def _norm_query_key(path_str: str) -> str:
    return str(Path(path_str)).replace("\\", "/").lower()


by_query: Dict[str, Dict[str, Dict]] = {}
by_query_norm: Dict[str, Dict[str, Dict]] = {}
for r in ssf_all:
    qp = r.get("query_path", "")
    combo = r.get("combo", "")
    by_query.setdefault(qp, {})[combo] = r
    by_query_norm.setdefault(_norm_query_key(qp), {})[combo] = r

fig_examples, axes_examples = plt.subplots(
    3,
    3,
    figsize=(7.2, 5.9),
    gridspec_kw={"wspace": 0.01, "hspace": 0.01},
)
fig_examples.patch.set_facecolor("white")

for col, info in enumerate(example_cases):
    qpath_full = (DATA / info["rel"]).resolve()
    nk = _norm_query_key(str(qpath_full))
    row_dict = by_query.get(str(qpath_full), {}) or by_query_norm.get(nk, {})
    rpred = row_dict.get(info["combo"])
    qimg = _load_gray_to_rgb(qpath_full)
    if rpred:
        ref_name = str(rpred.get("best_ref_filename") or "")
        pb = str(rpred.get("pred_building") or "")
        pc = str(rpred.get("pred_corridor") or "")
        ref_path = DATA / pb / pc / "Reference" / ref_name
        rimg = _load_gray_to_rgb(ref_path)
        blend = _blend_query_reference(qimg, rimg, alpha=0.5)
    else:
        rimg = np.zeros_like(qimg)
        blend = qimg.copy()

    stack = (qimg, rimg, blend)
    _row_lbl = ("Query", "Reference", "Blend")
    for row in range(3):
        ax = axes_examples[row, col]
        ax.imshow(stack[row])
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel(_row_lbl[row], fontsize=7, rotation=90, va="center", labelpad=6)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.35)
            spine.set_edgecolor("#cccccc")

fig_examples.subplots_adjust(left=0.07, right=0.995, top=0.995, bottom=0.01, wspace=0.02, hspace=0.02)
fig_examples.savefig(OUT / "examples.pdf", facecolor="white")
fig_examples.savefig(OUT / "examples.png", facecolor="white")
plt.close(fig_examples)

# The same three queries, one column per matcher reference
cases_info = [
    {"label": "Clean success", "query": "EMBuilding/C1/Test/EM_C1_test_02.jpg"},
    {"label": "Distance ambiguity", "query": "JNBuilding/C1/Test/JN_C1_test_01.jpg"},
    {"label": "QAHF rescue", "query": "CMEB2F5/C1/Test/CME_C1_test_05.jpg"},
]

fig_methods, axes_methods = plt.subplots(3, 5, figsize=(11, 8.6), constrained_layout=True)
for row_i, info in enumerate(cases_info):
    qpath_full = (DATA / info["query"]).resolve()
    qimg = _load_gray_to_rgb(qpath_full)
    axq = axes_methods[row_i, 0]
    axq.imshow(qimg)
    axq.set_title("Query", fontsize=9, pad=10)
    axq.set_ylabel(
        info["label"],
        fontsize=10,
        rotation=90,
        va="center",
        labelpad=12,
    )
    axq.set_xticks([])
    axq.set_yticks([])
    for s in axq.spines.values():
        s.set_visible(False)
    query_key = _norm_query_key(str(qpath_full))
    combos_for_q = by_query.get(str(qpath_full), {}) or by_query_norm.get(query_key, {})
    for col_i, c in enumerate(METHODS_ORDER[:4]):
        ax = axes_methods[row_i, col_i + 1]
        r = combos_for_q.get(c)
        if r:
            ref = r.get("best_ref_filename", "")
            bld = r.get("pred_building","")
            cor = r.get("pred_corridor","")
            ref_path = DATA / bld / cor / "Reference" / ref
            if ref_path.exists():
                rimg = _load_gray_to_rgb(ref_path)
            else:
                rimg = np.zeros((200, 200, 3), dtype=np.uint8)
            ax.imshow(rimg)
            ae = _sf(r.get("abs_err_m"))
            ax.set_title(
                f"{LABELS[c]}\nerr={ae:.2f}m" if ae is not None else LABELS[c],
                fontsize=8,
                pad=10,
            )
        else:
            ax.imshow(np.full(qimg.shape, 245, dtype=np.uint8))
            ax.set_title(LABELS[c], fontsize=8, pad=10)
        ax.axis("off")
fig_methods.set_constrained_layout_pads(w_pad=0.02, h_pad=0.04, wspace=0.03, hspace=0.14)
fig_methods.savefig(OUT / "examples_by_method.pdf")
fig_methods.savefig(OUT / "examples_by_method.png")
plt.close(fig_methods)

# ──────────────────────────────────────────────────────────────
#  LATEX TABLES
# ──────────────────────────────────────────────────────────────
print("[7/8] LaTeX tables...")
tex_out = OUT / "latex_tables.tex"

def _tbl_rows_from(source_rows, combo_order=METHODS_ORDER):
    by_c = _group_by(source_rows, "combo")
    out = []
    for c in combo_order:
        m = _metrics(by_c.get(c, []))
        if m:
            out.append((c, m))
    return out

def _6col_line(label, m):
    return (f"  {label} & {m['acc_c']:.1f}\\% & {m['mae']:.3f} & {m['medae']:.3f} "
            f"& {m['acc2']:.1f}\\% & {m['acc5']:.1f}\\% & {m['tms']:.0f} \\\\")

lines = []
lines.append("% ============ Acquisition variation ============")
lines.append(r"\begin{table}[htbp]")
lines.append(r"\centering")
lines.append(r"\caption{Robustness summary across acquisition variation (GPU).}")
lines.append(r"\label{tab:robustness-summary}")
lines.append(r"\small")
lines.append(r"\begin{tabular}{lrrrrrr}")
lines.append(r"\toprule")
lines.append(r"Method & Acc(C) & MAE (m) & MedAE (m) & Acc@2m & Acc@5m & Total ms \\")
lines.append(r"\midrule")
lines.append(r"\multicolumn{7}{l}{\textit{Block A: Height variation (n\,=\,54)}} \\")
for c, m in _tbl_rows_from(hv_all):
    lines.append(_6col_line(LABELS[c], m))
lines.append(r"\midrule")
lines.append(r"\multicolumn{7}{l}{\textit{Block B: Mixed-device overall (n\,=\,51)}} \\")
for c, m in _tbl_rows_from(cd_all):
    lines.append(_6col_line(LABELS[c], m))
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")

lines.append("")
lines.append("% ============ Scene conditions ============")
lines.append(r"\begin{table}[htbp]")
lines.append(r"\centering")
lines.append(r"\caption{Robustness across scene conditions (standard test set, n\,=\,51).}")
lines.append(r"\label{tab:condition-robustness}")
lines.append(r"\small")
lines.append(r"\begin{tabular}{llrrrrrr}")
lines.append(r"\toprule")
lines.append(r"Condition & Method & Acc(C) & MAE & MedAE & Acc@2m & Acc@5m & ms \\")
lines.append(r"\midrule")
for grp, grp_label in [("normal_corridor", r"\texttt{normal} ($n=38$)"),
                         ("high_ceiling", r"\texttt{high\_ceiling} ($n=7$)"),
                         ("low_texture_low_ceiling", r"\texttt{low\_tex\_low\_ceil} ($n=6$)")]:
    lines.append(rf"\multicolumn{{8}}{{l}}{{\textit{{{grp_label}}}}} \\")
    chunk = [r for r in cd_all if _cond_group(r.get("gt_building","")) == grp]
    for c, m in _tbl_rows_from(chunk):
        lines.append(f"  & {LABELS[c]} & {m['acc_c']:.1f}\\% & {m['mae']:.3f} & {m['medae']:.3f} & {m['acc2']:.1f}\\% & {m['acc5']:.1f}\\% & {m['tms']:.0f} \\\\")
    lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")

lines.append("")
lines.append("% ============ Error by height ============")
lines.append(r"\begin{table}[htbp]")
lines.append(r"\centering")
lines.append(r"\caption{Level-wise MAE under height variation.}")
lines.append(r"\label{tab:height-level-mae}")
lines.append(r"\small")
lines.append(r"\begin{tabular}{lrrr}")
lines.append(r"\toprule")
lines.append(r"Method & low MAE (m) & mid MAE (m) & high MAE (m) \\")
lines.append(r"\midrule")
all_hl = hv_level_single + hv_level_qahf
for c in METHODS_ORDER:
    lows = [r for r in all_hl if r["combo"]==c and r.get("height_level")=="low"]
    mids = [r for r in all_hl if r["combo"]==c and r.get("height_level")=="mid"]
    highs= [r for r in all_hl if r["combo"]==c and r.get("height_level")=="high"]
    l = _sf(lows[0]["mae"]) if lows else None
    m_ = _sf(mids[0]["mae"]) if mids else None
    h = _sf(highs[0]["mae"]) if highs else None
    def _f(v): return f"{v:.3f}" if v is not None else "--"
    lines.append(f"  {LABELS[c]} & {_f(l)} & {_f(m_)} & {_f(h)} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")

lines.append("")
lines.append("% ============ Matches and inliers ============")
lines.append(r"\begin{table}[htbp]")
lines.append(r"\centering")
lines.append(r"\caption{Matching quality in low-error and high-error cases (standard single-frame).}")
lines.append(r"\label{tab:matching-quality}")
lines.append(r"\small")
lines.append(r"\begin{tabular}{lrrrr}")
lines.append(r"\toprule")
lines.append(r" & \multicolumn{2}{c}{error $\leq$ 1\,m} & \multicolumn{2}{c}{error $\geq$ 5\,m} \\")
lines.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
lines.append(r"Method & Avg Inliers & Avg Conf & Avg Inliers & Avg Conf \\")
lines.append(r"\midrule")
by_c_ssf = _group_by(ssf_all, "combo")
for c in METHODS_ORDER:
    rs = by_c_ssf.get(c, [])
    low = [r for r in rs if _sf(r.get("abs_err_m")) is not None and float(r["abs_err_m"]) <= 1.0]
    high = [r for r in rs if _sf(r.get("abs_err_m")) is not None and float(r["abs_err_m"]) >= 5.0]
    li = f"{np.mean([float(r.get('best_inliers',0)) for r in low]):.1f}" if low else "--"
    lc = f"{np.mean([float(r.get('best_avg_conf',0)) for r in low]):.3f}" if low else "--"
    hi = f"{np.mean([float(r.get('best_inliers',0)) for r in high]):.1f}" if high else "--"
    hc = f"{np.mean([float(r.get('best_avg_conf',0)) for r in high]):.3f}" if high else "--"
    lines.append(f"  {LABELS[c]} & {li} & {lc} & {hi} & {hc} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")

lines.append("")
lines.append("% ============ Short sequences ============")
lines.append(r"\begin{table}[htbp]")
lines.append(r"\centering")
lines.append(r"\caption{Seq5 short-sequence fusion results (QAHF upstream, 7 sequences).}")
lines.append(r"\label{tab:seq5}")
lines.append(r"\small")
lines.append(r"\begin{tabular}{lrr}")
lines.append(r"\toprule")
lines.append(r"Method / Setting & MAE (m) & Corridor Acc \\")
lines.append(r"\midrule")
keys_seq5 = [
    ("single-frame mean", "single_mean_abs_err_to_center_m", "single_corridor_acc"),
    ("single-frame median", "single_median_abs_err_to_center_m", "single_corridor_acc"),
    ("single-frame best (oracle)", "single_best_abs_err_to_center_m", "single_corridor_acc"),
    ("mean fusion", "mean_fused_abs_err_to_center_m", "mean_corridor_correct"),
    ("median fusion", "median_fused_abs_err_to_center_m", "median_corridor_correct"),
    ("conf-weighted fusion", "conf_weighted_fused_abs_err_to_center_m", "conf_weighted_corridor_correct"),
    ("robust conf-weighted", "robust_conf_weighted_fused_abs_err_to_center_m", "robust_conf_weighted_corridor_correct"),
]
for label, mk, ak in keys_seq5:
    maes = [float(r[mk]) for r in seq5_compare]
    accs = [float(r[ak]) for r in seq5_compare]
    lines.append(f"  {label} & {np.mean(maes):.3f} & {np.mean(accs)*100:.1f}\\% \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")

lines.append("")
lines.append("% ============ Longer walks ============")
lines.append(r"\begin{table}[htbp]")
lines.append(r"\centering")
lines.append(r"\caption{PF-inspired temporal consistency results (QAHF upstream, 4 sequences).}")
lines.append(r"\label{tab:pf}")
lines.append(r"\small")
lines.append(r"\begin{tabular}{lrrrrrr}")
lines.append(r"\toprule")
lines.append(r"Setting & MAE (m) & Corr.\ Acc & Jump Mean & Jump P95 & Large Jump & Switches \\")
lines.append(r"\midrule")
ps = pf_summary[0] if pf_summary else {}
for setting, pref in [("Single-frame", "single_"), ("PF-smoothed", "pf_")]:
    mae_v = _sf(ps.get(f"{pref}mae_interp_m_mean"))
    ca = _sf(ps.get(f"{pref}corridor_acc_mean"))
    jm = _sf(ps.get(f"{pref}jump_mean_m_mean"))
    jp = _sf(ps.get(f"{pref}jump_p95_m_mean"))
    ljr = _sf(ps.get(f"{pref}large_jump_rate_mean"))
    ss = _sf(ps.get(f"{pref}scene_switches_mean"))
    def _f2(v, fmt=".3f"): return f"{v:{fmt}}" if v is not None else "--"
    lines.append(f"  {setting} & {_f2(mae_v)} & {_f2(ca,'.1%')} & {_f2(jm)} & {_f2(jp)} & {_f2(ljr,'.3f')} & {_f2(ss,'.1f')} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")

tex_out.write_text("\n".join(lines), encoding="utf-8")
print(f"[INFO] LaTeX tables written to {tex_out}")

print("[8/8] Done! All figures saved to:", OUT)
