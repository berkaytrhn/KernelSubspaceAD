"""Figures for the report (static PNG + PDF, light background, for the written report).

Colours follow one rule each: a signed difference uses the blue/red diverging pair (blue =
the change helps, red = it hurts); counts and anomaly maps use one blue ramp, light to dark.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT, TEXT2, GRID, EMPTY = "#191919", "#666666", "#e5e5e5", "#f3f3f3"
POS, NEG = "#257de0", "#ec4647"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
})


def _save(fig, path):
    fig.savefig(path.with_suffix(".png"))
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def difference_bars(per_shot, path, title, xlabel):
    """per_shot: {shots: {category: (mean_diff, std_over_seeds)}} in points.
    One panel per shot setting, categories sorted by the first panel."""
    shots = [k for k in sorted(per_shot) if per_shot[k]]
    if not shots:
        return None
    first = per_shot[shots[0]]
    cats = sorted(first, key=lambda c: first[c][0])
    allv = [abs(m) + (s if np.isfinite(s) else 0) for d in per_shot.values() for m, s in d.values()]
    lim = max(allv + [1.0]) * 1.08
    fig, axes = plt.subplots(1, len(shots), figsize=(2.6 * len(shots) + 1.2, 0.24 * len(cats) + 1.0),
                             sharey=True, squeeze=False)
    for ax, k in zip(axes[0], shots):
        d = per_shot[k]
        y = np.arange(len(cats))
        m = np.array([d.get(c, (np.nan, np.nan))[0] for c in cats])
        s = np.array([d.get(c, (np.nan, np.nan))[1] for c in cats])
        ax.barh(y, m, height=0.62, color=[POS if v >= 0 else NEG for v in np.nan_to_num(m)], edgecolor="white",
                linewidth=1.0, zorder=2)
        ax.errorbar(m, y, xerr=np.nan_to_num(s), fmt="none", ecolor=TEXT2, elinewidth=0.8, capsize=1.5, zorder=3)
        ax.axvline(0, color=TEXT, linewidth=0.8, zorder=1)
        ax.set_xlim(-lim, lim)
        ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
        ax.set_title(f"{k} shot{'s' if k > 1 else ''} (mean {np.nanmean(m):+.1f})")
        ax.set_xlabel(xlabel)
    axes[0][0].set_yticks(np.arange(len(cats)), [c.replace("_", " ") for c in cats])
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return path


def chosen_m_heatmap(counts, M_grid, path, title):
    """counts: {shots: {category: {M: number of seeds}}}."""
    shots = [k for k in sorted(counts) if counts[k]]
    if not shots:
        return None
    cats = sorted({c for k in shots for c in counts[k]})
    vmax = max(max(v.values()) for k in shots for v in counts[k].values())
    fig, axes = plt.subplots(1, len(shots), figsize=(1.9 * len(shots) + 1.4, 0.24 * len(cats) + 1.2),
                             sharey=True, squeeze=False)
    for ax, k in zip(axes[0], shots):
        A = np.array([[counts[k].get(c, {}).get(M, 0) for M in M_grid] for c in cats], dtype=float)
        cmap = BLUES.copy()
        cmap.set_bad(EMPTY)
        ax.imshow(np.ma.masked_equal(A, 0), cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(-0.5, len(M_grid)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(cats)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                if A[i, j]:
                    ax.text(j, i, int(A[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if A[i, j] > vmax / 2 else TEXT)
        ax.set_xticks(range(len(M_grid)), [str(M) for M in M_grid])
        ax.set_xlabel("M chosen")
        ax.set_title(f"{k} shot{'s' if k > 1 else ''}")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0][0].set_yticks(range(len(cats)), [c.replace("_", " ") for c in cats])
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return path


def map_grid(images, masks, columns, path, title):
    """images: list of RGB arrays; masks: list of binary arrays; columns: [(label, [map per image], (lo, hi))]."""
    n_rows, n_cols = len(images), 2 + len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.55 * n_cols, 1.6 * n_rows + 0.4), squeeze=False)
    for i, (img, mask) in enumerate(zip(images, masks)):
        axes[i][0].imshow(img)
        axes[i][1].imshow(img)
        if mask.any():
            axes[i][1].contour(mask, levels=[0.5], colors=[NEG], linewidths=1.0)
        for j, (label, maps, (lo, hi)) in enumerate(columns):
            axes[i][2 + j].imshow(maps[i], cmap=BLUES, vmin=lo, vmax=hi)
    heads = ["image", "ground truth"] + [c[0] for c in columns]
    for j, h in enumerate(heads):
        axes[0][j].set_title(h, fontsize=8, fontweight="bold")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return path
