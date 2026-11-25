"""
Anomaly-map grid for the slides: input | ground truth | anomaly map | overlay.

Rows are picked automatically from the image scores (unless --files is given):
  1. the highest-scoring defect image
  2. the highest-scoring defect image of a different defect type
  3. a typical good image (median score among good images)
  4. the lowest-scoring defect image, usually a missed defect (failure case)
  (5. with --false_alarm: the highest-scoring good image)

The colour scale is the same for every row of a category: white is the median
pixel score of the good test images, dark red is the 99.9th percentile of all
pixel scores in the category.

Examples (run from the repo root, after handcrafted_ad.py):
  python extension/make_figures.py --run_dir extension_results/pca_gabor-lbp-color_tau0.99_k1_rot8_seed42
  python extension/make_figures.py --run_dir <run> --categories bottle --files broken_large/003.png good/005.png
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from handcrafted_ad import load_mask, load_rgb  # noqa: E402

MAP_CMAP = "Reds"          # single hue, light -> dark = low -> high anomaly score
OVERLAY_RGB = (0.70, 0.08, 0.08)
GT_OUTLINE = "#1f6fd6"     # ground-truth outline on the overlay
INK = "#222222"


def pick_rows(types, scores, false_alarm):
    order = list(np.argsort(-scores))  # most anomalous first
    defects = [i for i in order if types[i] != "good"]
    goods = [i for i in order if types[i] == "good"]
    rows = []
    if defects:
        rows.append((defects[0], "highest-scoring defect"))
        other = next((i for i in defects if types[i] != types[defects[0]]), None)
        if other is not None:
            rows.append((other, "best of another defect type"))
    if goods:
        rows.append((goods[len(goods) // 2], "typical good image"))
    if len(defects) > 2:
        rows.append((defects[-1], "lowest-scoring defect (failure?)"))
    if false_alarm and goods:
        rows.append((goods[0], "highest-scoring good (false alarm?)"))
    return rows


def make_grid(npz_path, out_path, files=None, false_alarm=False):
    data = np.load(npz_path)
    maps, scores = data["maps"], data["scores"]
    types, paths = data["types"].astype(str), data["paths"].astype(str)
    category = str(data["category"])
    cat_dir = Path(str(data["data_root"])) / category
    size = int(data["img_size"])

    if files:
        lookup = {p: i for i, p in enumerate(paths)}
        missing = [f for f in files if f not in lookup]
        if missing:
            raise SystemExit(f"not in this run's test set: {missing}")
        rows = [(lookup[f], "chosen") for f in files]
    else:
        rows = pick_rows(types, scores, false_alarm)

    rank_of = {int(i): r + 1 for r, i in enumerate(np.argsort(-scores))}
    good_pixels = maps[types == "good"] if (types == "good").any() else maps
    vmin = float(np.median(good_pixels))
    vmax = float(np.percentile(maps, 99.9))

    cols = ["input", "ground truth", "anomaly map", "overlay (blue = ground truth)"]
    fig, axes = plt.subplots(len(rows), 4, figsize=(9.6, 2.45 * len(rows) + 0.9),
                             squeeze=False, layout="constrained")
    for r, (i, why) in enumerate(rows):
        rel = paths[i]
        img = load_rgb(cat_dir / "test" / rel, size)
        mask_path = None
        if types[i] != "good":
            mask_path = cat_dir / "ground_truth" / types[i] / f"{Path(rel).stem}_mask.png"
        mask = load_mask(mask_path, size)
        amap = maps[i]
        strength = np.clip((amap - vmin) / (vmax - vmin + 1e-12), 0, 1)

        axes[r, 0].imshow(img)
        axes[r, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        im = axes[r, 2].imshow(amap, cmap=MAP_CMAP, vmin=vmin, vmax=vmax)
        axes[r, 3].imshow(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cmap="gray", vmin=0, vmax=255)
        overlay = np.zeros((size, size, 4))
        overlay[..., :3] = OVERLAY_RGB
        overlay[..., 3] = 0.7 * strength
        axes[r, 3].imshow(overlay)
        if mask.any():
            axes[r, 3].contour(mask, levels=[0.5], colors=[GT_OUTLINE], linewidths=1.2)

        axes[r, 0].set_ylabel(f"{rel}\nscore {scores[i]:.2f} (rank {rank_of[int(i)]}/{len(scores)})\n{why}",
                              fontsize=8, color=INK)
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for spine in axes[r, c].spines.values():
                spine.set_visible(False)
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=9, color=INK)

    cbar = fig.colorbar(im, ax=axes[:, 2:], shrink=0.6, pad=0.02)
    cbar.set_label("anomaly score (same scale for all rows)", fontsize=8, color=INK)
    cbar.ax.tick_params(labelsize=7)
    fig.suptitle(f"{category}  ·  {Path(npz_path).parent.parent.name}", fontsize=10, color=INK)
    fig.supxlabel("Images, masks and maps at 256 px. Rank 1 = most anomalous test image.",
                  fontsize=8, color="#555555")
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="a run folder written by handcrafted_ad.py")
    p.add_argument("--categories", nargs="*", default=None, help="default: every category in the run")
    p.add_argument("--files", nargs="*", default=None,
                   help="choose rows yourself, e.g. broken_large/003.png good/005.png")
    p.add_argument("--false_alarm", action="store_true", help="add the highest-scoring good image")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    cats = args.categories or sorted(d.name for d in run_dir.iterdir() if (d / "maps.npz").exists())
    if not cats:
        raise SystemExit(f"no maps.npz found under {run_dir}")
    for cat in cats:
        make_grid(run_dir / cat / "maps.npz", run_dir / cat / "figure_grid.png",
                  files=args.files, false_alarm=args.false_alarm)


if __name__ == "__main__":
    main()
