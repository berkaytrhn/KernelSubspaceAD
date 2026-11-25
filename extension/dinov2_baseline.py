"""
DINOv2 + PCA baseline in exactly our setting, plus a report for the slides.

This is SubspaceAD with a small DINOv2, run on a CPU through the SAME pipeline
as handcrafted_ad.py. Only the patch features change, so the gap between the
two runs measures what the features contribute:

                  handcrafted_ad.py                 dinov2_baseline.py
  features        Gabor + LBP + Lab colour, 256 px  DINOv2-small (with registers), 448 px,
                  16 px windows every 8 px          mean of layers -4, -5, -6
  patch grid      31 x 31                           32 x 32 (14 px tokens)
  normalisation   z-score (features have            subtract the mean only, like SubspaceAD
                  different units)
  shared code     k-shot choice (same seed, so the same training image), 8 rotations
                  every 45 deg with reflected borders (none for transistor), PCA keeping
                  tau = 99% of the variance, squared residual, bilinear to 256 px,
                  Gaussian sigma 4, image score = mean of the top 1% of pixels,
                  image / pixel / per-defect-type AUROC with masks at 256 px

Outputs (same format as handcrafted_ad.py, so make_figures.py also works on them):
  <outdir>/<run>/<category>/metrics.json, scores.csv, maps.npz, figure_grid.png
  <outdir>/<run>/summary.csv
  <outdir>/<run>/report/report.md                  tables and headline numbers
  <outdir>/<run>/report/comparison.csv             one row per category
  <outdir>/<run>/report/auroc_by_category.png      dot chart, ours vs DINOv2
  <outdir>/<run>/report/side_by_side/<cat>.png     input | our map | DINOv2 map

The comparison uses the handcrafted run given by --compare. Run it on the same
categories first, e.g.  python extension/handcrafted_ad.py --categories all

The expired Hugging Face token is never sent (HF_HUB_DISABLE_IMPLICIT_TOKEN is
set below), because the model is public. The first run downloads it (~90 MB).
Categories that are already finished are skipped, so an interrupted run can
simply be started again (use --overwrite to recompute).

Examples (run from the repo root):
  python extension/dinov2_baseline.py --categories bottle --limit 10    # quick check
  python extension/dinov2_baseline.py                                   # all 15 categories
  python extension/dinov2_baseline.py --categories bottle tile screw
  python extension/dinov2_baseline.py --report_only                     # rebuild the report
"""

import os

# Must be set before any Hugging Face import: do not send the cached (expired) token.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoImageProcessor, AutoModel  # noqa: E402

from handcrafted_ad import (NO_ROTATE, SubspaceModel, all_categories, auroc,  # noqa: E402
                            evenly_spaced, list_test_set, load_mask, load_rgb, rotations,
                            top_fraction_mean, write_summary)
from make_figures import make_grid  # noqa: E402

log = logging.getLogger("dinov2_baseline")

TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}
PAPER_REFERENCE = 97.1  # SubspaceAD, 1-shot MVTec AD image AUROC (DINOv2-giant, 672 px, 30 rot., GPU)

# Chart colours (validated colour-blind-safe pair) and ink
OURS_COLOR = "#2a78d6"
DINO_COLOR = "#eb6834"
INK, INK_2, GRID_INK, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
OVERLAY_RGB = (0.70, 0.08, 0.08)
GT_OUTLINE = "#1f6fd6"


# -----------------------------------------------------------------------------
# DINOv2 patch features
# -----------------------------------------------------------------------------
class DinoFeatures:
    """DINOv2 patch tokens averaged over a few layers: (grid*grid, C) per image."""

    def __init__(self, model_id, res, layers):
        proc = AutoImageProcessor.from_pretrained(model_id)
        self.mean = np.array(proc.image_mean, dtype=np.float32)
        self.std = np.array(proc.image_std, dtype=np.float32)
        self.model = AutoModel.from_pretrained(model_id).eval()
        cfg = self.model.config
        if res % cfg.patch_size:
            raise SystemExit(f"--res must be a multiple of the patch size {cfg.patch_size}, e.g. 448")
        n_hidden = cfg.num_hidden_layers + 1  # hidden_states[0] is the patch embedding
        bad = [li for li in layers if not -n_hidden <= li < n_hidden]
        if bad:
            raise SystemExit(f"--layers {bad} out of range for a {cfg.num_hidden_layers}-layer model")
        self.layers = layers
        self.grid = res // cfg.patch_size
        self.drop_front = 1 + getattr(cfg, "num_register_tokens", 0)  # CLS + register tokens
        self.dim = cfg.hidden_size
        log.info(f"model {model_id}: {cfg.num_hidden_layers} layers, dim {self.dim}, "
                 f"patch {cfg.patch_size} px, {self.drop_front - 1} register tokens, "
                 f"grid {self.grid} x {self.grid} at {res} px")

    @torch.inference_mode()
    def __call__(self, images):
        """List of RGB uint8 images (res, res, 3) -> (B, grid*grid, C) float64."""
        x = (np.stack(images).astype(np.float32) / 255.0 - self.mean) / self.std
        x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()
        hidden = self.model(pixel_values=x, output_hidden_states=True).hidden_states
        n = self.grid * self.grid
        tokens = [hidden[li][:, self.drop_front:self.drop_front + n] for li in self.layers]
        return torch.stack(tokens).mean(dim=0).double().numpy()


def batched(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


# -----------------------------------------------------------------------------
# One category (mirrors handcrafted_ad.run_category)
# -----------------------------------------------------------------------------
def run_category(args, dino, category, run_dir):
    cat_dir = Path(args.data_root) / category
    out_dir = run_dir / category
    if (out_dir / "metrics.json").exists() and (out_dir / "maps.npz").exists() and not args.overwrite:
        log.info(f"[{category}] already done, skipping (use --overwrite to recompute)")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    size = args.map_size

    # 1. k-shot normal images: same seed and same call as handcrafted_ad.py -> same images
    rng = np.random.default_rng(args.seed)
    train_paths = sorted((cat_dir / "train" / "good").glob("*.png"))
    pick = sorted(rng.choice(len(train_paths), size=args.k_shot, replace=False))
    shots = [train_paths[i] for i in pick]
    n_rot = 1 if category in NO_ROTATE else args.n_rot

    # 2. fit PCA on the normal patch tokens
    t0 = time.perf_counter()
    train_imgs = [r for p in shots for r in rotations(load_rgb(p, args.res), n_rot)]
    X = np.concatenate([f for batch in batched(train_imgs, args.batch_size) for f in dino(batch)])
    model = SubspaceModel(args.tau, seed=args.seed, standardize=args.standardize).fit(X)
    fit_seconds = time.perf_counter() - t0
    log.info(f"[{category}] shots: {[p.name for p in shots]}, rotations: {n_rot}, "
             f"train patches: {X.shape[0]}, dim: {X.shape[1]}")
    log.info(f"[{category}] PCA kept {model.n_components} / {model.dim} components (tau = {args.tau})")

    # 3. score the test set
    test_items = evenly_spaced(list_test_set(cat_dir), args.limit)
    maps = np.empty((len(test_items), size, size), dtype=np.float32)
    img_scores = np.empty(len(test_items))
    test_seconds = 0.0
    done = 0
    with tqdm(total=len(test_items), desc=category, leave=False) as bar:
        for chunk in batched(test_items, args.batch_size):
            imgs = [load_rgb(p, args.res) for p, _, _ in chunk]
            t = time.perf_counter()
            for feats in dino(imgs):
                grid = model.score(feats).reshape(dino.grid, dino.grid).astype(np.float32)
                amap = cv2.resize(grid, (size, size), interpolation=cv2.INTER_LINEAR)
                maps[done] = gaussian_filter(amap, sigma=args.sigma)
                img_scores[done] = top_fraction_mean(maps[done], 0.01)
                done += 1
            test_seconds += time.perf_counter() - t
            bar.update(len(chunk))

    types = np.array([t for _, t, _ in test_items])
    rel_paths = [f"{t}/{p.name}" for p, t, _ in test_items]
    masks = np.stack([load_mask(m, size) for _, _, m in test_items])
    is_defect = (types != "good").astype(int)

    # 4. metrics (same definitions as handcrafted_ad.py)
    per_type = {}
    for t in sorted(set(types) - {"good"}):
        sel = (types == "good") | (types == t)
        per_type[t] = auroc(is_defect[sel], img_scores[sel])

    metrics = {
        "category": category,
        "image_auroc": auroc(is_defect, img_scores),
        "pixel_auroc": auroc(masks.ravel(), maps.ravel()),
        "image_auroc_per_type": per_type,
        "mean_score_good": float(img_scores[is_defect == 0].mean()) if (is_defect == 0).any() else None,
        "mean_score_defect": float(img_scores[is_defect == 1].mean()) if (is_defect == 1).any() else None,
        "pca_components": model.n_components,
        "model_dim": model.dim,
        "feature_dim": int(X.shape[1]),
        "backbone": args.model,
        "layers": args.layers,
        "input_res": args.res,
        "patch_grid": dino.grid,
        "standardize": args.standardize,
        "train_patches": int(X.shape[0]),
        "train_images": [p.name for p in shots],
        "rotations": n_rot,
        "n_test_images": len(test_items),
        "fit_seconds": round(fit_seconds, 2),
        "seconds_per_test_image": round(test_seconds / len(test_items), 3),
        "settings": {k: v for k, v in vars(args).items() if k != "categories"},
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(out_dir / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "type", "score"])
        for p, t, s in zip(rel_paths, types, img_scores):
            writer.writerow([p, t, f"{s:.6f}"])

    np.savez_compressed(out_dir / "maps.npz", maps=maps, scores=img_scores,
                        types=types, paths=np.array(rel_paths),
                        category=category, data_root=str(Path(args.data_root).resolve()),
                        img_size=size)
    make_grid(out_dir / "maps.npz", out_dir / "figure_grid.png", false_alarm=True)

    log.info(f"[{category}] image AUROC {100 * metrics['image_auroc']:.1f} | "
             f"pixel AUROC {100 * metrics['pixel_auroc']:.1f} | "
             f"fit {fit_seconds:.1f} s, {metrics['seconds_per_test_image']:.2f} s per test image")
    log.info(f"[{category}] per defect type: "
             + ", ".join(f"{t} {100 * a:.1f}" for t, a in per_type.items()))


# -----------------------------------------------------------------------------
# Report
# -----------------------------------------------------------------------------
def load_run(run_dir):
    """{category: metrics} for every finished category in a run folder."""
    out = {}
    if run_dir is None or not Path(run_dir).is_dir():
        return out
    for path in sorted(Path(run_dir).glob("*/metrics.json")):
        with open(path) as f:
            m = json.load(f)
        out[m["category"]] = m
    return out


def pct(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else 100.0 * x


def fmt(x, signed=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:+.1f}" if signed else f"{x:.1f}"


def diff(a, b):
    """a - b, or None when either is missing."""
    return None if a is None or b is None else a - b


def nanmean(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return sum(vals) / len(vals) if vals else None


def category_rows(base, comp):
    """One row per baseline category; textures first, then objects."""
    rows = []
    for cat in sorted(base, key=lambda c: (c not in TEXTURES, c)):
        b, c = base[cat], comp.get(cat)
        same = c is not None and c["n_test_images"] == b["n_test_images"]
        rows.append({
            "category": cat,
            "kind": "texture" if cat in TEXTURES else "object",
            "n_test": b["n_test_images"],
            "dino_img": pct(b["image_auroc"]), "dino_pix": pct(b["pixel_auroc"]),
            "ours_img": pct(c["image_auroc"]) if c else None,
            "ours_pix": pct(c["pixel_auroc"]) if c else None,
            "paired": same,
            "dino_fit": b["fit_seconds"], "dino_spi": b["seconds_per_test_image"],
            "ours_fit": c["fit_seconds"] if c else None,
            "ours_spi": c["seconds_per_test_image"] if c else None,
        })
    return rows


def row_gaps(r):
    """Image and pixel gap (DINOv2 - ours), only when both runs used the same test images."""
    if not r["paired"]:
        return None, None
    return diff(r["dino_img"], r["ours_img"]), diff(r["dino_pix"], r["ours_pix"])


def group_means(rows, kind=None):
    sel = [r for r in rows if r["paired"] and (kind is None or r["kind"] == kind)]
    if not sel:
        return None
    m = {k: nanmean([r[k] for r in sel]) for k in ("dino_img", "dino_pix", "ours_img", "ours_pix")}
    m["n"] = len(sel)
    return m


def plot_dots(rows, means, out_path, has_comp, subtitle):
    """Dot chart per category: our AUROC and DINOv2's AUROC, joined by a line (the gap)."""
    labels, entries = [], []
    for kind, header in (("texture", "TEXTURES"), ("object", "OBJECTS")):
        sel = [r for r in rows if r["kind"] == kind]
        if sel:
            labels.append(header)
            entries.append(None)
            for r in sel:
                labels.append(r["category"] if (r["paired"] or not has_comp) else f"{r['category']} *")
                entries.append(r)
    n_mean = means["n"] if means else len(rows)
    mean_label = f"mean ({n_mean} {'category' if n_mean == 1 else 'categories'})"
    if has_comp and means:
        mean_entry = {"ours_img": means["ours_img"], "ours_pix": means["ours_pix"],
                      "dino_img": means["dino_img"], "dino_pix": means["dino_pix"]}
    else:
        mean_entry = {"dino_img": nanmean([r["dino_img"] for r in rows]),
                      "dino_pix": nanmean([r["dino_pix"] for r in rows]),
                      "ours_img": None, "ours_pix": None}
    labels.append(mean_label)
    entries.append(mean_entry)

    n = len(labels)
    y = np.arange(n)[::-1].astype(float)
    all_vals = [e[k] for e in entries if e for k in ("ours_img", "ours_pix", "dino_img", "dino_pix")
                if e.get(k) is not None]
    lo = min(45.0, math.floor(min(all_vals) / 5) * 5 - 2) if all_vals else 45.0

    # fixed margins in inches, so the title and legend never collide with the panels
    top_in, bottom_in, row_in = 1.15, 0.75, 0.34
    height = top_in + bottom_in + row_in * n
    fig, axes = plt.subplots(1, 2, figsize=(10, height), sharey=True, facecolor=SURFACE)
    fig.subplots_adjust(left=0.17, right=0.98, wspace=0.1,
                        top=1 - top_in / height, bottom=bottom_in / height)
    for ax, key, title in zip(axes, ("img", "pix"), ("Image AUROC", "Pixel AUROC")):
        ax.set_facecolor(SURFACE)
        for yi, e in zip(y, entries):
            if e is None:
                continue
            o, d = e.get(f"ours_{key}"), e.get(f"dino_{key}")
            if o is not None and d is not None:
                ax.plot([o, d], [yi, yi], color="#c9c8c2", lw=2, zorder=1, solid_capstyle="round")
            if o is not None:
                ax.scatter(o, yi, s=70, color=OURS_COLOR, edgecolor=SURFACE, linewidth=1.5, zorder=3)
            if d is not None:
                ax.scatter(d, yi, s=70, color=DINO_COLOR, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        # direct labels on the mean row only
        e = entries[-1]
        o, d = e.get(f"ours_{key}"), e.get(f"dino_{key}")
        for v, other in ((o, d), (d, o)):
            if v is None:
                continue
            right = other is None or v >= other
            ax.annotate(f"{v:.1f}", (v, y[-1]), xytext=(8 if right else -8, 0),
                        textcoords="offset points", ha="left" if right else "right",
                        va="center", fontsize=8.5, color=INK, fontweight="bold")
        ax.axhline(y[-1] + 0.5, color=GRID_INK, lw=1)
        top_edge = blended_transform_factory(ax.transData, ax.transAxes)
        ax.axvline(50, color=INK_2, lw=1, ls=(0, (3, 3)), zorder=0)
        ax.text(50, 1.01, "chance", transform=top_edge, ha="center", va="bottom",
                fontsize=7.5, color=INK_2)
        if key == "img":
            ax.axvline(PAPER_REFERENCE, color=INK_2, lw=1, ls=(0, (1, 2)), zorder=0)
            ax.text(PAPER_REFERENCE, 1.01, f"paper {PAPER_REFERENCE}", transform=top_edge,
                    ha="center", va="bottom", fontsize=7.5, color=INK_2)
        ax.set_xlim(lo, 107)  # room for the value labels right of 100
        ax.set_xticks(np.arange(math.ceil(lo / 10) * 10, 101, 10))
        ax.set_ylim(y[-1] - 0.7, y[0] + 0.6)
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=16)
        ax.grid(axis="x", color=GRID_INK, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=8.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID_INK)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    for tick, lab in zip(axes[0].get_yticklabels(), labels):
        if lab in ("TEXTURES", "OBJECTS"):
            tick.set_fontsize(7.5)
            tick.set_color(INK_2)
        elif lab.startswith("mean"):
            tick.set_fontweight("bold")
            tick.set_color(INK)

    handles = []
    if has_comp:
        handles.append(Line2D([], [], marker="o", ls="", ms=8, color=OURS_COLOR,
                              label="handcrafted + PCA (ours)"))
    handles.append(Line2D([], [], marker="o", ls="", ms=8, color=DINO_COLOR, label="DINOv2-small + PCA"))
    fig.text(0.01, 1 - 0.12 / height, "Same pipeline, different features" if has_comp
             else "DINOv2-small + PCA baseline", fontsize=12, color=INK, ha="left", va="top")
    if has_comp:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.42 / height),
                   ncol=2, frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.5)
    fig.text(0.5, 0.12 / height, subtitle, fontsize=7.5, color=INK_2, ha="center", va="bottom",
             wrap=True)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def side_by_side(dino_npz, ours_npz, out_path):
    """Input | our anomaly map | DINOv2 anomaly map on the same test images."""
    d, o = np.load(dino_npz), np.load(ours_npz)
    d_paths, o_paths = list(d["paths"].astype(str)), list(o["paths"].astype(str))
    common = [p for p in d_paths if p in set(o_paths)]
    if len(common) < 2:
        return False
    di = np.array([d_paths.index(p) for p in common])
    oi = np.array([o_paths.index(p) for p in common])
    types = d["types"].astype(str)[di]
    d_sc, o_sc = d["scores"][di], o["scores"][oi]
    n = len(common)
    # rank percentile within each method (scores of the two methods are not comparable)
    d_r, o_r = (rankdata(d_sc) - 1) / max(n - 1, 1), (rankdata(o_sc) - 1) / max(n - 1, 1)
    d_rank, o_rank = n - rankdata(d_sc, "min") + 1, n - rankdata(o_sc, "min") + 1
    defects = np.where(types != "good")[0]
    goods = np.where(types == "good")[0]

    rows = []
    if len(defects):
        gap = d_r[defects] - o_r[defects]
        if gap.max() > 0.15:
            rows.append((defects[gap.argmax()], "DINOv2 finds it, ours misses it"))
        if (-gap).max() > 0.15:
            rows.append((defects[(-gap).argmax()], "ours finds it, DINOv2 misses it"))
        both = np.minimum(d_r[defects], o_r[defects])
        rows.append((defects[both.argmax()], "both find it"))
    if len(goods):
        avg = (d_r[goods] + o_r[goods]) / 2
        rows.append((goods[np.argsort(avg)[len(goods) // 2]], "typical good image"))
    seen, uniq = set(), []
    for i, why in rows:
        if i not in seen:
            seen.add(i)
            uniq.append((i, why))
    rows = uniq

    size = int(d["img_size"])
    cat_dir = Path(str(d["data_root"])) / str(d["category"])

    def scale(npz):
        maps, t = npz["maps"], npz["types"].astype(str)
        good = maps[t == "good"] if (t == "good").any() else maps
        return float(np.median(good)), float(np.percentile(maps, 99.9))

    d_lo, d_hi = scale(d)
    o_lo, o_hi = scale(o)

    fig, axes = plt.subplots(len(rows), 3, figsize=(7.6, 2.45 * len(rows) + 0.8), squeeze=False,
                             layout="constrained", facecolor="white")
    cols = ["input (blue = defect)", "handcrafted + PCA (ours)", "DINOv2-small + PCA"]
    for r, (k, why) in enumerate(rows):
        rel = common[k]
        img = load_rgb(cat_dir / "test" / rel, size)
        mask_path = None
        if types[k] != "good":
            mask_path = cat_dir / "ground_truth" / types[k] / f"{Path(rel).stem}_mask.png"
        mask = load_mask(mask_path, size)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        axes[r, 0].imshow(img)
        for c, (amap, lo, hi) in enumerate(((o["maps"][oi[k]], o_lo, o_hi),
                                            (d["maps"][di[k]], d_lo, d_hi)), start=1):
            strength = np.clip((amap - lo) / (hi - lo + 1e-12), 0, 1)
            overlay = np.zeros((size, size, 4))
            overlay[..., :3] = OVERLAY_RGB
            overlay[..., 3] = 0.75 * strength
            axes[r, c].imshow(gray, cmap="gray", vmin=0, vmax=255)
            axes[r, c].imshow(overlay)
        if mask.any():
            for c in range(3):
                axes[r, c].contour(mask, levels=[0.5], colors=[GT_OUTLINE], linewidths=1.2)
        axes[r, 0].set_ylabel(f"{rel}\n{why}", fontsize=8, color=INK)
        axes[r, 1].set_xlabel(f"rank {int(o_rank[k])}/{n}", fontsize=8, color=INK_2)
        axes[r, 2].set_xlabel(f"rank {int(d_rank[k])}/{n}", fontsize=8, color=INK_2)
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for spine in axes[r, c].spines.values():
                spine.set_visible(False)
            if r == 0:
                axes[r, c].set_title(cols[c], fontsize=9, color=INK)
    fig.suptitle(f"{d['category']}: where each method sees an anomaly", fontsize=10, color=INK)
    fig.supxlabel("Red = anomaly score, each method on its own scale (no red = like a typical good pixel). "
                  "Rank 1 = most anomalous test image.", fontsize=7.5, color=INK_2)
    fig.savefig(out_path, dpi=170, facecolor="white")
    plt.close(fig)
    return True


def build_report(run_dir, compare_dir, args):
    base = load_run(run_dir)
    if not base:
        log.warning(f"no finished categories in {run_dir}, nothing to report")
        return
    comp = load_run(compare_dir)
    has_comp = bool(comp)
    rows = category_rows(base, comp)
    means = group_means(rows) if has_comp else None
    report_dir = run_dir / "report"
    (report_dir / "side_by_side").mkdir(parents=True, exist_ok=True)

    with open(report_dir / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "kind", "n_test", "ours_image_auroc", "dinov2_image_auroc", "image_gap",
                    "ours_pixel_auroc", "dinov2_pixel_auroc", "pixel_gap", "same_test_set"])
        for r in rows:
            gi, gp = row_gaps(r)
            w.writerow([r["category"], r["kind"], r["n_test"], fmt(r["ours_img"]), fmt(r["dino_img"]),
                        fmt(gi, True), fmt(r["ours_pix"]), fmt(r["dino_pix"]), fmt(gp, True), r["paired"]])

    any_b = next(iter(base.values()))
    s = any_b["settings"]
    subtitle = (f"{s['k_shot']} shot, seed {s['seed']}, {s['n_rot']} rotations, tau {s['tau']}, CPU. "
                f"Preliminary. Dotted line: SubspaceAD paper average (DINOv2-giant, 672 px, "
                f"30 rotations, GPU), a different setting.")
    if has_comp and any(not r["paired"] for r in rows):
        subtitle += "  * = not in the mean (missing or different test images in the handcrafted run)."
    plot_dots(rows, means, report_dir / "auroc_by_category.png", has_comp, subtitle)

    sbs = []
    if has_comp:
        for r in rows:
            cat = r["category"]
            if cat in comp and side_by_side(run_dir / cat / "maps.npz", Path(compare_dir) / cat / "maps.npz",
                                            report_dir / "side_by_side" / f"{cat}.png"):
                sbs.append(cat)

    # ---- report.md
    L = []
    L.append("# DINOv2-small + PCA baseline: report\n")
    L.append(f"- Baseline run: `{run_dir}`")
    L.append(f"- Compared with: `{compare_dir}`" if has_comp else
             f"- No handcrafted run found at `{compare_dir}`, so there is no comparison yet.")
    L.append(f"- Backbone: `{any_b['backbone']}`, layers {any_b['layers']} averaged, "
             f"{any_b['input_res']} px input, {any_b['patch_grid']} x {any_b['patch_grid']} patch grid, "
             f"{'z-scored' if any_b['standardize'] else 'mean-centred'} features")
    L.append(f"- Shared protocol: {s['k_shot']} shot (seed {s['seed']}), {s['n_rot']} rotations "
             f"(none for transistor), PCA tau = {s['tau']}, Gaussian sigma = {s['sigma']}, "
             f"image score = mean of the top 1% of pixels, masks at {s['map_size']} px")
    L.append("- Gap = DINOv2 minus ours, in AUROC points. Positive = DINOv2 is better.\n")

    L.append("## Headline\n")
    if has_comp and means:
        L.append(f"Mean over the {means['n']} {'category' if means['n'] == 1 else 'categories'} "
                 f"both runs have:\n")
        L.append("| | Image AUROC | Pixel AUROC |")
        L.append("| --- | ---: | ---: |")
        L.append(f"| Handcrafted + PCA (ours) | {fmt(means['ours_img'])} | {fmt(means['ours_pix'])} |")
        L.append(f"| DINOv2-small + PCA (same setting) | {fmt(means['dino_img'])} | {fmt(means['dino_pix'])} |")
        L.append(f"| **Gap** | **{fmt(diff(means['dino_img'], means['ours_img']), True)}** | "
                 f"**{fmt(diff(means['dino_pix'], means['ours_pix']), True)}** |")
        L.append(f"| *SubspaceAD paper (DINOv2-giant, 672 px, 30 rot., GPU)* | *{PAPER_REFERENCE}* | – |\n")
        for kind in ("texture", "object"):
            g = group_means(rows, kind)
            if g:
                L.append(f"- {kind.capitalize()}s ({g['n']}): image AUROC ours {fmt(g['ours_img'])} vs "
                         f"DINOv2 {fmt(g['dino_img'])} (gap {fmt(diff(g['dino_img'], g['ours_img']), True)}); "
                         f"pixel AUROC ours {fmt(g['ours_pix'])} vs DINOv2 {fmt(g['dino_pix'])} "
                         f"(gap {fmt(diff(g['dino_pix'], g['ours_pix']), True)})")
        L.append("")
    else:
        L.append(f"Mean over {len(rows)} {'category' if len(rows) == 1 else 'categories'}: image AUROC {fmt(nanmean([r['dino_img'] for r in rows]))}, "
                 f"pixel AUROC {fmt(nanmean([r['dino_pix'] for r in rows]))}. "
                 f"SubspaceAD paper reference: {PAPER_REFERENCE} (different setting).\n")

    L.append("![AUROC by category](auroc_by_category.png)\n")

    L.append("## Per category\n")
    L.append("| Category | Kind | Test images | Image ours | Image DINOv2 | Gap | Pixel ours | Pixel DINOv2 | Gap |")
    L.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        gi, gp = row_gaps(r)
        name = r["category"] if (r["paired"] or not has_comp) else f"{r['category']} *"
        L.append(f"| {name} | {r['kind']} | {r['n_test']} | {fmt(r['ours_img'])} | {fmt(r['dino_img'])} | "
                 f"{fmt(gi, True)} | {fmt(r['ours_pix'])} | {fmt(r['dino_pix'])} | {fmt(gp, True)} |")
    if has_comp and any(not r["paired"] for r in rows):
        L.append("\n\\* Not in the means: the handcrafted run is missing this category or used different "
                 "test images (e.g. `--limit`).")
    L.append("")

    L.append("## Per defect type (image AUROC, defect type vs. good images)\n")
    L.append("| Category | Defect type | Ours | DINOv2 | Gap |")
    L.append("| --- | --- | ---: | ---: | ---: |")
    for r in rows:
        cat = r["category"]
        b_types = base[cat]["image_auroc_per_type"]
        c_types = comp[cat]["image_auroc_per_type"] if cat in comp else {}
        for t, v in b_types.items():
            d_v, o_v = pct(v), pct(c_types.get(t))
            gap = diff(d_v, o_v) if r["paired"] else None
            L.append(f"| {cat} | {t} | {fmt(o_v)} | {fmt(d_v)} | {fmt(gap, True)} |")
    L.append("")

    L.append("## Running time on this CPU\n")
    L.append("| Category | Fit ours (s) | Fit DINOv2 (s) | Per test image ours (s) | Per test image DINOv2 (s) |")
    L.append("| --- | ---: | ---: | ---: | ---: |")
    for r in rows:
        L.append(f"| {r['category']} | {fmt(r['ours_fit']) if r['ours_fit'] is not None else '–'} | "
                 f"{r['dino_fit']:.1f} | {r['ours_spi'] if r['ours_spi'] is not None else '–'} | "
                 f"{r['dino_spi']} |")
    L.append("")

    L.append("## Figures\n")
    L.append("- `auroc_by_category.png`: the chart above, for the results slide.")
    if sbs:
        L.append("- `side_by_side/<category>.png`: the same test images, our map next to DINOv2's. "
                 "Rows are chosen automatically: a defect only DINOv2 finds, one only ours finds "
                 "(when such cases exist), one both find, and a typical good image.")
        for cat in sbs:
            L.append(f"  - [{cat}](side_by_side/{cat}.png)")
    L.append("- `../<category>/figure_grid.png`: DINOv2 maps alone (best defects, a typical good image, "
             "the lowest-scoring defect, the highest-scoring good image).\n")

    L.append("## Notes for the slides\n")
    L.append("- Preliminary: 1 shot, 1 seed. More shots and 5 seeds are planned.")
    L.append("- Both rows use the same code for everything except the features, so the gap is what "
             "the features contribute. DINOv2-small is weaker than the paper's DINOv2-giant, so this "
             "is a lower bound for deep features.")
    L.append("- The paper's 97.1 is a different setting (DINOv2-giant, 672 px, 30 rotations, GPU) and "
             "is shown only as a reference.")
    with open(report_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    log.info(f"report written to {report_dir / 'report.md'}")
    if has_comp and means:
        log.info(f"mean image AUROC over {means['n']} categor{'y' if means['n'] == 1 else 'ies'}: ours {fmt(means['ours_img'])}, "
                 f"DINOv2 {fmt(means['dino_img'])} (gap {fmt(diff(means['dino_img'], means['ours_img']), True)})")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def run_name(args):
    short = args.model.split("/")[-1]
    layers = "".join(str(li) for li in args.layers)
    name = f"{short}_res{args.res}_L{layers}_tau{args.tau}_k{args.k_shot}_rot{args.n_rot}_seed{args.seed}"
    if args.standardize:
        name += "_zscore"
    if args.limit:
        name += f"_limit{args.limit}"
    if args.tag:
        name += f"_{args.tag}"
    return name


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--categories", nargs="+", default=["all"],
                   help="e.g. bottle tile screw (default: every category in --data_root)")
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--outdir", default="extension_results")
    p.add_argument("--model", default="facebook/dinov2-with-registers-small")
    p.add_argument("--res", type=int, default=448, help="input size; a multiple of 14")
    p.add_argument("--layers", default="-4,-5,-6",
                   help="layers to average; write it as --layers=-4,-5,-6 (with '=')")
    p.add_argument("--map_size", type=int, default=256, help="size of anomaly maps and masks")
    p.add_argument("--k_shot", type=int, default=1)
    p.add_argument("--n_rot", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tau", type=float, default=0.99)
    p.add_argument("--sigma", type=float, default=4.0)
    p.add_argument("--standardize", action="store_true",
                   help="z-score the DINOv2 features (default: subtract the mean only, like SubspaceAD)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="use only N test images (quick check)")
    p.add_argument("--tag", default="")
    p.add_argument("--compare", default="extension_results/pca_gabor-lbp-color_tau0.99_k1_rot8_seed42",
                   help="handcrafted run folder to compare against")
    p.add_argument("--overwrite", action="store_true", help="recompute finished categories")
    p.add_argument("--report_only", action="store_true", help="only rebuild the report")
    args = p.parse_args()
    args.layers = [int(x) for x in args.layers.split(",") if x.strip()]
    return args


def main():
    args = parse_args()
    if args.categories == ["all"]:
        args.categories = all_categories(args.data_root)
    run_dir = Path(args.outdir) / run_name(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(run_dir / "run.log", encoding="utf-8")])
    log.info(f"run folder: {run_dir}")

    if not args.report_only:
        dino = DinoFeatures(args.model, args.res, args.layers)
        t0 = time.perf_counter()
        for category in args.categories:
            run_category(args, dino, category, run_dir)
            write_summary(run_dir)
        log.info(f"all categories done in {(time.perf_counter() - t0) / 60:.1f} min")
    build_report(run_dir, Path(args.compare), args)


if __name__ == "__main__":
    main()
