"""
CPU-only few-shot anomaly detection with handcrafted patch features.

This keeps the SubspaceAD idea (fit PCA on normal patches, score test patches
by how badly PCA reconstructs them) but replaces DINOv2 with classical
descriptors, and optionally replaces linear PCA with approximate kernel PCA
(random Fourier features + PCA).

Pipeline, for each MVTec AD category:
  1. Pick k normal training images (seeded), resize to 256 px, rotate 8 times.
  2. Per-pixel descriptor maps: Gabor magnitude, LBP codes, Lab colour.
  3. Average each map over a 16x16 window (box filter) and sample every 8 px
     -> 31 x 31 = 961 patch feature vectors per image.
  4. z-score every feature with statistics of the normal patches only.
  5. (optional, --kernel rff) random Fourier features -> approximate kernel PCA.
  6. PCA keeping tau = 99% of the variance.
  7. Patch score = squared reconstruction residual.
  8. 31x31 score grid -> bilinear 256x256 -> Gaussian blur (sigma 4).
     Image score = mean of the top 1% of pixel scores.
  9. Image AUROC, pixel AUROC, and image AUROC per defect type.

Examples (run from the repo root):
  python extension/handcrafted_ad.py --categories bottle --limit 5
  python extension/handcrafted_ad.py --categories bottle tile screw
  python extension/handcrafted_ad.py --categories bottle tile --features gabor
  python extension/handcrafted_ad.py --categories bottle tile --kernel rff
  python extension/handcrafted_ad.py --categories all
"""

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import pdist
from skimage.feature import local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# SubspaceAD does not augment transistor: one defect type ("misplaced") is a
# rotated/shifted transistor, so rotations must not be taught as normal.
NO_ROTATE = {"transistor"}
FAMILIES = ("gabor", "lbp", "color")

log = logging.getLogger("handcrafted_ad")


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def load_rgb(path, size):
    """Read an image as RGB uint8, resized to size x size.
    Grayscale PNGs (screw, grid, zipper) come back as 3 identical channels."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def load_mask(path, size):
    """Binary ground-truth mask at size x size (all zeros for good images)."""
    if path is None:
        return np.zeros((size, size), dtype=np.uint8)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8)


def list_test_set(cat_dir):
    """All test images as (image_path, defect_type, mask_path or None)."""
    items = []
    for type_dir in sorted(p for p in (cat_dir / "test").iterdir() if p.is_dir()):
        for img_path in sorted(type_dir.glob("*.png")):
            mask_path = None
            if type_dir.name != "good":
                mask_path = cat_dir / "ground_truth" / type_dir.name / f"{img_path.stem}_mask.png"
            items.append((img_path, type_dir.name, mask_path))
    return items


def rotations(img, n_rot):
    """n_rot evenly spaced rotations around the centre, with reflected borders."""
    h, w = img.shape[:2]
    out = []
    for i in range(n_rot):
        angle = 360.0 * i / n_rot
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out.append(cv2.warpAffine(img, rot, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101))
    return out


# -----------------------------------------------------------------------------
# Handcrafted patch features
# -----------------------------------------------------------------------------
class FeatureExtractor:
    """Per-pixel descriptor maps -> window statistics sampled on a regular grid.

    Gabor : 4 wavelengths x 6 orientations, magnitude; window mean + std  (48)
    LBP   : uniform LBP (P=8, R=1) -> 10 one-hot maps; window mean
            = local histogram of LBP codes                                (10)
    Color : Lab; window mean + std per channel                            (6)
    """

    def __init__(self, families, img_size=256, window=16, stride=8,
                 wavelengths=(4, 8, 12, 16), n_orient=6):
        self.families = families
        self.window = window
        # Window centres. cv2.blur with an even window w averages the pixels
        # [c - w/2, c + w/2 - 1], so centres 8, 16, ..., 248 tile the image.
        self.centres = np.arange(window // 2, img_size - window // 2 + 1, stride)
        self.grid = len(self.centres)
        self.gabor_bank = self._gabor_bank(wavelengths, n_orient) if "gabor" in families else []

    @staticmethod
    def _gabor_bank(wavelengths, n_orient):
        """Pairs of (even, odd) Gabor kernels; magnitude = sqrt(even^2 + odd^2)."""
        bank = []
        for lam in wavelengths:
            sigma = 0.56 * lam  # roughly one-octave bandwidth
            ksize = int(2 * np.ceil(3 * sigma) + 1)
            for i in range(n_orient):
                theta = np.pi * i / n_orient
                even = cv2.getGaborKernel((ksize, ksize), sigma, theta, lam, 0.5, 0, ktype=cv2.CV_32F)
                odd = cv2.getGaborKernel((ksize, ksize), sigma, theta, lam, 0.5, np.pi / 2, ktype=cv2.CV_32F)
                bank.append((even - even.mean(), odd - odd.mean()))  # ignore flat brightness
        return bank

    def _window_mean(self, maps):
        """(H, W, C) per-pixel maps -> (grid, grid, C) window means at the centres."""
        idx = np.ix_(self.centres, self.centres)
        out = np.empty((self.grid, self.grid, maps.shape[-1]), dtype=np.float64)
        for ch in range(maps.shape[-1]):
            blurred = cv2.blur(maps[..., ch], (self.window, self.window),
                               borderType=cv2.BORDER_REFLECT_101)
            out[..., ch] = blurred[idx]
        return out

    def _window_mean_std(self, maps):
        """Window mean and std, with std = sqrt(E[x^2] - E[x]^2)."""
        mean = self._window_mean(maps)
        mean_sq = self._window_mean(maps ** 2)
        std = np.sqrt(np.clip(mean_sq - mean ** 2, 0.0, None))
        return np.concatenate([mean, std], axis=-1)

    def __call__(self, rgb):
        """rgb uint8 (H, W, 3) -> features (grid*grid, D) and family name per column."""
        gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blocks, fams = [], []

        if "gabor" in self.families:
            gray = gray_u8.astype(np.float32) / 255.0
            mags = [np.hypot(cv2.filter2D(gray, -1, even), cv2.filter2D(gray, -1, odd))
                    for even, odd in self.gabor_bank]
            f = self._window_mean_std(np.stack(mags, axis=-1).astype(np.float64))
            blocks.append(f)
            fams += ["gabor"] * f.shape[-1]

        if "lbp" in self.families:
            codes = local_binary_pattern(gray_u8, P=8, R=1, method="uniform").astype(np.int64)
            onehot = (codes[..., None] == np.arange(10)).astype(np.float64)  # codes are 0..9
            f = self._window_mean(onehot)
            blocks.append(f)
            fams += ["lbp"] * f.shape[-1]

        if "color" in self.families:
            # uint8 Lab on purpose: grey images then give exactly constant a/b,
            # which are dropped as constant features later.
            lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab).astype(np.float64)
            f = self._window_mean_std(lab)
            blocks.append(f)
            fams += ["color"] * f.shape[-1]

        feats = np.concatenate(blocks, axis=-1)
        return feats.reshape(-1, feats.shape[-1]), fams


# -----------------------------------------------------------------------------
# Subspace model: z-score -> (optional RFF) -> PCA -> residual
# -----------------------------------------------------------------------------
class SubspaceModel:
    """standardize=True: z-score every feature (needed for handcrafted features,
    which have different units). standardize=False: only subtract the mean, like
    SubspaceAD does with DINOv2 features (used by dinov2_baseline.py)."""

    def __init__(self, tau=0.99, kernel="none", rff_dim=1024, rff_sigma=None, seed=0,
                 standardize=True):
        self.tau = tau
        self.kernel = kernel
        self.rff_dim = rff_dim
        self.rff_sigma = rff_sigma
        self.standardize = standardize
        self.rng = np.random.default_rng(seed)

    def fit(self, X):
        """X: normal training patches (N, D)."""
        sd = X.std(axis=0)
        self.keep = sd > 1e-6  # drop features that are constant on the normal image
        self.mu = X.mean(axis=0)[self.keep]
        self.sd = sd[self.keep] if self.standardize else np.ones(int(self.keep.sum()))
        Z = self._standardize(X)

        if self.kernel == "rff":
            self._fit_rff(Z)
            Z = self._rff(Z)

        self.pca = PCA(n_components=self.tau, svd_solver="full").fit(Z)
        self.n_components = int(self.pca.n_components_)
        self.dim = Z.shape[1]
        return self

    def _standardize(self, X):
        return (X[:, self.keep] - self.mu) / self.sd

    def _fit_rff(self, Z):
        """Random Fourier features for the Gaussian kernel exp(-|x-y|^2 / (2 sigma^2))."""
        if self.rff_sigma is None:
            # median heuristic: sigma = median distance between normal patches
            idx = self.rng.choice(len(Z), size=min(2000, len(Z)), replace=False)
            self.rff_sigma = float(np.median(pdist(Z[idx])))
        self.W = self.rng.normal(0.0, 1.0 / self.rff_sigma, size=(Z.shape[1], self.rff_dim))
        self.b = self.rng.uniform(0.0, 2 * np.pi, size=self.rff_dim)

    def _rff(self, Z):
        return np.sqrt(2.0 / self.rff_dim) * np.cos(Z @ self.W + self.b)

    def transform(self, X):
        Z = self._standardize(X)
        return self._rff(Z) if self.kernel == "rff" else Z

    def score(self, X):
        """Squared distance between each patch and its PCA reconstruction."""
        Z = self.transform(X)
        recon = self.pca.inverse_transform(self.pca.transform(Z))
        return ((Z - recon) ** 2).sum(axis=1)


# -----------------------------------------------------------------------------
# Scoring helpers and metrics
# -----------------------------------------------------------------------------
def top_fraction_mean(values, frac=0.01):
    flat = np.sort(values.ravel())
    k = max(1, int(round(frac * flat.size)))
    return float(flat[-k:].mean())


def auroc(labels, scores):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")  # undefined with a single class (e.g. tiny --limit)
    return float(roc_auc_score(labels, scores))


def all_categories(data_root):
    """Every category folder under data_root that has normal training images."""
    return sorted(p.name for p in Path(data_root).iterdir() if (p / "train" / "good").is_dir())


def evenly_spaced(items, n):
    """Pick n items spread over the sorted test list, so --limit covers several types."""
    if n is None or n >= len(items):
        return items
    idx = np.unique(np.linspace(0, len(items) - 1, n).round().astype(int))
    return [items[i] for i in idx]


# -----------------------------------------------------------------------------
# One category
# -----------------------------------------------------------------------------
def run_category(args, category, run_dir):
    cat_dir = Path(args.data_root) / category
    out_dir = run_dir / category
    out_dir.mkdir(parents=True, exist_ok=True)
    size = args.img_size

    # 1. k-shot normal images, chosen with the seed
    rng = np.random.default_rng(args.seed)
    train_paths = sorted((cat_dir / "train" / "good").glob("*.png"))
    pick = sorted(rng.choice(len(train_paths), size=args.k_shot, replace=False))
    shots = [train_paths[i] for i in pick]
    n_rot = 1 if category in NO_ROTATE else args.n_rot

    extractor = FeatureExtractor(args.features, img_size=size, window=args.window, stride=args.stride)

    # 2-6. fit on normal patches
    t0 = time.perf_counter()
    train_feats = []
    for path in shots:
        for img in rotations(load_rgb(path, size), n_rot):
            feats, fams = extractor(img)
            train_feats.append(feats)
    X = np.concatenate(train_feats)
    model = SubspaceModel(args.tau, args.kernel, args.rff_dim, args.rff_sigma, args.seed).fit(X)
    fit_seconds = time.perf_counter() - t0

    kept_fams = [f for f, k in zip(fams, model.keep) if k]
    fam_share = {f: kept_fams.count(f) / len(kept_fams) for f in args.features}
    log.info(f"[{category}] shots: {[p.name for p in shots]}, rotations: {n_rot}")
    log.info(f"[{category}] train patches: {X.shape[0]}, feature dim: {X.shape[1]} "
             f"({X.shape[1] - model.keep.sum()} constant dims dropped)")
    log.info(f"[{category}] variance share per family after z-scoring: "
             + ", ".join(f"{f} {s:.0%}" for f, s in fam_share.items()))
    if args.kernel == "rff":
        log.info(f"[{category}] RFF: D = {args.rff_dim}, sigma = {model.rff_sigma:.3f}")
    log.info(f"[{category}] PCA kept {model.n_components} / {model.dim} components (tau = {args.tau})")
    if model.n_components > 0.85 * model.dim:
        log.warning(f"[{category}] PCA keeps almost every dimension, so residuals may be "
                    f"close to zero. Consider a lower --tau.")

    # 7-8. score the test set
    test_items = evenly_spaced(list_test_set(cat_dir), args.limit)
    maps, masks, img_scores, types, rel_paths = [], [], [], [], []
    test_seconds = 0.0
    for img_path, dtype, mask_path in tqdm(test_items, desc=category, leave=False):
        img = load_rgb(img_path, size)
        t = time.perf_counter()
        feats, _ = extractor(img)
        grid = model.score(feats).reshape(extractor.grid, extractor.grid).astype(np.float32)
        amap = cv2.resize(grid, (size, size), interpolation=cv2.INTER_LINEAR)
        amap = gaussian_filter(amap, sigma=args.sigma)
        img_scores.append(top_fraction_mean(amap, 0.01))
        test_seconds += time.perf_counter() - t

        maps.append(amap)
        masks.append(load_mask(mask_path, size))
        types.append(dtype)
        rel_paths.append(f"{dtype}/{img_path.name}")

    maps = np.stack(maps)
    masks = np.stack(masks)
    img_scores = np.array(img_scores)
    types = np.array(types)
    is_defect = (types != "good").astype(int)

    # 9. metrics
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
        "constant_dims_dropped": int(X.shape[1] - model.keep.sum()),
        "variance_share_per_family": fam_share,
        "train_patches": int(X.shape[0]),
        "train_images": [p.name for p in shots],
        "rotations": n_rot,
        "rff_sigma": model.rff_sigma if args.kernel == "rff" else None,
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

    # anomaly maps for make_figures.py
    np.savez_compressed(out_dir / "maps.npz", maps=maps, scores=img_scores,
                        types=types, paths=np.array(rel_paths),
                        category=category, data_root=str(Path(args.data_root).resolve()),
                        img_size=size)

    log.info(f"[{category}] image AUROC {100 * metrics['image_auroc']:.1f} | "
             f"pixel AUROC {100 * metrics['pixel_auroc']:.1f} | "
             f"mean score good {metrics['mean_score_good']} vs defect {metrics['mean_score_defect']}")
    log.info(f"[{category}] per defect type: "
             + ", ".join(f"{t} {100 * a:.1f}" for t, a in per_type.items()))
    log.info(f"[{category}] fit {fit_seconds:.1f} s, "
             f"{metrics['seconds_per_test_image']:.2f} s per test image")
    return metrics


def write_summary(run_dir):
    """Collect every category's metrics.json in this run into summary.csv."""
    rows = []
    for mpath in sorted(run_dir.glob("*/metrics.json")):
        with open(mpath) as f:
            m = json.load(f)
        rows.append([m["category"], 100 * m["image_auroc"], 100 * m["pixel_auroc"],
                     m["pca_components"], m["model_dim"], m["seconds_per_test_image"]])
    if not rows:
        return
    with open(run_dir / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "image_auroc", "pixel_auroc", "pca_components", "dim", "sec_per_image"])
        for r in rows:
            writer.writerow([r[0], f"{r[1]:.1f}", f"{r[2]:.1f}", r[3], r[4], f"{r[5]:.3f}"])
        if len(rows) > 1:
            writer.writerow(["mean", f"{np.nanmean([r[1] for r in rows]):.1f}",
                             f"{np.nanmean([r[2] for r in rows]):.1f}", "", "", ""])
    log.info(f"summary written to {run_dir / 'summary.csv'}")


def run_name(args):
    model = "pca" if args.kernel == "none" else f"rffpca-D{args.rff_dim}"
    name = f"{model}_{'-'.join(args.features)}_tau{args.tau}_k{args.k_shot}_rot{args.n_rot}_seed{args.seed}"
    if args.limit:
        name += f"_limit{args.limit}"
    if args.tag:
        name += f"_{args.tag}"
    return name


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--categories", nargs="+", required=True,
                   help="e.g. bottle tile screw, or 'all' for every category in --data_root")
    p.add_argument("--data_root", default="datasets/mvtec-ad")
    p.add_argument("--outdir", default="extension_results")
    p.add_argument("--features", default="gabor,lbp,color",
                   help="comma-separated subset of gabor,lbp,color")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--window", type=int, default=16)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--k_shot", type=int, default=1)
    p.add_argument("--n_rot", type=int, default=8, help="rotations of each normal image")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tau", type=float, default=0.99, help="fraction of variance PCA keeps")
    p.add_argument("--sigma", type=float, default=4.0, help="Gaussian smoothing of the map")
    p.add_argument("--kernel", choices=["none", "rff"], default="none",
                   help="'rff' = random Fourier features before PCA (approximate kernel PCA)")
    p.add_argument("--rff_dim", type=int, default=1024)
    p.add_argument("--rff_sigma", type=float, default=None, help="default: median heuristic")
    p.add_argument("--limit", type=int, default=None, help="use only N test images (debugging)")
    p.add_argument("--tag", default="", help="extra text appended to the run folder name")
    args = p.parse_args()

    args.features = [f.strip() for f in args.features.split(",") if f.strip()]
    unknown = set(args.features) - set(FAMILIES)
    if unknown:
        p.error(f"unknown feature families: {unknown}")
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
    for category in args.categories:
        run_category(args, category, run_dir)
        write_summary(run_dir)


if __name__ == "__main__":
    main()
