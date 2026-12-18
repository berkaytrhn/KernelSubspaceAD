"""Handcrafted patch features and their normalisation.

Families (docs/theoretical_background.md, section 4):
    gabor  4 wavelengths x 6 directions, magnitude; window mean + std     48
    lbp    uniform LBP (P=8, R=1), histogram of the 10 codes in the window 10
    color  Lab; window mean + std per channel                               6
    hog    8 px cells, 2 x 2 blocks, 9 directions, L2-normalised blocks    36
Windows of 16 x 16 px every 8 px give 31 x 31 = 961 patches per 256 px image. HOG blocks
fall on exactly the same grid (block i covers pixels 8i .. 8i + 15).
"""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from . import config as C


class HandcraftedExtractor:
    """rgb uint8 (256, 256, 3) -> (961, 100) float64 features; .family names each column."""

    def __init__(self, families=C.FAMILIES, img_size=C.IMG_SIZE, window=C.WINDOW, stride=C.STRIDE,
                 wavelengths=(4, 8, 12, 16), n_orient=6):
        self.families = tuple(families)
        self.window = window
        # cv2.blur with an even window w averages pixels [c - w/2, c + w/2 - 1],
        # so centres 8, 16, ..., 248 tile the image.
        self.centres = np.arange(window // 2, img_size - window // 2 + 1, stride)
        self.grid = len(self.centres)
        self.img_size = img_size
        self.gabor_bank = self._gabor_bank(wavelengths, n_orient)
        self.family = None

    @staticmethod
    def _gabor_bank(wavelengths, n_orient):
        bank = []
        for lam in wavelengths:
            sigma = 0.56 * lam
            ksize = int(2 * np.ceil(3 * sigma) + 1)
            for i in range(n_orient):
                theta = np.pi * i / n_orient
                even = cv2.getGaborKernel((ksize, ksize), sigma, theta, lam, 0.5, 0, ktype=cv2.CV_32F)
                odd = cv2.getGaborKernel((ksize, ksize), sigma, theta, lam, 0.5, np.pi / 2, ktype=cv2.CV_32F)
                bank.append((even - even.mean(), odd - odd.mean()))  # ignore flat brightness
        return bank

    def _window_mean(self, maps):
        idx = np.ix_(self.centres, self.centres)
        out = np.empty((self.grid, self.grid, maps.shape[-1]), dtype=np.float64)
        for ch in range(maps.shape[-1]):
            blurred = cv2.blur(maps[..., ch], (self.window, self.window), borderType=cv2.BORDER_REFLECT_101)
            out[..., ch] = blurred[idx]
        return out

    def _window_mean_std(self, maps):
        mean = self._window_mean(maps)
        mean_sq = self._window_mean(maps ** 2)
        return np.concatenate([mean, np.sqrt(np.clip(mean_sq - mean ** 2, 0.0, None))], axis=-1)

    def __call__(self, rgb):
        gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blocks, fams = [], []
        if "gabor" in self.families:
            gray = gray_u8.astype(np.float32) / 255.0
            mags = [np.hypot(cv2.filter2D(gray, -1, e), cv2.filter2D(gray, -1, o)) for e, o in self.gabor_bank]
            f = self._window_mean_std(np.stack(mags, axis=-1).astype(np.float64))
            blocks.append(f)
            fams += ["gabor"] * f.shape[-1]
        if "lbp" in self.families:
            codes = local_binary_pattern(gray_u8, P=8, R=1, method="uniform").astype(np.int64)
            f = self._window_mean((codes[..., None] == np.arange(10)).astype(np.float64))
            blocks.append(f)
            fams += ["lbp"] * f.shape[-1]
        if "color" in self.families:
            # uint8 Lab on purpose: grey images give exactly constant a/b, dropped later
            f = self._window_mean_std(cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab).astype(np.float64))
            blocks.append(f)
            fams += ["color"] * f.shape[-1]
        if "hog" in self.families:
            h = hog(gray_u8, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                    block_norm="L2", feature_vector=False)  # (31, 31, 2, 2, 9)
            if h.shape[:2] != (self.grid, self.grid):
                raise ValueError(f"HOG grid {h.shape[:2]} does not match the patch grid {self.grid}")
            blocks.append(h.reshape(self.grid, self.grid, -1).astype(np.float64))
            fams += ["hog"] * 36
        feats = np.concatenate(blocks, axis=-1)
        self.family = np.array(fams)
        return feats.reshape(-1, feats.shape[-1])


class Normalizer:
    """Fitted on normal training patches only; test patches never influence it.

    modes:
        balanced  z-score, drop constant dimensions, then divide each family by
                  sqrt(its number of kept dimensions), so every family has total variance 1
        zscore    z-score and drop constant dimensions (the "plain" ablation)
        center    subtract the mean only (DINOv2, as in SubspaceAD)
    families: optional subset of columns (ablations "each family alone", "without HOG").
    """

    def __init__(self, mode="balanced", families=None):
        if mode not in ("balanced", "zscore", "center"):
            raise ValueError(mode)
        self.mode = mode
        self.families = None if families is None else tuple(families)

    def fit(self, X, family=None):
        cols = np.ones(X.shape[1], dtype=bool)
        if self.families is not None:
            cols = np.isin(family, self.families)
        sd = X.std(axis=0)
        self.keep = cols & (sd > C.CONST_STD)
        self.mu = X[:, self.keep].mean(axis=0)
        scale = sd[self.keep] if self.mode in ("balanced", "zscore") else np.ones(int(self.keep.sum()))
        self.info = {"dim_raw": int(cols.sum()), "dim_kept": int(self.keep.sum()),
                     "dropped_constant": int((cols & ~self.keep).sum())}
        if family is not None:
            kept_fam = np.asarray(family)[self.keep]
            names = list(dict.fromkeys(kept_fam))
            self.info["kept_per_family"] = {f: int((kept_fam == f).sum()) for f in names}
            if self.mode == "balanced":
                weight = np.array([np.sqrt((kept_fam == f).sum()) for f in kept_fam])
                scale = scale * weight
        self.scale = scale
        return self

    def transform(self, X):
        return (X[:, self.keep] - self.mu) / self.scale
