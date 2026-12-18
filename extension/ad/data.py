"""Datasets, shot choice, rotations and masks.

Both datasets are read through the same small interface, so `--dataset` is the only switch:
    mvtec  <root>/<category>/train/good/*.png, test/<type>/*.png,
           ground_truth/<type>/<stem>_mask.png
    visa   the 1cls layout written by tools/prepare_visa.py:
           <root>/<category>/train/good/*.JPG, test/good|bad/*.JPG, ground_truth/bad/<stem>.png
"""

import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config as C

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp")


def stable_seed(*parts):
    """A seed that is the same on every machine and Python version (no hash randomisation)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


def _images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXT) if Path(folder).is_dir() else []


@dataclass(frozen=True)
class TestItem:
    path: Path
    dtype: str            # "good" or the defect type
    mask: Path | None     # None for good images

    @property
    def rel(self):
        return f"{self.dtype}/{self.path.name}"


class Dataset:
    name = "base"
    default_root = None

    def __init__(self, root=None):
        self.root = Path(root or self.default_root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"dataset folder not found: {self.root}")

    def categories(self):
        return sorted(p.name for p in self.root.iterdir() if (p / "train" / "good").is_dir())

    def train_paths(self, category):
        paths = _images(self.root / category / "train" / "good")
        if not paths:
            raise FileNotFoundError(f"no training images in {self.root / category / 'train' / 'good'}")
        return paths

    def test_items(self, category):
        raise NotImplementedError


class MVTec(Dataset):
    name = "mvtec"
    default_root = "datasets/mvtec-ad"

    def test_items(self, category):
        cat = self.root / category
        items = []
        for type_dir in sorted(p for p in (cat / "test").iterdir() if p.is_dir()):
            for img in _images(type_dir):
                mask = None if type_dir.name == "good" else cat / "ground_truth" / type_dir.name / f"{img.stem}_mask.png"
                items.append(TestItem(img, type_dir.name, mask))
        return items


class VisA(Dataset):
    name = "visa"
    default_root = "datasets/VisA_pytorch/1cls"

    def test_items(self, category):
        cat = self.root / category
        items = [TestItem(p, "good", None) for p in _images(cat / "test" / "good")]
        items += [TestItem(p, "bad", cat / "ground_truth" / "bad" / f"{p.stem}.png")
                  for p in _images(cat / "test" / "bad")]
        return items


DATASETS = {"mvtec": MVTec, "visa": VisA}
TEXTURES = {"mvtec": {"carpet", "grid", "leather", "tile", "wood"}, "visa": set()}


def get_dataset(name, root=None):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return DATASETS[name](root)


def load_rgb(path, size):
    """RGB uint8 at size x size. Grayscale files come back as 3 identical channels."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def load_mask(path, size):
    """Binary mask at size x size, all zeros for good images."""
    if path is None:
        return np.zeros((size, size), dtype=np.uint8)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8)


def choose_shots(train_paths, seed, draw=C.DRAW, legacy_k=None):
    """Normal images for one seed.

    Protocol: draw `draw` images with the seed; 1, 2 and 4 shots use the first 1, 2, 4 of
    them, so a larger shot set always contains the smaller one (as in SubspaceAD's code).
    legacy_k: the old extension scripts' choice (sorted draw of k), only for reproduction.
    """
    rng = np.random.default_rng(seed)
    if legacy_k is not None:
        return [train_paths[i] for i in sorted(rng.choice(len(train_paths), size=legacy_k, replace=False))]
    return [train_paths[i] for i in rng.choice(len(train_paths), size=min(draw, len(train_paths)), replace=False)]


def view_angles(category, seed, shot_index, mode="random", n_rot=C.N_ROT):
    """Angles of the views of one normal image. View 0 is always the unrotated image.

    random: SubspaceAD's protocol, the original plus n_rot angles drawn uniformly in [0, 345].
    even:   the old extension scripts (n_rot angles 360 * i / n_rot, including 0), for reproduction.
    none:   only the original (transistor).
    """
    if mode == "none" or category in C.NO_ROTATE:
        return np.zeros(1)
    if mode == "even":
        return 360.0 * np.arange(n_rot) / n_rot
    rng = np.random.default_rng(stable_seed("angles", category, seed, shot_index))
    return np.concatenate([[0.0], rng.uniform(*C.ROT_RANGE, size=n_rot)])


def rotate(img, angle, border=C.BORDER):
    if angle == 0:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
    mode = cv2.BORDER_REFLECT_101 if border == "reflect" else cv2.BORDER_CONSTANT
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=mode, borderValue=0)


def holdout_views(angles, n_hold=C.HOLDOUT_VIEWS):
    """Indices of the views held out for choosing M and q: n_hold neighbouring angles.

    Neighbours, not random views, so a held-out view has no near-copy 12 degrees away in the
    fitting part. The block is centred on the median angle, so the unrotated view (angle 0)
    is never held out.
    """
    order = np.argsort(angles, kind="stable")
    start = (len(angles) - n_hold) // 2
    return np.sort(order[start:start + n_hold])


def holdout_rows_mask(grid, n_rows=C.HOLDOUT_ROWS):
    """Patch mask for categories without rotations: a band of n_rows patch rows in the middle."""
    rows = np.zeros((grid, grid), dtype=bool)
    start = (grid - n_rows) // 2
    rows[start:start + n_rows] = True
    return rows.ravel()


def evenly_spaced(items, n):
    """n items spread over the list (debugging and smoke tests cover several defect types)."""
    if n is None or n >= len(items):
        return items
    idx = np.unique(np.linspace(0, len(items) - 1, n).round().astype(int))
    return [items[i] for i in idx]
