"""Checks of the parts around the models: features, metrics, data protocol, plan, results, status."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from ad import config as C  # noqa: E402
from ad import status  # noqa: E402
from ad.data import choose_shots, holdout_rows_mask, holdout_views, rotate, view_angles  # noqa: E402
from ad.features import HandcraftedExtractor, Normalizer  # noqa: E402
from ad.jobs import Job, plan, split_categories  # noqa: E402
from ad.models import RFF  # noqa: E402
from ad.results import append_row, done_ids  # noqa: E402
from ad.scoring import anomaly_map, image_score, invalid_reason, pixel_auroc  # noqa: E402

MVTEC = C.CATEGORIES["mvtec"]


def random_image(seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    return (img // 32 * 32).astype(np.uint8)


# ---------------------------------------------------------------- features
def test_feature_grid_and_dimensions():
    ex = HandcraftedExtractor()
    X = ex(random_image())
    assert X.shape == (961, 100), X.shape
    assert ex.grid == 31
    names, counts = np.unique(ex.family, return_counts=True)
    assert dict(zip(names, counts)) == {"color": 6, "gabor": 48, "hog": 36, "lbp": 10}
    assert np.isfinite(X).all()


def test_balanced_normalisation_gives_each_family_variance_one():
    ex = HandcraftedExtractor()
    X = np.concatenate([ex(random_image(s)) for s in range(3)])
    n = Normalizer("balanced").fit(X, ex.family)
    Z = n.transform(X)
    fam = ex.family[n.keep]
    for f in np.unique(fam):
        total = Z[:, fam == f].var(0).sum()
        assert abs(total - 1.0) < 1e-6, (f, total)


def test_normaliser_drops_constant_dims_and_selects_families():
    X = np.random.default_rng(0).standard_normal((500, 4))
    X[:, 2] = 3.0
    fam = np.array(["a", "a", "b", "c"])
    n = Normalizer("zscore").fit(X, fam)
    assert n.info["dim_kept"] == 3 and n.info["dropped_constant"] == 1
    n = Normalizer("balanced", families=("a",)).fit(X, fam)
    assert n.transform(X).shape == (500, 2)


# ---------------------------------------------------------------- metrics
def test_fast_pixel_auroc_equals_sklearn():
    rng = np.random.default_rng(0)
    masks = (rng.random((6, 32, 32)) < 0.1).astype(np.uint8)
    maps = rng.random((6, 32, 32)).round(2) + masks * 0.3  # ties on purpose
    assert abs(pixel_auroc(masks, maps) - roc_auc_score(masks.ravel(), maps.ravel())) < 1e-12


def test_image_score_is_mean_of_top_one_percent():
    amap = np.arange(256 * 256, dtype=float).reshape(256, 256)
    k = round(0.01 * amap.size)
    assert image_score(amap) == np.sort(amap.ravel())[-k:].mean()


def test_anomaly_map_shape_and_peak():
    s = np.zeros(31 * 31)
    s[15 * 31 + 15] = 1.0
    m = anomaly_map(s, 31)
    assert m.shape == (256, 256)
    r, c = np.unravel_index(m.argmax(), m.shape)
    assert abs(r - 128) <= 8 and abs(c - 128) <= 8


def test_invalid_reason_for_constant_scores():
    maps = np.ones((5, 8, 8))
    assert invalid_reason(np.ones(5), maps) is not None
    assert invalid_reason(np.arange(5.0), np.random.default_rng(0).random((5, 8, 8))) is None


def test_rff_approximates_gaussian_kernel():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 10))
    rff = RFF(dim=8192).fit(X, seed=1, device="cpu")
    Z = rff.transform(X[:50]).numpy()
    d2 = ((X[:50, None] - X[None, :50]) ** 2).sum(-1)
    K = np.exp(-d2 / (2 * rff.sigma ** 2))
    assert np.abs(Z @ Z.T - K).max() < 0.08


# ---------------------------------------------------------------- data protocol
def test_shots_are_nested_and_seeded():
    paths = [Path(f"{i:03d}.png") for i in range(200)]
    a = choose_shots(paths, 42)
    assert len(a) == 4 and a == choose_shots(paths, 42)
    assert a != choose_shots(paths, 43)
    for k in (1, 2, 4):
        assert a[:k] == choose_shots(paths, 42)[:k]


def test_view_angles_protocol():
    a = view_angles("bottle", 42, 0)
    assert len(a) == C.N_ROT + 1 and a[0] == 0
    assert np.all((a >= 0) & (a <= 345))
    assert np.array_equal(a, view_angles("bottle", 42, 0))
    assert not np.array_equal(a, view_angles("bottle", 42, 1))
    assert len(view_angles("transistor", 42, 0)) == 1
    assert np.allclose(view_angles("bottle", 42, 0, mode="even", n_rot=8), np.arange(8) * 45)


def test_holdout_never_takes_the_unrotated_view():
    for seed in range(20):
        a = view_angles("bottle", seed, 0)
        h = holdout_views(a)
        assert len(h) == C.HOLDOUT_VIEWS and 0 not in h
        # neighbours in angle order
        order = list(np.argsort(a, kind="stable"))
        pos = sorted(order.index(i) for i in h)
        assert pos == list(range(pos[0], pos[0] + len(h)))
    m = holdout_rows_mask(31)
    assert m.sum() == C.HOLDOUT_ROWS * 31


def test_reflect_rotation_has_no_black_corners():
    img = np.full((64, 64, 3), 200, dtype=np.uint8)
    assert rotate(img, 45, "reflect").min() > 150
    assert rotate(img, 45, "black").min() == 0


# ---------------------------------------------------------------- plan, results, status
def test_job_counts():
    jobs = plan("mvtec", MVTEC)
    by = {}
    for j in jobs:
        by[j.block] = by.get(j.block, 0) + 1
    assert by == {"main": 1800, "ablation": 450, "reference": 450, "timing": 10}, by
    assert len({j.id for j in jobs}) == len(jobs)


def test_split_categories_is_balanced_and_complete():
    w = {c: 1.0 + i / 10 for i, c in enumerate(MVTEC)}
    groups, load = split_categories(w, 3)
    assert sorted(c for g in groups for c in g) == sorted(MVTEC)
    assert max(load) - min(load) < max(w.values())


def test_resume_skips_finished_and_retries_failed():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "results.csv"
        a = Job("mvtec", "main", "bottle", "B1", "", 1, 42)
        b = Job("mvtec", "main", "bottle", "B2", "", 1, 42)
        c = Job("mvtec", "main", "bottle", "C1", "", 1, 42)
        append_row(f, {"job_id": a.id, "status": "ok"})
        append_row(f, {"job_id": b.id, "status": "failed", "reason": "x"})
        append_row(f, {"job_id": c.id, "status": "failed"})
        append_row(f, {"job_id": c.id, "status": "invalid"})
        assert done_ids([f]) == {a.id, c.id}


def test_status_file_builds_from_results():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "pods" / "pod1" / "mvtec" / "results.csv"
        jobs = plan("mvtec", ["bottle"], blocks=("main",))
        for j in jobs[:10]:
            append_row(f, {"job_id": j.id, "block": j.block, "model": j.model, "status": "ok", "total_s": 10})
        append_row(f, {"job_id": jobs[10].id, "block": "main", "model": jobs[10].model, "status": "failed",
                       "reason": "RuntimeError: test", "log_file": "x.jsonl"})
        text = status.build(d)
        assert "| **Required** | **mvtec** | **all** | **10** | **0** | **1** |" in text, text[:2000]
        assert "Failed jobs" in text and "How to resume" in text
