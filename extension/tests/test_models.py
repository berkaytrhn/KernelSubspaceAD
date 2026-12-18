"""The four checks the roadmap requires before any run (Phase 3), plus model sanity checks.

1. L2 with M = 1 and B1's q, scored by the residual only, equals B1.
2. The likelihood never goes down during EM.
3. L2 recovers M on synthetic data made from 3 known subspaces.
4. L1 with K = 1 equals B1.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ad.models import B1, B2, C1, C2, L1, FitContext, kmeans  # noqa: E402
from ad.mppca import L2, MPPCA, select_and_fit  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def low_rank_data(n=3000, D=30, rank=5, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.standard_normal((D, rank)))[0]
    z = rng.standard_normal((n, rank)) * np.linspace(3, 1, rank)
    return z @ basis.T + noise * rng.standard_normal((n, D)) + rng.standard_normal(D)


def three_subspaces(n_per=1500, D=20, q=3, noise=0.05, seed=0):
    """Three 3-dimensional subspaces with well separated centres; labels returned too."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k in range(3):
        basis = np.linalg.qr(rng.standard_normal((D, q)))[0]
        centre = 8.0 * rng.standard_normal(D)
        X.append(centre + rng.standard_normal((n_per, q)) @ basis.T + noise * rng.standard_normal((n_per, D)))
        y.append(np.full(n_per, k))
    return np.concatenate(X), np.concatenate(y)


def test_1_l2_m1_residual_equals_b1():
    X = low_rank_data()
    Xt = low_rank_data(n=500, seed=1)
    b1 = B1(tau=0.99).fit(X, FitContext(DEV))
    m = MPPCA(1, b1.pca.q, DEV).fit(X)
    r_l2 = m.residual(Xt).cpu().numpy()
    r_b1 = b1.score(Xt)
    assert np.allclose(r_l2, r_b1, rtol=1e-6, atol=1e-10), np.abs(r_l2 - r_b1).max()


def test_2_em_likelihood_never_decreases():
    X, _ = three_subspaces()
    for M, q in [(2, 3), (3, 3), (4, 2), (6, 5)]:
        m = MPPCA(M, q, DEV, seed=3).fit(X)
        for s in m.starts:
            assert not s["ll_drops"], (M, q, s["ll_drops"])
            tr = np.array(s["ll_trace"])
            restart_steps = {r["step"] for r in s["restarts"]}
            for i in range(1, len(tr)):
                if i not in restart_steps:
                    assert tr[i] >= tr[i - 1] - 1e-9 * abs(tr[i - 1]), (M, q, i, tr[i - 1], tr[i])


def test_3_l2_recovers_three_subspaces():
    X, y = three_subspaces()
    rng = np.random.default_rng(0)
    held = rng.random(len(X)) < 0.2
    _, rec = select_and_fit(X, X[~held], X[held], DEV, seed=0, M_grid=(1, 2, 3, 4, 5, 6), q_grid=(1, 2, 3, 5))
    assert rec["M"] == 3, [(c["M"], c["q"], round(c["heldout_ll"], 3)) for c in rec["grid"]]
    assert rec["q"] == 3, rec["q"]


def test_4_l1_k1_equals_b1():
    X = low_rank_data()
    Xt = low_rank_data(n=500, seed=2)
    b1 = B1().fit(X, FitContext(DEV)).score(Xt)
    l1 = L1(K=1).fit(X, FitContext(DEV)).score(Xt)
    assert np.allclose(b1, l1, rtol=1e-9, atol=1e-12)


def test_l2_wrapper_runs_and_scores_outliers_higher():
    X, _ = three_subspaces(n_per=600)
    split = np.random.default_rng(1).random(len(X)) < 0.2
    m = L2(M_grid=(1, 3), q_grid=(2, 3)).fit(X, FitContext(DEV, seed=5), split)
    normal = m.score(X[:50])
    outlier = m.score(X[:50] + 3.0)
    assert np.median(outlier) > np.median(normal)
    assert m.info["M"] == 3


def test_b1_invalid_when_every_dimension_is_kept():
    X = low_rank_data(noise=1.0)
    m = B1(tau=1.0).fit(X, FitContext(DEV))
    assert m.invalid is not None


def test_kmeans_finds_separated_clusters():
    X, y = three_subspaces(n_per=300)
    _, labels, info = kmeans(X, 3, seed=0, device=DEV)
    labels = labels.cpu().numpy()
    # each true group maps to one cluster
    for k in range(3):
        assert len(np.unique(labels[y == k])) == 1


def test_all_models_rank_outliers_above_normal():
    X = low_rank_data(n=2000)
    normal = low_rank_data(n=200, seed=4)
    outlier = normal + np.random.default_rng(5).standard_normal(normal.shape) * 2.0
    ctx = FitContext(DEV, seed=1, rff_seed=2)
    for model in (B1(), B2(), L1(), C1(), C2()):
        model.fit(X, ctx)
        assert np.median(model.score(outlier)) > np.median(model.score(normal)), model.name
