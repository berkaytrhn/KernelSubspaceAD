"""Models of "normal" with one interface: fit(X, ctx) on normal patches, score(X) -> anomaly score.

    B1  PCA, tau = 0.99, squared residual (SubspaceAD's model)
    B2  random Fourier features (1,024, median-heuristic width) + PCA, residual
    L1  k-means + one PCA per cluster, smallest residual over clusters (LocalSubspaceAD)
        L1a: K = min(128, N / 20); L1b: K = the M chosen for L2
    C1  kNN: distance to the nearest normal patch
    C2  one-class SVM (SGDOneClassSVM, nu = 0.05) on B2's random features
L2 and L2 (M = 1) live in mppca.py. Higher score = more anomalous for every model.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial.distance import pdist
from sklearn.linear_model import SGDOneClassSVM

from . import config as C
from .linalg import as_tensor, chunks, fit_pca, residual


@dataclass
class FitContext:
    device: str = "cpu"
    seed: int = 0                     # derived per job (data.stable_seed)
    rff_seed: int = 0                 # shared by B2 and C2 of the same row
    log: callable = field(default=lambda *a, **k: None)  # log(event, **fields) -> job log


class Model:
    name = "base"

    def __init__(self):
        self.info = {}
        self.invalid = None   # reason string if the scores carry no information


class B1(Model):
    name = "B1"

    def __init__(self, tau=C.TAU):
        super().__init__()
        self.tau = tau

    def fit(self, X, ctx):
        self.device = ctx.device
        self.pca = fit_pca(X, ctx.device, tau=self.tau)
        self.info = {"pca_q": self.pca.q, "model_dim": self.pca.dim}
        if self.pca.keeps_everything:
            self.invalid = f"PCA keeps all {self.pca.dim} dimensions, so every residual is 0"
        return self

    def score(self, X):
        return residual(X, self.pca.mu, self.pca.U, self.device).cpu().numpy()


class RFF:
    """z(x) = sqrt(2/D) cos(W^T x + b), W ~ N(0, 1/sigma^2), b ~ U(0, 2 pi): z(x).z(y) ~ exp(-|x-y|^2 / 2 sigma^2)."""

    def __init__(self, dim=C.RFF_DIM):
        self.dim = dim

    def fit(self, X, seed, device):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=min(C.RFF_SIGMA_SAMPLE, len(X)), replace=False)
        self.sigma = float(np.median(pdist(np.asarray(X)[idx])))
        self.W = torch.as_tensor(rng.normal(0.0, 1.0 / self.sigma, size=(X.shape[1], self.dim)),
                                 dtype=torch.float64, device=device)
        self.b = torch.as_tensor(rng.uniform(0.0, 2 * np.pi, size=self.dim), dtype=torch.float64, device=device)
        self.device = device
        return self

    def transform(self, X):
        out = torch.empty(X.shape[0], self.dim, dtype=torch.float64, device=self.device)
        for s in chunks(X.shape[0], 16384):
            out[s] = np.sqrt(2.0 / self.dim) * torch.cos(as_tensor(X[s], self.device) @ self.W + self.b)
        return out


class B2(Model):
    name = "B2"

    def __init__(self, tau=C.TAU, dim=C.RFF_DIM):
        super().__init__()
        self.tau, self.dim = tau, dim

    def fit(self, X, ctx):
        self.device = ctx.device
        self.rff = RFF(self.dim).fit(X, ctx.rff_seed, ctx.device)
        self.pca = fit_pca(self.rff.transform(X), ctx.device, tau=self.tau)
        self.info = {"rff_sigma": self.rff.sigma, "pca_q": self.pca.q, "model_dim": self.dim}
        if self.pca.keeps_everything:
            self.invalid = f"PCA keeps all {self.dim} random features"
        return self

    def score(self, X):
        out = np.empty(X.shape[0])
        for s in chunks(X.shape[0], 16384):
            out[s] = residual(self.rff.transform(X[s]), self.pca.mu, self.pca.U, self.device).cpu().numpy()
        return out


def _sqdist(X, Cn, c2):
    x2 = (X * X).sum(1, keepdim=True)
    return torch.clamp(x2 - 2 * X @ Cn.T + c2[None], min=0)


def kmeans(X, K, seed, device, n_init=C.KMEANS_STARTS, max_iter=C.KMEANS_MAX_ITER, tol=1e-4):
    """Lloyd's k-means with k-means++ starts, best inertia of n_init starts (like sklearn).
    Returns (centres, labels, info)."""
    X = as_tensor(X, device)
    N = X.shape[0]
    K = int(min(K, N))
    tol_abs = tol * float(X.var(0).mean())
    gen = torch.Generator().manual_seed(int(seed))
    best = None
    for start in range(n_init):
        # k-means++ initialisation
        idx = [int(torch.randint(N, (1,), generator=gen))]
        mind = ((X - X[idx[0]]) ** 2).sum(1)
        for _ in range(1, K):
            p = (mind / mind.sum()).cpu() if mind.sum() > 0 else torch.full((N,), 1.0 / N)
            j = int(torch.multinomial(p, 1, generator=gen))
            idx.append(j)
            mind = torch.minimum(mind, ((X - X[j]) ** 2).sum(1))
        cent = X[idx].clone()
        for it in range(1, max_iter + 1):
            labels, mind = _assign(X, cent)
            counts = torch.bincount(labels, minlength=K)
            new = torch.zeros_like(cent).index_add_(0, labels, X) / counts.clamp(min=1)[:, None]
            empty = torch.nonzero(counts == 0).flatten()
            if len(empty):  # re-seed empty clusters with the worst-explained points
                far = torch.argsort(mind, descending=True)[:len(empty)]
                new[empty] = X[far]
            shift = float(((new - cent) ** 2).sum())
            cent = new
            if shift <= tol_abs:
                break
        labels, mind = _assign(X, cent)
        inertia = float(mind.sum())
        if best is None or inertia < best[2]:
            best = (cent, labels, inertia, it, start)
    cent, labels, inertia, iters, start = best
    return cent, labels, {"inertia": inertia, "iterations": iters, "best_start": start, "K": K}


def _assign(X, cent):
    c2 = (cent * cent).sum(1)
    labels = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
    mind = torch.empty(X.shape[0], dtype=X.dtype, device=X.device)
    for s in chunks(X.shape[0], 16384):
        d = _sqdist(X[s], cent, c2)
        mind[s], labels[s] = d.min(1)
    return labels, mind


class L1(Model):
    """k-means, then one PCA (tau) per cluster; score = smallest residual over all clusters."""

    def __init__(self, K=None, tau=C.TAU, name="L1a"):
        super().__init__()
        self.K, self.tau, self.name = K, tau, name

    def fit(self, X, ctx):
        self.device = ctx.device
        N = X.shape[0]
        K = self.K if self.K is not None else max(1, min(C.L1A_MAX_K, N // C.L1A_MIN_PER_CLUSTER))
        Xt = as_tensor(X, ctx.device)
        if K == 1:
            labels = torch.zeros(N, dtype=torch.long, device=ctx.device)
            km = {"K": 1, "iterations": 0}
        else:
            _, labels, km = kmeans(Xt, K, ctx.seed, ctx.device)
        self.parts = []
        qs, sizes, full = [], [], 0
        for k in range(km["K"]):
            Xk = Xt[labels == k]
            sizes.append(int(len(Xk)))
            if len(Xk) == 0:
                continue
            if len(Xk) == 1:
                self.parts.append((Xk[0], torch.zeros(X.shape[1], 0, dtype=torch.float64, device=ctx.device)))
                qs.append(0)
                continue
            p = fit_pca(Xk, ctx.device, tau=self.tau)
            full += int(p.keeps_everything)
            self.parts.append((p.mu, p.U))
            qs.append(p.q)
        self.info = {"K": km["K"], "kmeans_iterations": km["iterations"],
                     "cluster_size_min": min(sizes), "cluster_size_median": float(np.median(sizes)),
                     "cluster_size_max": max(sizes), "local_q_min": min(qs), "local_q_median": float(np.median(qs)),
                     "local_q_max": max(qs), "clusters_keeping_all_dims": full}
        ctx.log("l1_fit", **self.info)
        if full == len(self.parts):
            self.invalid = "every local PCA keeps all dimensions"
        return self

    def score(self, X):
        best = None
        for mu, U in self.parts:
            r = residual(X, mu, U, self.device)
            best = r if best is None else torch.minimum(best, r)
        return best.cpu().numpy()


class C1(Model):
    """Distance to the nearest normal patch (float32 matrix products, TF32 off)."""
    name = "C1"

    def fit(self, X, ctx):
        self.device = ctx.device
        self.bank = as_tensor(X, ctx.device, torch.float32)
        self.b2 = (self.bank * self.bank).sum(1)
        self.info = {"bank_size": int(len(self.bank))}
        return self

    def score(self, X):
        out = np.empty(X.shape[0])
        for s in chunks(X.shape[0], 4096):
            x = as_tensor(X[s], self.device, torch.float32)
            x2 = (x * x).sum(1, keepdim=True)
            best = torch.full((x.shape[0],), float("inf"), device=self.device)
            for b in chunks(self.bank.shape[0], 32768):
                d = torch.clamp(x2 - 2 * x @ self.bank[b].T + self.b2[b][None], min=0)
                best = torch.minimum(best, d.min(1).values)
            out[s] = torch.sqrt(best).double().cpu().numpy()
        return out


class C2(Model):
    """One-class SVM on B2's random features: score = rho - w.z(x), positive = outside."""
    name = "C2"

    def __init__(self, nu=C.OCSVM_NU, dim=C.RFF_DIM):
        super().__init__()
        self.nu, self.dim = nu, dim

    def fit(self, X, ctx):
        self.rff = RFF(self.dim).fit(X, ctx.rff_seed, ctx.device)
        Z = self.rff.transform(X).cpu().numpy()
        self.svm = SGDOneClassSVM(nu=self.nu, random_state=ctx.seed % (2 ** 31)).fit(Z)
        self.info = {"rff_sigma": self.rff.sigma, "ocsvm_iterations": int(self.svm.n_iter_),
                     "ocsvm_offset": float(np.ravel(self.svm.offset_)[0])}
        return self

    def score(self, X):
        out = np.empty(X.shape[0])
        for s in chunks(X.shape[0], 16384):
            out[s] = -self.svm.decision_function(self.rff.transform(X[s]).cpu().numpy())
        return out
