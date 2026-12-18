"""PCA and residual helpers shared by B1, B2, L1, L2 and the DINOv2 references.

Everything is float64 (like SubspaceAD's PCAModel) and works in chunks, so the same code
handles 961 handcrafted patches or 285,000 DINOv2-giant tokens of 1,536 dimensions.
"""

from dataclasses import dataclass

import numpy as np
import torch

CHUNK = 65536


def as_tensor(X, device, dtype=torch.float64):
    if isinstance(X, torch.Tensor):
        return X.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(X), device=device, dtype=dtype)


def chunks(n, size=CHUNK):
    for i in range(0, n, size):
        yield slice(i, min(i + size, n))


def mean(X, device):
    total = torch.zeros(X.shape[1], dtype=torch.float64, device=device)
    for s in chunks(X.shape[0]):
        total += as_tensor(X[s], device).sum(0)
    return total / X.shape[0]


def covariance(X, mu, device):
    """Biased covariance (divide by N). Only eigenvectors and variance ratios are used."""
    D = X.shape[1]
    cov = torch.zeros(D, D, dtype=torch.float64, device=device)
    for s in chunks(X.shape[0]):
        xc = as_tensor(X[s], device) - mu
        cov += xc.T @ xc
    return cov / X.shape[0]


def n_components(evals, tau):
    """Smallest q whose leading eigenvalues explain more than tau of the variance
    (the same rule as sklearn's PCA(n_components=tau))."""
    ev = torch.clamp(evals, min=0)
    ratio = torch.cumsum(ev, 0) / ev.sum()
    q = int(torch.searchsorted(ratio, torch.tensor([tau], dtype=ratio.dtype, device=ratio.device), right=True)) + 1
    return min(q, len(evals))


@dataclass
class PCAFit:
    mu: torch.Tensor      # (D,)
    U: torch.Tensor       # (D, q) leading eigenvectors
    evals: torch.Tensor   # (D,) all eigenvalues, descending
    q: int
    dim: int

    @property
    def keeps_everything(self):
        return self.q >= self.dim


def fit_pca(X, device, tau=None, q=None):
    mu = mean(X, device)
    evals, evecs = torch.linalg.eigh(covariance(X, mu, device))
    evals, evecs = evals.flip(0), evecs.flip(1)
    if q is None:
        q = n_components(evals, tau)
    return PCAFit(mu=mu, U=evecs[:, :q].contiguous(), evals=evals, q=q, dim=X.shape[1])


def residual(X, mu, U, device):
    """Squared distance of each row to the affine subspace mu + span(U); explicit, not
    |x|^2 - |p|^2, so tiny residuals keep their precision."""
    out = torch.empty(X.shape[0], dtype=torch.float64, device=device)
    for s in chunks(X.shape[0]):
        xc = as_tensor(X[s], device) - mu
        r = xc - (xc @ U) @ U.T
        out[s] = (r * r).sum(1)
    return out
