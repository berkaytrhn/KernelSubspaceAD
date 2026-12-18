"""L2: mixture of probabilistic PCA (Tipping and Bishop 1999), trained with EM, in float64.

    p(x) = sum_m pi_m N(x | mu_m, W_m W_m^T + sigma_m^2 I),   score = -log p(x)

E-step in the log domain. M-step: responsibility-weighted mean and covariance per component,
eigendecomposition; the top q directions and eigenvalues give W, the mean of the remaining
eigenvalues gives sigma^2 (floored). Start from k-means (3 starts, best likelihood kept). Stop
when the mean log-likelihood per patch changes by < 1e-4, or after 200 steps. A component that
loses (almost) all its patches is restarted at the worst-explained patch; that step is excluded
from the "likelihood never decreases" check.

M and q are chosen by the likelihood of held-out normal views (neighbouring rotation angles),
on at most 20,000 fitting patches; BIC is computed next to it as a check. The chosen (M, q)
is then refitted on all training patches.
"""

import math
import time

import numpy as np
import torch

from . import config as C
from .linalg import as_tensor, chunks
from .models import Model, kmeans

LOG2PI = math.log(2 * math.pi)


class MPPCA:
    def __init__(self, M, q, device, seed=0, n_starts=C.EM_STARTS, max_steps=C.EM_MAX_STEPS,
                 tol=C.EM_TOL, var_floor=C.EM_VAR_FLOOR):
        self.M, self.q, self.device, self.seed = M, q, device, seed
        self.n_starts = 1 if M == 1 else n_starts  # M = 1 has a closed-form optimum
        self.max_steps, self.tol, self.var_floor = max_steps, tol, var_floor

    # ---- the two EM steps
    def _m_step(self, X, R):
        M, q = R.shape[1], self.q
        N, D = X.shape
        Nk = R.sum(0).clamp(min=1e-300)
        mu = (R.T @ X) / Nk[:, None]
        S = torch.zeros(M, D, D, dtype=torch.float64, device=self.device)
        for s in chunks(N, 32768):
            Xc = X[s][None] - mu[:, None]                      # (M, n, D)
            S += (Xc * R[s].T[:, :, None]).transpose(1, 2) @ Xc
        S /= Nk[:, None, None]
        evals, evecs = torch.linalg.eigh(S.cpu())              # small (M, D, D): CPU is fastest
        evals, evecs = evals.to(self.device).flip(-1), evecs.to(self.device).flip(-1)
        s2 = evals[:, q:].mean(1)
        hits = int((s2 < self.floor).sum())
        s2 = s2.clamp(min=self.floor)
        lam = torch.maximum(evals[:, :q], s2[:, None])
        return dict(logpi=torch.log(Nk / N), mu=mu, U=evecs[:, :, :q].contiguous(), lam=lam, s2=s2), hits

    def _log_joint(self, X, P):
        """(N, M): log pi_m + log N(x_n | component m)."""
        N, D = X.shape
        out = torch.empty(N, P["mu"].shape[0], dtype=torch.float64, device=self.device)
        logdet = torch.log(P["lam"]).sum(1) + (D - self.q) * torch.log(P["s2"])
        for s in chunks(N, 16384):
            Xc = X[s][None] - P["mu"][:, None]                 # (M, n, D)
            proj = Xc @ P["U"]                                 # (M, n, q)
            res = Xc - proj @ P["U"].transpose(1, 2)
            maha = (proj * proj / P["lam"][:, None]).sum(-1) + (res * res).sum(-1) / P["s2"][:, None]
            out[s] = (P["logpi"][:, None] - 0.5 * (D * LOG2PI + logdet[:, None] + maha)).T
        return out

    def _restart_empty(self, X, R, ll_per_patch):
        """Give a component that has (almost) no patches the worst-explained patches."""
        Nk = R.sum(0)
        empty = torch.nonzero(Nk < 1.0).flatten().tolist()
        if not empty:
            return R, []
        per = max(self.q + 1, X.shape[0] // (10 * R.shape[1]))
        worst = torch.argsort(ll_per_patch)[: per * len(empty)]
        R = R.clone()
        for i, m in enumerate(empty):
            rows = worst[i::len(empty)]
            R[rows] = 0.0
            R[rows, m] = 1.0
        return R, empty

    def _fit_start(self, X, start):
        N = X.shape[0]
        if self.M == 1:
            R = torch.ones(N, 1, dtype=torch.float64, device=self.device)
            km_iter = 0
        else:
            _, labels, km = kmeans(X, self.M, self.seed + 1000 * start, self.device, n_init=1)
            R = torch.nn.functional.one_hot(labels, self.M).double()
            km_iter = km["iterations"]
        P, hits = self._m_step(X, R)
        trace, restarts, floor_hits, drops = [], [], hits, []
        restarted_prev = False
        converged = False
        for step in range(1, self.max_steps + 1):
            lj = self._log_joint(X, P)
            ll = torch.logsumexp(lj, 1)
            cur = float(ll.mean())
            if trace and cur < trace[-1] - 1e-9 * abs(trace[-1]) and not restarted_prev:
                drops.append({"step": step, "before": trace[-1], "after": cur})
            trace.append(cur)
            if len(trace) > 1 and abs(trace[-1] - trace[-2]) < self.tol:
                converged = True
                break
            if self.M == 1 and step >= 2:
                converged = True
                break
            R = torch.exp(lj - ll[:, None])
            R, empty = self._restart_empty(X, R, ll)
            restarted_prev = bool(empty)
            if empty:
                restarts.append({"step": step, "components": empty})
            P, hits = self._m_step(X, R)
            floor_hits += hits
        return P, {"start": start, "steps": len(trace), "converged": converged, "final_ll": trace[-1],
                   "ll_trace": trace, "restarts": restarts, "floor_hits": floor_hits, "ll_drops": drops,
                   "kmeans_iterations": km_iter}

    def fit(self, X):
        X = as_tensor(X, self.device)
        self.floor = self.var_floor * float(X.var(0).mean())
        best, self.starts = None, []
        for start in range(self.n_starts):
            P, rec = self._fit_start(X, start)
            self.starts.append(rec)
            if best is None or rec["final_ll"] > best[1]["final_ll"]:
                best = (P, rec)
        self.params, self.best = best
        self.train_ll = self.best["final_ll"]
        return self

    def log_prob(self, X):
        X = as_tensor(X, self.device)
        out = torch.empty(X.shape[0], dtype=torch.float64, device=self.device)
        for s in chunks(X.shape[0], 65536):
            out[s] = torch.logsumexp(self._log_joint(X[s], self.params), 1)
        return out

    def residual(self, X):
        """Squared residual to the (single) subspace; only meaningful for M = 1 (test 1)."""
        X = as_tensor(X, self.device)
        mu, U = self.params["mu"][0], self.params["U"][0]
        xc = X - mu
        r = xc - (xc @ U) @ U.T
        return (r * r).sum(1)

    def n_params(self, D):
        per = D + D * self.q - self.q * (self.q - 1) / 2 + 1
        return (self.M - 1) + self.M * per


def select_and_fit(X_all, X_fit, X_ho, device, seed, M_grid=C.M_GRID, q_grid=C.Q_GRID, log=None,
                   max_steps=C.EM_MAX_STEPS):
    """Grid over (M, q): fit on X_fit, held-out log-likelihood on X_ho, BIC on X_fit.
    Refit the held-out choice on X_all. Returns (model, record)."""
    log = log or (lambda *a, **k: None)
    D = X_fit.shape[1]
    Xf, Xh = as_tensor(X_fit, device), as_tensor(X_ho, device)
    grid = []
    t_sel = time.perf_counter()
    for M in M_grid:
        for q in q_grid:
            if q >= D:
                continue
            t0 = time.perf_counter()
            m = MPPCA(M, q, device, seed=seed, max_steps=max_steps).fit(Xf)
            ho = float(m.log_prob(Xh).mean())
            bic = -2 * m.train_ll * len(Xf) + m.n_params(D) * math.log(len(Xf))
            cell = {"M": M, "q": q, "heldout_ll": ho, "train_ll": m.train_ll, "bic": bic,
                    "steps": [s["steps"] for s in m.starts], "converged": [s["converged"] for s in m.starts],
                    "floor_hits": sum(s["floor_hits"] for s in m.starts),
                    "restarts": sum(len(s["restarts"]) for s in m.starts),
                    "ll_drops": sum(len(s["ll_drops"]) for s in m.starts),
                    "seconds": time.perf_counter() - t0}
            grid.append(cell)
            log("selection_cell", **cell)
    valid = [c for c in grid if np.isfinite(c["heldout_ll"])]
    if not valid:
        raise RuntimeError("no (M, q) cell gave a finite held-out likelihood")
    choice = max(valid, key=lambda c: c["heldout_ll"])
    choice_bic = min((c for c in grid if np.isfinite(c["bic"])), key=lambda c: c["bic"])
    select_s = time.perf_counter() - t_sel

    t0 = time.perf_counter()
    model = MPPCA(choice["M"], choice["q"], device, seed=seed, max_steps=max_steps).fit(X_all)
    record = {"grid": grid, "M": choice["M"], "q": choice["q"], "M_bic": choice_bic["M"], "q_bic": choice_bic["q"],
              "select_seconds": select_s, "refit_seconds": time.perf_counter() - t0,
              "n_fit": int(len(Xf)), "n_heldout": int(len(Xh)), "n_all": int(X_all.shape[0]),
              "refit": [{k: v for k, v in s.items()} for s in model.starts]}
    log("refit", M=choice["M"], q=choice["q"], starts=record["refit"])
    return model, record


class L2(Model):
    """MPPCA with (M, q) chosen on held-out normal views. M_grid=(1,) gives L2 (M = 1), the
    extra ablation model that changes only the score (-log p instead of the residual)."""

    def __init__(self, M_grid=C.M_GRID, q_grid=C.Q_GRID, name="L2", max_steps=C.EM_MAX_STEPS):
        super().__init__()
        self.M_grid, self.q_grid, self.name, self.max_steps = tuple(M_grid), tuple(q_grid), name, max_steps

    def fit(self, X, ctx, split):
        """split: boolean mask over the rows of X, True = held out for the selection."""
        self.device = ctx.device
        X = np.asarray(X)
        fit_idx = np.flatnonzero(~split)
        if len(fit_idx) > C.SELECT_MAX_PATCHES:
            rng = np.random.default_rng(ctx.seed)
            fit_idx = np.sort(rng.choice(fit_idx, C.SELECT_MAX_PATCHES, replace=False))
        self.model, rec = select_and_fit(X, X[fit_idx], X[split], ctx.device, ctx.seed,
                                         self.M_grid, self.q_grid, log=ctx.log, max_steps=self.max_steps)
        self.record = rec
        self.info = {"M": rec["M"], "q": rec["q"], "M_bic": rec["M_bic"], "q_bic": rec["q_bic"],
                     "em_steps": max(s["steps"] for s in rec["refit"]), "select_s": rec["select_seconds"],
                     "ll_drops": sum(c["ll_drops"] for c in rec["grid"]) + sum(len(s["ll_drops"]) for s in rec["refit"])}
        return self

    def score(self, X):
        return (-self.model.log_prob(X)).cpu().numpy()
