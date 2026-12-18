"""Paired statistics for "is model B really better than model A, or was it luck?" (F6).

Unit of analysis: one category. For every category the difference d = B - A is averaged over
the 5 seeds first, so n = 15 for MVTec. The seeds of one category share the same test images,
so 75 seed-level differences would not be independent and would overstate the evidence.

    win / tie / loss   per category; a tie when |d| is smaller than the std of the 5 per-seed
                       differences of that category (the seed-to-seed noise of this comparison)
    Wilcoxon           signed-rank test on the 15 differences, two-sided, exact p when possible
    bootstrap CI       95% percentile interval of the mean difference, categories resampled
    Holm               correction of the p-values of all comparisons of one table
"""

import numpy as np
from scipy.stats import wilcoxon

N_BOOT = 10000


def paired(rows_a, rows_b, metric):
    """rows_*: {(category, seed): row}. Returns {category: array of per-seed differences}."""
    out = {}
    for key in sorted(set(rows_a) & set(rows_b)):
        a, b = rows_a[key].get(metric), rows_b[key].get(metric)
        if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):
            continue
        out.setdefault(key[0], []).append(b - a)
    return {c: np.asarray(v) for c, v in out.items()}


def win_tie_loss(per_cat):
    w = t = l = 0
    for d in per_cat.values():
        m = d.mean()
        noise = d.std(ddof=1) if len(d) > 1 else 0.0
        if abs(m) < noise:
            t += 1
        elif m > 0:
            w += 1
        else:
            l += 1
    return w, t, l


def wilcoxon_p(d):
    d = np.asarray(d, dtype=float)
    if len(d) < 2 or np.allclose(d, 0):
        return float("nan"), float("nan")
    res = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def bootstrap_ci(d, n_boot=N_BOOT, alpha=0.05, seed=0):
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input; NaN stays NaN)."""
    p = np.asarray(pvalues, dtype=float)
    ok = np.flatnonzero(np.isfinite(p))
    adj = np.full_like(p, np.nan)
    if len(ok) == 0:
        return adj
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def compare(rows_a, rows_b, metric, seed=0):
    per_cat = paired(rows_a, rows_b, metric)
    d = np.array([v.mean() for v in per_cat.values()])
    w, t, l = win_tie_loss(per_cat)
    stat, p = wilcoxon_p(d)
    lo, hi = bootstrap_ci(d, seed=seed)
    return {"n": len(d), "mean_diff": float(d.mean()) if len(d) else float("nan"), "ci_low": lo, "ci_high": hi,
            "wins": w, "ties": t, "losses": l, "wilcoxon_W": stat, "p": p,
            "per_category": {c: float(v.mean()) for c, v in per_cat.items()}}
