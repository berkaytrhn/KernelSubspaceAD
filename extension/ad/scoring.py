"""From patch scores to anomaly maps, image scores and metrics (theoretical_background.md, 16-17).

Identical for every model:
    31 x 31 (or 32 / 48 for DINOv2) patch scores -> bilinear to 256 x 256 -> Gaussian blur
    sigma 4 -> image score = mean of the top 1% of the pixels of the smoothed map.
Metrics: image AUROC, image AUPR, pixel AUROC, AUPRO (FPR <= 0.3), image AUROC per defect type.
"""

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter, generate_binary_structure, label as cc_label
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config as C


def anomaly_map(patch_scores, grid, size=C.IMG_SIZE, sigma=C.BLUR_SIGMA):
    g = np.asarray(patch_scores, dtype=np.float32).reshape(grid, grid)
    amap = cv2.resize(g, (size, size), interpolation=cv2.INTER_LINEAR)
    return gaussian_filter(amap, sigma=sigma)


def image_score(amap, frac=C.TOP_FRACTION):
    flat = np.sort(amap.ravel())
    k = max(1, int(round(frac * flat.size)))
    return float(flat[-k:].mean())


def auroc(labels, scores):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def aupr(labels, scores):
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(average_precision_score(labels, scores))


def pixel_auroc(masks, maps, device="cpu"):
    """Exact AUROC over all pixels (Mann-Whitney with average ranks for ties).

    Same value as sklearn's roc_auc_score, but one sort on the GPU instead of ~2 s on the CPU
    per result row.
    """
    y = torch.as_tensor(np.asarray(masks).ravel().astype(bool), device=device)
    s = torch.as_tensor(np.asarray(maps, dtype=np.float64).ravel(), device=device)  # float32 would add ties
    n1 = int(y.sum())
    n0 = y.numel() - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    s_sorted, order = torch.sort(s)
    y_sorted = y[order]
    _, inverse, counts = torch.unique_consecutive(s_sorted, return_inverse=True, return_counts=True)
    ends = torch.cumsum(counts, 0).double()
    avg_rank = (ends - counts.double() + 1 + ends) / 2
    rank_sum = avg_rank[inverse][y_sorted].sum().item()
    return float((rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0))


def compute_aupro(anomaly_maps, gt_masks, fpr_limit=C.AUPRO_FPR_LIMIT, num_thresholds=C.AUPRO_THRESHOLDS,
                  connectivity=8):
    """MVTec AD AUPRO (Bergmann et al.). Copied from SubspaceAD's main.py (compute_aupro), unchanged
    apart from formatting, so our numbers use the same definition as the original code."""
    preds = np.stack([np.asarray(p, dtype=np.float32) for p in anomaly_maps])
    gts = np.stack([np.asarray(g, dtype=np.uint8) for g in gt_masks])
    assert preds.shape == gts.shape, f"shape mismatch: {preds.shape} vs {gts.shape}"
    if not np.isfinite(preds).all():
        return float("nan")

    structure = generate_binary_structure(2, 2 if connectivity == 8 else 1)
    region_sorted_scores = []
    for i in range(gts.shape[0]):
        if gts[i].sum() == 0:
            continue
        labeled, n = cc_label(gts[i], structure=structure)
        for r in range(1, n + 1):
            region_sorted_scores.append(np.sort(preds[i][labeled == r]))
    if not region_sorted_scores:
        return float("nan")

    neg_scores = preds[gts == 0]
    if neg_scores.size == 0:
        return float("nan")
    neg_sorted = np.sort(neg_scores)
    n_neg = neg_sorted.size

    target_fprs = np.linspace(0.0, fpr_limit, num_thresholds + 1)[1:]
    q_idx = np.clip(np.floor((1.0 - target_fprs) * (n_neg - 1)).astype(np.int64), 0, n_neg - 1)
    thresholds = neg_sorted[q_idx]
    fp_counts = n_neg - np.searchsorted(neg_sorted, thresholds, side="left")
    fprs = fp_counts.astype(np.float64) / n_neg

    pros_accum = np.zeros(num_thresholds, dtype=np.float64)
    for rs in region_sorted_scores:
        pros_accum += (rs.size - np.searchsorted(rs, thresholds, side="left")) / rs.size
    pros = pros_accum / len(region_sorted_scores)

    order = np.argsort(fprs, kind="stable")
    fprs_s = np.concatenate([[0.0], fprs[order]])
    pros_s = np.concatenate([[0.0], pros[order]])
    if fprs_s[-1] > fpr_limit:
        cut = np.searchsorted(fprs_s, fpr_limit, side="right")
        f0, f1 = fprs_s[cut - 1], fprs_s[cut]
        p0, p1 = pros_s[cut - 1], pros_s[cut]
        p_at = p0 + (p1 - p0) * (fpr_limit - f0) / (f1 - f0) if f1 > f0 else p0
        fprs_s = np.concatenate([fprs_s[:cut], [fpr_limit]])
        pros_s = np.concatenate([pros_s[:cut], [p_at]])
    elif fprs_s[-1] < fpr_limit:
        fprs_s = np.concatenate([fprs_s, [fpr_limit]])
        pros_s = np.concatenate([pros_s, [pros_s[-1]]])
    return float(np.trapezoid(pros_s, fprs_s) / fpr_limit)


def evaluate(maps, masks, img_scores, types, device="cpu"):
    """All metrics of one result row. maps (n, 256, 256), masks (n, 256, 256), types (n,)."""
    types = np.asarray(types)
    is_defect = (types != "good").astype(int)
    per_type = {}
    for t in sorted(set(types) - {"good"}):
        sel = (types == "good") | (types == t)
        per_type[t] = auroc(is_defect[sel], img_scores[sel])
    return {
        "image_auroc": auroc(is_defect, img_scores),
        "image_aupr": aupr(is_defect, img_scores),
        "pixel_auroc": pixel_auroc(masks, maps, device),
        "aupro": compute_aupro(list(maps), list(masks)),
        "per_type_auroc": per_type,
    }


def invalid_reason(img_scores, maps):
    """A row whose scores carry no ranking information is reported as invalid, never as a number."""
    if not np.isfinite(img_scores).all() or not np.isfinite(maps).all():
        return "non-finite scores"
    if np.ptp(img_scores) == 0:
        return "all image scores are equal"
    return None
