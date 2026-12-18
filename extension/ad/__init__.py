"""Few-shot anomaly detection with handcrafted features and learned subspace models.

Modules:
    config    protocol settings (one place for every number in docs/ROADMAP.md)
    data      datasets (MVTec AD, VisA), shot choice, rotations, masks
    features  Gabor, LBP, Lab colour, HOG, normalisation and family balancing
    deep      DINOv2 patch features (reference runs)
    linalg    PCA and residual helpers shared by the models
    models    B1, B2, L1, C1, C2 with the same fit() / score() interface
    mppca     L2: mixture of probabilistic PCA, EM, held-out selection of M and q
    scoring   anomaly maps, image score, AUROC, AUPR, AUPRO
    jobs      the full experiment plan, job ids, splitting over pods
    results   results.csv with resume
    explog    experiment logging: per-job JSONL + readable log, provenance, heartbeat
    stats     paired statistics for the report (Wilcoxon, bootstrap, Holm)
    pipeline  running jobs: feature caches, fit, score, maps, metrics, rows, logs
    timing    CPU time per test image (Phase 4)
    status    study_status.md
    reproduce the Phase 1 check against the old scripts' numbers
"""

import os

# DINOv2 weights are public: never send a stored Hugging Face login token. Set here, before
# anything imports huggingface_hub, which reads it once at import time.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
