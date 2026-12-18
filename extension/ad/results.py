"""results.csv: one row per finished job, appended as soon as the job ends.

Resume rule: a job whose latest row has status "ok" or "invalid" is skipped; a "failed" job
is tried again. Every pod writes its own file (pods/<pod>/<dataset>/results.csv), so pods never
write to the same file; the report and the status file merge them.
"""

import csv
import json
import math
import os
from pathlib import Path

COLUMNS = [
    "job_id", "dataset", "block", "model", "variant", "category", "shots", "seed", "status", "reason",
    "image_auroc", "image_aupr", "pixel_auroc", "aupro", "per_type_auroc",
    "n_test", "n_train_patches", "dim_raw", "dim_kept", "pca_q", "rff_sigma", "K", "M", "q", "M_bic", "q_bic",
    "em_steps", "ll_drops", "fit_s", "select_s", "score_s", "metrics_s", "total_s", "s_per_test_image",
    "train_images", "device", "pod", "code_hash", "finished_utc", "log_file",
]
DONE = ("ok", "invalid")


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.6g}"
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, sort_keys=True)
    return str(v)


def append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise KeyError(f"unknown result columns: {sorted(unknown)}")
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: _fmt(row.get(k)) for k in COLUMNS})
        f.flush()
        os.fsync(f.fileno())


def read_rows(paths):
    rows = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def latest(rows):
    """The last row of every job (a later 'ok' replaces an earlier 'failed')."""
    out = {}
    for r in rows:
        out[r["job_id"]] = r
    return out


def done_ids(paths):
    return {jid for jid, r in latest(read_rows(paths)).items() if r["status"] in DONE}


def result_files(out_root, dataset):
    return sorted(Path(out_root).glob(f"pods/*/{dataset}/results.csv"))
