"""Roadmap Phase 1 check: the new code, run with the old scripts' settings, must give the old
numbers (B1 with Gabor + LBP + colour, and DINOv2-small, 1 shot, seed 42, 8 even rotations).

    python extension/run.py --reproduce            # bottle, tile, transistor on this machine

Old numbers are read from the summary.csv files the old scripts wrote. If they match within
the tolerance, the old scripts can be deleted (they stay in git history).
"""

import csv
from pathlib import Path

from .jobs import Job
from .results import latest, read_rows

OLD = {
    "B1": "extension_results/pca_gabor-lbp-color_tau0.99_k1_rot8_seed42/summary.csv",
    "DINO-S": "extension_results/dinov2-with-registers-small_res448_L-4-5-6_tau0.99_k1_rot8_seed42/summary.csv",
}
CATEGORIES = ("bottle", "tile", "transistor")
TOLERANCE = 0.2  # AUROC points; the old summaries are rounded to 0.1


def jobs(dataset, categories):
    return [Job(dataset, block, cat, model, "", 1, 42)
            for cat in categories for block, model in (("main", "B1"), ("reference", "DINO-S"))]


def compare(results_path, categories, log):
    rows = latest(read_rows([results_path]))
    ok = True
    log("reproduction check (AUROC in %, old -> new):")
    for model, old_file in OLD.items():
        if not Path(old_file).exists():
            log(f"  {model}: old summary {old_file} not found, nothing to compare")
            ok = False
            continue
        with open(old_file, newline="") as f:
            old = {r["category"]: r for r in csv.DictReader(f)}
        for cat in categories:
            block = "main" if model == "B1" else "reference"
            new = rows.get(Job("mvtec", block, cat, model, "", 1, 42).id)
            if cat not in old or not new or new["status"] != "ok":
                log(f"  {model:7s} {cat:11s} missing ({'no old value' if cat not in old else 'no new row'})")
                ok = False
                continue
            line = f"  {model:7s} {cat:11s}"
            for key in ("image_auroc", "pixel_auroc"):
                o, n = float(old[cat][key]), 100 * float(new[key])
                match = abs(o - n) <= TOLERANCE
                ok &= match
                line += f"  {key.split('_')[0]} {o:5.1f} -> {n:5.1f} {'ok' if match else 'DIFFERENT'}"
            log(line)
    log("REPRODUCTION " + ("PASSED: the old scripts can be deleted" if ok else "FAILED: look at the differences"))
    return ok
