"""The report runs end to end on a synthetic result tree, and the statistics behave."""

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ad import config as C  # noqa: E402
from ad import stats as S  # noqa: E402
from ad.explog import append_jsonl  # noqa: E402
from ad.jobs import plan  # noqa: E402
from ad.results import append_row  # noqa: E402

EXT = Path(__file__).resolve().parents[1]
CATS = ["bottle", "tile", "transistor", "carpet"]


def test_holm_matches_hand_computation():
    adj = S.holm([0.01, 0.04, 0.03, float("nan")])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


def test_wilcoxon_and_bootstrap_on_clear_improvement():
    d = np.linspace(0.01, 0.05, 15)
    _, p = S.wilcoxon_p(d)
    assert p < 0.001
    lo, hi = S.bootstrap_ci(d)
    assert 0 < lo < d.mean() < hi


def test_win_tie_loss_uses_seed_noise():
    per_cat = {"a": np.array([0.05, 0.06, 0.05]), "b": np.array([0.01, -0.01, 0.005]),
               "c": np.array([-0.05, -0.04, -0.06])}
    assert S.win_tie_loss(per_cat) == (1, 1, 1)


def _fake_tree(root):
    rng = np.random.default_rng(0)
    pod = Path(root) / "pods" / "pod1"
    res = pod / "mvtec" / "results.csv"
    quality = {m: 0.6 + 0.03 * i for i, m in enumerate(("B1", "B2", "L1a", "L1b", "L2M1", "L2", "C1", "C2"))}
    quality.update({"DINO-S": 0.92, "DINO-G": 0.96})
    for j in plan("mvtec", CATS):
        base = quality.get(j.model, 0.6) if not j.variant else 0.55
        row = {"job_id": j.id, "dataset": "mvtec", "block": j.block, "model": j.model, "variant": j.variant,
               "category": j.category, "shots": j.shots, "seed": j.seed, "status": "ok", "pod": "pod1",
               "total_s": 10.0}
        if j.block == "timing":
            row.update(fit_s=2.0, s_per_test_image=0.1 + 0.01 * len(j.model))
        else:
            v = lambda: float(np.clip(base + 0.02 * j.shots + rng.normal(0, 0.02), 0, 1))  # noqa: E731
            row.update(image_auroc=v(), pixel_auroc=v(), aupro=v(), image_aupr=v(),
                       per_type_auroc={"crack": v(), "scratch": v()})
        if j.model in ("L2", "L2M1") and j.block == "main":
            M = 1 if j.model == "L2M1" else int(rng.choice([4, 8, 16]))
            row.update(M=M, q=64, M_bic=M, q_bic=48, log_file=f"mvtec/logs/{j.slug}.jsonl")
            grid = [{"M": m, "q": q, "heldout_ll": 50 + m + q / 10, "train_ll": 1.0, "bic": 1.0, "steps": [30],
                     "converged": [True], "floor_hits": 0, "restarts": 0, "ll_drops": 0}
                    for m in ((1,) if M == 1 else C.M_GRID) for q in C.Q_GRID]
            append_jsonl(pod / row["log_file"], {"event": "selection", "grid": grid, "M": M, "q": 64,
                                                 "M_bic": M, "q_bic": 48,
                                                 "refit": [{"steps": 40, "converged": True, "ll_drops": [],
                                                            "restarts": [], "floor_hits": 0}]})
        append_row(res, row)
    append_jsonl(pod / "runs.jsonl", {"event": "run_start", "cpu": "test cpu", "torch_threads": 8})


def test_report_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        _fake_tree(d)
        r = subprocess.run([sys.executable, str(EXT / "report.py"), "--out", d, "--categories", *CATS],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
        rep = Path(d) / "report" / "mvtec"
        md = (rep / "tables.md").read_text(encoding="utf-8")
        tex = (rep / "tables.tex").read_text(encoding="utf-8")
        for needle in ("Image AUROC (%)", "Paired comparisons", "Feature ablations", "L2: settings chosen",
                       "CPU time", "textures vs. objects", "per defect type", "EM health"):
            assert needle in md, needle
        assert tex.count("\\begin{table}") == md.count("### ")
        assert "\\toprule" in tex and "±" not in tex
        assert (rep / "figures" / "l2_vs_b1_per_category.png").exists()
        assert (rep / "figures" / "l2_chosen_M.pdf").exists()
        assert (rep / "per_category.csv").exists() and (rep / "stats.json").exists()
