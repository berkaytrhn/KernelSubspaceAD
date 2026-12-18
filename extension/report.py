"""Tables, paired statistics and figures from the synced results (roadmap Phase 5). Run on the PC.

    python extension/report.py                          # MVTec, all pods' results
    python extension/report.py --dataset visa --data-root datasets/VisA_pytorch/1cls

Output: extension_results/final/report/<dataset>/
    tables.md          every table, readable
    tables.tex         the same tables for LaTeX (booktabs; \\usepackage{booktabs})
    stats.json         paired comparisons with per-category differences
    per_category.csv   mean and std over seeds for every model, shot setting, category, metric
    figures/           L2 vs B1 per category, chosen M per category, maps (success / failure)

Numbers are percentages. "mean ± std" = the mean over categories is taken per seed, then
mean and sample std (n - 1) over the seeds, as in SubspaceAD. A † marks a value with
missing rows (an unfinished run or an invalid row); the table notes say how many.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from ad import config as C  # noqa: E402
from ad import stats as S  # noqa: E402
from ad.data import TEXTURES, get_dataset, load_mask, load_rgb  # noqa: E402
from ad.results import latest, read_rows, result_files  # noqa: E402

METRICS = {"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC", "aupro": "AUPRO", "image_aupr": "Image AUPR"}
NUMERIC = list(METRICS) + ["fit_s", "s_per_test_image", "select_s", "total_s", "M", "q", "M_bic", "q_bic",
                           "pca_q", "K", "em_steps", "ll_drops"]
MAIN = ("B1", "B2", "L1a", "L1b", "L2M1", "L2", "C1", "C2")
REF = ("DINO-S", "DINO-G")
ABL = ("B1", "B1-plain", "B1-nohog", "B1-gabor", "B1-lbp", "B1-color", "B1-hog")
LABEL = {
    "B1": "B1 PCA", "B2": "B2 RFF + PCA", "L1a": "L1a local PCA, K ≤ 128", "L1b": "L1b local PCA, K = M",
    "L2M1": "L2 (M = 1)", "L2": "L2 MPPCA", "C1": "C1 kNN", "C2": "C2 one-class SVM",
    "DINO-S": "DINOv2-S + PCA", "DINO-G": "DINOv2-G + PCA",
    "B1-plain": "z-score only (no balancing)", "B1-nohog": "without HOG", "B1-gabor": "Gabor only",
    "B1-lbp": "LBP only", "B1-color": "colour only", "B1-hog": "HOG only",
}
ABL_LABEL = dict(LABEL, B1="all four, balanced (B1)")
# one-change comparisons (docs/ABLATIONS.md): (A, B, what changes from A to B)
PAIRS = [
    ("B1", "B2", "linear → Gaussian kernel (random features)"),
    ("B1", "L1a", "one subspace → many local subspaces"),
    ("B1", "L2M1", "residual → full Gaussian likelihood"),
    ("L2M1", "L2", "one → M Gaussians (held-out M)"),
    ("L1b", "L2", "hard clusters + residual → soft mixture + likelihood, same M"),
    ("B1", "L2", "the whole change (main result)"),
    ("B1", "C1", "subspace → memory of all patches"),
    ("B2", "C2", "PCA residual → one-class SVM, same random features"),
    ("C1", "L2", "memory of all patches → mixture model"),
    ("B1", "DINO-S", "handcrafted → DINOv2-small features (same PCA)"),
    ("B1", "DINO-G", "handcrafted → DINOv2-giant features (same PCA)"),
]
ABL_PAIRS = [("B1-plain", "B1", "add family balancing"), ("B1-nohog", "B1", "add HOG")] + [
    (f"B1-{f}", "B1", f"{LABEL[f'B1-{f}']} → all four families") for f in C.FAMILIES]
PAPER = {"mvtec": "SubspaceAD (DINOv2-G, 672 px) reports 97.1 ± 0.9 image AUROC at 1 shot on MVTec AD."}
DAGGER = "†"


# ------------------------------------------------------------------ loading
def load(out, dataset):
    rows = latest(read_rows(result_files(out, dataset)))
    data, timing = {}, {}
    for r in rows.values():
        if r["status"] not in ("ok", "invalid"):
            continue
        for k in NUMERIC:
            v = r.get(k)
            r[k] = float(v) if v not in (None, "", "nan") else float("nan")
        r["shots"], r["seed"] = int(r["shots"]), int(r["seed"])
        r["per_type_auroc"] = json.loads(r["per_type_auroc"]) if r.get("per_type_auroc") else {}
        if r["block"] == "timing":
            timing[r["model"]] = r
            continue
        key = r["model"] + (f"-{r['variant']}" if r["variant"] else "")
        data.setdefault((key, r["shots"]), {})[(r["category"], r["seed"])] = r
    return data, timing


def summary(cell, metric, cats, seeds=C.SEEDS):
    """Mean over categories per seed, then mean and sample std over seeds (in %)."""
    if not cell:
        return None
    per_seed, missing = [], 0
    for s in seeds:
        vals = [cell[(c, s)][metric] for c in cats if (c, s) in cell and np.isfinite(cell[(c, s)][metric])]
        missing += len(cats) - len(vals)
        if vals:
            per_seed.append(np.mean(vals))
    if not per_seed:
        return {"mean": float("nan"), "std": float("nan"), "missing": missing, "invalid": True}
    std = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else float("nan")
    return {"mean": 100 * float(np.mean(per_seed)), "std": 100 * std, "missing": missing, "invalid": False}


def cat_stats(cell, metric, cat, seeds=C.SEEDS):
    v = [cell[(cat, s)][metric] for s in seeds if (cat, s) in cell and np.isfinite(cell[(cat, s)][metric])]
    if not v:
        return float("nan"), float("nan"), 0
    return 100 * float(np.mean(v)), (100 * float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")), len(v)


# ------------------------------------------------------------------ tables
def fmt(m, s=None, mark=False):
    if m is None or not np.isfinite(m):
        return "–"
    t = f"{m:.1f}" if s is None or not np.isfinite(s) else f"{m:.1f} ± {s:.1f}"
    return t + (DAGGER if mark else "")


class Table:
    def __init__(self, title, header, label, note="", text_cols=1):
        self.title, self.header, self.label, self.note = title, header, label, note
        self.text_cols = text_cols  # leading columns that hold text (left-aligned)
        self.rows = []   # list of (cells, values) or "rule"

    def add(self, cells, values=None):
        self.rows.append((cells, values or [None] * len(cells)))

    def rule(self):
        self.rows.append("rule")

    def best(self, col, rows=None, higher=True):
        """Bold the best numeric value in a column among the given row indices."""
        idx = [i for i, r in enumerate(self.rows) if r != "rule" and (rows is None or i in rows)]
        vals = [(self.rows[i][1][col], i) for i in idx if self.rows[i][1][col] is not None
                and np.isfinite(self.rows[i][1][col])]
        if not vals:
            return
        target = max(vals)[0] if higher else min(vals)[0]
        for v, i in vals:
            if math.isclose(v, target, abs_tol=0.05):
                cells = list(self.rows[i][0])
                cells[col] = ("**", cells[col])
                self.rows[i] = (cells, self.rows[i][1])

    @staticmethod
    def _md(c):
        return f"**{c[1]}**" if isinstance(c, tuple) else str(c)

    @staticmethod
    def _tex(c):
        bold = isinstance(c, tuple)
        t = str(c[1] if bold else c)
        t = (t.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
             .replace("#", "\\#"))
        t = (t.replace(" ± ", " $\\pm$ ").replace("±", "$\\pm$").replace("≤", "$\\le$").replace("→", "$\\to$")
             .replace(DAGGER, "$^\\dagger$").replace("σ²", "$\\sigma^2$").replace("−", "$-$"))
        return f"\\textbf{{{t}}}" if bold else t

    def md(self):
        out = [f"### {self.title}", "", "| " + " | ".join(self.header) + " |",
               "| " + " | ".join(["---"] * self.text_cols + ["---:"] * (len(self.header) - self.text_cols)) + " |"]
        for r in self.rows:
            if r == "rule":
                continue
            out.append("| " + " | ".join(self._md(c) for c in r[0]) + " |")
        if self.note:
            out += ["", self.note]
        return "\n".join(out) + "\n"

    def tex(self):
        cols = "l" * self.text_cols + "r" * (len(self.header) - self.text_cols)
        out = ["\\begin{table}[t]", "\\centering", "\\small",
               f"\\caption{{{self._tex(self.title)}.{(' ' + self._tex(self.note)) if self.note else ''}}}",
               f"\\label{{tab:{self.label}}}", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
               " & ".join(self._tex(h) for h in self.header) + " \\\\", "\\midrule"]
        for r in self.rows:
            out.append("\\midrule" if r == "rule" else " & ".join(self._tex(c) for c in r[0]) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        return "\n".join(out) + "\n"


def missing_note(n):
    return f"{DAGGER} {n} result rows missing or invalid (not finished yet, or invalid scores)." if n else ""


def main_tables(data, cats):
    tables = []
    for metric, name in METRICS.items():
        t = Table(f"{name} (%), mean ± std over {len(C.SEEDS)} seeds", ["Model"] + [f"{k}-shot" for k in C.SHOTS],
                  f"main-{metric}")
        miss = 0
        for group in (MAIN, REF):
            if group is REF:
                t.rule()
            for m in group:
                cells, vals = [LABEL[m]], [None]
                for k in C.SHOTS:
                    s = summary(data.get((m, k)), metric, cats)
                    if s is None:
                        cells.append("–")
                        vals.append(None)
                        continue
                    miss += s["missing"]
                    cells.append("invalid" if s["invalid"] else fmt(s["mean"], s["std"], s["missing"] > 0))
                    vals.append(s["mean"])
                t.add(cells, vals)
        for j in range(1, len(C.SHOTS) + 1):
            t.best(j, rows=set(range(len(MAIN))))
        notes = ["Best handcrafted model in bold. DINOv2 rows are references, not competitors."]
        if metric == "image_auroc" and PAPER.get(DATASET):
            notes.append(PAPER[DATASET])
        notes.append(missing_note(miss))
        t.note = " ".join(n for n in notes if n)
        tables.append(t)
    return tables


def per_category_tables(data, cats, metric, models=MAIN + REF):
    tables = []
    textures = TEXTURES.get(DATASET, set())
    for k in C.SHOTS:
        t = Table(f"{METRICS[metric]} per category (%), {k}-shot, mean over seeds",
                  ["Category"] + [m for m in models], f"cat-{metric}-{k}")
        any_row = False
        for c in cats:
            vals = [cat_stats(data.get((m, k), {}), metric, c)[0] for m in models]
            any_row |= any(np.isfinite(v) for v in vals)
            t.add([c] + [fmt(v) for v in vals], [None] + vals)
        if not any_row:
            continue
        t.rule()
        groups = [("mean", cats)]
        if textures:
            groups += [("textures", [c for c in cats if c in textures]),
                       ("objects", [c for c in cats if c not in textures])]
        for gname, gcats in groups:
            vals = []
            for m in models:
                v = [cat_stats(data.get((m, k), {}), metric, c)[0] for c in gcats]
                v = [x for x in v if np.isfinite(x)]
                vals.append(float(np.mean(v)) if v and len(v) == len(gcats) else float("nan"))
            t.add([gname] + [fmt(v) for v in vals], [None] + vals)
        main_cols = set(range(1, 1 + sum(m in MAIN for m in models)))
        for i, r in enumerate(t.rows):
            if r == "rule":
                continue
            vals = [r[1][j] for j in main_cols if r[1][j] is not None and np.isfinite(r[1][j])]
            if not vals:
                continue
            top = max(vals)
            cells = list(r[0])
            for j in main_cols:
                if r[1][j] is not None and np.isfinite(r[1][j]) and math.isclose(r[1][j], top, abs_tol=0.05):
                    cells[j] = ("**", cells[j])
            t.rows[i] = (cells, r[1])
        t.note = "Best handcrafted model per row in bold."
        tables.append(t)
    return tables


def texture_object_table(data, cats):
    textures = TEXTURES.get(DATASET, set())
    if not textures:
        return []
    groups = [("textures", [c for c in cats if c in textures]), ("objects", [c for c in cats if c not in textures])]
    header = ["Model"] + [f"{g} {k}-shot" for k in C.SHOTS for g, _ in groups]
    t = Table("Image AUROC (%), textures vs. objects, mean ± std over seeds", header, "textures-objects")
    for group in (MAIN, REF):
        if group is REF:
            t.rule()
        for m in group:
            cells, vals = [LABEL[m]], [None]
            for k in C.SHOTS:
                for _, gc in groups:
                    s = summary(data.get((m, k)), "image_auroc", gc)
                    cells.append("–" if s is None else fmt(s["mean"], s["std"], s["missing"] > 0))
                    vals.append(None if s is None else s["mean"])
            t.add(cells, vals)
    for j in range(1, len(header)):
        t.best(j, rows=set(range(len(MAIN))))
    return [t]


def defect_type_table(data, cats, k=1):
    models = [m for m in MAIN + REF if (m, k) in data]
    if not models:
        return []
    t = Table(f"Image AUROC (%) per defect type (defect images of one type vs. all good images), {k}-shot",
              ["Category", "Defect type"] + models, f"defect-types-{k}", text_cols=2)
    for c in cats:
        types = sorted({tp for m in models for (cc, s), r in data[(m, k)].items() if cc == c
                        for tp in r["per_type_auroc"]})
        for tp in types:
            vals = []
            for m in models:
                v = [r["per_type_auroc"].get(tp) for (cc, s), r in data[(m, k)].items() if cc == c]
                v = [x for x in v if x is not None and np.isfinite(x)]
                vals.append(100 * float(np.mean(v)) if v else float("nan"))
            t.add([c, tp] + [fmt(v) for v in vals], [None, None] + vals)
    return [t]


def timing_table(timing, out):
    if not timing:
        return []
    t = Table("CPU time on one setting (bottle, 1 shot, seed 42)",
              ["Model", "Fit (s)", "Per test image (s)", "× B1"], "cpu-time")
    b1 = timing.get("B1", {}).get("s_per_test_image", float("nan"))
    for m in MAIN + REF:
        r = timing.get(m)
        if not r:
            continue
        per = r["s_per_test_image"]
        t.add([LABEL[m], f"{r['fit_s']:.1f}", f"{per:.3f}", f"{per / b1:.1f}" if np.isfinite(b1) else "–"],
              [None, r["fit_s"], per, None])
    cpu = _cpu_of(out, next(iter(timing.values()))["pod"])
    t.note = ("Everything on the CPU: image loading, features, scoring, map and image score; median of 3 repeats "
              f"over 20 test images. Fit = one fit on the 31 views of the shot (L2: one EM fit with the (M, q) the main "
              f"run chose; the selection grid is not included). {cpu}")
    return [t]


def _cpu_of(out, pod):
    f = Path(out) / "pods" / pod / "runs.jsonl"
    cpu = None
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("event") == "run_start":
                cpu = f"Machine: {ev.get('cpu')}, {ev.get('torch_threads')} torch threads."
    return cpu or ""


def ablation_table(data, cats):
    if not any((m, 1) in data for m in ABL[1:]):
        return []
    t = Table("Feature ablations with B1, 1-shot (%), mean ± std over seeds",
              ["Features"] + list(METRICS.values()), "ablations")
    miss = 0
    for m in ABL:
        cells, vals = [ABL_LABEL[m]], [None]
        for metric in METRICS:
            s = summary(data.get((m, 1)), metric, cats)
            if s is None:
                cells.append("–")
                vals.append(None)
                continue
            miss += s["missing"]
            cells.append("invalid" if s["invalid"] else fmt(s["mean"], s["std"], s["missing"] > 0))
            vals.append(s["mean"])
        t.add(cells, vals)
    for j in range(1, len(METRICS) + 1):
        t.best(j)
    t.note = missing_note(miss)
    return [t]


def comparison_tables(data, pairs, shots, metrics, label, family_note, heading="Paired comparisons"):
    tables, out = [], []
    for k in shots:
        for metric in metrics:
            res = []
            for a, b, what in pairs:
                if (a, k) not in data or (b, k) not in data:
                    continue
                r = S.compare(data[(a, k)], data[(b, k)], metric)
                if r["n"] == 0:
                    continue
                res.append((a, b, what, r))
            if not res:
                continue
            adj = S.holm([r["p"] for *_, r in res])
            t = Table(f"{heading}, {METRICS[metric]}, {k}-shot (B − A in points)",
                      ["A → B", "What changes", "Δ mean [95% CI]", "W / T / L", "p", "p (Holm)"],
                      f"{label}-{metric}-{k}", text_cols=2)
            for (a, b, what, r), p_adj in zip(res, adj):
                d, lo, hi = 100 * r["mean_diff"], 100 * r["ci_low"], 100 * r["ci_high"]
                t.add([f"{a} → {b}", what, f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]",
                       f"{r['wins']} / {r['ties']} / {r['losses']}", _p(r["p"]), _p(p_adj)])
                out.append({"shots": k, "metric": metric, "A": a, "B": b, "what": what, **r, "p_holm": p_adj,
                            "per_category": {c: 100 * v for c, v in r["per_category"].items()}})
            t.note = ("One value per category (mean over seeds), n = categories. W / T / L: categories where B "
                      "wins, ties (|Δ| smaller than the std of the per-seed differences) or loses. p: two-sided "
                      f"Wilcoxon signed-rank test. Holm: corrected over {family_note}.")
            tables.append(t)
    return tables, out


def _p(p):
    if p is None or not np.isfinite(p):
        return "–"
    return f"{p:.3f}" if p >= 0.001 else "< 0.001"


def selection_info(data, out):
    """L2's choices and the full (M, q) grids, read from the job logs."""
    info = {}
    for model in ("L2", "L2M1"):
        for k in C.SHOTS:
            for (c, s), r in data.get((model, k), {}).items():
                f = Path(out) / "pods" / r["pod"] / r["log_file"]
                sel, health = None, None
                if f.exists():
                    for line in f.read_text(encoding="utf-8").splitlines():
                        try:
                            ev = json.loads(line)
                        except ValueError:
                            continue
                        if ev.get("event") == "selection":
                            sel = ev
                if sel:
                    grid = {(g["M"], g["q"]): g for g in sel["grid"]}
                    ho = grid[(sel["M"], sel["q"])]["heldout_ll"]
                    ho_bic = grid[(sel["M_bic"], sel["q_bic"])]["heldout_ll"]
                    starts = [st for g in sel["grid"] for st in zip(g["steps"], g["converged"])]
                    starts += [(st["steps"], st["converged"]) for st in sel["refit"]]
                    health = {"fits": len(starts), "not_converged": sum(not cv for _, cv in starts),
                              "ll_drops": sum(g["ll_drops"] for g in sel["grid"])
                              + sum(len(st["ll_drops"]) for st in sel["refit"]),
                              "restarts": sum(g["restarts"] for g in sel["grid"])
                              + sum(len(st["restarts"]) for st in sel["refit"]),
                              "floor_hits": sum(g["floor_hits"] for g in sel["grid"])
                              + sum(st["floor_hits"] for st in sel["refit"])}
                    info[(model, k, c, s)] = {"M": sel["M"], "q": sel["q"], "M_bic": sel["M_bic"],
                                              "q_bic": sel["q_bic"], "bic_heldout_loss": ho - ho_bic,
                                              "health": health}
                elif np.isfinite(r["M"]):
                    info[(model, k, c, s)] = {"M": int(r["M"]), "q": int(r["q"]), "M_bic": int(r["M_bic"]),
                                              "q_bic": int(r["q_bic"]), "bic_heldout_loss": float("nan"),
                                              "health": None}
    return info


def selection_tables(info, cats):
    if not any(key[0] == "L2" for key in info):
        return []
    header = ["Category"] + [f"{k}-shot M / q" for k in C.SHOTS] + ["BIC agrees", "BIC loss (nats)"]
    t = Table("L2: settings chosen on held-out views (most frequent over seeds, with count)", header, "l2-choice")
    edge_q = edge_m = total = agree = 0
    for c in cats:
        cells = [c]
        agree_c = n_c = 0
        loss = []
        for k in C.SHOTS:
            ch = [info[key] for key in info if key[:3] == ("L2", k, c)]
            if not ch:
                cells.append("–")
                continue
            pairs = [(x["M"], x["q"]) for x in ch]
            top = max(set(pairs), key=pairs.count)
            cells.append(f"{top[0]} / {top[1]} ({pairs.count(top)}/{len(pairs)})")
            for x in ch:
                n_c += 1
                agree_c += (x["M"], x["q"]) == (x["M_bic"], x["q_bic"])
                edge_q += x["q"] == max(C.Q_GRID)
                edge_m += x["M"] == max(C.M_GRID)
                if np.isfinite(x["bic_heldout_loss"]):
                    loss.append(x["bic_heldout_loss"])
        total += n_c
        agree += agree_c
        cells += [f"{agree_c}/{n_c}" if n_c else "–", f"{np.mean(loss):.3f}" if loss else "–"]
        t.add(cells)
    t.note = (f"BIC agrees: runs where BIC picks the same (M, q). BIC loss: held-out log-likelihood per patch lost "
              f"by taking BIC's choice instead (0 when they agree). Over all {total} L2 runs: BIC agrees in {agree}; "
              f"q = {max(C.Q_GRID)} (the largest q tried) was chosen {edge_q} times and M = {max(C.M_GRID)} "
              f"{edge_m} times. Choices at the edge of the grid mean a larger value might have been chosen.")
    tables = [t]
    h = [x["health"] for x in info.values() if x["health"]]
    if h:
        t2 = Table("EM health over all L2 and L2 (M = 1) runs", ["Quantity", "Count"], "em-health")
        t2.text_cols = 1
        for key, name in (("fits", "EM fits (grid cells × starts, and refits)"),
                          ("not_converged", f"stopped at {C.EM_MAX_STEPS} steps without converging"),
                          ("ll_drops", "likelihood decreased at a step (should be 0)"),
                          ("restarts", "empty components restarted"),
                          ("floor_hits", "σ² hit its floor")):
            t2.add([name, str(sum(x[key] for x in h))])
        tables.append(t2)
    return tables


def write_per_category_csv(data, cats, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "shots", "category", "metric", "mean", "std", "n_seeds"])
        for (m, k), cell in sorted(data.items()):
            for c in cats:
                for metric in METRICS:
                    mean, std, n = cat_stats(cell, metric, c)
                    if n:
                        w.writerow([m, k, c, metric, f"{mean:.3f}", f"{std:.3f}", n])


# ------------------------------------------------------------------ figures
def make_figures(data, cats, info, fig_dir, out, data_root):
    from ad import figures as F

    made = []
    per_shot = {}
    for k in C.SHOTS:
        if ("L2", k) in data and ("B1", k) in data:
            per = S.paired(data[("B1", k)], data[("L2", k)], "image_auroc")
            per_shot[k] = {c: (100 * v.mean(), 100 * v.std(ddof=1) if len(v) > 1 else float("nan"))
                           for c, v in per.items()}
    p = F.difference_bars(per_shot, fig_dir / "l2_vs_b1_per_category",
                          "L2 vs. B1 per category (blue: L2 better)", "L2 − B1, image AUROC (points)")
    made.append(p)
    counts = {}
    for (model, k, c, s), x in info.items():
        if model == "L2":
            counts.setdefault(k, {}).setdefault(c, {}).setdefault(x["M"], 0)
            counts[k][c][x["M"]] += 1
    made.append(F.chosen_m_heatmap(counts, C.M_GRID, fig_dir / "l2_chosen_M",
                                   "Number of mixture components L2 chose (count of seeds)"))
    if 1 in per_shot and per_shot[1]:
        order = sorted(per_shot[1], key=lambda c: per_shot[1][c][0])
        for tag, cat in (("success", order[-1]), ("failure", order[0])):
            made.append(map_figure(data, cat, tag, per_shot[1][cat][0], fig_dir, out, data_root))
    return [m for m in made if m]


def map_figure(data, cat, tag, diff, fig_dir, out, data_root):
    from ad import figures as F

    models = [m for m in ("B1", "L2", "DINO-S", "DINO-G") if (m, 1) in data]
    found = {}
    for m in models:
        block = "reference" if m in REF else "main"
        hits = sorted(Path(out).glob(f"pods/*/{DATASET}/maps/{DATASET}__{block}__{m}__{cat}__k1__s42.npz"))
        if hits:
            found[m] = np.load(hits[0], allow_pickle=False)
    if "B1" not in found or "L2" not in found:
        return None
    try:
        ds = get_dataset(DATASET, data_root)
        items = {it.rel: it for it in ds.test_items(cat)}
    except (FileNotFoundError, OSError):
        print(f"  maps figure skipped: dataset not found at {data_root or 'the default path'}")
        return None
    paths = [str(p) for p in found["B1"]["paths"]]
    types = [str(t) for t in found["B1"]["types"]]
    pick, seen = [], set()
    for i, tp in enumerate(types):  # first image of up to 3 defect types
        if tp != "good" and tp not in seen and paths[i] in items:
            pick.append(i)
            seen.add(tp)
        if len(pick) == 3:
            break
    if not pick:
        return None
    imgs = [load_rgb(items[paths[i]].path, C.IMG_SIZE) for i in pick]
    masks = [load_mask(items[paths[i]].mask, C.IMG_SIZE) for i in pick]
    cols = []
    for m, z in found.items():
        maps = z["maps"].astype(np.float32)
        if [str(p) for p in z["paths"]] != paths:
            continue
        lo, hi = np.percentile(maps, [1, 99.5])
        auc = data[(m, 1)].get((cat, 42), {}).get("image_auroc", float("nan"))
        cols.append((f"{m} ({100 * auc:.0f})", [maps[i] for i in pick], (lo, hi)))
    title = (f"{cat.replace('_', ' ')}: L2 − B1 = {diff:+.1f} points (1 shot, mean over seeds). "
             f"Maps of seed 42, image AUROC in brackets.")
    return F.map_grid(imgs, masks, cols, fig_dir / f"maps_{tag}_{cat}", title)


# ------------------------------------------------------------------ main
DATASET = "mvtec"


def main():
    global DATASET
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="mvtec", choices=sorted(C.CATEGORIES))
    p.add_argument("--out", default="extension_results/final")
    p.add_argument("--data-root", default=None, help="only for the map figures (test images and masks)")
    p.add_argument("--categories", nargs="+", default=None)
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()
    DATASET = args.dataset
    cats = args.categories or list(C.CATEGORIES[args.dataset])
    data, timing = load(args.out, args.dataset)
    if not data and not timing:
        sys.exit(f"no results for {args.dataset} under {args.out}/pods/*/{args.dataset}/results.csv")
    rep = Path(args.out) / "report" / args.dataset
    (rep / "figures").mkdir(parents=True, exist_ok=True)

    info = selection_info(data, args.out)
    main_cmp, main_stats = comparison_tables(data, PAIRS, C.SHOTS, ("image_auroc", "pixel_auroc", "aupro"),
                                             "pairs", "the comparisons of this table")
    abl_cmp, abl_stats = comparison_tables(data, ABL_PAIRS, (1,), ("image_auroc", "pixel_auroc"),
                                           "ablation-pairs", "the ablation comparisons of this table",
                                           heading="Ablation comparisons")
    sections = [
        ("Main results", main_tables(data, cats)),
        ("Per category", per_category_tables(data, cats, "image_auroc")
         + per_category_tables(data, cats, "pixel_auroc")),
        ("Textures and objects", texture_object_table(data, cats)),
        ("Per defect type", defect_type_table(data, cats)),
        ("Ablations", ablation_table(data, cats) + abl_cmp),
        ("Paired comparisons", main_cmp),
        ("L2 model selection", selection_tables(info, cats)),
        ("CPU time", timing_table(timing, args.out)),
    ]
    md = [f"# Results: {args.dataset}", "", "Generated by `extension/report.py`; do not edit by hand.", ""]
    tex = ["% Generated by extension/report.py. Needs \\usepackage{booktabs}.", ""]
    for name, tables in sections:
        if not tables:
            continue
        md += [f"## {name}", ""]
        for t in tables:
            md.append(t.md())
            tex.append(t.tex())
    figs = [] if args.no_figures else make_figures(data, cats, info, rep / "figures", args.out, args.data_root)
    if figs:
        md += ["## Figures", ""] + [f"![{f.stem}](figures/{f.stem}.png)" for f in figs] + [""]
    (rep / "tables.md").write_text("\n".join(md), encoding="utf-8")
    (rep / "tables.tex").write_text("\n".join(tex), encoding="utf-8")
    (rep / "stats.json").write_text(json.dumps({"comparisons": main_stats, "ablations": abl_stats},
                                               indent=1, default=float), encoding="utf-8")
    write_per_category_csv(data, cats, rep / "per_category.csv")
    print(f"written: {rep} ({sum(len(t) for _, t in sections)} tables, {len(figs)} figures)")


if __name__ == "__main__":
    main()
