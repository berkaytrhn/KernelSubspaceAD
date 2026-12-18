"""CPU time per test image for every model, on one setting (roadmap Phase 4).

Everything runs on the CPU, also when a GPU is present: load the image, compute its features,
score it, build the map and the image score. 20 test images, 3 repeats, the median is reported.
The fit is timed once. For L2 and L2 (M = 1) the fit uses the (M, q) that the main run chose for
the same setting, so it measures one EM fit, not the whole selection grid (the selection time
is in the main rows). Run it with nothing else running on the machine.
"""

import time

import numpy as np
import torch

from . import config as C
from .data import load_rgb, stable_seed
from .explog import JobLog, utc_now
from .features import Normalizer
from .models import FitContext
from .mppca import MPPCA
from .results import append_row
from .scoring import anomaly_map, image_score

N_IMAGES, REPEATS = 20, 3


class _FixedL2:
    """L2 with a given (M, q): one EM fit, no selection."""

    def __init__(self, M, q):
        self.M, self.q, self.info, self.invalid = M, q, {"M": M, "q": q}, None

    def fit(self, X, ctx):
        self.model = MPPCA(self.M, self.q, "cpu", seed=ctx.seed).fit(X)
        return self

    def score(self, X):
        return (-self.model.log_prob(X)).numpy()


def _chosen(runner, job, model):
    from dataclasses import replace

    from .results import latest, read_rows
    row = latest(read_rows([runner.E.paths.results])).get(replace(job, block="main", model=model).id)
    if row and row["status"] == "ok" and row["M"] and row["q"]:
        return int(float(row["M"])), int(float(row["q"]))
    return None


def run_timing(runner, jobs):
    E = runner.E
    items = runner.items[:N_IMAGES]
    for job in jobs:
        jl = JobLog(E.paths.logs, job, E.console, E.heartbeat)
        jl.start(device="cpu", torch_threads=torch.get_num_threads(), n_images=len(items), repeats=REPEATS)
        row = {"job_id": job.id, "dataset": job.dataset, "block": "timing", "model": job.model, "variant": "",
               "category": job.category, "shots": job.shots, "seed": job.seed, "n_test": len(items),
               "device": "cpu", "pod": E.pod, "code_hash": E.code_hash,
               "log_file": jl.jsonl.relative_to(E.paths.base).as_posix()}
        status, reason, per_image, fit_s = "failed", None, None, None
        try:
            ctx = FitContext("cpu", seed=stable_seed(job.dataset, job.category, job.model, "", job.shots, job.seed),
                             rff_seed=stable_seed("rff", job.dataset, job.category, job.shots, job.seed), log=jl.event)
            t0 = time.perf_counter()
            if job.model in C.DINO:
                from .deep import DinoFeatures
                cfg = C.DINO[job.model]
                dino = DinoFeatures(cfg["model_id"], cfg["res"], cfg["layers"], "cpu", half=False)
                jl.event("model_loaded", seconds=time.perf_counter() - t0)
                t0 = time.perf_counter()
                imgs, meta, _ = runner.views(job.seed, job.shots, dino.res)
                X = torch.cat([dino([im]) for im in imgs]).reshape(-1, dino.dim)
                from .models import B1
                model = B1().fit(X, ctx)
                feat = lambda path: dino([load_rgb(path, dino.res)])[0]  # noqa: E731
                grid = dino.grid
            else:
                t0 = time.perf_counter()
                imgs, meta, _ = runner.views(job.seed, job.shots, C.IMG_SIZE)
                X_raw = np.concatenate([runner.extractor(im) for im in imgs])
                normer = Normalizer(runner.P.norm).fit(X_raw, runner.extractor.family)
                X = normer.transform(X_raw)
                if job.model in ("L2", "L2M1"):
                    mq = _chosen(runner, job, job.model)
                    if mq is None:
                        split = runner.split_mask(meta, job.shots, runner.extractor.grid)
                        model = runner.make_model(job)
                        model.fit(X, ctx, split)
                        jl.event("note", text="no main-run choice found; the fit includes the selection grid")
                    else:
                        model = _FixedL2(*mq).fit(X, ctx)
                else:
                    model = runner.make_model(job)  # L1b takes K from the main L2 row
                    model.fit(X, ctx)
                feat = lambda path: normer.transform(runner.extractor(load_rgb(path, C.IMG_SIZE)))  # noqa: E731
                grid = runner.extractor.grid
            fit_s = time.perf_counter() - t0
            times = []
            for rep in range(REPEATS):
                t1 = time.perf_counter()
                for it in items:
                    s = model.score(feat(it.path))
                    image_score(anomaly_map(s, grid))
                times.append((time.perf_counter() - t1) / len(items))
            per_image = float(np.median(times))
            jl.event("timing", fit_s=fit_s, per_image_repeats=times, per_image_median=per_image, info=model.info)
            status = "ok"
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            jl.failed(exc)
            if E.fail_fast:
                raise
        total = jl.finish(status, reason=reason)
        row.update(status=status, reason=reason, fit_s=fit_s, s_per_test_image=per_image, total_s=total,
                   finished_utc=utc_now())
        append_row(E.paths.results, row)
        E.counter[0] += 1
        if E.heartbeat:
            E.heartbeat.job_finished(job, status, total)
        E.console.info(f"[{E.counter[0]}/{E.counter[1]}] {job.id} {status} "
                       + (f"{per_image:.3f} s per test image on the CPU, fit {fit_s:.1f} s" if status == "ok"
                          else f"({reason})"))
        if E.on_job_done:
            E.on_job_done()
