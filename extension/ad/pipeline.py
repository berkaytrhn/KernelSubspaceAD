"""Running jobs: features per category, one model per row, maps, metrics, results and logs.

Work is grouped so that nothing is computed twice:
    per category       test features (handcrafted, and per DINOv2 backbone), masks
    per seed           features of the 4 drawn normal images and all their views
    per shot setting   normalisation (fitted on the normal patches of that row only)
    per job            fit, score, map, metrics, one row in results.csv, one job log
A failed job is logged with its traceback and the run goes on with the next job.
"""

import csv
import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .data import (choose_shots, evenly_spaced, holdout_rows_mask, holdout_views, load_mask, load_rgb, rotate,
                   stable_seed, view_angles)
from .explog import JobLog, utc_now
from .features import HandcraftedExtractor, Normalizer
from .jobs import ABLATIONS, Job
from .models import B1, B2, C1, C2, L1, FitContext
from .mppca import L2
from .results import append_row, latest, read_rows
from .scoring import anomaly_map, evaluate, image_score, invalid_reason

EXEC_ORDER = ("B1", "B2", "C2", "L1a", "L2M1", "L2", "L1b", "C1")  # L2 before L1b (L1b uses L2's M)


@dataclass(frozen=True)
class Protocol:
    rotation: str = "random"        # random (SubspaceAD) | even (old extension scripts)
    n_rot: int = C.N_ROT
    border: str = C.BORDER
    shot_draw: str = "nested"       # nested: draw 4, use the first k | legacy: old scripts
    families: tuple = C.FAMILIES
    norm: str = "balanced"
    M_grid: tuple = C.M_GRID
    q_grid: tuple = C.Q_GRID
    em_max_steps: int = C.EM_MAX_STEPS
    limit: int | None = None        # test images per category (debugging and smoke test only)

    @classmethod
    def legacy(cls, **kw):
        """Settings of the old extension scripts, only to check that the new code reproduces them."""
        return cls(rotation="even", n_rot=8, shot_draw="legacy", families=("gabor", "lbp", "color"),
                   norm="zscore", **kw)

    @classmethod
    def smoke(cls):
        return cls(M_grid=(1, 2), q_grid=(8, 16), em_max_steps=20, limit=10)


class Paths:
    def __init__(self, out, pod, dataset, sub=None):
        self.pod_dir = Path(out) / "pods" / pod
        self.base = self.pod_dir / sub if sub else self.pod_dir
        self.data_dir = self.base / dataset
        self.results = self.data_dir / "results.csv"
        self.image_scores = self.data_dir / "image_scores.csv"
        self.logs = self.data_dir / "logs"
        self.maps = self.data_dir / "maps"
        self.heartbeat = self.base / "heartbeat.json"
        self.runs = self.base / "runs.jsonl"
        self.status = self.base / "study_status.md"

    def create(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class Engine:
    dataset: object                  # data.Dataset
    protocol: Protocol
    paths: Paths
    device: str
    console: object
    pod: str = "pod1"
    code_hash: str = ""
    heartbeat: object = None
    fail_fast: bool = False
    on_job_done: object = None       # callback after every job (status file)
    deep_cache: dict = field(default_factory=dict)
    counter: list = field(default_factory=lambda: [0, 0])  # done, total in this invocation

    def run(self, jobs):
        self.counter[1] = len(jobs)
        by_cat = {}
        for j in jobs:
            by_cat.setdefault(j.category, []).append(j)
        for cat, cat_jobs in by_cat.items():
            CategoryRunner(self, cat).run(cat_jobs)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def dino(self, name):
        if name not in self.deep_cache:
            from .deep import DinoFeatures
            cfg = C.DINO[name]
            self.console.info(f"loading {cfg['model_id']} on {self.device}")
            self.deep_cache[name] = DinoFeatures(cfg["model_id"], cfg["res"], cfg["layers"], self.device, cfg["half"])
        return self.deep_cache[name]


class CategoryRunner:
    def __init__(self, engine, category):
        self.E, self.cat = engine, category
        self.P = engine.protocol
        ds = engine.dataset
        self.items = evenly_spaced(ds.test_items(category), self.P.limit)
        self.types = np.array([it.dtype for it in self.items])
        self.train_paths = ds.train_paths(category)
        self._masks = None
        self._hc_test = None
        self._hc_train = {}     # seed -> (features (views, 961, D), meta)
        self._norm = {}         # (seed, shots, variant) -> (X, Xte, normaliser info)
        self._deep_test = {}
        self._deep_train = {}
        self.chosen_M = {}      # (shots, seed) -> M chosen by L2 in this run
        self.extractor = HandcraftedExtractor(self.P.families)

    # ---------------------------------------------------------------- data
    @property
    def masks(self):
        if self._masks is None:
            self._masks = np.stack([load_mask(it.mask, C.IMG_SIZE) for it in self.items])
        return self._masks

    def shots(self, seed, k):
        if self.P.shot_draw == "legacy":
            return choose_shots(self.train_paths, seed, legacy_k=k)
        return choose_shots(self.train_paths, seed)[:k]

    def views(self, seed, n_images, size):
        """Normal images and their views, shot-major, so k shots are a prefix of the list."""
        out, meta = [], []
        paths = self.shots(seed, n_images)
        for si, p in enumerate(paths):
            img = load_rgb(p, size)
            angles = view_angles(self.cat, seed, si, self.P.rotation, self.P.n_rot)
            for vi, a in enumerate(angles):
                out.append(rotate(img, a, self.P.border))
                meta.append((si, vi, float(a)))
        return out, np.array(meta), [p.name for p in paths]

    def hc_test(self):
        if self._hc_test is None:
            feats = [self.extractor(load_rgb(it.path, C.IMG_SIZE)) for it in self.items]
            self._hc_test = np.stack(feats)  # (n, 961, D)
        return self._hc_test

    def hc_train(self, seed, n_images):
        key = (seed, n_images)
        if key not in self._hc_train:
            imgs, meta, names = self.views(seed, n_images, C.IMG_SIZE)
            self._hc_train[key] = (np.stack([self.extractor(im) for im in imgs]), meta, names)
        return self._hc_train[key]

    def split_mask(self, meta, k, grid):
        """Held-out rows for L2's selection: neighbouring angles per normal image, or a band of
        patch rows when there are no rotations."""
        sel = meta[:, 0] < k
        meta = meta[sel]
        held = np.zeros(len(meta), dtype=bool)
        if len(meta) == k:  # one view per image: hold out a band of patch rows
            return np.tile(holdout_rows_mask(grid), k)
        for si in range(k):
            idx = np.flatnonzero(meta[:, 0] == si)
            held[idx[holdout_views(meta[idx, 2])]] = True
        return np.repeat(held, grid * grid)

    def normalized(self, seed, k, variant):
        key = (seed, k, variant)
        if key not in self._norm:
            n_draw = k if self.P.shot_draw == "legacy" else C.DRAW
            feats, meta, names = self.hc_train(seed, n_draw)
            n_views = int((meta[:, 0] < k).sum())
            X_raw = feats[:n_views].reshape(-1, feats.shape[-1])
            if variant:
                norm_mode, fams = ABLATIONS[variant]
            else:
                norm_mode, fams = self.P.norm, None
            normer = Normalizer(norm_mode, fams).fit(X_raw, self.extractor.family)
            Xte = normer.transform(self.hc_test().reshape(-1, feats.shape[-1]))
            self._norm[key] = (normer.transform(X_raw), Xte, normer.info, meta, names[:k])
            if len(self._norm) > 4:  # keep memory bounded
                self._norm.pop(next(iter(self._norm)))
        return self._norm[key]

    # ---------------------------------------------------------------- jobs
    def run(self, jobs):
        hc = [j for j in jobs if j.block in ("main", "ablation")]
        deep = [j for j in jobs if j.block == "reference"]
        timing = [j for j in jobs if j.block == "timing"]
        rank = {m: i for i, m in enumerate(EXEC_ORDER)}
        hc.sort(key=lambda j: (j.seed, j.shots, j.block != "main", rank.get(j.model, 99), j.variant))
        for job in hc:
            self.run_job(job, self.prepare_handcrafted)
        for job in sorted(deep, key=lambda j: (j.model, j.seed, j.shots)):
            self.run_job(job, self.prepare_deep)
        if timing:
            from .timing import run_timing
            run_timing(self, timing)

    def prepare_handcrafted(self, job):
        X, Xte, ninfo, meta, names = self.normalized(job.seed, job.shots, job.variant)
        grid = self.extractor.grid
        split = self.split_mask(meta, job.shots, grid) if job.model in ("L2", "L2M1") else None
        return dict(X=X, Xte=Xte, grid=grid, split=split, norm=ninfo, train_images=names)

    def prepare_deep(self, job):
        dino = self.E.dino(job.model)
        bs = 8 if str(self.E.device).startswith("cuda") else 1
        if job.model not in self._deep_test:
            feats = []
            for i in range(0, len(self.items), bs):
                feats.append(dino([load_rgb(it.path, dino.res) for it in self.items[i:i + bs]]))
            self._deep_test = {job.model: torch.cat(feats).reshape(-1, dino.dim)}  # one backbone at a time
        n_draw = job.shots if self.P.shot_draw == "legacy" else C.DRAW
        key = (job.model, job.seed, n_draw)
        if key not in self._deep_train:
            imgs, meta, names = self.views(job.seed, n_draw, dino.res)
            feats = [dino(imgs[i:i + bs]) for i in range(0, len(imgs), bs)]
            self._deep_train = {key: (torch.cat(feats), meta, names)}
        feats, meta, names = self._deep_train[key]
        n_views = int((meta[:, 0] < job.shots).sum())
        X = feats[:n_views].reshape(-1, dino.dim)
        return dict(X=X, Xte=self._deep_test[job.model], grid=dino.grid, split=None,
                    norm={"mode": "center", "dim": dino.dim, **dino.info}, train_images=names[:job.shots])

    def make_model(self, job):
        P = self.P
        if job.model in ("B1", "DINO-S", "DINO-G"):
            return B1()
        if job.model == "B2":
            return B2()
        if job.model == "C2":
            return C2()
        if job.model == "C1":
            return C1()
        if job.model == "L1a":
            return L1(name="L1a")
        if job.model == "L1b":
            M = self.chosen_M.get((job.shots, job.seed)) or self._M_from_results(job)
            if M is None:
                raise RuntimeError("L1b needs the M chosen by L2 for the same row, and that L2 row is missing")
            return L1(K=M, name="L1b")
        if job.model == "L2":
            return L2(P.M_grid, P.q_grid, name="L2", max_steps=P.em_max_steps)
        if job.model == "L2M1":
            return L2((1,), P.q_grid, name="L2M1", max_steps=P.em_max_steps)
        raise ValueError(job.model)

    def _M_from_results(self, job):
        jid = replace(job, block="main", model="L2", variant="").id
        row = latest(read_rows([self.E.paths.results])).get(jid)
        return int(row["M"]) if row and row["status"] == "ok" and row["M"] else None

    def run_job(self, job, prepare):
        E = self.E
        jl = JobLog(E.paths.logs, job, E.console, E.heartbeat)
        jl.start(protocol=asdict(self.P), device=str(E.device), pod=E.pod, code_hash=E.code_hash)
        row = {"job_id": job.id, "dataset": job.dataset, "block": job.block, "model": job.model,
               "variant": job.variant, "category": job.category, "shots": job.shots, "seed": job.seed,
               "n_test": len(self.items), "device": str(E.device), "pod": E.pod, "code_hash": E.code_hash,
               "log_file": jl.jsonl.relative_to(E.paths.base).as_posix()}
        status, reason, metrics, maps, img = "failed", None, {}, None, None
        try:
            with jl.stage("prepare"):
                d = prepare(job)
            jl.event("data", n_train_patches=int(d["X"].shape[0]), n_test_patches=int(d["Xte"].shape[0]),
                     grid=d["grid"], train_images=d["train_images"], normalisation=d["norm"],
                     heldout_patches=None if d["split"] is None else int(d["split"].sum()))
            row.update(n_train_patches=int(d["X"].shape[0]), train_images=d["train_images"],
                       dim_raw=d["norm"].get("dim_raw", d["norm"].get("dim")),
                       dim_kept=d["norm"].get("dim_kept", d["norm"].get("dim")))
            ctx = FitContext(E.device, seed=stable_seed(job.dataset, job.category, job.model, job.variant,
                                                         job.shots, job.seed),
                             rff_seed=stable_seed("rff", job.dataset, job.category, job.shots, job.seed), log=jl.event)
            model = self.make_model(job)
            with jl.stage("fit"):
                model.fit(d["X"], ctx, d["split"]) if job.model in ("L2", "L2M1") else model.fit(d["X"], ctx)
            if job.model in ("L2", "L2M1"):
                if job.model == "L2":
                    self.chosen_M[(job.shots, job.seed)] = model.info["M"]
                jl.event("selection", **model.record)
            jl.event("model", **model.info)
            row.update({k: model.info.get(k) for k in ("pca_q", "rff_sigma", "K", "M", "q", "M_bic", "q_bic",
                                                       "em_steps", "ll_drops")})
            row["select_s"] = model.info.get("select_s")
            with jl.stage("score"):
                s = model.score(d["Xte"]).reshape(len(self.items), -1)
            with jl.stage("maps"):
                maps = np.stack([anomaly_map(si, d["grid"]) for si in s])
                img = np.array([image_score(m) for m in maps])
            reason = model.invalid or invalid_reason(img, maps)
            if reason:
                status = "invalid"
                jl.event("invalid", reason=reason)
            else:
                with jl.stage("metrics"):
                    metrics = evaluate(maps, self.masks, img, self.types, E.device)
                status = "ok"
            self.save_outputs(job, img, maps)
        except Exception as exc:  # the run goes on; the row says what happened
            reason = f"{type(exc).__name__}: {exc}"
            jl.failed(exc)
            if E.fail_fast:
                raise
        total = jl.finish(status, metrics=metrics, reason=reason)
        st = jl.stages
        row.update(status=status, reason=reason, total_s=total, fit_s=st.get("fit"), score_s=st.get("score"),
                   metrics_s=st.get("metrics"), finished_utc=utc_now(),
                   s_per_test_image=(st.get("score", 0) + st.get("maps", 0)) / max(1, len(self.items)),
                   **{k: metrics.get(k) for k in ("image_auroc", "image_aupr", "pixel_auroc", "aupro",
                                                  "per_type_auroc")})
        append_row(E.paths.results, row)
        E.counter[0] += 1
        if E.heartbeat:
            E.heartbeat.job_finished(job, status, total)
        eta = E.heartbeat.eta_hours() if E.heartbeat else None
        msg = (f"[{E.counter[0]}/{E.counter[1]}] {job.id} {status}"
               + (f" img {100 * metrics['image_auroc']:.1f} pix {100 * metrics['pixel_auroc']:.1f}"
                  f" pro {100 * metrics['aupro']:.1f}" if status == "ok" else f" ({reason})")
               + f" {total:.0f}s" + (f" | ETA {eta:.1f} h" if eta is not None else ""))
        E.console.info(msg)
        if E.on_job_done:
            E.on_job_done()

    def save_outputs(self, job, img, maps):
        """Per-image scores for every row (re-computing image metrics, failure analysis);
        full anomaly maps only for 1 shot, seed 42 (figures)."""
        path = self.E.paths.image_scores
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["job_id", "image", "type", "score"])
            for it, s in zip(self.items, img):
                w.writerow([job.id, it.rel, it.dtype, f"{s:.6g}"])
        if job.shots == C.SAVE_MAPS["shots"] and job.seed == C.SAVE_MAPS["seed"] and job.block in C.SAVE_MAPS["blocks"]:
            self.E.paths.maps.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.E.paths.maps / f"{job.slug}.npz", maps=maps.astype(np.float16), scores=img,
                                types=self.types, paths=np.array([it.rel for it in self.items]),
                                category=job.category, dataset=job.dataset,
                                data_root=str(Path(self.E.dataset.root).resolve()), img_size=C.IMG_SIZE)


def describe(jobs):
    out = {}
    for j in jobs:
        out.setdefault(j.block, {}).setdefault(j.model + (f"-{j.variant}" if j.variant else ""), 0)
        out[j.block][j.model + (f"-{j.variant}" if j.variant else "")] += 1
    return json.dumps(out, indent=1)
