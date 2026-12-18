"""The experiment plan: every result row the roadmap needs, as data.

One job = one row of results.csv = one model on one category, shot setting and seed.
study_status.md, the runner and the report all read the plan from here.

Blocks:
    main       8 handcrafted models x 3 shot settings x 5 seeds x all categories
    ablation   B1 variants, 1 shot, 5 seeds (the balanced B1 with all families is in main)
    reference  DINOv2-small and DINOv2-giant + PCA, same shots and seeds
    timing     CPU time per test image for every model, one setting, on one machine
"""

from dataclasses import dataclass

from . import config as C

MAIN_MODELS = ("B1", "B2", "L1a", "L1b", "L2", "L2M1", "C1", "C2")
REFERENCE_MODELS = tuple(C.DINO)                       # DINO-S, DINO-G
ABLATIONS = {                                           # variant -> (normalisation, families)
    "plain": ("zscore", C.FAMILIES),
    "nohog": ("balanced", ("gabor", "lbp", "color")),
    "gabor": ("balanced", ("gabor",)),
    "lbp": ("balanced", ("lbp",)),
    "color": ("balanced", ("color",)),
    "hog": ("balanced", ("hog",)),
}
TIMING_SETTING = dict(category={"mvtec": "bottle", "visa": "candle"}, shots=1, seed=42)
BLOCKS = ("main", "ablation", "reference", "timing")
REQUIRED = {"mvtec": ("main", "ablation", "reference", "timing")}  # VisA: optional (Phase 6)
OPTIONAL = {"visa": ("main", "reference")}


@dataclass(frozen=True, order=True)
class Job:
    dataset: str
    block: str
    category: str
    model: str
    variant: str
    shots: int
    seed: int

    @property
    def id(self):
        v = f"-{self.variant}" if self.variant else ""
        return f"{self.dataset}/{self.block}/{self.model}{v}/{self.category}/k{self.shots}/s{self.seed}"

    @property
    def slug(self):
        return self.id.replace("/", "__")

    @property
    def is_deep(self):
        return self.model in C.DINO


def plan(dataset, categories, blocks=BLOCKS, models=None, shots=C.SHOTS, seeds=C.SEEDS):
    """All jobs for these categories, in the order they should run."""
    jobs = []
    for cat in categories:
        if "main" in blocks:
            jobs += [Job(dataset, "main", cat, m, "", k, s) for s in seeds for k in shots for m in MAIN_MODELS
                     if models is None or m in models]
        if "ablation" in blocks:
            jobs += [Job(dataset, "ablation", cat, "B1", v, 1, s) for s in seeds for v in ABLATIONS
                     if (models is None or "B1" in models) and 1 in shots]
        if "reference" in blocks:
            jobs += [Job(dataset, "reference", cat, m, "", k, s) for m in REFERENCE_MODELS for s in seeds for k in shots
                     if models is None or m in models]
    if "timing" in blocks:
        t = TIMING_SETTING
        cat = t["category"].get(dataset)
        if cat in categories:
            jobs += [Job(dataset, "timing", cat, m, "", t["shots"], t["seed"])
                     for m in MAIN_MODELS + REFERENCE_MODELS if models is None or m in models]
    return jobs


def category_weight(dataset, category, n_test):
    """Rough relative cost of one category, for splitting categories over pods.
    L2's selection costs the same for every rotated category; the test set adds the rest."""
    base = 0.15 if category in C.NO_ROTATE else 1.0
    return base + n_test / 400.0


def split_categories(weights, n_shards):
    """Greedy balanced split: heaviest category to the lightest shard. Deterministic."""
    shards = [[] for _ in range(n_shards)]
    load = [0.0] * n_shards
    for cat, w in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(n_shards), key=lambda j: (load[j], j))
        shards[i].append(cat)
        load[i] += w
    return [sorted(s) for s in shards], load
