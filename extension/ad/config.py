"""Protocol settings. Every number of the agreed protocol lives here (see docs/ROADMAP.md).

Change a value here and it changes for every model, so comparisons stay fair.
"""

# ---- datasets (category lists fixed here, so the plan and the status file need no data folder)
CATEGORIES = {
    "mvtec": ("bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill",
              "screw", "tile", "toothbrush", "transistor", "wood", "zipper"),
    "visa": ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2",
             "pcb3", "pcb4", "pipe_fryum"),
}

# ---- shots and seeds (SubspaceAD: 5 seeds, k in {1, 2, 4}, shots drawn at random)
SEEDS = (42, 43, 44, 45, 46)
SHOTS = (1, 2, 4)
DRAW = 4  # images drawn per seed; 1, 2 and 4 shots use the first 1, 2 or 4 of them

# ---- images, patches, rotations
IMG_SIZE = 256        # handcrafted features and every anomaly map / mask
WINDOW, STRIDE = 16, 8  # 31 x 31 = 961 patches per image
N_ROT = 30            # random rotations per normal image, plus the unrotated image (SubspaceAD)
ROT_RANGE = (0.0, 345.0)  # SubspaceAD: "random rotations between 0 and 345 degrees"
BORDER = "reflect"    # how rotated corners are filled: "reflect" or "black" (see docs/ABLATIONS.md)
NO_ROTATE = frozenset({"transistor"})  # "misplaced" defects are rotations

# ---- shared post-processing and metrics (SubspaceAD)
TAU = 0.99            # PCA keeps 99% of the variance
BLUR_SIGMA = 4.0      # real Gaussian, sigma 4 px, on the 256 px map
TOP_FRACTION = 0.01   # image score = mean of the top 1% of pixels of the smoothed map
AUPRO_FPR_LIMIT = 0.3
AUPRO_THRESHOLDS = 300

# ---- handcrafted features
FAMILIES = ("gabor", "lbp", "color", "hog")
CONST_STD = 1e-6      # features with a smaller std on the normal patches are dropped

# ---- models
RFF_DIM = 1024        # B2, C2
RFF_SIGMA_SAMPLE = 2000  # patches used for the median heuristic
L1A_MAX_K = 128       # LocalSubspaceAD
L1A_MIN_PER_CLUSTER = 20
KMEANS_STARTS = 3
KMEANS_MAX_ITER = 300
OCSVM_NU = 0.05       # C2
KNN_K = 1             # C1: distance to the nearest normal patch

# ---- L2 (MPPCA) and its selection of M and q
M_GRID = (1, 2, 4, 8, 16)
Q_GRID = (8, 16, 32, 48, 64)
EM_STARTS = 3
EM_MAX_STEPS = 200
EM_TOL = 1e-4                 # change of the mean log-likelihood per patch
EM_VAR_FLOOR = 1e-6           # floor on sigma^2 and eigenvalues, relative to the mean feature variance
SELECT_MAX_PATCHES = 20000
HOLDOUT_VIEWS = 6             # neighbouring rotation angles held out per normal image
HOLDOUT_ROWS = 6              # transistor (no rotations): a band of 6 patch rows is held out

# ---- reference runs with deep features (same shots, rotations, blur, metrics)
DINO = {
    "DINO-S": dict(model_id="facebook/dinov2-with-registers-small", res=448, layers=(-4, -5, -6), half=False),
    "DINO-G": dict(model_id="facebook/dinov2-with-registers-giant", res=672,
                   layers=(-12, -13, -14, -15, -16, -17, -18), half=True),
}

# ---- what is saved
SAVE_MAPS = dict(shots=1, seed=42, blocks=("main", "reference"))  # full maps only here (figures); ~1.5 GB per MVTec run
