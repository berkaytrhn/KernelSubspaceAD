#!/usr/bin/env bash
# One-time setup of a vast.ai pod (Linux, NVIDIA GPU, CUDA 12.4). Run from anywhere:
#
#     POD=pod1 bash extension/pod/setup_pod.sh            # MVTec, models, tests, smoke test
#     POD=pod1 bash extension/pod/setup_pod.sh --visa     # also VisA (optional Phase 6)
#
# Safe to run again: finished steps are skipped (the download resumes where it stopped).
# Steps: Python packages -> CUDA check -> MVTec AD (5 GB, sha256 checked) -> [VisA] ->
#        DINOv2 weights (small 0.1 GB, giant 4.4 GB) -> unit tests -> smoke test (~5 min).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
PY="${PYTHON:-python3}"
POD="${POD:-pod1}"
WITH_VISA=0
SKIP_SMOKE=0
for arg in "$@"; do
  case "$arg" in
    --visa) WITH_VISA=1 ;;
    --no-smoke) SKIP_SMOKE=1 ;;
    *) echo "unknown option $arg"; exit 2 ;;
  esac
done

MVTEC_URL="https://www.mydrive.ch/shares/150996/b52ecdcbf521176e9db9c731f2304b27/download/420938113-1629960298/mvtec_anomaly_detection.tar.xz"
MVTEC_SHA="cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"
VISA_URL="https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"
VISA_SHA="2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"

step() { printf '\n==== %s\n' "$*"; }

download() {  # url, file, sha256
  local url="$1" file="$2" sha="$3"
  mkdir -p "$(dirname "$file")"
  if [ -f "$file.ok" ]; then echo "$file already downloaded and checked"; return; fi
  curl -L --fail --retry 5 --retry-delay 10 -C - -o "$file" "$url"
  echo "checking sha256 ..."
  echo "$sha  $file" | sha256sum -c -
  touch "$file.ok"
}

step "1/7 Python packages ($($PY --version))"
$PY - <<'EOF'
import sys
if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or newer is needed (the code uses X | None type hints)")
EOF
$PY -m pip install --upgrade pip >/dev/null
if $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "keeping the installed torch: $($PY -c 'import torch; print(torch.__version__, "CUDA", torch.version.cuda)')"
else
  echo "no working CUDA torch: installing the CUDA 12.4 build"
  $PY -m pip install torch --index-url https://download.pytorch.org/whl/cu124
fi
$PY -m pip install -r extension/pod/requirements.txt

step "2/7 GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import torch; assert torch.cuda.is_available(), 'torch sees no GPU'; print('torch', torch.__version__, 'on', torch.cuda.get_device_name(0))"

step "3/7 MVTec AD"
if [ -d datasets/mvtec-ad/zipper/ground_truth ]; then
  echo "datasets/mvtec-ad already there"
else
  download "$MVTEC_URL" datasets/downloads/mvtec_anomaly_detection.tar.xz "$MVTEC_SHA"
  mkdir -p datasets/mvtec-ad
  echo "extracting ..."
  tar -xJf datasets/downloads/mvtec_anomaly_detection.tar.xz -C datasets/mvtec-ad
fi
$PY - <<'EOF'
import sys
sys.path.insert(0, "extension")
from ad import config as C
from ad.data import get_dataset
ds = get_dataset("mvtec")
cats = ds.categories()
assert cats == sorted(C.CATEGORIES["mvtec"]), cats
n = sum(len(ds.test_items(c)) for c in cats)
assert n == 1725, f"expected 1725 test images, found {n}"
print(f"MVTec AD ok: {len(cats)} categories, {n} test images")
EOF

step "4/7 VisA (optional)"
if [ "$WITH_VISA" = 1 ]; then
  if [ -d datasets/VisA_pytorch/1cls/pipe_fryum ]; then
    echo "datasets/VisA_pytorch already there"
  else
    download "$VISA_URL" datasets/downloads/VisA_20220922.tar "$VISA_SHA"
    mkdir -p datasets/VisA_20220922
    tar -xf datasets/downloads/VisA_20220922.tar -C datasets/VisA_20220922
    $PY tools/prepare_visa.py --split-type 1cls --data-folder datasets/VisA_20220922 \
        --save-folder datasets/VisA_pytorch --split-file datasets/VisA_20220922/split_csv/1cls.csv
  fi
  $PY -c "import sys; sys.path.insert(0, 'extension'); from ad.data import get_dataset; print('VisA ok:', get_dataset('visa').categories())"
else
  echo "skipped (add --visa)"
fi

step "5/7 DINOv2 weights"
$PY -c "import sys; sys.path.insert(0, 'extension'); from ad import config as C; from ad.deep import prefetch; prefetch([d['model_id'] for d in C.DINO.values()])"

step "6/7 unit tests"
$PY extension/tests/run_tests.py

step "7/7 smoke test"
if [ "$SKIP_SMOKE" = 1 ]; then
  echo "skipped"
else
  $PY extension/run.py --smoke --pod "$POD"
fi

printf '\nSetup done. Next: connect Syncthing (extension/docs/POD_AND_SYNC.md), then start the run:\n'
printf '    POD=%s bash extension/pod/start_run.sh\n' "$POD"
