# Handcrafted features and learned subspace models for few-shot anomaly detection

CMP730 final project, built on SubspaceAD. The plan is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Quick start

On the PC (checks, reproduction, report):

```bash
python extension/tests/run_tests.py          # 28 checks, about 20 s on a CPU
python extension/run.py --reproduce          # old B1 / DINOv2-small numbers (passed 18 Dec)
python extension/run.py --dry-run            # the full run plan, nothing computed
python extension/status.py                   # progress of all pods -> extension_results/final/study_status.md
python extension/report.py                   # tables, statistics, figures -> extension_results/final/report/mvtec/
```

On the pod (vast.ai, RTX 4090): see [docs/POD_AND_SYNC.md](docs/POD_AND_SYNC.md).

```bash
POD=pod1 bash extension/pod/setup_pod.sh     # packages, MVTec, DINOv2 weights, tests, smoke test
POD=pod1 bash extension/pod/start_run.sh     # the whole study, resumable, in tmux
```

`run.py` options: `--dataset mvtec|visa`, `--data-root`, `--pod`, `--blocks main,ablation,reference,timing`, `--models B1,L2,...`, `--categories ...`, `--shard i/n`, `--shots`, `--seeds`, `--device`, `--smoke`, `--dry-run`, `--fail-fast`, `--limit` (debugging).

## Documents

| File | What it is for |
| --- | --- |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What we do, in which order, and what is done |
| [docs/theoretical_background.md](docs/theoretical_background.md) | Why the features and models work, from the ground up |
| [docs/ABLATIONS.md](docs/ABLATIONS.md) | Why each comparison and ablation is made, how, and how to read it |
| [docs/POD_AND_SYNC.md](docs/POD_AND_SYNC.md) | Renting the pod, setup, Syncthing (pod → PC), running, recovering |
| [docs/LOGGING.md](docs/LOGGING.md) | Every file and field the runs record |
| [docs/study_notes.md](docs/study_notes.md) | Your notes (not synced, never overwritten) |

## Code

```
run.py, status.py, report.py     the three commands
ad/config.py                     every protocol number (seeds, rotations, tau, grids, DINOv2 settings)
ad/data.py                       MVTec and VisA, shots, rotations, held-out views, masks
ad/features.py                   Gabor, LBP, Lab colour, HOG; z-score, family balancing
ad/deep.py                       DINOv2 features (references)
ad/linalg.py, ad/models.py       PCA helpers; B1, B2, L1a, L1b, C1, C2
ad/mppca.py                      L2 and L2 (M = 1): MPPCA, EM, held-out choice of M and q
ad/scoring.py                    maps, image score, AUROC, AUPR, AUPRO
ad/jobs.py, ad/pipeline.py       the run plan; running it with feature caches
ad/results.py, ad/explog.py      results.csv with resume; experiment logs, heartbeat
ad/status.py, ad/timing.py       study_status.md; CPU time per image
ad/stats.py, ad/figures.py       paired statistics; report figures
ad/reproduce.py                  the Phase 1 check against the old scripts
pod/                             setup_pod.sh, start_run.sh, syncthing_setup.py, push_code.ps1, requirements.txt
tests/                           run_tests.py (plain Python; also works with pytest)
```

Results go to `extension_results/final/` (not tracked by git).
