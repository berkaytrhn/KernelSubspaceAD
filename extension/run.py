"""One command for every experiment of the study.

Rows already in this pod's results.csv are skipped and failed rows are retried, so the same
command resumes an interrupted run. Run from the repository root.

Examples
    python extension/run.py --smoke                        # ~5 min check of everything (do this first)
    python extension/run.py --dry-run                      # what would run, nothing is computed
    python extension/run.py --reproduce                    # old B1 and DINOv2-small numbers (Phase 1)
    python extension/run.py --pod pod1                     # the whole required MVTec plan on this machine
    python extension/run.py --pod pod1 --shard 1/3         # one third of the categories (several pods)
    python extension/run.py --pod pod1 --categories bottle tile --blocks main
    python extension/run.py --pod pod1 --dataset visa --data-root datasets/VisA_pytorch/1cls   # optional

Outputs (extension_results/final/pods/<pod>/, the folder Syncthing sends to your PC)
    <dataset>/results.csv        one row per job
    <dataset>/image_scores.csv   image score of every test image, every job
    <dataset>/maps/              anomaly maps, 1 shot and seed 42 only
    <dataset>/logs/              one .jsonl + .log per job
    runs.jsonl, run_<time>.log   every invocation, with machine and code version
    heartbeat.json               updated every minute while running
    study_status.md              what is done and how to resume, rebuilt after every job
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from ad import config as C  # noqa: E402
from ad import reproduce, status  # noqa: E402
from ad.data import DATASETS, get_dataset  # noqa: E402
from ad.explog import Heartbeat, append_jsonl, code_hash, provenance, setup_console, utc_now  # noqa: E402
from ad.jobs import BLOCKS, OPTIONAL, REQUIRED, category_weight, plan, split_categories  # noqa: E402
from ad.pipeline import Engine, Paths, Protocol, describe  # noqa: E402
from ad.results import done_ids  # noqa: E402

SMOKE_CATEGORIES = {"mvtec": ["bottle", "transistor"], "visa": ["candle", "capsules"]}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="mvtec", choices=sorted(DATASETS))
    p.add_argument("--data-root", default=None, help="default: datasets/mvtec-ad or datasets/VisA_pytorch/1cls")
    p.add_argument("--out", default="extension_results/final")
    p.add_argument("--pod", default="pod1", help="name of this machine; results go to <out>/pods/<pod>/")
    p.add_argument("--blocks", default=None, help=f"comma list of {','.join(BLOCKS)} (default: the plan for the dataset)")
    p.add_argument("--models", default=None, help="comma list, e.g. B1,L2,DINO-G (default: all)")
    p.add_argument("--categories", nargs="+", default=["all"])
    p.add_argument("--shard", default=None, help="i/n: run the i-th of n balanced category groups")
    p.add_argument("--shots", nargs="+", type=int, default=list(C.SHOTS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    p.add_argument("--device", default="auto", help="auto, cuda, cuda:1 or cpu")
    p.add_argument("--limit", type=int, default=None, help="test images per category (debugging; separate folder)")
    p.add_argument("--smoke", action="store_true", help="small end-to-end check, separate folder")
    p.add_argument("--reproduce", action="store_true",
                   help="old scripts' settings on bottle, tile, transistor; compares with their numbers")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--fail-fast", action="store_true", help="stop at the first failed job (debugging)")
    return p.parse_args()


def main():
    args = parse_args()
    ds = get_dataset(args.dataset, args.data_root)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.backends.cuda.matmul.allow_tf32 = False   # exact float32 products (kNN)
    torch.backends.cudnn.allow_tf32 = False

    blocks = tuple(args.blocks.split(",")) if args.blocks else REQUIRED.get(args.dataset) or OPTIONAL[args.dataset]
    models = tuple(args.models.split(",")) if args.models else None
    cats = ds.categories() if args.categories == ["all"] else args.categories
    if args.smoke:
        cats = SMOKE_CATEGORIES[args.dataset] if args.categories == ["all"] else cats
        args.seeds, args.shots = [42], [1, 2]
    if args.reproduce:
        if args.dataset != "mvtec":
            sys.exit("--reproduce compares with the old MVTec results only")
        cats = list(reproduce.CATEGORIES) if args.categories == ["all"] else cats
    missing = sorted(set(cats) - set(ds.categories()))
    if missing:
        sys.exit(f"categories not found in {ds.root}: {missing}")
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        weights = {c: category_weight(args.dataset, c, len(ds.test_items(c))) for c in cats}
        groups, load = split_categories(weights, n)
        cats = groups[i - 1]
        print(f"shard {i}/{n}: {cats} (relative load {load[i - 1]:.2f} of {sum(load):.2f})")

    if args.reproduce:
        proto, sub = Protocol.legacy(limit=args.limit), "_reproduce"
    elif args.smoke:
        proto, sub = Protocol.smoke(), "_smoke"
    else:
        proto, sub = Protocol(limit=args.limit), ("_debug" if args.limit else None)
    paths = Paths(args.out, args.pod, args.dataset, sub)
    if args.reproduce:
        jobs = reproduce.jobs(args.dataset, cats)
    else:
        jobs = plan(args.dataset, cats, blocks, models, tuple(args.shots), tuple(args.seeds))
    done = done_ids([paths.results])
    todo = [j for j in jobs if j.id not in done]

    print(f"{args.dataset}: {len(cats)} categories, {len(jobs)} jobs in the plan, {len(jobs) - len(todo)} finished, "
          f"{len(todo)} to run on {device}. Output: {paths.base}")
    print(describe(todo))
    if args.reproduce and not todo and not args.dry_run:
        reproduce.compare(paths.results, cats, print)
    if args.dry_run or not todo:
        return
    if device == "cpu" and not args.smoke and "main" in blocks:
        print("WARNING: no GPU. L2's float64 EM will take days on a CPU.")

    paths.create()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    console = setup_console(paths.base / f"run_{stamp}.log")
    chash = code_hash()
    append_jsonl(paths.runs, {"event": "run_start", "utc": utc_now(), **provenance(args.pod, sys.argv),
                              "dataset": args.dataset, "categories": cats, "blocks": blocks, "jobs_to_run": len(todo)})
    hb = Heartbeat(paths.heartbeat, args.pod, len(todo)).start(Counter(j.model for j in todo))

    def update_status():
        if sub is None:
            try:
                status.write(args.out, paths.status, scope=f"pod {args.pod}", pods=[args.pod])
            except Exception as exc:  # the status file must never stop a run
                console.info(f"status file not updated: {exc!r}")

    engine = Engine(ds, proto, paths, device, console, pod=args.pod, code_hash=chash, heartbeat=hb,
                    fail_fast=args.fail_fast, on_job_done=update_status)
    t0 = time.perf_counter()
    ended = "finished"
    try:
        engine.run(todo)
    except KeyboardInterrupt:
        ended = "interrupted"
        raise
    except Exception:
        ended = "crashed"
        raise
    finally:
        hb.stop()
        append_jsonl(paths.runs, {"event": "run_end", "utc": utc_now(), "how": ended,
                                  "hours": (time.perf_counter() - t0) / 3600, "jobs_done": engine.counter[0]})
        update_status()
        console.info(f"run {ended} after {(time.perf_counter() - t0) / 3600:.2f} h, {engine.counter[0]} jobs")
        if args.smoke:
            smoke_summary(paths, console)
        if args.reproduce:
            reproduce.compare(paths.results, cats, console.info)


def smoke_summary(paths, console):
    from ad.results import latest, read_rows
    rows = latest(read_rows([paths.results]))
    bad = [r for r in rows.values() if r["status"] == "failed"]
    console.info("smoke test summary (reduced grid and 10 test images: the numbers are not results):")
    for r in rows.values():
        console.info(f"  {r['status']:8s} {r['job_id']:55s} img {r['image_auroc'] or '-':>8s} "
                     f"total {float(r['total_s'] or 0):6.1f}s")
    console.info("SMOKE TEST " + ("FAILED: " + ", ".join(r["job_id"] for r in bad) if bad else "PASSED"))


if __name__ == "__main__":
    main()
