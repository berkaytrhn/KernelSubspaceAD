"""study_status.md: what is done, what is missing, and how to resume.

Built from three things only: the plan (jobs.py), the result rows (pods/*/<dataset>/results.csv)
and the pods' heartbeat / run history. It is rewritten after every job on the pod, and on the PC
by `python extension/status.py` (which merges all pods). It is never edited by hand; notes go in
extension/docs/study_notes.md.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config as C
from .explog import atomic_write, utc_now
from .jobs import OPTIONAL, REQUIRED, plan
from .results import latest, read_rows

PARTS = {"main": "main grid (8 models)", "ablation": "ablations (B1, 1 shot)",
         "reference": "DINOv2 references", "timing": "CPU time per image"}


def _rows(out_root, dataset, pods):
    files = []
    for pod_dir in sorted(Path(out_root).glob("pods/*")):
        if pods and pod_dir.name not in pods:
            continue
        f = pod_dir / dataset / "results.csv"
        if f.exists():
            files.append(f)
    rows = latest(read_rows(files))
    return rows


def _age(utc):
    try:
        t = datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        mins = (datetime.now(timezone.utc) - t).total_seconds() / 60
        return f"{mins:.0f} min ago" if mins < 120 else f"{mins / 60:.1f} h ago"
    except (TypeError, ValueError):
        return "?"


def _count(jobs, rows):
    c = {"ok": 0, "invalid": 0, "failed": 0, "pending": 0}
    for j in jobs:
        r = rows.get(j.id)
        c[r["status"] if r and r["status"] in c else "pending"] += 1
    return c


def _eta_hours(jobs, rows):
    dur = {}
    for r in rows.values():
        if r["status"] in ("ok", "invalid") and r.get("total_s"):
            try:
                dur.setdefault((r["block"], r["model"]), []).append(float(r["total_s"]))
            except ValueError:
                pass
    pending = [j for j in jobs if j.id not in rows or rows[j.id]["status"] not in ("ok", "invalid")]
    if not pending:
        return 0.0, 0
    if not dur:
        return None, len(pending)
    all_med = float(np.median([d for v in dur.values() for d in v]))
    secs = sum(float(np.median(dur[(j.block, j.model)])) if (j.block, j.model) in dur else all_med for j in pending)
    unknown = sum((j.block, j.model) not in dur for j in pending)
    return secs / 3600, unknown


def build(out_root, scope="all pods", pods=None):
    out_root = Path(out_root)
    L = [f"# Study status ({scope})", "",
         f"Rebuilt {utc_now()} from the plan in `extension/ad/jobs.py` and the result rows. Do not edit: "
         "it is overwritten after every job. Notes go in `extension/docs/study_notes.md`.", ""]

    # ---- pods
    pod_dirs = [p for p in sorted(out_root.glob("pods/*")) if p.is_dir() and (not pods or p.name in pods)]
    L += ["## Pods", "", "| Pod | Last heartbeat | Current job | Done in this run | ETA of this run |",
          "| --- | --- | --- | ---: | ---: |"]
    last_cmd = {}
    for pd in pod_dirs:
        hb = {}
        if (pd / "heartbeat.json").exists():
            try:
                hb = json.loads((pd / "heartbeat.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                hb = {}
        if (pd / "runs.jsonl").exists():
            for line in (pd / "runs.jsonl").read_text(encoding="utf-8").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") == "run_start" and "--smoke" not in ev.get("argv", []):
                    last_cmd[pd.name] = ev.get("argv")
        eta = hb.get("eta_hours")
        L.append(f"| {pd.name} | {_age(hb.get('updated_utc'))} | {hb.get('current_job') or '–'} | "
                 f"{hb.get('jobs_done_this_run', '–')} / {hb.get('jobs_this_run', '–')} | "
                 f"{'–' if eta is None else f'{eta:.1f} h'} |")
    if not pod_dirs:
        L.append("| – | no pod has written results yet | | | |")
    L.append("")

    sections = [("Required", ds, REQUIRED[ds]) for ds in REQUIRED] + [("Optional", ds, OPTIONAL[ds]) for ds in OPTIONAL]
    summary, details = [], []
    for kind, ds, blocks in sections:
        rows = _rows(out_root, ds, pods)
        cats = C.CATEGORIES[ds]
        for b in blocks:
            jobs = plan(ds, cats, blocks=(b,))
            c = _count(jobs, rows)
            summary.append(f"| {kind} | {ds} | {PARTS[b]} | {c['ok']} | {c['invalid']} | {c['failed']} | "
                           f"{c['pending']} | {len(jobs)} |")
        all_jobs = plan(ds, cats, blocks=blocks)
        c = _count(all_jobs, rows)
        eta, unknown = _eta_hours(all_jobs, rows)
        done = c["ok"] + c["invalid"]
        summary.append(f"| **{kind}** | **{ds}** | **all** | **{c['ok']}** | **{c['invalid']}** | **{c['failed']}** | "
                       f"**{c['pending']}** | **{len(all_jobs)}** |")
        if not rows and kind == "Optional":
            continue
        details += [f"## {ds}: {done} of {len(all_jobs)} rows finished ({100 * done / max(1, len(all_jobs)):.0f}%)", ""]
        if eta is not None and c["pending"] + c["failed"]:
            details.append(f"Estimated time left on one GPU: **{eta:.1f} h** (median time of finished rows per "
                           f"model{'' if not unknown else f'; {unknown} rows of models not run yet use the overall median'}).")
            details.append("")
        # by model and shots
        details += ["### By model", "", "| Block | Model | " + " | ".join(f"{k} shot" for k in C.SHOTS) + " |",
                    "| --- | --- | " + " | ".join("---:" for _ in C.SHOTS) + " |"]
        models = {}
        for j in all_jobs:
            if j.block == "timing":
                continue
            models.setdefault((j.block, j.model + (f"-{j.variant}" if j.variant else "")), []).append(j)
        for (b, m), js in models.items():
            cells = []
            for k in C.SHOTS:
                jk = [j for j in js if j.shots == k]
                if not jk:
                    cells.append("–")
                    continue
                ck = _count(jk, rows)
                mark = " ⚠" if ck["failed"] else ""
                cells.append(f"{ck['ok'] + ck['invalid']}/{len(jk)}{mark}")
            details.append(f"| {b} | {m} | " + " | ".join(cells) + " |")
        details.append("")
        # by category
        details += ["### By category", "", "| Category | " + " | ".join(PARTS[b] for b in blocks) + " | Complete |",
                    "| --- | " + " | ".join("---:" for _ in blocks) + " | :---: |"]
        unfinished = []
        for cat in cats:
            cells, complete = [], True
            for b in blocks:
                jb = [j for j in all_jobs if j.category == cat and j.block == b]
                if not jb:
                    cells.append("–")
                    continue
                cb = _count(jb, rows)
                complete &= cb["pending"] == 0 and cb["failed"] == 0
                cells.append(f"{cb['ok'] + cb['invalid']}/{len(jb)}")
            if not complete:
                unfinished.append(cat)
            details.append(f"| {cat} | " + " | ".join(cells) + f" | {'yes' if complete else ''} |")
        details.append("")
        # failed and invalid
        failed = [rows[j.id] for j in all_jobs if j.id in rows and rows[j.id]["status"] == "failed"]
        invalid = [rows[j.id] for j in all_jobs if j.id in rows and rows[j.id]["status"] == "invalid"]
        if failed:
            details += ["### Failed jobs (retried automatically on the next run)", "", "| Job | Reason | Log |",
                        "| --- | --- | --- |"]
            details += [f"| `{r['job_id']}` | {r['reason'][:160]} | `{r['log_file']}` |" for r in failed]
            details.append("")
        if invalid:
            details += ["### Invalid rows (finished, reported as invalid, not as a number)", "", "| Job | Reason |",
                        "| --- | --- |"]
            details += [f"| `{r['job_id']}` | {r['reason']} |" for r in invalid]
            details.append("")
        if unfinished and kind == "Required":
            details += ["### How to resume", ""]
            if last_cmd:
                details += ["Finished rows are skipped and failed rows are retried, so the same command continues "
                            "where the run stopped:", ""]
            for pod, argv in last_cmd.items():
                details += [f"- pod `{pod}`, last command:", "", "  ```bash", f"  python {' '.join(argv)}", "  ```", ""]
            details += [("If a pod is gone, start the unfinished categories on another pod (copy the pod's "
                         "results folder there first if you want its finished rows of these categories kept):")
                        if last_cmd else "Nothing has run yet. Start with (see extension/docs/POD_AND_SYNC.md):", "",
                        "```bash", f"python extension/run.py --dataset {ds} --pod <name> --categories {' '.join(unfinished)}",
                        "```", ""]

    L += ["## Summary", "", "| | Dataset | Part | Done | Invalid | Failed | Pending | Total |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"] + summary + [""]
    L += details
    return "\n".join(L) + "\n"


def write(out_root, path, scope="all pods", pods=None):
    atomic_write(path, build(out_root, scope, pods))
