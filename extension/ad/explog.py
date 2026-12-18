"""Experiment logging, separate from the console output (docs/LOGGING.md lists every field).

Per pod (<out>/pods/<pod>/):
    runs.jsonl          one "run_start" and one "run_end" line per invocation of run.py:
                        command line, machine, GPU, CPU, package versions, code hash
    run_<time>.log      the console output of that invocation
    heartbeat.json      rewritten every minute while run.py is alive (current job, ETA, memory)
Per job (<out>/pods/<pod>/<dataset>/logs/):
    <job>.jsonl         machine-readable events: settings, shots, feature dims, chosen settings,
                        the full (M, q) selection grid, EM traces, stage times, memory, metrics,
                        invalid reason, traceback on failure
    <job>.log           the same, readable
"""

import hashlib
import json
import logging
import math
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

try:
    import psutil
except ImportError:  # optional; peak memory then comes from the OS where possible
    psutil = None

EXT_ROOT = Path(__file__).resolve().parents[1]


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def dumps(obj):
    return json.dumps(obj, default=_json_default, allow_nan=True)


def code_hash(root=EXT_ROOT):
    """Hash of every .py file under extension/. The pod has no git history (only the code is
    copied there), so this is what ties a result row to the exact code that produced it."""
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(str(p.relative_to(root)).replace("\\", "/").encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _ram_gb():
    if psutil:
        return round(psutil.virtual_memory().total / 2 ** 30, 1)
    try:
        kb = int(Path("/proc/meminfo").read_text().split()[1])
        return round(kb / 2 ** 20, 1)
    except (OSError, ValueError, IndexError):
        return None


def _git_commit():
    try:
        out = subprocess.run(["git", "-C", str(EXT_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(EXT_ROOT), "status", "--porcelain", "--", "."],
                               capture_output=True, text=True, timeout=5)
        return (out.stdout.strip() or None), bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def provenance(pod, argv):
    import cv2
    import scipy
    import skimage
    import sklearn

    versions = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                "scipy": scipy.__version__, "sklearn": sklearn.__version__, "skimage": skimage.__version__,
                "opencv": cv2.__version__}
    try:
        import transformers
        versions["transformers"] = transformers.__version__
    except ImportError:
        pass
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"name": p.name, "memory_gb": round(p.total_memory / 2 ** 30, 1),
                         "capability": f"{p.major}.{p.minor}"})
    commit, dirty = _git_commit()
    return {
        "pod": pod, "host": socket.gethostname(), "platform": platform.platform(), "argv": argv,
        "cwd": os.getcwd(), "cpu": _cpu_model(), "cpu_count": os.cpu_count(), "ram_gb": _ram_gb(),
        "torch_threads": torch.get_num_threads(), "cuda": torch.version.cuda, "gpus": gpus,
        "versions": versions, "code_hash": code_hash(), "git_commit": commit, "git_dirty": dirty,
        "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "HF_HOME")},
    }


def setup_console(log_file):
    log = logging.getLogger("ext")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(dumps(obj) + "\n")
        f.flush()


def atomic_write(path, text):
    """Write to a temp file and rename, so Syncthing never sends a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _proc_status(key):
    """Linux: a memory line of /proc/self/status in GiB (VmRSS = now, VmHWM = peak of the process)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 2 ** 20
    except (OSError, ValueError, IndexError):
        pass
    return None


def rss_gb():
    """Resident memory of this process now, in GiB (None if the OS does not tell us)."""
    if psutil:
        return psutil.Process().memory_info().rss / 2 ** 30
    return _proc_status("VmRSS")


def process_peak_gb():
    return _proc_status("VmHWM")


class Heartbeat:
    """Background thread: samples memory every 2 s, rewrites heartbeat.json every minute."""

    def __init__(self, path, pod, total_jobs, interval=60):
        self.path, self.pod, self.interval = Path(path), pod, interval
        self.state = {"pod": pod, "pid": os.getpid(), "host": socket.gethostname(), "run_started": utc_now(),
                      "jobs_this_run": total_jobs, "jobs_done_this_run": 0, "current_job": None,
                      "job_started": None, "last_job": None, "last_status": None}
        self.durations = {}   # model -> list of seconds
        self.remaining = {}   # model -> count of jobs still to run in this invocation
        self.peak_rss = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self, remaining_by_model):
        self.remaining = dict(remaining_by_model)
        self.write()
        self._thread.start()
        return self

    def _loop(self):
        last = time.time()
        while not self._stop.wait(2.0):
            r = rss_gb()
            if r is not None:
                self.peak_rss = max(self.peak_rss, r)
            if time.time() - last >= self.interval:
                self.write()
                last = time.time()

    def job_started(self, job):
        self.state.update(current_job=job.id, job_started=utc_now())
        self.peak_rss = rss_gb() or 0.0

    def job_finished(self, job, status, seconds):
        self.durations.setdefault(job.model, []).append(seconds)
        self.remaining[job.model] = max(0, self.remaining.get(job.model, 1) - 1)
        self.state.update(current_job=None, last_job=job.id, last_status=status,
                          jobs_done_this_run=self.state["jobs_done_this_run"] + 1)
        self.write()

    def eta_hours(self):
        all_d = [d for v in self.durations.values() for d in v]
        if not all_d:
            return None
        fallback = float(np.median(all_d))
        secs = sum(n * (float(np.median(self.durations[m])) if self.durations.get(m) else fallback)
                   for m, n in self.remaining.items())
        return secs / 3600

    def write(self):
        s = dict(self.state, updated_utc=utc_now(), eta_hours=self.eta_hours(),
                 rss_gb=rss_gb(), peak_rss_job_gb=self.peak_rss or None, process_peak_rss_gb=process_peak_gb(),
                 remaining_by_model=self.remaining)
        if torch.cuda.is_available():
            s["gpu_mem_allocated_gb"] = torch.cuda.memory_allocated() / 2 ** 30
            s["gpu_mem_reserved_gb"] = torch.cuda.memory_reserved() / 2 ** 30
        try:
            atomic_write(self.path, json.dumps(s, indent=2, default=_json_default))
        except OSError:
            pass

    def stop(self):
        self._stop.set()
        self.write()


class JobLog:
    """Everything one job wants to remember, as JSON lines plus a readable copy."""

    def __init__(self, log_dir, job, console, heartbeat=None):
        self.job, self.console, self.heartbeat = job, console, heartbeat
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = log_dir / f"{job.slug}.jsonl"
        self.text = log_dir / f"{job.slug}.log"
        self.stages = {}
        self.t0 = time.perf_counter()

    def event(self, name, **fields):
        rec = {"utc": utc_now(), "t": round(time.perf_counter() - self.t0, 3), "event": name, **fields}
        append_jsonl(self.jsonl, rec)
        short = {k: v for k, v in fields.items() if not isinstance(v, (list, dict)) or len(dumps(v)) < 300}
        with open(self.text, "a", encoding="utf-8") as f:
            f.write(f"{rec['utc']} +{rec['t']:.1f}s {name} {dumps(short)}\n")

    __call__ = event

    @contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = self.stages.get(name, 0.0) + time.perf_counter() - t0

    def start(self, **fields):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if self.heartbeat:
            self.heartbeat.job_started(self.job)
        self.event("job_start", job_id=self.job.id, **fields)

    def finish(self, status, **fields):
        mem = {"peak_rss_gb": (self.heartbeat.peak_rss or None) if self.heartbeat else rss_gb(),
               "process_peak_rss_gb": process_peak_gb()}
        if torch.cuda.is_available():
            mem["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        total = time.perf_counter() - self.t0
        self.event("job_end", status=status, stages_s=self.stages, total_s=total, memory=mem, **fields)
        return total

    def failed(self, exc):
        self.event("failed", error=repr(exc), traceback=traceback.format_exc())
