"""Run records: one JSON file per training run in results/runs/<run_id>.json.

`log_run` is the Milestone 1 writer and is kept unchanged so the M1 code and records still work.
`RunRecord` is the Milestone 2 writer: it loads or creates the file, adds training time across
resumed sessions, and writes atomically so a Colab disconnect can never leave half a file.

Units: `*_acc` fields are percentages (0-100, as in the M1 records); `*_macro_f1` are in [0, 1].
"""
import json
import os
import subprocess
from datetime import datetime, timezone


def get_git_hash() -> str:
    try:
        h = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
        if dirty:
            h += "+dirty"
    except Exception:
        pass
    return h


def log_run(
    run_id: str,
    member: str,
    config: dict,
    seed: int,
    gpu_name: str,
    session_seconds: float,
    peak_gpu_mb: float,
    metrics: dict,
    runs_dir: str = "results/runs",
):
    """Milestone 1 run writer (unchanged)."""
    os.makedirs(runs_dir, exist_ok=True)
    filepath = os.path.join(runs_dir, f"{run_id}.json")

    total_seconds = session_seconds
    if os.path.exists(filepath):
        with open(filepath, "r") as f:
            old_data = json.load(f)
        total_seconds += old_data.get("training_time_seconds", 0.0)

    record = {
        "run_id": run_id,
        "member": member,
        "commit_hash": get_git_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "gpu": gpu_name,
        "training_time_seconds": round(total_seconds, 2),
        "peak_gpu_memory_mb": round(peak_gpu_mb, 2),
        "config": config,
        "metrics": metrics,
    }

    with open(filepath, "w") as f:
        json.dump(record, f, indent=2)


REQUIRED_FIELDS = [
    "run_id", "member", "commit_hash", "config", "seed", "gpu",
    "total_train_time_sec", "peak_gpu_mb", "params", "infer_ms_per_img",
    "best_val_acc", "best_val_macro_f1", "test_acc", "test_macro_f1",
    "steps_to_90pct_val_acc", "status", "failure_notes",
]

# running | completed | diverged | failed | abandoned | benchmark
STATUSES = ("running", "completed", "diverged", "failed", "abandoned", "benchmark")


def _defaults(run_id: str) -> dict:
    d = {k: None for k in REQUIRED_FIELDS}
    d.update(
        run_id=run_id,
        config={},
        total_train_time_sec=0.0,
        peak_gpu_mb=0.0,
        status="running",
        failure_notes="",
        val_history=[],
    )
    return d


class RunRecord:
    """Load-or-create run record. Training time accumulates across sessions."""

    def __init__(self, run_id: str, runs_dir: str = "results/runs"):
        self.run_id = run_id
        self.runs_dir = runs_dir
        self.path = os.path.join(runs_dir, f"{run_id}.json")
        os.makedirs(runs_dir, exist_ok=True)
        self.data = _defaults(run_id)
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                old = json.load(f)
            self.data.update(old)
            # tolerate M1-style key names
            if "total_train_time_sec" not in old and "training_time_seconds" in old:
                self.data["total_train_time_sec"] = old["training_time_seconds"]

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    def update(self, **kwargs):
        self.data.update(kwargs)

    def add_time(self, seconds: float):
        self.data["total_train_time_sec"] = round(float(self.data["total_train_time_sec"]) + float(seconds), 3)

    def note_peak_mb(self, mb: float):
        self.data["peak_gpu_mb"] = round(max(float(self.data["peak_gpu_mb"] or 0.0), float(mb)), 2)

    def save(self):
        self.data["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp, self.path)

    def missing_fields(self) -> list:
        return [k for k in REQUIRED_FIELDS if k not in self.data]


def steps_to_fraction(val_history: list, frac: float = 0.9, ref_acc: float = None):
    """First eval step whose VAL accuracy reaches frac * ref_acc.

    ref_acc defaults to the best VAL accuracy in this history; the optimiser study passes the
    optimiser's best VAL accuracy over its seeds. Returns None if never reached.
    """
    if not val_history:
        return None
    if ref_acc is None:
        ref_acc = max(h["val_acc"] for h in val_history)
    thr = frac * ref_acc
    for h in val_history:
        if h["val_acc"] >= thr:
            return int(h["step"])
    return None
