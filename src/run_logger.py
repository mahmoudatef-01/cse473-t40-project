import json
import os
import subprocess
from datetime import datetime, timezone

def get_git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"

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