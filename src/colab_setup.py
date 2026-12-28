"""Helpers shared by the Colab notebooks (05 onwards). `04_backfill.ipynb` keeps its own inline setup.

A notebook first clones the repo (a few lines that must live in the notebook itself, because this
module is inside the repo), then calls `prepare(...)`. Run records, profiles, checkpoints.csv and the
selection file all live on Google Drive so a disconnect never loses them.
"""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

from src.ckpt_registry import drive_file_id, drive_url, sha256_file, upsert_checkpoint_row

MEMBER = "Mahmoud Atef Mohamed"


def prepare(drive: str, npz_name: str = "t40_dataset.npz", vae_rel: str = "checkpoints/vae_run3_z128_best.pt",
            require_cuda: bool = True) -> SimpleNamespace:
    """Paths, local copy of the dataset, checkpoint SHA check, and the dataset loaded into (GPU) memory once."""
    import torch
    from src.data import load_t40

    S = SimpleNamespace(
        DRIVE=drive, MEMBER=MEMBER, VAE_CKPT=f"{drive}/{vae_rel}", CKPT_M1=f"{drive}/checkpoints",
        CKPT_M2=f"{drive}/checkpoints_m2", RUNS_DIR=f"{drive}/results/runs", PROFILES=f"{drive}/results/profiles",
        CKPT_CSV=f"{drive}/results/checkpoints.csv", SELECTION=f"{drive}/results/selection_classifiers.json",
        TABLES=f"{drive}/results/tables", LOCAL_NPZ="/content/t40_dataset.npz",
        OPT_STATE=f"{drive}/results/optim_state", SELECTION_OPT=f"{drive}/results/selection_optimisers.json",
        FIGURES=f"{drive}/results/figures",
    )
    for d in (S.CKPT_M2, S.RUNS_DIR, S.PROFILES, S.TABLES, S.OPT_STATE, S.FIGURES):
        os.makedirs(d, exist_ok=True)
    if not os.path.exists(S.LOCAL_NPZ):
        shutil.copy(f"{drive}/{npz_name}", S.LOCAL_NPZ)       # one copy to local disk, then into RAM once
    if not os.path.exists(S.CKPT_CSV):
        shutil.copy("results/checkpoints.csv", S.CKPT_CSV)    # seed with the M1 rows from the repo
    listed = {r["checkpoint_filename"]: r["sha256_hash"] for r in csv.DictReader(open("results/checkpoints.csv"))}
    assert sha256_file(S.VAE_CKPT) == listed["vae_run3_z128_best.pt"], "vae_run3_z128_best.pt does not match its SHA-256"
    if require_cuda:
        assert torch.cuda.is_available(), "Runtime > Change runtime type > T4 GPU"
    S.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True                     # faster convs; seeded but not bit-exact
    S.D = load_t40(S.LOCAL_NPZ, S.dev)
    print("VAE checkpoint SHA-256 verified |", torch.cuda.get_device_name(0) if S.dev.type == "cuda" else "CPU",
          "| train", tuple(S.D.train_x.shape), "val", tuple(S.D.val_x.shape), "test", tuple(S.D.test_x.shape))
    return S


def train_spec_run(S, tcfg, run: dict, **kw) -> dict:
    """Run one entry of m2_config.trial_runs()/seed_runs() on the labelled TRAIN set it names."""
    from src.trainer import train_run

    D = S.D
    return train_run(run["run_id"], run["spec"], run["opt"], D.train_subset(run["label_pct"]),
                     (D.val_x, D.val_y), (D.test_x, D.test_y), ckpt_dir=S.CKPT_M2, runs_dir=S.RUNS_DIR, cfg=tcfg,
                     seed=run["seed"], device=S.dev, member=S.MEMBER,
                     extra_config={"label_pct": run["label_pct"], "family": run.get("family"), "trial": run.get("trial"),
                                   **run.get("extra", {})}, **kw)


def run_profiling(S, include: str) -> None:
    subprocess.run([sys.executable, "-m", "src.profiling", "--ckpt-dir", S.CKPT_M1, "--ckpt-dir", S.CKPT_M2,
                    "--out-dir", S.PROFILES, "--include", include], check=True)


def _link(path: str, fallback: str) -> str:
    fid = drive_file_id(path)  # never raises: warns and returns None if Drive does not expose user.drive.id
    return drive_url(fid) if fid else fallback


def fill_m1_links(csv_path: str, ckpt_m1: str, member: str = MEMBER) -> None:
    """M1 checkpoints are immutable: only fill in the Drive link; warn if a SHA-256 changed."""
    existing = {r["checkpoint_filename"]: r for r in csv.DictReader(open(csv_path, newline="", encoding="utf-8"))}
    for p in sorted(glob.glob(f"{ckpt_m1}/*_best.pt")):
        fn = os.path.basename(p)
        row = dict(existing.get(fn, {"checkpoint_filename": fn, "model_name": fn, "milestone": "Milestone 1",
                                    "member": member, "commit_hash": ""}))
        sha = sha256_file(p)
        if row.get("sha256_hash") and row["sha256_hash"] != sha:
            print(f"WARNING: {fn} SHA-256 differs from the listed value - M1 checkpoints must not change")
        row["sha256_hash"] = row.get("sha256_hash") or sha
        row["cloud_link"] = _link(p, row.get("cloud_link") or f"GoogleDrive/CSE473_T40/checkpoints/{fn}")
        upsert_checkpoint_row(csv_path, row)


def register_m2_checkpoints(csv_path: str, ckpt_m2: str, runs_dir: str, member: str = MEMBER) -> int:
    """One checkpoints.csv row per <run_id>/best.pt (benchmark runs skipped). Returns the row count."""
    n = 0
    for p in sorted(glob.glob(f"{ckpt_m2}/*/best.pt")):
        run_id = os.path.basename(os.path.dirname(p))
        jpath = os.path.join(runs_dir, f"{run_id}.json")
        if run_id.startswith("bench_") or not os.path.exists(jpath):
            continue
        if os.path.getsize(p) == 0:
            print(f"WARNING: {run_id}/best.pt is empty - not registered; train this run again")
            continue
        rec = json.load(open(jpath, encoding="utf-8"))
        if rec.get("status") == "abandoned":                     # a damaged file kept as evidence, not a model of a table
            continue
        upsert_checkpoint_row(csv_path, {
            "checkpoint_filename": f"{run_id}/best.pt",
            "model_name": f"{rec.get('config', {}).get('model', {}).get('name', 'model')} ({run_id})",
            "milestone": "Milestone 2", "sha256_hash": sha256_file(p),
            "cloud_link": _link(p, f"GoogleDrive/CSE473_T40/checkpoints_m2/{run_id}/best.pt"),
            "member": rec.get("member", member), "commit_hash": rec.get("commit_hash", "")})
        n += 1
    return n


def empty_checkpoints(ckpt_dir: str) -> list:
    """Runs whose best.pt has 0 bytes: what a full Drive leaves behind."""
    return [os.path.basename(os.path.dirname(p)) for p in sorted(glob.glob(f"{ckpt_dir}/*/best.pt")) if os.path.getsize(p) == 0]


def export_zip(S, name: str, extra_files: dict = None) -> str:
    """Zip runs/profiles/checkpoints.csv (+ extra {zip_path: drive_file}) straight from Drive."""
    stage = f"{S.DRIVE}/_export_{name}"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(S.RUNS_DIR, f"{stage}/results/runs")
    shutil.copytree(S.PROFILES, f"{stage}/results/profiles")
    shutil.copy2(S.CKPT_CSV, f"{stage}/results/checkpoints.csv")
    for rel, src in (extra_files or {}).items():
        if os.path.isdir(src):                                   # e.g. the optimiser stage-lock folder
            shutil.copytree(src, f"{stage}/{rel}", dirs_exist_ok=True)
        elif os.path.exists(src):
            os.makedirs(os.path.dirname(f"{stage}/{rel}"), exist_ok=True)
            shutil.copy2(src, f"{stage}/{rel}")
    return shutil.make_archive(f"{S.DRIVE}/t40_{name}_results", "zip", stage)
