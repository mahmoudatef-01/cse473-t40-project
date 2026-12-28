"""Find and repair checkpoints that are not the model their run record describes.

    python -m src.check_checkpoints --ckpt-dir <drive>/checkpoints_m2 --runs <drive>/results/runs

When Google Drive is full, Colab keeps showing the new file during the session while Drive keeps the
old one, or an empty one. A later session then loads the wrong weights without any error. A best.pt is

    ok        its step is the selected step of the run record
    stale     it holds an earlier step: a snapshot from the middle of training
    empty     it has 0 bytes
    missing   there is no best.pt
    unreadable

Every number measured from a checkpoint that is not `ok` belongs to a different model.
"""
import argparse
import json
import os
import shutil

import torch

from src.build_tables import load_runs
from src.run_logger import RunRecord


def checkpoint_status(run_id: str, rec: dict, ckpt_dir: str) -> dict:
    path = os.path.join(ckpt_dir, run_id, "best.pt")
    out = {"run_id": run_id, "recorded_step": rec.get("selected_step"), "file_step": None}
    if not os.path.exists(path):
        return {**out, "status": "missing"}
    if os.path.getsize(path) == 0:
        return {**out, "status": "empty"}
    try:
        out["file_step"] = torch.load(path, map_location="cpu", weights_only=False).get("step")
    except Exception as e:
        return {**out, "status": "unreadable", "error": type(e).__name__}
    return {**out, "status": "ok" if out["file_step"] == out["recorded_step"] else "stale"}


def check_all(ckpt_dir: str, runs_dir: str, prefix: str = "m2") -> list:
    """Status of every finished run whose id starts with `prefix`."""
    return [checkpoint_status(rid, rec, ckpt_dir) for rid, rec in sorted(load_runs(runs_dir).items())
            if rid.startswith(prefix) and rec.get("status") == "completed" and rec.get("selected_step") is not None]


def needed_runs(opt_state_dir: str, runs_dir: str) -> list:
    """The three seeds of every optimiser's best setting: the models behind the summary of Table 2.2."""
    from src.optim_study import load_optimiser_config, setting_run_ids

    cfg = load_optimiser_config()
    return [rid for opt in cfg["optimisers"] for rid in setting_run_ids(cfg, opt, opt_state_dir)]


def _read(runs_dir: str, run_id: str) -> dict:
    path = os.path.join(runs_dir, f"{run_id}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _lost_ids(runs_dir: str, run_id: str) -> list:
    """Archived versions of a run, oldest first: <run_id>_lost, <run_id>_lost2, ..."""
    ids, n = [], 1
    while _read(runs_dir, rid := f"{run_id}_lost{n if n > 1 else ''}"):
        ids.append(rid)
        n += 1
    return ids


def repair_queue(rows: list, runs_dir: str, wanted: list = None) -> list:
    """[(run_id, reason)]: damaged runs, and repairs that a disconnect interrupted. wanted=None means all."""
    queue = [(r["run_id"], f"best.pt on Drive was {r['status']}: file step {r['file_step']}, recorded step {r['recorded_step']}")
             for r in rows if r["status"] != "ok"]
    listed = {r["run_id"] for r in rows}
    archived = {f.split("_lost")[0] for f in os.listdir(runs_dir) if "_lost" in f}
    queue += [(rid, "repair continued after a disconnect") for rid in sorted(archived - listed)]
    return [q for q in queue if wanted is None or q[0] in wanted]


def retrain(run_id: str, data, *, ckpt_dir: str, runs_dir: str, member: str, device, reason: str) -> dict:
    """Train a damaged classifier run again with the configuration and seed of its record.

    Nothing is deleted: the old record becomes <run_id>_lost.json (status abandoned, with the reason) and
    the old folder <run_id>_lost. A repair cut by a disconnect continues when it is called again. GPU
    training is seeded but not bit-exact, so the new metrics can differ slightly; the tables use the new
    record. TEST is not evaluated here.
    """
    from src.trainer import TrainConfig, train_run

    lost = _lost_ids(runs_dir, run_id)
    current = _read(runs_dir, run_id)
    if current.get("status") == "completed":
        lost.append(f"{run_id}_lost{len(lost) + 1 if lost else ''}")
        rec = RunRecord(lost[-1], runs_dir)
        rec.data = {**current, "run_id": lost[-1], "status": "abandoned", "failure_notes": reason}
        rec.save()
        if os.path.isdir(os.path.join(ckpt_dir, run_id)):
            shutil.move(os.path.join(ckpt_dir, run_id), os.path.join(ckpt_dir, lost[-1]))
        os.remove(os.path.join(runs_dir, f"{run_id}.json"))
    old = _read(runs_dir, lost[-1])
    c = old["config"]
    fixed = {"model", "optimizer", "train_cfg", "augment", "n_train", "n_val", "n_test"}
    return train_run(run_id, c["model"], c["optimizer"], data.train_subset(c["label_pct"]), (data.val_x, data.val_y),
                     (data.test_x, data.test_y), ckpt_dir=ckpt_dir, runs_dir=runs_dir, cfg=TrainConfig(**c["train_cfg"]),
                     seed=old["seed"], augment=c["augment"], member=member, device=device,
                     extra_config={**{k: v for k, v in c.items() if k not in fixed}, "retrained_because": old["failure_notes"]})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--runs", required=True)
    a = ap.parse_args(argv)
    rows = check_all(a.ckpt_dir, a.runs)
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['run_id']:32s} {r['status']:10s} recorded step {r['recorded_step']}, file step {r['file_step']}")
    print(f"{sum(r['status'] == 'ok' for r in rows)} of {len(rows)} checkpoints match their run record")


if __name__ == "__main__":
    main()
