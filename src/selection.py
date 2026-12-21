"""Lock the Step 1 winners on VAL macro-F1, and pick the overall best classifier.

Order of operations (enforced here and in src/finalize.py):
  1. all 12 trials finish (VAL only; the trainer never touches TEST for trials);
  2. lock_selection() picks each family's best trial by VAL macro-F1 and writes
     results/selection_classifiers.json (refuses to overwrite);
  3. only runs listed in that file may be evaluated on TEST (record_test);
  4. overall_winner() compares families by the mean VAL macro-F1 of their locked setting over
     its seeds (VAL only).
"""
import json
import os
from datetime import datetime, timezone

from src.m2_config import run_id, seed_runs
from src.run_logger import RunRecord, get_git_hash
from src.stats import mean_std

DONE = ("completed", "diverged")


class StudyIncomplete(RuntimeError):
    pass


def lock_selection(cfg: dict, runs_dir: str, out_path: str = "results/selection_classifiers.json") -> dict:
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} already exists: the selection is locked")
    families, allowed = {}, []
    for fam, fc in cfg["architectures"].items():
        scored = []
        for order, t in enumerate(fc["trials"]):
            rec = RunRecord(run_id(cfg, fam, t["id"]), runs_dir)
            if not os.path.exists(rec.path) or rec["status"] not in DONE:
                raise StudyIncomplete(f"{rec.run_id} is not finished (status={rec['status']})")
            if rec["status"] == "completed":
                scored.append((rec["best_val_macro_f1"], rec["best_val_acc"], -order, t["id"], rec))
        if not scored:
            raise StudyIncomplete(f"{fam}: no trial completed")
        f1, acc, _, tid, rec = max(scored, key=lambda s: s[:3])  # F1, then accuracy, then earlier trial
        families[fam] = {
            "trial": tid, "run_id": rec.run_id, "val_macro_f1": f1, "val_acc": acc,
            "all_trials": {run_id(cfg, fam, t["id"]): RunRecord(run_id(cfg, fam, t["id"]), runs_dir)["best_val_macro_f1"]
                           for t in fc["trials"]},
        }
        seeds = [s["run_id"] for s in seed_runs(cfg, fam, tid, [0, 0, 0], [1, 1, 1])]
        families[fam]["seed_run_ids"] = seeds
        allowed += [rec.run_id] + seeds
    sel = {"locked_utc": datetime.now(timezone.utc).isoformat(), "commit_hash": get_git_hash(),
           "criterion": "highest VAL macro-F1 per family (ties: VAL accuracy, then earlier trial)",
           "families": families, "allowed_test_runs": allowed}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=2)
    return sel


def load_selection(path: str = "results/selection_classifiers.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def overall_winner(selection: dict, runs_dir: str) -> dict:
    """Family with the highest mean VAL macro-F1 over its locked setting's finished seeds (VAL only)."""
    stats = {}
    for fam, info in selection["families"].items():
        f1s = []
        for rid in [info["run_id"]] + info["seed_run_ids"]:
            p = os.path.join(runs_dir, f"{rid}.json")
            if os.path.exists(p):
                rec = RunRecord(rid, runs_dir)
                if rec["status"] == "completed":
                    f1s.append(rec["best_val_macro_f1"])
        m, s = mean_std(f1s)
        stats[fam] = {"mean_val_macro_f1": m, "std_val_macro_f1": s, "n_seeds": len(f1s)}
    best = max(stats, key=lambda k: stats[k]["mean_val_macro_f1"])
    return {"winner": best, "families": stats}
