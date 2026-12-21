"""One-shot TEST evaluation of a locked classifier, written into its run record.

record_test refuses to run when
  - the selection file does not exist (VAL selection not locked yet),
  - the run is not on the locked list (a non-selected trial must never see TEST),
  - the run is not completed, or
  - TEST was already evaluated for this run (each final model is evaluated on TEST once).
"""
import os

import torch

from src.models.registry import build_model
from src.run_logger import RunRecord
from src.selection import load_selection
from src.trainer import evaluate_model


class TestGuardError(RuntimeError):
    __test__ = False  # not a pytest class


def record_test(run_id: str, ckpt_dir: str, runs_dir: str, test: tuple, device="cpu",
                selection_path: str = "results/selection_classifiers.json") -> dict:
    if not os.path.exists(selection_path):
        raise TestGuardError("VAL selection is not locked yet (selection file missing)")
    if run_id not in load_selection(selection_path)["allowed_test_runs"]:
        raise TestGuardError(f"{run_id} is not a locked selection; it must not be evaluated on TEST")
    rec = RunRecord(run_id, runs_dir)
    if rec["status"] != "completed":
        raise TestGuardError(f"{run_id} is not completed (status={rec['status']})")
    if rec.get("test_evaluated"):
        raise TestGuardError(f"{run_id} was already evaluated on TEST")

    device = torch.device(device)
    ck = torch.load(os.path.join(ckpt_dir, run_id, "best.pt"), map_location=device, weights_only=False)
    model = build_model(ck["spec"], load_init=False)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device)
    m = evaluate_model(model, test[0], test[1], device, amp=False)
    rec.update(test_acc=round(m["top1"], 4), test_macro_f1=round(m["macro_f1"], 6), test_top5=round(m["top5"], 4),
               test_cm=m["cm"], test_evaluated=True)
    rec.save()
    return rec.data
