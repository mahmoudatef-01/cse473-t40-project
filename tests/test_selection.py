import json
import os

import pytest

from src.data import load_t40
from src.finalize import TestGuardError, record_test
from src.m2_config import load_classifier_config, seed_runs, trial_runs
from src.run_logger import RunRecord
from src.selection import StudyIncomplete, load_selection, lock_selection, overall_winner
from src.stats import fmt_mean_std, is_real_difference, mean_std, steps_to_90_against
from src.trainer import TrainConfig, train_run

CFG = load_classifier_config("configs/m2/classifiers.yaml")


def _fake(runs_dir, rid, f1, acc=50.0, status="completed"):
    r = RunRecord(rid, str(runs_dir))
    r.update(status=status, best_val_macro_f1=f1, best_val_acc=acc)
    r.save()


def _all_trials(runs_dir, best=("m2_adv_resnet18_t3", "m2_adv_mobilenetv2_t1", "m2_adv_vit_t4")):
    for r in trial_runs(CFG, [0] * 3, [1] * 3):
        _fake(runs_dir, r["run_id"], 0.9 if r["run_id"] in best else 0.5)


# ----------------------------------------------------------------------------------- selection
def test_lock_picks_best_trial_per_family_and_lists_allowed_test_runs(tmp_path):
    _all_trials(tmp_path)
    sel = lock_selection(CFG, str(tmp_path), str(tmp_path / "sel.json"))
    assert {f: v["trial"] for f, v in sel["families"].items()} == {"resnet18": "t3", "mobilenetv2": "t1", "vit": "t4"}
    allowed = set(sel["allowed_test_runs"])
    assert {"m2_adv_resnet18_t3", "m2_adv_resnet18_sel_s43", "m2_adv_resnet18_sel_s44", "m2_adv_vit_t4"} <= allowed
    assert "m2_adv_resnet18_t1" not in allowed and len(allowed) == 9
    assert load_selection(str(tmp_path / "sel.json")) == sel


def test_lock_refuses_incomplete_study_and_relock(tmp_path):
    _all_trials(tmp_path)
    os.remove(tmp_path / "m2_adv_vit_t2.json")
    with pytest.raises(StudyIncomplete):
        lock_selection(CFG, str(tmp_path), str(tmp_path / "sel.json"))
    _fake(tmp_path, "m2_adv_vit_t2", 0.5, status="running")
    with pytest.raises(StudyIncomplete):
        lock_selection(CFG, str(tmp_path), str(tmp_path / "sel.json"))
    _fake(tmp_path, "m2_adv_vit_t2", 0.5)
    lock_selection(CFG, str(tmp_path), str(tmp_path / "sel.json"))
    with pytest.raises(FileExistsError):
        lock_selection(CFG, str(tmp_path), str(tmp_path / "sel.json"))


def test_diverged_trial_never_wins_but_is_reported(tmp_path):
    _all_trials(tmp_path)
    _fake(tmp_path, "m2_adv_vit_t1", 0.99, status="diverged")  # would win on F1 if it counted
    sel = lock_selection(CFG, str(tmp_path), str(tmp_path / "sel.json"))
    assert sel["families"]["vit"]["trial"] == "t4"
    assert "m2_adv_vit_t1" in sel["families"]["vit"]["all_trials"]


def test_ties_break_on_accuracy_then_earlier_trial(tmp_path):
    _all_trials(tmp_path, best=())
    _fake(tmp_path, "m2_adv_resnet18_t2", 0.7, acc=60.0)
    _fake(tmp_path, "m2_adv_resnet18_t4", 0.7, acc=61.0)
    _fake(tmp_path, "m2_adv_vit_t2", 0.7, acc=60.0)
    _fake(tmp_path, "m2_adv_vit_t3", 0.7, acc=60.0)
    sel = lock_selection(CFG, str(tmp_path), str(tmp_path / "sel.json"))
    assert sel["families"]["resnet18"]["trial"] == "t4" and sel["families"]["vit"]["trial"] == "t2"


def test_overall_winner_uses_mean_val_f1_over_seeds(tmp_path):
    _all_trials(tmp_path)
    sel = lock_selection(CFG, str(tmp_path), str(tmp_path / "sel.json"))
    for fam, (a, b) in {"resnet18": (0.80, 0.82), "mobilenetv2": (0.70, 0.72), "vit": (0.99, 0.5)}.items():
        _fake(tmp_path, f"m2_adv_{fam}_sel_s43", a)
        _fake(tmp_path, f"m2_adv_{fam}_sel_s44", b)
    w = overall_winner(sel, str(tmp_path))
    # vit's locked run (0.9) with 0.99 and 0.5 -> mean 0.797; resnet 0.9/0.8/0.82 -> 0.84
    assert w["winner"] == "resnet18" and w["families"]["resnet18"]["n_seeds"] == 3
    assert w["families"]["vit"]["mean_val_macro_f1"] == pytest.approx((0.9 + 0.99 + 0.5) / 3)


# ------------------------------------------------------------------------------ TEST guards
def _tiny_run(tmp_path, fake_npz, rid):
    d = load_t40(fake_npz)
    spec = {"name": "m1_classifier", "kwargs": {"regime": "scratch", "latent_dim": 16}}
    cfg = TrainConfig(max_steps=10, batch_size=16, eval_every=5, patience=100, amp=False)
    train_run(rid, spec, {"name": "adamw", "lr": 1e-3}, (d.train_x, d.train_y), (d.val_x, d.val_y), (d.test_x, d.test_y),
              ckpt_dir=str(tmp_path / "c"), runs_dir=str(tmp_path / "r"), cfg=cfg, device="cpu")
    return (d.test_x, d.test_y)


def test_record_test_guards_and_one_shot(tmp_path, fake_npz):
    test = _tiny_run(tmp_path, fake_npz, "locked_run")
    _tiny_run(tmp_path, fake_npz, "other_run")
    sel = tmp_path / "sel.json"
    kw = dict(ckpt_dir=str(tmp_path / "c"), runs_dir=str(tmp_path / "r"), test=test, selection_path=str(sel))
    with pytest.raises(TestGuardError, match="not locked"):
        record_test("locked_run", **kw)  # no selection file yet
    json.dump({"allowed_test_runs": ["locked_run"]}, open(sel, "w"))
    with pytest.raises(TestGuardError, match="not a locked selection"):
        record_test("other_run", **kw)  # unselected trial must not see TEST
    assert RunRecord("other_run", str(tmp_path / "r"))["test_acc"] is None
    out = record_test("locked_run", **kw)
    assert out["test_evaluated"] is True and 0 <= out["test_acc"] <= 100 and len(out["test_cm"]) == 10
    with pytest.raises(TestGuardError, match="already evaluated"):
        record_test("locked_run", **kw)


# ----------------------------------------------------------------------------------- stats
def test_mean_std_and_real_difference_rule():
    m, s = mean_std([0.80, 0.82, 0.84])
    assert m == pytest.approx(0.82) and s == pytest.approx(0.02)  # sample std (ddof=1)
    assert mean_std([0.5]) == (0.5, 0.0)
    assert all(x != x for x in mean_std([]))
    assert is_real_difference(0.85, 0.01, 0.80, 0.02) is True
    assert is_real_difference(0.82, 0.02, 0.80, 0.03) is False  # gap 0.02 <= max std 0.03
    assert fmt_mean_std(0.8234, 0.0156, 3) == "0.823 ± 0.016"


def test_steps_to_90_uses_the_shared_reference_accuracy():
    h1 = [{"step": 91, "val_acc": 40.0}, {"step": 182, "val_acc": 70.0}, {"step": 273, "val_acc": 80.0}]
    h2 = [{"step": 91, "val_acc": 50.0}, {"step": 182, "val_acc": 90.0}]
    # reference = best over both histories = 90 -> threshold 81: h1 never reaches it, h2 at step 182
    assert steps_to_90_against([h1, h2]) == [None, 182]
    assert steps_to_90_against([h1, h2], ref_acc=80.0) == [273, 182]  # threshold 72: h1 has 70 at 182, 80 at 273
    assert steps_to_90_against([]) == []
