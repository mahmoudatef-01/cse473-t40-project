import glob
import json
import os
import shutil

import pytest
import torch

from src.build_tables import build_all, build_table_2_2, build_table_2_2_summary, load_runs
from src.finalize import TestGuardError, record_test
from src.m2_config import load_classifier_config, trial_runs
from src.optim_study import (StudyIncomplete, all_run_ids, load_optimiser_config, load_state, lock_best_setting, lock_overall,
                             lock_stage1, rank_key, seed_runs, setting_run_ids, stage1_runs, stage2_runs, validate_optimiser_config)
from src.run_logger import RunRecord
from src.trainer import build_optimizer

MEAN, STD = [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]


@pytest.fixture(scope="module")
def cfg():
    return load_optimiser_config("configs/m2/optimisers.yaml")


@pytest.fixture(scope="module")
def cls_cfg():
    return load_classifier_config("configs/m2/classifiers.yaml")


def _write(runs_dir, rid, cfg_, opt, stage, lr, f1, acc=None, status="completed", key=None, value=None, step=2000, seed=42, hist=None):
    d = {"run_id": rid, "status": status, "seed": seed, "best_val_macro_f1": f1, "best_val_acc": acc or f1 * 100,
         "selected_val_acc": acc or f1 * 100, "selected_step": step, "steps_run": step + 91, "early_stopped": False,
         "total_train_time_sec": 400.0, "skipped_updates": 1,
         "config": {"optimiser": opt, "stage": stage, "lr": lr, "sweep_key": key, "sweep_value": value,
                    "optimizer": {"name": cfg_["optimisers"][opt]["name"], "lr": lr, "weight_decay": 0.0}},
         "val_history": hist or [{"step": 91, "val_acc": f1 * 50, "val_macro_f1": f1 / 2}, {"step": 182, "val_acc": f1 * 100, "val_macro_f1": f1}]}
    os.makedirs(runs_dir, exist_ok=True)
    with open(os.path.join(runs_dir, f"{rid}.json"), "w") as f:
        json.dump(d, f)


# ------------------------------------------------------------------------------ config and run generation
def test_config_is_the_approved_design(cfg):
    assert list(cfg["optimisers"]) == ["sgd", "rmsprop", "adam", "adamw", "nadam"]
    assert cfg["optimisers"]["sgd"]["lrs"] == [0.01, 0.03, 0.1, 0.3, 1.0]
    assert cfg["study"]["extra_seeds"] == [43, 44] and cfg["study"]["family"] == "resnet18"
    ids = all_run_ids(cfg)
    assert len(ids) == 45 and len(set(ids)) == 45
    assert sum(1 for i in ids if "_lr" in i) == 25 and sum(1 for i in ids if "_s2" in i) == 10 and sum(1 for i in ids if "_best_s" in i) == 10


def test_validation_rejects_repeated_stage1_setting_and_bad_grids(cfg):
    import copy
    bad = copy.deepcopy(cfg)
    bad["optimisers"]["rmsprop"]["stage2"]["values"] = [0.0, 0.9]   # momentum 0 is already the stage-1 setting
    with pytest.raises(AssertionError, match="repeats"):
        validate_optimiser_config(bad)
    bad = copy.deepcopy(cfg)
    bad["optimisers"]["adam"]["lrs"] = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # decade steps are not the approved half-decade grid
    with pytest.raises(AssertionError, match="log-spaced"):
        validate_optimiser_config(bad)


def test_every_generated_optimiser_spec_builds_in_torch(cfg, cls_cfg):
    p = [{"params": [torch.nn.Parameter(torch.zeros(2))]}]
    for opt, ocfg in cfg["optimisers"].items():
        s1 = stage1_runs(cfg, cls_cfg, opt, MEAN, STD)
        assert [r["opt"]["lr"] for r in s1] == ocfg["lrs"]
        s2 = stage2_runs(cfg, cls_cfg, opt, ocfg["lrs"][2], MEAN, STD)
        assert len(s2) == 2 and all(r["opt"]["lr"] == ocfg["lrs"][2] for r in s2)
        for r in s1 + s2:
            build_optimizer(r["opt"], p)


def test_optimiser_settings_follow_the_decisions(cfg, cls_cfg):
    g = lambda opt, lr=0.01: stage1_runs(cfg, cls_cfg, opt, MEAN, STD)[0]["opt"]
    assert g("sgd")["momentum"] == 0.9 and g("sgd")["weight_decay"] == 0.0
    for o in ("rmsprop", "adam", "nadam"):
        assert g(o)["weight_decay"] == 0.0
    assert g("adamw") == {"name": "adamw_scratch", "lr": 3e-4, "weight_decay": 0.01}
    s2 = stage2_runs(cfg, cls_cfg, "adam", 1e-3, MEAN, STD)
    assert [r["opt"]["betas"] for r in s2] == [[0.9, 0.99], [0.9, 0.9999]]
    assert [r["opt"]["weight_decay"] for r in stage2_runs(cfg, cls_cfg, "adamw", 3e-3, MEAN, STD)] == [0.001, 0.1]
    assert [r["opt"]["momentum"] for r in stage2_runs(cfg, cls_cfg, "sgd", 0.1, MEAN, STD)] == [0.8, 0.99]


def test_model_spec_is_the_unchanged_step1_t3_resnet(cfg, cls_cfg):
    t3 = next(r for r in trial_runs(cls_cfg, MEAN, STD) if r["run_id"] == "m2_adv_resnet18_t3")
    for opt in cfg["optimisers"]:
        for r in stage1_runs(cfg, cls_cfg, opt, MEAN, STD):
            assert r["spec"] == t3["spec"] and r["label_pct"] == 100 and r["seed"] == 42


def test_seed_runs_repeat_the_best_setting(cfg, cls_cfg):
    best = {"lr": 3e-3, "key": "beta2", "value": 0.9999}
    rs = seed_runs(cfg, cls_cfg, "nadam", best, MEAN, STD)
    assert [(r["run_id"], r["seed"]) for r in rs] == [("m2_opt_nadam_best_s43", 43), ("m2_opt_nadam_best_s44", 44)]
    assert all(r["opt"]["betas"] == [0.9, 0.9999] and r["opt"]["lr"] == 3e-3 for r in rs)


# ------------------------------------------------------------------------------ the locks
def _fill_stage1(runs, cfg, opt, f1s, over=None):
    over = over or {}
    for i, (lr, f1) in enumerate(zip(cfg["optimisers"][opt]["lrs"], f1s)):
        _write(runs, f"m2_opt_{opt}_lr{i + 1}", cfg, opt, "stage1", lr, f1, **over.get(i, {}))


def test_rank_rule_f1_then_acc_then_fewer_steps():
    r = lambda f1, acc, step: {"best_val_macro_f1": f1, "selected_val_acc": acc, "selected_step": step}
    assert rank_key(r(0.8, 80, 100)) > rank_key(r(0.79, 90, 50))
    assert rank_key(r(0.8, 81, 900)) > rank_key(r(0.8, 80, 100))
    assert rank_key(r(0.8, 80, 100)) > rank_key(r(0.8, 80, 200))   # fewer steps wins the last tie


def test_stage1_lock_picks_best_lr_ignores_diverged_and_is_idempotent(cfg, tmp_path):
    runs, state = str(tmp_path / "runs"), str(tmp_path / "state")
    _fill_stage1(runs, cfg, "sgd", [0.70, 0.80, 0.85, 0.60, 0.99], over={4: {"status": "diverged"}})
    lk = lock_stage1(cfg, "sgd", runs, state)
    assert lk["best_lr"] == 0.1 and lk["best_run_id"] == "m2_opt_sgd_lr3" and lk["scores"]["m2_opt_sgd_lr5"] is None
    _write(runs, "m2_opt_sgd_lr1", cfg, "sgd", "stage1", 0.01, 0.99)   # later change cannot move a locked stage
    assert lock_stage1(cfg, "sgd", runs, state)["best_lr"] == 0.1
    assert os.path.exists(os.path.join(state, "sgd.json"))


def test_stage1_tie_breaks_on_acc_then_fewer_steps(cfg, tmp_path):
    runs, state = str(tmp_path / "runs"), str(tmp_path / "state")
    _fill_stage1(runs, cfg, "adam", [0.8, 0.8, 0.8, 0.7, 0.7], over={0: {"acc": 79.0}, 1: {"acc": 80.0, "step": 3000}, 2: {"acc": 80.0, "step": 2000}})
    assert lock_stage1(cfg, "adam", runs, state)["best_run_id"] == "m2_opt_adam_lr3"


def test_incomplete_stage_cannot_be_locked(cfg, tmp_path):
    runs, state = str(tmp_path / "runs"), str(tmp_path / "state")
    _fill_stage1(runs, cfg, "adam", [0.8, 0.8, 0.8, 0.7, 0.7], over={4: {"status": "running"}})
    with pytest.raises(StudyIncomplete):
        lock_stage1(cfg, "adam", runs, state)
    with pytest.raises(StudyIncomplete):
        lock_best_setting(cfg, "adam", runs, state)   # stage 1 not locked


def _full_study(cfg, runs, state, f1_best, extra_seed_f1=(0.0, 0.0)):
    """Every optimiser: lr3 is the best stage-1 LR, stage-2 'a' beats it slightly; seeds follow."""
    for k, opt in enumerate(cfg["optimisers"]):
        base = f1_best - 0.01 * k
        _fill_stage1(runs, cfg, opt, [base - .1, base - .05, base, base - .02, base - .08])
        lock_stage1(cfg, opt, runs, state)
        lr = cfg["optimisers"][opt]["lrs"][2]
        key, vals = cfg["optimisers"][opt]["stage2"]["key"], cfg["optimisers"][opt]["stage2"]["values"]
        _write(runs, f"m2_opt_{opt}_s2a", cfg, opt, "stage2", lr, base + 0.004, key=key, value=vals[0])
        _write(runs, f"m2_opt_{opt}_s2b", cfg, opt, "stage2", lr, base - 0.03, key=key, value=vals[1])
        bs = lock_best_setting(cfg, opt, runs, state)
        assert bs["run_id"] == f"m2_opt_{opt}_s2a"
        for s, d in zip((43, 44), (0.0, extra_seed_f1[0] - extra_seed_f1[1])):
            _write(runs, f"m2_opt_{opt}_best_s{s}", cfg, opt, "seed", lr, base + 0.004 + d, key=key, value=vals[0], seed=s)


def test_best_setting_spans_all_seven_runs_and_overall_picks_one_test_run(cfg, tmp_path):
    runs, state, sel_path = str(tmp_path / "runs"), str(tmp_path / "state"), str(tmp_path / "sel.json")
    _full_study(cfg, runs, state, 0.88)
    _write(runs, "m2_opt_sgd_best_s44", cfg, "sgd", "seed", 0.1, 0.9, seed=44)    # sgd's best seed is 44
    sel = lock_overall(cfg, runs, state, sel_path)
    assert sel["winner"] == "sgd"                                              # highest mean VAL macro-F1
    assert sel["test_run_id"] == "m2_opt_sgd_best_s44" and sel["allowed_test_runs"] == ["m2_opt_sgd_best_s44"]
    assert setting_run_ids(cfg, "sgd", state) == ["m2_opt_sgd_s2a", "m2_opt_sgd_best_s43", "m2_opt_sgd_best_s44"]
    with pytest.raises(FileExistsError):
        lock_overall(cfg, runs, state, sel_path)


def test_test_guard_allows_only_the_single_locked_run(cfg, tmp_path):
    runs, state, sel_path = str(tmp_path / "runs"), str(tmp_path / "state"), str(tmp_path / "sel.json")
    _full_study(cfg, runs, state, 0.88)
    lock_overall(cfg, runs, state, sel_path)
    with pytest.raises(TestGuardError, match="not a locked selection"):
        record_test("m2_opt_adam_best_s43", str(tmp_path), runs, (None, None), selection_path=sel_path)
    with pytest.raises(TestGuardError, match="not locked yet"):
        record_test("m2_opt_sgd_lr1", str(tmp_path), runs, (None, None), selection_path=str(tmp_path / "missing.json"))


def test_overall_lock_needs_every_seed_finished(cfg, tmp_path):
    runs, state = str(tmp_path / "runs"), str(tmp_path / "state")
    _full_study(cfg, runs, state, 0.88)
    os.remove(os.path.join(runs, "m2_opt_nadam_best_s44.json"))
    with pytest.raises(StudyIncomplete):
        lock_overall(cfg, runs, state, str(tmp_path / "sel.json"))


# ------------------------------------------------------------------------------ Table 2.2
def test_table_2_2_rows_summary_and_build_all(cfg, tmp_path):
    runs_dir, state, sel_path = str(tmp_path / "runs"), str(tmp_path / "state"), str(tmp_path / "sel.json")
    _full_study(cfg, runs_dir, state, 0.88)
    sel = lock_overall(cfg, runs_dir, state, sel_path)
    runs = load_runs(runs_dir)
    h, rows = build_table_2_2(runs, cfg, state)
    assert len(rows) == 45 and h.index("Steps_to_90pct_Val_Acc")
    best_flags = [r[h.index("Run_ID")] for r in rows if r[h.index("Best_Setting")] == "Yes"]
    assert sorted(best_flags) == sorted(f"m2_opt_{o}_s2a" for o in cfg["optimisers"])
    for r in rows:   # a run that never reaches 90% of its optimiser's best VAL acc has no value; the best ones do
        if r[h.index("Best_Setting")] == "Yes":
            assert r[h.index("Steps_to_90pct_Val_Acc")] == 182
    sh, srows = build_table_2_2_summary(runs, cfg, state, sel)
    assert len(srows) == 5 and sum(1 for r in srows if r[sh.index("Best_Mean")] == "Yes") == 1
    winner = next(r for r in srows if r[sh.index("Best_Mean")] == "Yes")
    assert winner[sh.index("Test_Run_ID")] == sel["test_run_id"] and winner[sh.index("N_Seeds")] == 3
    assert sum(1 for r in srows if r[sh.index("Test_Run_ID")]) == 1          # TEST appears for exactly one run
    # a difference smaller than the seed spread is labelled as such
    assert any("no" in str(r[sh.index("Real_Diff_vs_Best")]) or r[sh.index("Real_Diff_vs_Best")] == "yes" for r in srows if r is not winner)


def test_build_all_skips_table_2_2_before_step2_but_writes_it_after(cfg, tmp_path):
    before = tmp_path / "step1_runs"                                                    # the committed runs without Step 2
    before.mkdir()
    for p in glob.glob("results/runs/*.json"):
        if not os.path.basename(p).startswith("m2_opt_"):
            shutil.copy(p, before)
    out0 = build_all(str(before), "results/profiles", "results/selection_classifiers.json", str(tmp_path / "t0"),
                     opt_state_dir=str(tmp_path / "nostate"))
    assert not any(os.path.basename(p).startswith("table_2_2") for p in out0)          # real Step 1 data has no optimiser runs
    runs_dir, state = str(tmp_path / "runs"), str(tmp_path / "state")
    _full_study(cfg, runs_dir, state, 0.88)
    out = build_all(runs_dir, "results/profiles", "results/selection_classifiers.json", str(tmp_path / "t1"), opt_state_dir=state,
                    opt_selection_path=str(tmp_path / "none.json"))
    assert {os.path.basename(p) for p in out} >= {"table_2_2_optimisers.csv", "table_2_2_summary.csv"}


def test_lr_sweep_figure_is_written_from_json_only(cfg, tmp_path):
    from src.plot_optimisers import plot_lr_sweep
    runs_dir, state = str(tmp_path / "runs"), str(tmp_path / "state")
    _full_study(cfg, runs_dir, state, 0.88)
    _write(runs_dir, "m2_opt_rmsprop_lr5", cfg, "rmsprop", "stage1", 1e-2, 0.1, status="diverged")   # shown as a cross
    out = plot_lr_sweep(load_runs(runs_dir), cfg, state, str(tmp_path / "fig.png"))
    assert os.path.getsize(out) > 5000


# ------------------------------------------------------------------------------ end-to-end on a tiny net
def _tiny(run):
    run["spec"]["kwargs"]["width"] = 4   # same ResNet18-64 family, 8x narrower, so CPU runs take seconds
    return run


def test_every_optimiser_trains_and_a_full_chunk_resumes(cfg, cls_cfg, fake_npz, tmp_path):
    from types import SimpleNamespace
    import dataclasses
    from src.colab_setup import train_spec_run
    from src.data import load_t40
    from src.optim_study import overall_stats
    from src.trainer import TrainConfig

    D = load_t40(fake_npz)
    S = SimpleNamespace(D=D, CKPT_M2=str(tmp_path / "ck"), RUNS_DIR=str(tmp_path / "runs"), dev=torch.device("cpu"), MEMBER="t")
    tc = TrainConfig(max_steps=6, batch_size=16, eval_every=3, patience=100, amp=False, ckpt_every_evals=1)
    state = str(tmp_path / "state")

    for opt in cfg["optimisers"]:                       # every optimiser runs end to end with its stage-1 spec
        rec = train_spec_run(S, tc, _tiny(stage1_runs(cfg, cls_cfg, opt, D.mean, D.std)[2]))
        assert rec["status"] == "completed" and rec["config"]["optimiser"] == opt and rec["config"]["stage"] == "stage1"
        assert rec["config"]["optimizer"]["name"] == cfg["optimisers"][opt]["name"]

    opt = "adamw"                                        # a whole chunk, interrupted halfway and resumed
    for run in stage1_runs(cfg, cls_cfg, opt, D.mean, D.std):
        train_spec_run(S, tc, _tiny(run))
    lk = lock_stage1(cfg, opt, S.RUNS_DIR, state)
    for run in stage2_runs(cfg, cls_cfg, opt, lk["best_lr"], D.mean, D.std):
        train_spec_run(S, tc, _tiny(run))
    bs = lock_best_setting(cfg, opt, S.RUNS_DIR, state)
    before = {r: os.path.getmtime(os.path.join(S.RUNS_DIR, f"{r}.json")) for r in (f"m2_opt_adamw_lr{i}" for i in range(1, 6))}
    for run in seed_runs(cfg, cls_cfg, opt, bs, D.mean, D.std):
        train_spec_run(S, tc, _tiny(run))
    for run in stage1_runs(cfg, cls_cfg, opt, D.mean, D.std):       # "re-run the cell": finished runs are skipped
        train_spec_run(S, tc, _tiny(run))
    assert before == {r: os.path.getmtime(os.path.join(S.RUNS_DIR, f"{r}.json")) for r in before}
    assert lock_stage1(cfg, opt, S.RUNS_DIR, state)["best_lr"] == lk["best_lr"]
    st = overall_stats({**cfg, "optimisers": {opt: cfg["optimisers"][opt]}}, S.RUNS_DIR, state)[opt]
    assert st["n_completed"] == 3 and st["best_seed_run"] in setting_run_ids(cfg, opt, state)
    assert load_state(state, opt)["best_setting"]["run_id"] == bs["run_id"]
