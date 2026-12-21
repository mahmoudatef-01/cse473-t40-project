import math

import numpy as np
import pytest
import torch

from src.data import load_t40
from src.run_logger import RunRecord
from src.trainer import (TrainConfig, build_optimizer, macro_f1_from_preds, make_lr_lambda, train_run)

SPEC = {"name": "m1_classifier", "kwargs": {"regime": "scratch", "latent_dim": 16}}
OPT = {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4}


def _splits(fake_npz):
    d = load_t40(fake_npz)
    return (d.train_x, d.train_y), (d.val_x, d.val_y), (d.test_x, d.test_y)


def _run(tmp_path, tag, fake_npz, cfg, **kw):
    tr, va, te = _splits(fake_npz)
    return train_run(tag, SPEC, OPT, tr, va, te, ckpt_dir=str(tmp_path / "ckpt"), runs_dir=str(tmp_path / "runs"),
                     cfg=cfg, seed=7, device="cpu", **kw)


# ---------------------------------------------------------------------------- pure functions
def test_macro_f1_matches_hand_computation():
    y = torch.tensor([0, 0, 1, 1, 2, 2])
    assert macro_f1_from_preds(y, y, 3) == pytest.approx(1.0)
    p = torch.tensor([0, 1, 1, 1, 2, 0])
    # class0: tp1 fp1 fn1 -> .5 ; class1: tp2 fp1 fn0 -> .8 ; class2: tp1 fp0 fn1 -> 2/3
    assert macro_f1_from_preds(y, p, 3) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)
    assert macro_f1_from_preds(torch.tensor([0, 0]), torch.tensor([0, 0]), 3) == pytest.approx(1 / 3)  # absent classes score 0


def test_lr_schedule_warmup_then_cosine_to_zero():
    f = make_lr_lambda(5460, 0.05)
    warm = 273
    assert f(0) == pytest.approx(1 / warm) and f(warm - 1) == pytest.approx(1.0)
    assert f(warm) == pytest.approx(1.0)
    vals = [f(s) for s in range(warm, 5460)]
    assert all(a >= b for a, b in zip(vals, vals[1:])) and vals[-1] < 1e-4
    assert f(5460) == pytest.approx(0.0, abs=1e-9)


def test_build_optimizer_all_five_and_group_scales():
    p1, p2 = [torch.nn.Parameter(torch.zeros(2))], [torch.nn.Parameter(torch.zeros(2))]
    groups = [{"params": p1, "lr_scale": 0.1}, {"params": p2, "lr_scale": 1.0}]
    sgd = build_optimizer({"name": "sgd", "lr": 0.1}, groups)
    assert sgd.defaults["nesterov"] is True and sgd.defaults["momentum"] == 0.9
    assert [g["lr"] for g in sgd.param_groups] == pytest.approx([0.01, 0.1])
    for name, cls in [("rmsprop", torch.optim.RMSprop), ("adam", torch.optim.Adam),
                      ("adamw", torch.optim.AdamW), ("nadam", torch.optim.NAdam)]:
        assert isinstance(build_optimizer({"name": name, "lr": 1e-3}, groups), cls)
    adam = build_optimizer({"name": "adam", "lr": 1e-3, "betas": [0.9, 0.99]}, groups)
    assert adam.param_groups[0]["betas"] == (0.9, 0.99)
    with pytest.raises(ValueError):
        build_optimizer({"name": "lion", "lr": 1e-3}, groups)


# ------------------------------------------------------------------------------- training runs
def test_run_completes_logs_required_fields_and_hides_test_by_default(tmp_path, fake_npz, tiny_cfg):
    rec = _run(tmp_path, "t_basic", fake_npz, tiny_cfg)
    assert rec["status"] == "completed" and rec["steps_run"] == 40
    assert len(rec["val_history"]) == 4 and [h["step"] for h in rec["val_history"]] == [10, 20, 30, 40]
    assert {"step", "val_acc", "val_macro_f1", "val_loss", "train_loss"} <= set(rec["val_history"][0])
    assert rec["params"] > 0 and rec["total_train_time_sec"] > 0 and rec["seed"] == 7
    assert rec["test_evaluated"] is False and rec["test_acc"] is None  # TEST untouched without final_test
    assert RunRecord("t_basic", str(tmp_path / "runs")).missing_fields() == []


def test_final_test_is_evaluated_once_when_requested(tmp_path, fake_npz, tiny_cfg):
    rec = _run(tmp_path, "t_final", fake_npz, tiny_cfg, final_test=True)
    assert rec["test_evaluated"] is True and 0 <= rec["test_acc"] <= 100 and 0 <= rec["test_macro_f1"] <= 1
    again = _run(tmp_path, "t_final", fake_npz, tiny_cfg, final_test=True)  # completed -> skipped, unchanged
    assert again["total_train_time_sec"] == rec["total_train_time_sec"]


def test_resume_reproduces_uninterrupted_run(tmp_path, fake_npz, tiny_cfg):
    full = _run(tmp_path, "t_full", fake_npz, tiny_cfg)
    cut = _run(tmp_path, "t_cut", fake_npz, tiny_cfg, max_session_steps=20)
    assert cut["status"] == "running" and cut["val_history"][-1]["step"] == 20
    resumed = _run(tmp_path, "t_cut", fake_npz, tiny_cfg)
    assert resumed["status"] == "completed" and resumed["steps_run"] == 40
    assert resumed["val_history"] == full["val_history"]  # same losses/metrics at every eval
    a = torch.load(tmp_path / "ckpt" / "t_full" / "best.pt", weights_only=False)["model_state_dict"]
    b = torch.load(tmp_path / "ckpt" / "t_cut" / "best.pt", weights_only=False)["model_state_dict"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert resumed["total_train_time_sec"] >= cut["total_train_time_sec"]  # time adds up across sessions


def test_benchmark_mode_writes_timing_and_no_checkpoints(tmp_path, fake_npz, tiny_cfg):
    rec = _run(tmp_path, "bench", fake_npz, tiny_cfg, benchmark_steps=10)
    assert rec["status"] == "benchmark" and rec["s_per_step"] > 0 and rec["projected_min_for_max_steps"] > 0
    assert not (tmp_path / "ckpt" / "bench").exists()


class _SkipScaler:
    """Stands in for GradScaler: skips (and backs off) the first `skip_first` updates, like an fp16 overflow."""

    def __init__(self, skip_first):
        self.skip_first, self.calls, self.scale_, self._skipped = skip_first, 0, 65536.0, False

    def scale(self, loss):
        return loss

    def unscale_(self, opt):
        pass

    def get_scale(self):
        return self.scale_

    def step(self, opt):
        self.calls += 1
        self._skipped = self.calls <= self.skip_first
        if not self._skipped:
            opt.step()

    def update(self):
        if self._skipped:
            self.scale_ /= 2.0

    def state_dict(self):
        return {"calls": self.calls, "scale": self.scale_}

    def load_state_dict(self, s):
        self.calls, self.scale_ = s["calls"], s["scale"]


def test_skipped_amp_updates_do_not_advance_schedule_or_budget(tmp_path, fake_npz, tiny_cfg, monkeypatch):
    import warnings
    monkeypatch.setattr(torch.amp, "GradScaler", lambda *a, **k: _SkipScaler(skip_first=3))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec = _run(tmp_path, "t_skip", fake_npz, tiny_cfg)
    assert not [w for w in caught if "lr_scheduler.step()" in str(w.message)]  # the Colab UserWarning is gone
    assert rec["skipped_updates"] == 3 and rec["steps_run"] == 40  # max_steps counts APPLIED updates
    assert [h["step"] for h in rec["val_history"]] == [10, 20, 30, 40]
    st = torch.load(tmp_path / "ckpt" / "t_skip" / "last.pt", weights_only=False)
    assert st["scheduler_state_dict"]["last_epoch"] == 40 and st["skipped_total"] == 3


def test_endless_overflow_skips_are_declared_diverged(tmp_path, fake_npz, tiny_cfg, monkeypatch):
    import src.trainer as trainer_mod
    monkeypatch.setattr(torch.amp, "GradScaler", lambda *a, **k: _SkipScaler(skip_first=10 ** 9))
    monkeypatch.setattr(trainer_mod, "MAX_CONSECUTIVE_SKIPS", 5)
    rec = _run(tmp_path, "t_skipdiv", fake_npz, tiny_cfg)
    assert rec["status"] == "diverged" and "consecutive" in rec["failure_notes"] and rec["steps_run"] == 0


def test_channels_last_flag_is_a_noop_on_cpu_and_recorded(tmp_path, fake_npz):
    cfg = TrainConfig(max_steps=10, batch_size=16, eval_every=5, patience=100, amp=False, channels_last=True)
    rec = _run(tmp_path, "t_cl", fake_npz, cfg)
    assert rec["status"] == "completed" and rec["config"]["train_cfg"]["channels_last"] is True


def test_failure_is_recorded(tmp_path, fake_npz, tiny_cfg):
    bad = {"name": "m1_classifier", "kwargs": {"regime": "nope"}}
    tr, va, te = _splits(fake_npz)
    with pytest.raises(ValueError):
        train_run("t_fail", bad, OPT, tr, va, te, ckpt_dir=str(tmp_path / "c"), runs_dir=str(tmp_path / "r"),
                  cfg=tiny_cfg, device="cpu")
    rec = RunRecord("t_fail", str(tmp_path / "r"))
    assert rec["status"] == "failed" and "regime" in rec["failure_notes"]


def test_nonfinite_loss_marks_run_diverged(tmp_path, fake_npz, tiny_cfg):
    tr, va, te = _splits(fake_npz)
    huge = {"name": "sgd", "lr": 1e30, "momentum": 0.9}
    rec = train_run("t_div", SPEC, huge, tr, va, te, ckpt_dir=str(tmp_path / "c"), runs_dir=str(tmp_path / "r"),
                    cfg=tiny_cfg, device="cpu")
    assert rec["status"] == "diverged" and "non-finite" in rec["failure_notes"]
    assert (tmp_path / "c" / "t_div" / "best.pt").exists()  # still evaluable
