import copy

import pytest

from src.m2_config import MAX_TRIALS, load_classifier_config, seed_runs, train_config, trial_runs, validate_classifier_config
from src.models.registry import build_model
from src.trainer import TrainConfig

MEAN, STD = [0.5, 0.4, 0.3], [0.25, 0.2, 0.15]


@pytest.fixture(scope="module")
def cfg():
    return load_classifier_config("configs/m2/classifiers.yaml")


def test_protocol_equals_trainer_defaults(cfg):
    assert train_config(cfg) == TrainConfig()
    assert (cfg["protocol"]["max_steps"], cfg["protocol"]["eval_every"], cfg["protocol"]["patience"]) == (5460, 91, 15)


def test_three_families_four_trials_each_at_100_percent(cfg):
    assert set(cfg["architectures"]) == {"resnet18", "mobilenetv2", "vit"}
    runs = trial_runs(cfg, MEAN, STD)
    assert len(runs) == 12
    for fam in cfg["architectures"]:
        assert len([r for r in runs if r["family"] == fam]) == 4 <= MAX_TRIALS
    assert {r["label_pct"] for r in runs} == {100} and {r["seed"] for r in runs} == {42}
    assert len({r["run_id"] for r in runs}) == 12
    assert {r["opt"]["name"] for r in runs} == {"adamw"}


def test_trials_are_2x2_grids(cfg):
    runs = trial_runs(cfg, MEAN, STD)
    for fam in ("resnet18", "mobilenetv2"):
        pts = {(r["opt"]["lr"], r["opt"]["weight_decay"]) for r in runs if r["family"] == fam}
        assert len(pts) == 4
    vit = {(r["opt"]["lr"], r["spec"]["kwargs"]["drop_path"]) for r in runs if r["family"] == "vit"}
    assert len(vit) == 4


def test_every_trial_spec_builds_and_carries_train_stats(cfg):
    for r in trial_runs(cfg, MEAN, STD):
        m = build_model(r["spec"])
        assert m.input_norm.mean.flatten().tolist() == pytest.approx(MEAN)
    assert build_model(trial_runs(cfg, MEAN, STD)[0]["spec"]).stem[0].out_channels == 32  # ResNet base width 32


def test_seed_runs_repeat_the_locked_trial_with_new_seeds(cfg):
    trial = next(r for r in trial_runs(cfg, MEAN, STD) if r["run_id"] == "m2_adv_vit_t3")
    extra = seed_runs(cfg, "vit", "t3", MEAN, STD)
    assert [r["seed"] for r in extra] == [43, 44]
    assert [r["run_id"] for r in extra] == ["m2_adv_vit_sel_s43", "m2_adv_vit_sel_s44"]
    assert all(r["spec"] == trial["spec"] and r["opt"] == trial["opt"] for r in extra)


def test_channels_last_is_supported_and_may_differ_from_default(cfg):
    assert cfg["protocol"]["channels_last"] is False and train_config(cfg).channels_last is False
    on = copy.deepcopy(cfg)
    on["protocol"]["channels_last"] = True  # speed-only flag: not a protocol violation
    validate_classifier_config(on)
    assert train_config(on).channels_last is True


def test_stale_trainconfig_gives_a_helpful_error_not_attributeerror(cfg, monkeypatch):
    import dataclasses
    import src.m2_config as m2c

    @dataclasses.dataclass
    class OldTrainConfig:  # what an out-of-date, already-imported src.trainer looks like
        max_steps: int = 5460
        batch_size: int = 128
        eval_every: int = 91
        patience: int = 15
        warmup_frac: float = 0.05
        amp: bool = True
        grad_clip: float = None

    monkeypatch.setattr(m2c, "TrainConfig", OldTrainConfig)
    with pytest.raises(AssertionError, match="restart the runtime"):
        validate_classifier_config(cfg)


def test_validation_rejects_too_many_trials_and_wrong_protocol(cfg):
    bad = copy.deepcopy(cfg)
    bad["architectures"]["vit"]["trials"].append({"id": "t5", "lr": 1e-3, "weight_decay": 0.05})
    with pytest.raises(AssertionError, match="max 4"):
        validate_classifier_config(bad)
    bad = copy.deepcopy(cfg)
    bad["protocol"]["max_steps"] = 1000
    with pytest.raises(AssertionError, match="max_steps"):
        validate_classifier_config(bad)
    bad = copy.deepcopy(cfg)
    bad["step1"]["label_pct"] = 10
    with pytest.raises(AssertionError, match="100%"):
        validate_classifier_config(bad)
