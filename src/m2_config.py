"""Load and validate configs/m2/classifiers.yaml and turn it into runnable (spec, optimiser) pairs."""
import dataclasses

import yaml

from src.models.registry import _REGISTRY
from src.trainer import TrainConfig

MAX_TRIALS = 4  # TA cap (the Brief allows 8)


def load_classifier_config(path: str = "configs/m2/classifiers.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate_classifier_config(cfg)
    return cfg


def train_config(cfg: dict) -> TrainConfig:
    return TrainConfig(**cfg["protocol"])


def run_id(cfg: dict, family: str, suffix: str) -> str:
    return f"{cfg['step1']['run_id_prefix']}_{family}_{suffix}"


SPEED_ONLY_KEYS = {"channels_last"}  # same maths, different memory layout: may differ from the default


def validate_classifier_config(cfg: dict) -> None:
    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = sorted(set(cfg["protocol"]) - fields)
    assert not unknown, (
        f"protocol keys {unknown} are not TrainConfig fields. If src/ was updated by a git pull, the old "
        f"modules are still cached in this Python session: restart the runtime and re-run Cell 0.")
    default = TrainConfig()
    for k, v in cfg["protocol"].items():
        if k in SPEED_ONLY_KEYS:
            continue
        assert getattr(default, k) == v, f"protocol.{k}={v} differs from TrainConfig default {getattr(default, k)}"
    assert cfg["step1"]["label_pct"] == 100, "all hyper-parameter trials run at 100% labels"
    ids = set()
    for fam, fc in cfg["architectures"].items():
        assert fc["model"] in _REGISTRY, f"{fam}: model '{fc['model']}' is not registered"
        trials = fc["trials"]
        assert 1 <= len(trials) <= MAX_TRIALS, f"{fam}: {len(trials)} trials (max {MAX_TRIALS})"
        tids = [t["id"] for t in trials]
        assert len(set(tids)) == len(tids), f"{fam}: duplicate trial ids"
        for t in trials:
            assert "lr" in t and "weight_decay" in t, f"{fam}/{t['id']}: needs lr and weight_decay"
            rid = run_id(cfg, fam, t["id"])
            assert rid not in ids, f"duplicate run id {rid}"
            ids.add(rid)


def _spec(fc: dict, overrides: dict, mean, std) -> dict:
    kwargs = {**fc["arch"], **(overrides or {}), "mean": [float(x) for x in mean], "std": [float(x) for x in std]}
    return {"name": fc["model"], "kwargs": kwargs}


def _opt(cfg: dict, lr: float, weight_decay: float) -> dict:
    return {"name": cfg["step1"]["optimizer"], "lr": float(lr), "weight_decay": float(weight_decay)}


def trial_runs(cfg: dict, mean, std) -> list:
    """All hyper-parameter trials: [{run_id, family, trial, spec, opt, label_pct, seed}]."""
    out = []
    for fam, fc in cfg["architectures"].items():
        for t in fc["trials"]:
            out.append({
                "run_id": run_id(cfg, fam, t["id"]), "family": fam, "trial": t["id"],
                "spec": _spec(fc, t.get("arch_overrides"), mean, std), "opt": _opt(cfg, t["lr"], t["weight_decay"]),
                "label_pct": cfg["step1"]["label_pct"], "seed": cfg["step1"]["seed"],
            })
    return out


def seed_runs(cfg: dict, family: str, trial_id: str, mean, std) -> list:
    """Extra-seed repeats of one family's locked trial (not hyper-parameter trials)."""
    fc = cfg["architectures"][family]
    t = next(t for t in fc["trials"] if t["id"] == trial_id)
    return [{
        "run_id": run_id(cfg, family, f"sel_s{s}"), "family": family, "trial": trial_id,
        "spec": _spec(fc, t.get("arch_overrides"), mean, std), "opt": _opt(cfg, t["lr"], t["weight_decay"]),
        "label_pct": cfg["step1"]["label_pct"], "seed": int(s),
    } for s in cfg["step1"]["extra_seeds"]]
