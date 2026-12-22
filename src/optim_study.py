"""Step 2 - optimiser study: run generation, stage locks and the single TEST selection.

Flow per optimiser (resumable at every point; each lock is written once and never overwritten):
  stage 1   5 learning rates (seed 42)                    -> lock_stage1()      picks the best LR
  stage 2   2 values of one key at that LR                -> lock_best_setting() picks the best of the 7 runs
  seeds     2 extra seeds of the best setting             -> (repeats, not trials)
Then, once for all optimisers:
  lock_overall() -> results/selection_optimisers.json: best mean VAL macro-F1 over 3 seeds, and the ONE run
  (its best seed by VAL macro-F1) that may be evaluated on TEST (src.finalize.record_test).

Ranking rule everywhere: highest VAL macro-F1, then VAL accuracy, then fewer steps to the selected checkpoint.
Diverged runs are recorded and shown but can never be selected.
State files live in a state directory (Drive during training): <state_dir>/<optimiser>.json.
"""
import json
import os
from datetime import datetime, timezone

import yaml

from src.m2_config import SPEED_ONLY_KEYS
from src.run_logger import RunRecord, get_git_hash
from src.stats import mean_std
from src.trainer import TrainConfig

DONE = ("completed", "diverged")


class StudyIncomplete(RuntimeError):
    pass


# ------------------------------------------------------------------------------------- config
def load_optimiser_config(path: str = "configs/m2/optimisers.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    validate_optimiser_config(cfg)
    return cfg


def validate_optimiser_config(cfg: dict) -> None:
    import dataclasses

    fields = {f.name for f in dataclasses.fields(TrainConfig)}
    unknown = sorted(set(cfg["protocol"]) - fields)
    assert not unknown, f"protocol keys {unknown} are not TrainConfig fields (stale modules? restart the runtime)"
    default = TrainConfig()
    for k, v in cfg["protocol"].items():
        if k not in SPEED_ONLY_KEYS:
            assert getattr(default, k) == v, f"protocol.{k}={v} differs from TrainConfig default"
    assert cfg["study"]["label_pct"] == 100
    assert len(cfg["optimisers"]) == 5, "the study compares exactly five optimisers"
    n = 0
    for name, o in cfg["optimisers"].items():
        lrs = o["lrs"]
        assert len(lrs) == 5 and all(a < b for a, b in zip(lrs, lrs[1:])), f"{name}: need 5 increasing learning rates"
        ratios = [b / a for a, b in zip(lrs, lrs[1:])]
        assert all(1.5 < r < 4.0 for r in ratios), f"{name}: learning rates must be roughly log-spaced (half-decade steps)"
        s2 = o["stage2"]
        assert len(s2["values"]) == 2 and len(set(s2["values"])) == 2, f"{name}: stage 2 needs two distinct values"
        base = {"momentum": o["fixed"].get("momentum", 0.0), "weight_decay": o["fixed"].get("weight_decay"),
                "beta2": 0.999}.get(s2["key"])
        assert base not in s2["values"], f"{name}: a stage-2 value repeats the stage-1 setting ({s2['key']}={base})"
        assert s2["key"] in ("momentum", "beta2", "weight_decay")
        n += 5 + 2 + len(cfg["study"]["extra_seeds"])
    assert n == 45, f"the study must have 45 runs, found {n}"


def train_config(cfg: dict) -> TrainConfig:
    return TrainConfig(**cfg["protocol"])


def _rid(cfg: dict, opt: str, suffix: str) -> str:
    return f"{cfg['study']['run_id_prefix']}_{opt}_{suffix}"


def _opt_spec(ocfg: dict, lr: float, key: str = None, value=None) -> dict:
    spec = {"name": ocfg["name"], "lr": float(lr), **ocfg.get("fixed", {})}
    if key == "beta2":
        spec["betas"] = [0.9, float(value)]
    elif key:
        spec[key] = float(value)
    return spec


def _model_spec(cfg: dict, cls_cfg: dict, mean, std) -> dict:
    fam = cfg["study"]["family"]
    fc = cls_cfg["architectures"][fam]
    t = next(t for t in fc["trials"] if t["id"] == cfg["study"]["step1_trial"])
    kwargs = {**fc["arch"], **(t.get("arch_overrides") or {}), "mean": [float(x) for x in mean], "std": [float(x) for x in std]}
    return {"name": fc["model"], "kwargs": kwargs}


def _run(cfg, cls_cfg, opt, rid, stage, lr, key, value, seed, mean, std) -> dict:
    ocfg = cfg["optimisers"][opt]
    return {
        "run_id": rid, "family": cfg["study"]["family"], "trial": f"{opt}_{stage}",
        "spec": _model_spec(cfg, cls_cfg, mean, std), "opt": _opt_spec(ocfg, lr, key, value),
        "label_pct": cfg["study"]["label_pct"], "seed": int(seed),
        "extra": {"study": "optimiser", "optimiser": opt, "stage": stage, "lr": float(lr),
                  "sweep_key": key, "sweep_value": value},
    }


def stage1_runs(cfg, cls_cfg, opt, mean, std) -> list:
    return [_run(cfg, cls_cfg, opt, _rid(cfg, opt, f"lr{i + 1}"), "stage1", lr, None, None, cfg["study"]["seed"], mean, std)
            for i, lr in enumerate(cfg["optimisers"][opt]["lrs"])]


def stage2_runs(cfg, cls_cfg, opt, best_lr, mean, std) -> list:
    s2 = cfg["optimisers"][opt]["stage2"]
    return [_run(cfg, cls_cfg, opt, _rid(cfg, opt, f"s2{'ab'[i]}"), "stage2", best_lr, s2["key"], v, cfg["study"]["seed"], mean, std)
            for i, v in enumerate(s2["values"])]


def seed_runs(cfg, cls_cfg, opt, setting: dict, mean, std) -> list:
    return [_run(cfg, cls_cfg, opt, _rid(cfg, opt, f"best_s{s}"), "seed", setting["lr"], setting.get("key"), setting.get("value"),
                 s, mean, std) for s in cfg["study"]["extra_seeds"]]


# ------------------------------------------------------------------------------------- ranking
def rank_key(rec) -> tuple:
    """Larger is better: VAL macro-F1, then VAL accuracy, then FEWER steps to the selected checkpoint."""
    step = rec.get("selected_step")
    return (rec["best_val_macro_f1"], rec.get("selected_val_acc") or rec.get("best_val_acc") or 0.0,
            -(step if step is not None else rec.get("steps_run") or 0))


def _record(runs_dir, rid):
    rec = RunRecord(rid, runs_dir)
    return rec if os.path.exists(rec.path) else None


def _finished(runs_dir, rids):
    recs = []
    for rid in rids:
        rec = _record(runs_dir, rid)
        if rec is None or rec["status"] not in DONE:
            raise StudyIncomplete(f"{rid} is not finished" + ("" if rec is None else f" (status={rec['status']})"))
        recs.append(rec)
    return recs


def _best(recs):
    ok = [r for r in recs if r["status"] == "completed"]
    if not ok:
        raise StudyIncomplete("no completed run to select from")
    return max(ok, key=rank_key)


# ------------------------------------------------------------------------------------- state
def _state_path(state_dir, opt):
    return os.path.join(state_dir, f"{opt}.json")


def load_state(state_dir: str, opt: str) -> dict:
    p = _state_path(state_dir, opt)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"optimiser": opt}


def _save_state(state_dir, opt, st):
    os.makedirs(state_dir, exist_ok=True)
    tmp = _state_path(state_dir, opt) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)
    os.replace(tmp, _state_path(state_dir, opt))


def _stamp():
    return {"locked_utc": datetime.now(timezone.utc).isoformat(), "commit_hash": get_git_hash()}


def lock_stage1(cfg, opt, runs_dir, state_dir) -> dict:
    """Pick the best of the 5 learning rates (idempotent: a locked stage 1 is returned unchanged)."""
    st = load_state(state_dir, opt)
    if "stage1" in st:
        return st["stage1"]
    rids = [_rid(cfg, opt, f"lr{i + 1}") for i in range(5)]
    recs = _finished(runs_dir, rids)
    best = _best(recs)
    st["stage1"] = {**_stamp(), "best_run_id": best.run_id, "best_lr": best["config"]["lr"],
                    "scores": {r.run_id: (r["best_val_macro_f1"] if r["status"] == "completed" else None) for r in recs}}
    _save_state(state_dir, opt, st)
    return st["stage1"]


def lock_best_setting(cfg, opt, runs_dir, state_dir) -> dict:
    """Pick the best setting of the 7 study runs (idempotent)."""
    st = load_state(state_dir, opt)
    if "best_setting" in st:
        return st["best_setting"]
    if "stage1" not in st:
        raise StudyIncomplete(f"{opt}: stage 1 is not locked")
    rids = [_rid(cfg, opt, f"lr{i + 1}") for i in range(5)] + [_rid(cfg, opt, f"s2{c}") for c in "ab"]
    recs = _finished(runs_dir, rids)
    best = _best(recs)
    c = best["config"]
    st["best_setting"] = {**_stamp(), "run_id": best.run_id, "lr": c["lr"], "key": c.get("sweep_key"), "value": c.get("sweep_value"),
                          "stage": c["stage"], "scores": {r.run_id: (r["best_val_macro_f1"] if r["status"] == "completed" else None) for r in recs}}
    _save_state(state_dir, opt, st)
    return st["best_setting"]


def setting_run_ids(cfg, opt, state_dir) -> list:
    """The 3 runs (seed 42 + the 2 extra seeds) of an optimiser's locked best setting."""
    bs = load_state(state_dir, opt)["best_setting"]
    return [bs["run_id"]] + [_rid(cfg, opt, f"best_s{s}") for s in cfg["study"]["extra_seeds"]]


def overall_stats(cfg, runs_dir, state_dir) -> dict:
    out = {}
    for opt in cfg["optimisers"]:
        recs = _finished(runs_dir, setting_run_ids(cfg, opt, state_dir))
        ok = [r for r in recs if r["status"] == "completed"]
        m, s = mean_std([r["best_val_macro_f1"] for r in ok])
        out[opt] = {"run_ids": [r.run_id for r in recs], "n_completed": len(ok), "mean_val_macro_f1": m, "std_val_macro_f1": s,
                    "mean_val_acc": mean_std([r.get("selected_val_acc") or r["best_val_acc"] for r in ok])[0],
                    "best_seed_run": _best(recs).run_id}
    return out


def lock_overall(cfg, runs_dir, state_dir, out_path="results/selection_optimisers.json") -> dict:
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} already exists: the optimiser selection is locked")
    stats = overall_stats(cfg, runs_dir, state_dir)
    winner = max(stats, key=lambda o: (stats[o]["mean_val_macro_f1"], stats[o]["mean_val_acc"]))
    sel = {**_stamp(), "criterion": "highest mean VAL macro-F1 over the 3 seeds of each optimiser's best setting; "
           "TEST once, for that setting's best seed (by VAL macro-F1)",
           "winner": winner, "optimisers": stats, "test_run_id": stats[winner]["best_seed_run"],
           "allowed_test_runs": [stats[winner]["best_seed_run"]]}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=2)
    return sel


def load_selection_optimisers(path="results/selection_optimisers.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def all_run_ids(cfg, state_dir=None) -> list:
    """Every planned run id (stage 2 / seed ids are known up front: only their settings depend on the locks)."""
    ids = []
    for opt in cfg["optimisers"]:
        ids += [_rid(cfg, opt, f"lr{i + 1}") for i in range(5)] + [_rid(cfg, opt, f"s2{c}") for c in "ab"]
        ids += [_rid(cfg, opt, f"best_s{s}") for s in cfg["study"]["extra_seeds"]]
    return ids
