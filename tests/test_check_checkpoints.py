"""Damaged checkpoints are found, and a repair keeps the old evidence."""
import json
import os

import torch

from src.check_checkpoints import check_all, checkpoint_status, needed_runs, repair_queue, retrain
from src.data import load_t40
from src.trainer import TrainConfig, train_run


def _run(data, tmp, rid="m2_x"):
    cfg = TrainConfig(max_steps=4, batch_size=16, eval_every=2, amp=False)
    return train_run(rid, {"name": "resnet18_64", "kwargs": {"width": 4}}, {"name": "adamw_scratch", "lr": 0.003}, (data.train_x, data.train_y),
                     (data.val_x, data.val_y), (data.test_x, data.test_y), ckpt_dir=str(tmp / "ck"), runs_dir=str(tmp / "runs"), cfg=cfg,
                     member="first", device="cpu", extra_config={"label_pct": 100, "optimiser": "adamw"})


def test_status_names_every_kind_of_damage(tmp_path):
    rec = {"selected_step": 4550}
    status = lambda rid: checkpoint_status(rid, rec, str(tmp_path))["status"]
    for rid, step in (("good", 4550), ("old", 1638)):
        (tmp_path / rid).mkdir()
        torch.save({"step": step}, tmp_path / rid / "best.pt")
    for rid, content in (("zero", b""), ("broken", b"not a checkpoint")):
        (tmp_path / rid).mkdir()
        (tmp_path / rid / "best.pt").write_bytes(content)
    assert [status(r) for r in ("good", "old", "zero", "broken", "none")] == ["ok", "stale", "empty", "unreadable", "missing"]


def test_retrain_replaces_the_model_and_keeps_the_old_record(fake_npz, tmp_path):
    data = load_t40(fake_npz)
    first = _run(data, tmp_path)
    best = tmp_path / "ck" / "m2_x" / "best.pt"
    ck = torch.load(best, weights_only=False)
    torch.save({**ck, "step": first["selected_step"] - 1}, best)
    kw = dict(ckpt_dir=str(tmp_path / "ck"), runs_dir=str(tmp_path / "runs"))
    assert [r["status"] for r in check_all(**kw)] == ["stale"]
    new = retrain("m2_x", data, **kw, member="second", device="cpu", reason="stale file")
    assert new["status"] == "completed" and new["member"] == "second" and not new["test_evaluated"]
    assert new["config"]["optimizer"] == first["config"]["optimizer"] and new["config"]["optimiser"] == "adamw" and new["seed"] == first["seed"]
    assert [(r["run_id"], r["status"]) for r in check_all(**kw)] == [("m2_x", "ok")]
    lost = json.load(open(tmp_path / "runs" / "m2_x_lost.json"))
    assert lost["status"] == "abandoned" and lost["failure_notes"] == "stale file" and lost["best_val_macro_f1"] == first["best_val_macro_f1"]
    assert os.path.exists(tmp_path / "ck" / "m2_x_lost" / "best.pt")


def test_a_cut_repair_continues_and_a_second_damage_is_archived_too(fake_npz, tmp_path):
    data = load_t40(fake_npz)
    _run(data, tmp_path)
    kw = dict(ckpt_dir=str(tmp_path / "ck"), runs_dir=str(tmp_path / "runs"))
    more = dict(**kw, member="second", device="cpu")
    best = tmp_path / "ck" / "m2_x" / "best.pt"
    best.write_bytes(b"")
    queue = repair_queue(check_all(**kw), kw["runs_dir"])
    assert queue == [("m2_x", f"best.pt on Drive was empty: file step None, recorded step {check_all(**kw)[0]['recorded_step']}")]
    retrain("m2_x", data, **more, reason=queue[0][1])
    os.remove(tmp_path / "runs" / "m2_x.json")                                        # cut right after the old run was archived
    assert repair_queue(check_all(**kw), kw["runs_dir"]) == [("m2_x", "repair continued after a disconnect")]
    assert repair_queue(check_all(**kw), kw["runs_dir"], wanted=["m2_y"]) == []
    assert retrain("m2_x", data, **more, reason="x")["config"]["retrained_because"] == queue[0][1]
    assert repair_queue(check_all(**kw), kw["runs_dir"]) == []
    best.write_bytes(b"")
    assert retrain("m2_x", data, **more, reason="again")["status"] == "completed"
    assert json.load(open(tmp_path / "runs" / "m2_x_lost2.json"))["failure_notes"] == "again"
    assert [r["status"] for r in check_all(**kw)] == ["ok"]


def test_needed_runs_are_the_three_seeds_of_each_best_setting():
    ids = needed_runs("results/optim_state", "results/runs")
    assert len(ids) == len(set(ids)) == 15 and "m2_opt_adamw_best_s44" in ids and "m2_opt_nadam_s2b" in ids
