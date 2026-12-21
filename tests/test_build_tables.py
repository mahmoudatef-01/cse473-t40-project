import csv
import json
import os

import pytest

from src.build_tables import (T21_HEADER, T26_HEADER, build_all, build_table_2_1, build_table_2_1_trials, build_table_2_6,
                              load_profiles, load_runs, main)
from src.m2_config import load_classifier_config
from src.selection import lock_selection

CFG = load_classifier_config("configs/m2/classifiers.yaml")


def _write(d, name, obj):
    os.makedirs(d, exist_ok=True)
    json.dump(obj, open(os.path.join(d, f"{name}.json"), "w"))


def _run(d, rid, f1, acc=60.0, status="completed", test=None, **kw):
    rec = {"run_id": rid, "status": status, "best_val_macro_f1": f1, "best_val_acc": acc + 1, "selected_val_acc": acc,
           "params": 1000, "params_trainable": 900, "total_train_time_sec": 100.0, "peak_gpu_mb": 500.0, "gpu": "Tesla T4",
           "config": {"label_pct": 100}, "test_evaluated": test is not None, "test_acc": test, "test_macro_f1": None if test is None else test / 100}
    rec.update(kw)
    _write(d, rid, rec)


def _fixture(tmp_path, lock=True):
    runs, prof = str(tmp_path / "runs"), str(tmp_path / "profiles")
    for fam, best in (("resnet18", "t3"), ("mobilenetv2", "t1"), ("vit", "t4")):
        for t in ("t1", "t2", "t3", "t4"):
            _run(runs, f"m2_adv_{fam}_{t}", 0.8 if t == best else 0.5, acc=70.0 if t == best else 50.0)
    sel = None
    if lock:
        sel = lock_selection(CFG, runs, str(tmp_path / "sel.json"))
        for fam, base in (("resnet18", 0.84), ("mobilenetv2", 0.7), ("vit", 0.6)):
            for s in (43, 44):
                _run(runs, f"m2_adv_{fam}_sel_s{s}", base, acc=base * 100)
    _run(runs, "m2_pretrained_r18_100pct", 0.95, acc=96.0, test=94.0)
    _run(runs, "m2p_finetune_100pct", 0.6, test=60.0)
    _run(runs, "bench_x", 0.1, status="benchmark")
    # M1-style records use other key names and keep metrics nested
    _write(runs, "vae_run3_z128", {"run_id": "vae_run3_z128", "training_time_seconds": 90.34, "peak_gpu_memory_mb": 212.65,
                                   "gpu": "Tesla T4", "metrics": {}})
    _write(prof, "vae_run3_z128", {"name": "vae_run3_z128", "kind": "vae", "params": 123456, "params_trainable": 123456,
                                   "encode_ms_per_img": 0.01, "generation_ms_per_img": 0.02, "peak_infer_mb": 50.0, "hardware": "Tesla T4"})
    _write(prof, "m2_adv_resnet18_t3", {"name": "m2_adv_resnet18_t3", "kind": "classifier", "params": 2797610,
                                        "infer_ms_per_img": 0.05, "hardware": "Tesla T4"})
    return runs, prof, sel


def _rows(header, rows):
    return [dict(zip(header, r)) for r in rows]


def test_benchmark_runs_are_ignored(tmp_path):
    runs, _, _ = _fixture(tmp_path)
    assert "bench_x" not in load_runs(runs)


def test_table_2_1_layout_means_and_chosen_marker(tmp_path):
    runs, prof, sel = _fixture(tmp_path)
    h, rows = build_table_2_1(load_runs(runs), load_profiles(prof), sel, CFG)
    assert h == T21_HEADER
    by = {r["Model"]: r for r in _rows(h, rows)}
    res = by["ResNet18-64"]
    assert res["N_Seeds"] == 3 and res["Chosen"] == "Yes"
    assert float(res["Val_MacroF1_Mean"]) == pytest.approx((0.8 + 0.84 + 0.84) / 3, abs=1e-5)  # locked trial + 2 extra seeds
    assert float(res["Val_MacroF1_Std"]) > 0 and res["Test_Acc_Mean"] == ""  # no TEST evaluated yet -> blank, not zero
    assert res["Params"] == 1000  # the run record's value wins over the profile's 2797610
    assert float(res["Infer_ms_per_img"]) == 0.05  # from the profile of the locked trial
    assert by["MobileNetV2-64"]["Chosen"] == "" and by["ViT-Small-64"]["Chosen"] == ""
    ref = by["ResNet-18, ImageNet-1k weights, 224x224 input"]
    assert float(ref["Test_Acc_Mean"]) == 94.0 and ref["Test_Acc_Std"] == "" and "VAL optimistic" in ref["Notes"]
    assert by["Fine-tuned VAE encoder"]["Group"] == "M1 models, new protocol"
    assert by["Linear probe on frozen VAE (mu)"]["Status"] == "missing"  # not run yet: shown, not invented


def test_table_2_1_is_provisional_before_the_lock(tmp_path):
    runs, prof, _ = _fixture(tmp_path, lock=False)
    h, rows = build_table_2_1(load_runs(runs), load_profiles(prof), None, CFG)
    res = {r["Model"]: r for r in _rows(h, rows)}["ResNet18-64"]
    assert res["Run_IDs"] == "m2_adv_resnet18_t3" and "PROVISIONAL" in res["Notes"] and res["Chosen"] == ""


def test_test_columns_only_use_test_evaluated_runs(tmp_path):
    runs, prof, sel = _fixture(tmp_path)
    _run(runs, "m2_adv_resnet18_t3", 0.8, acc=70.0, test=65.0)  # only the locked run has TEST so far
    h, rows = build_table_2_1(load_runs(runs), load_profiles(prof), sel, CFG)
    res = {r["Model"]: r for r in _rows(h, rows)}["ResNet18-64"]
    assert float(res["Test_Acc_Mean"]) == 65.0 and "TEST available for 1/3 runs" in res["Notes"]


def test_trials_table_lists_all_12_and_marks_selected(tmp_path):
    runs, _, sel = _fixture(tmp_path)
    h, rows = build_table_2_1_trials(load_runs(runs), sel, CFG)
    r = _rows(h, rows)
    assert len(r) == 12 and sum(x["Selected"] == "Yes" for x in r) == 3
    assert {x["Run_ID"] for x in r if x["Selected"] == "Yes"} == {"m2_adv_resnet18_t3", "m2_adv_mobilenetv2_t1", "m2_adv_vit_t4"}
    assert not any("Test" in c for c in h)  # trials never carry TEST
    assert "drop_path" in next(x for x in r if x["Run_ID"] == "m2_adv_vit_t2")["Arch_Overrides"]


def test_table_2_6_handles_m1_key_names_and_missing_profiles(tmp_path):
    runs, prof, sel = _fixture(tmp_path)
    h, rows = build_table_2_6(load_runs(runs), load_profiles(prof), sel, CFG)
    assert h == T26_HEADER
    by = {r["Run_ID"]: r for r in _rows(h, rows)}
    v = by["vae_run3_z128"]
    assert v["Train_Time_Sec"] == 90.34 and v["Peak_Train_GPU_MB"] == 212.65  # M1 key names
    assert v["Params"] == 123456 and v["Generation_ms_per_img"] == 0.02 and v["Hardware"] == "Tesla T4"
    assert "no profile yet" in by["cls_scratch_100pct"]["Notes"] and by["cls_scratch_100pct"]["Params"] == ""
    assert by["m2_adv_resnet18_t3"]["Notes"].startswith("locked trial")
    assert len(rows) == 6 + 6 + 4 + 3


def test_build_all_and_cli_write_deterministic_csvs(tmp_path):
    runs, prof, sel = _fixture(tmp_path)
    out = str(tmp_path / "tables")
    kw = dict(runs_dir=runs, profiles_dir=prof, selection_path=str(tmp_path / "sel.json"), out_dir=out,
              cfg_path="configs/m2/classifiers.yaml")
    written = build_all(**kw)
    assert sorted(os.path.basename(p) for p in written) == ["table_2_1_classifiers.csv", "table_2_1_trials.csv", "table_2_6_cost.csv"]
    first = {p: open(p, "rb").read() for p in written}
    main(["--runs", runs, "--profiles", prof, "--selection", str(tmp_path / "sel.json"), "--out", out])
    assert all(open(p, "rb").read() == first[p] for p in written)  # same inputs -> byte-identical tables
    rows = list(csv.reader(open(written[0], newline="", encoding="utf-8")))
    assert rows[0] == T21_HEADER and len(rows) == 1 + 3 + 3 + 1
