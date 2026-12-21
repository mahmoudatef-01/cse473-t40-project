"""Generate the Milestone 2 tables from results/runs/*.json and results/profiles/*.json.

    python -m src.build_tables [--runs results/runs] [--profiles results/profiles]
                               [--selection results/selection_classifiers.json] [--out results/tables]

Tables are NEVER typed by hand. Implemented here: Table 2.1 (+ the all-trials listing) and
Table 2.6. Tables 2.2-2.5 are added together with the studies that produce their data.

Conventions: `*_acc` columns are percentages, F1 is in [0, 1]. Val columns describe the SELECTED
(best VAL macro-F1) checkpoint. Std is the sample std (ddof=1) over seeds and is left blank when a
row has a single run. Runs with status `benchmark` are ignored; failed/diverged runs are kept and
labelled.
"""
import argparse
import csv
import glob
import json
import os

from src.m2_config import load_classifier_config
from src.selection import load_selection
from src.stats import mean_std

PREFIX = "m2_adv"
FAMILY_LABEL = {"resnet18": "ResNet18-64", "mobilenetv2": "MobileNetV2-64", "vit": "ViT-Small-64"}


# ------------------------------------------------------------------------------------- loading
def _load_dir(path: str, key: str) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(path, "*.json"))):
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        out[d.get(key) or os.path.splitext(os.path.basename(p))[0]] = d
    return out


def load_runs(runs_dir: str) -> dict:
    return {k: v for k, v in _load_dir(runs_dir, "run_id").items() if v.get("status") != "benchmark"}


def load_profiles(profiles_dir: str) -> dict:
    return _load_dir(profiles_dir, "name") if os.path.isdir(profiles_dir) else {}


def _get(rec: dict, *keys, default=None):
    """First present key. M1 records keep metrics under rec['metrics'] and use other key names."""
    for k in keys:
        if rec.get(k) is not None:
            return rec[k]
    return default


def _ms(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    m, s = mean_std(vals)
    return round(m, 6), (round(s, 6) if len(vals) > 1 else None)


def _blank(x):
    return "" if x is None else x


# --------------------------------------------------------------------------------- Table 2.1
T21_HEADER = ["Group", "Model", "Run_IDs", "Chosen", "N_Seeds", "Label_Pct",
              "Val_Acc_Mean", "Val_Acc_Std", "Val_MacroF1_Mean", "Val_MacroF1_Std",
              "Test_Acc_Mean", "Test_Acc_Std", "Test_MacroF1_Mean", "Test_MacroF1_Std",
              "Params", "Params_Trainable", "Train_Time_Sec_Mean", "Peak_GPU_MB", "Infer_ms_per_img", "Status", "Notes"]


def _row_21(group, model, rids, runs, profiles, chosen="", notes=""):
    recs = [runs[r] for r in rids if r in runs]
    done = [r for r in recs if r.get("status") == "completed"]
    tested = [r for r in done if r.get("test_evaluated")]
    va, vf = _ms([_get(r, "selected_val_acc", "best_val_acc") for r in done]), _ms([r.get("best_val_macro_f1") for r in done])
    ta, tf = _ms([r.get("test_acc") for r in tested]), _ms([r.get("test_macro_f1") for r in tested])
    first = recs[0] if recs else {}
    prof = profiles.get(rids[0], {}) if rids else {}
    statuses = sorted({r.get("status", "") for r in recs})
    peak = [r.get("peak_gpu_mb") for r in recs if r.get("peak_gpu_mb") is not None]
    t_mean, _ = _ms([r.get("total_train_time_sec") for r in done])
    note = notes
    if recs and len(tested) not in (0, len(done)):
        note = (note + "; " if note else "") + f"TEST available for {len(tested)}/{len(done)} runs"
    return [group, model, "|".join(rids), chosen, len(done), first.get("config", {}).get("label_pct", ""),
            _blank(va[0]), _blank(va[1]), _blank(vf[0]), _blank(vf[1]),
            _blank(ta[0]), _blank(ta[1]), _blank(tf[0]), _blank(tf[1]),
            _blank(_get(first, "params", default=prof.get("params"))),
            _blank(_get(first, "params_trainable", default=prof.get("params_trainable"))),
            _blank(t_mean), _blank(max(peak) if peak else None), _blank(prof.get("infer_ms_per_img")),
            "/".join(statuses) if statuses else "missing", note]


def _provisional_trial(runs, fam, cfg):
    best = None
    for t in cfg["architectures"][fam]["trials"]:
        r = runs.get(f"{PREFIX}_{fam}_{t['id']}")
        if r and r.get("status") == "completed" and (best is None or r["best_val_macro_f1"] > best["best_val_macro_f1"]):
            best = r
    return best["run_id"] if best else None


def build_table_2_1(runs: dict, profiles: dict, selection: dict = None, cfg: dict = None):
    cfg = cfg or load_classifier_config()
    rows = []
    rows.append(_row_21("M1 models, new protocol", "Linear probe on frozen VAE (mu)", ["m2_linprobe_vae_100pct"], runs, profiles))
    rows.append(_row_21("M1 models, new protocol", "Fine-tuned VAE encoder", ["m2p_finetune_100pct"], runs, profiles))
    rows.append(_row_21("M1 models, new protocol", "Supervised baseline (M1 encoder, random init)", ["m2p_scratch_100pct"], runs, profiles))

    winner = _winner_from_runs(selection, runs) if selection else None
    for fam in cfg["architectures"]:
        if selection:
            info = selection["families"][fam]
            rids = [info["run_id"]] + [s for s in info["seed_run_ids"] if s in runs]
            note = f"locked trial {info['trial']} (VAL macro-F1), seeds {len([r for r in rids if r in runs])}"
        else:
            rid = _provisional_trial(runs, fam, cfg)
            rids = [rid] if rid else []
            note = "PROVISIONAL: selection not locked yet; TEST not evaluated"
        chosen = "Yes" if winner and winner["winner"] == fam else ""
        rows.append(_row_21("Advanced classifiers (from scratch)", FAMILY_LABEL[fam], rids, runs, profiles, chosen, note))
    rows.append(_row_21("Pretrained reference", "ResNet-18, ImageNet-1k weights, 224x224 input",
                        ["m2_pretrained_r18_100pct"], runs, profiles,
                        notes="upper reference; VAL optimistic (saw TRAIN+VAL images); compare on TEST only"))
    return T21_HEADER, rows


def _winner_from_runs(selection: dict, runs: dict) -> dict:
    """overall_winner() on already-loaded records (same VAL-only rule, no disk access)."""
    stats = {}
    for fam, info in selection["families"].items():
        f1s = [runs[r]["best_val_macro_f1"] for r in [info["run_id"]] + info["seed_run_ids"]
               if r in runs and runs[r].get("status") == "completed"]
        stats[fam] = mean_std(f1s)[0] if f1s else float("-inf")
    return {"winner": max(stats, key=stats.get), "means": stats}


T21T_HEADER = ["Family", "Trial", "Run_ID", "LR", "Weight_Decay", "Arch_Overrides", "Status", "Val_Acc", "Val_MacroF1",
               "Steps_Run", "Early_Stopped", "Train_Time_Sec", "Peak_GPU_MB", "Selected"]


def build_table_2_1_trials(runs: dict, selection: dict = None, cfg: dict = None):
    """Every hyper-parameter trial (the Brief requires all trials to be reported). No TEST columns."""
    cfg = cfg or load_classifier_config()
    rows = []
    for fam, fc in cfg["architectures"].items():
        for t in fc["trials"]:
            rid = f"{PREFIX}_{fam}_{t['id']}"
            r = runs.get(rid, {})
            sel = "Yes" if selection and selection["families"][fam]["run_id"] == rid else ""
            rows.append([FAMILY_LABEL[fam], t["id"], rid, t["lr"], t["weight_decay"],
                         json.dumps(t.get("arch_overrides", {})) if t.get("arch_overrides") else "",
                         r.get("status", "not run"), _blank(_get(r, "selected_val_acc", "best_val_acc")),
                         _blank(r.get("best_val_macro_f1")), _blank(r.get("steps_run")), _blank(r.get("early_stopped")),
                         _blank(r.get("total_train_time_sec")), _blank(r.get("peak_gpu_mb")), sel])
    return T21T_HEADER, rows


# --------------------------------------------------------------------------------- Table 2.6
T26_HEADER = ["Milestone", "Kind", "Model", "Run_ID", "Params", "Params_Trainable", "Train_Time_Sec", "Peak_Train_GPU_MB",
              "Infer_ms_per_img", "Encode_ms_per_img", "Generation_ms_per_img", "Peak_Infer_MB", "Hardware", "Notes"]

M1_VAE_NAMES = ["vae_run1_baseline", "vae_run2_z32", "vae_run3_z128", "vae_run4_beta01", "vae_run5_beta40", "vae_run6_nowarmup"]
M1_CLS_IDS = ["cls_frozen_100pct", "cls_finetune_100pct", "cls_scratch_100pct",
              "cls_frozen_10pct", "cls_finetune_10pct", "cls_scratch_10pct"]
# Models added by later phases (optimiser winner, VAE-GAN, ...) are appended here when their runs exist.
M2_FIXED = [("Linear probe on frozen VAE", "m2_linprobe_vae_100pct"), ("Fine-tuned VAE encoder", "m2p_finetune_100pct"),
            ("Supervised baseline", "m2p_scratch_100pct"), ("Pretrained ResNet-18 reference", "m2_pretrained_r18_100pct")]


def _row_26(milestone, kind, model, rid, runs, profiles, notes=""):
    r, p = runs.get(rid), profiles.get(rid, {})
    r = r or {}
    peak = _get(r, "peak_gpu_mb", "peak_gpu_memory_mb")
    return [milestone, kind, model, rid,
            _blank(_get(r, "params", default=p.get("params"))), _blank(_get(r, "params_trainable", default=p.get("params_trainable"))),
            _blank(_get(r, "total_train_time_sec", "training_time_seconds")), _blank(peak),
            _blank(p.get("infer_ms_per_img")), _blank(p.get("encode_ms_per_img")), _blank(p.get("generation_ms_per_img")),
            _blank(p.get("peak_infer_mb")), _blank(p.get("hardware") or r.get("gpu")),
            notes + ("" if p else ("; " if notes else "") + "no profile yet")]


def build_table_2_6(runs: dict, profiles: dict, selection: dict = None, cfg: dict = None):
    cfg = cfg or load_classifier_config()
    rows = []
    for rid in M1_VAE_NAMES:
        rows.append(_row_26("M1", "VAE (decoder = generator)", rid, rid, runs, profiles, "M1 protocol: 30 epochs"))
    for rid in M1_CLS_IDS:
        rows.append(_row_26("M1", "Classifier", rid, rid, runs, profiles, "M1 protocol: 30 epochs, no augmentation"))
    for label, rid in M2_FIXED:
        rows.append(_row_26("M2", "Classifier", label, rid, runs, profiles, "5460-step protocol"))
    for fam in cfg["architectures"]:
        rid = selection["families"][fam]["run_id"] if selection else _provisional_trial(runs, fam, cfg)
        if rid:
            rows.append(_row_26("M2", "Classifier", FAMILY_LABEL[fam], rid, runs, profiles,
                                "locked trial" if selection else "PROVISIONAL trial"))
    return T26_HEADER, rows


# ------------------------------------------------------------------------------------- writing
def write_csv(path: str, header: list, rows: list) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def build_all(runs_dir="results/runs", profiles_dir="results/profiles", selection_path="results/selection_classifiers.json",
              out_dir="results/tables", cfg_path="configs/m2/classifiers.yaml") -> list:
    runs, profiles = load_runs(runs_dir), load_profiles(profiles_dir)
    selection = load_selection(selection_path) if os.path.exists(selection_path) else None
    cfg = load_classifier_config(cfg_path)
    written = []
    for name, (header, rows) in {
        "table_2_1_classifiers.csv": build_table_2_1(runs, profiles, selection, cfg),
        "table_2_1_trials.csv": build_table_2_1_trials(runs, selection, cfg),
        "table_2_6_cost.csv": build_table_2_6(runs, profiles, selection, cfg),
    }.items():
        path = os.path.join(out_dir, name)
        write_csv(path, header, rows)
        written.append(path)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--profiles", default="results/profiles")
    ap.add_argument("--selection", default="results/selection_classifiers.json")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--config", default="configs/m2/classifiers.yaml")
    a = ap.parse_args(argv)
    for p in build_all(a.runs, a.profiles, a.selection, a.out, a.config):
        print("wrote", p)


if __name__ == "__main__":
    main()
