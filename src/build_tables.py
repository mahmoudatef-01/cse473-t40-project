"""Generate the Milestone 2 tables from results/runs/*.json and results/profiles/*.json.

    python -m src.build_tables [--runs results/runs] [--profiles results/profiles]
                               [--selection results/selection_classifiers.json] [--out results/tables]

Tables are NEVER typed by hand. Implemented here: Table 2.1 (+ the all-trials listing),
Table 2.2 (optimiser study: every run + per-optimiser summary), Table 2.3 (VAE against VAE-GAN), Table 2.4 (generated
images as training data; numbering of the Milestone 2 slides) and Table 2.6. A table is skipped until its data exists.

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
from src.stats import is_real_difference, mean_std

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



# --------------------------------------------------------------------------------- Table 2.2
T22_HEADER = ["Optimiser", "Stage", "Run_ID", "Seed", "LR", "Sweep_Key", "Sweep_Value", "Weight_Decay", "Status",
              "Val_Acc", "Val_MacroF1", "Selected_Step", "Steps_Run", "Early_Stopped", "Steps_to_90pct_Val_Acc",
              "Skipped_Updates", "Train_Time_Sec", "Best_Setting"]
T22S_HEADER = ["Optimiser", "Best_Setting", "N_Seeds", "Val_Acc_Mean", "Val_Acc_Std", "Val_MacroF1_Mean", "Val_MacroF1_Std",
               "Steps_to_90pct_Mean", "Steps_to_90pct_Std", "Train_Time_Sec_Mean", "Best_Mean", "Real_Diff_vs_Best",
               "Test_Run_ID", "Test_Acc", "Test_MacroF1", "Notes"]


def _opt_runs(runs: dict, opt_cfg: dict) -> dict:
    """{optimiser: [records]} for every study run that exists, in planned order."""
    from src.optim_study import all_run_ids
    ids = all_run_ids(opt_cfg)
    out = {o: [] for o in opt_cfg["optimisers"]}
    for rid in ids:
        r = runs.get(rid)
        if r:
            out[r["config"]["optimiser"]].append(r)
    return out


def _setting_text(rec: dict, label_key: bool = True) -> str:
    c = rec["config"]
    o = c["optimizer"]
    txt = f"lr={c['lr']:g}"
    if c.get("sweep_key"):
        txt += f", {c['sweep_key']}={c['sweep_value']:g}"
    elif o.get("name") in ("adamw_scratch",):
        txt += f", wd={o.get('weight_decay'):g}"
    return txt


def build_table_2_2(runs: dict, opt_cfg: dict, state_dir: str = None):
    """One row per optimiser-study run (all stages and seeds), plus Steps_to_90pct against the optimiser's best VAL acc."""
    from src.optim_study import load_state
    from src.run_logger import steps_to_fraction
    rows = []
    for opt, recs in _opt_runs(runs, opt_cfg).items():
        done = [r for r in recs if r.get("status") == "completed"]
        ref = max((r["best_val_acc"] for r in done), default=None)
        best = (load_state(state_dir, opt).get("best_setting", {}).get("run_id") if state_dir else None)
        for r in recs:
            c = r["config"]
            hist = r.get("val_history") or []
            to90 = steps_to_fraction(hist, 0.9, ref) if (hist and ref is not None and r.get("status") == "completed") else None
            wd = c["optimizer"].get("weight_decay")
            rows.append([opt_cfg["optimisers"][opt]["label"], c["stage"], r["run_id"], r.get("seed"), c["lr"],
                         _blank(c.get("sweep_key")), _blank(c.get("sweep_value")), _blank(wd), r.get("status"),
                         _blank(r.get("selected_val_acc")), _blank(r.get("best_val_macro_f1")), _blank(r.get("selected_step")),
                         _blank(r.get("steps_run")), _blank(r.get("early_stopped")), _blank(to90), _blank(r.get("skipped_updates")),
                         _blank(r.get("total_train_time_sec")), "Yes" if best == r["run_id"] else ""])
    return T22_HEADER, rows


def build_table_2_2_summary(runs: dict, opt_cfg: dict, state_dir: str, selection: dict = None):
    """Per optimiser: its locked best setting over 3 seeds (mean +/- std), steps to 90%, and the one TEST run."""
    from src.optim_study import load_state, setting_run_ids
    from src.run_logger import steps_to_fraction
    stats = {}
    per = _opt_runs(runs, opt_cfg)
    for opt in opt_cfg["optimisers"]:
        st = load_state(state_dir, opt)
        if "best_setting" not in st:
            continue
        recs = [runs[r] for r in setting_run_ids(opt_cfg, opt, state_dir) if r in runs and runs[r].get("status") == "completed"]
        ref = max((r["best_val_acc"] for r in per[opt] if r.get("status") == "completed"), default=None)
        to90 = [steps_to_fraction(r["val_history"], 0.9, ref) for r in recs]
        f1m, f1s = _ms([r["best_val_macro_f1"] for r in recs])
        am, a_s = _ms([_get(r, "selected_val_acc", "best_val_acc") for r in recs])
        tm, ts = _ms([x for x in to90 if x is not None])
        stats[opt] = dict(recs=recs, f1m=f1m, f1s=f1s, am=am, as_=a_s, tm=tm, ts=ts, n90=len([x for x in to90 if x is not None]),
                          time=_ms([r.get("total_train_time_sec") for r in recs])[0])
    best_opt = max(stats, key=lambda o: stats[o]["f1m"]) if stats else None
    rows = []
    for opt, v in stats.items():
        first = v["recs"][0] if v["recs"] else None
        real = ""
        if best_opt and opt != best_opt:
            b = stats[best_opt]
            real = "yes" if is_real_difference(b["f1m"], b["f1s"] or 0.0, v["f1m"], v["f1s"] or 0.0) else "no (within seed spread)"
        test_rid = selection["test_run_id"] if (selection and selection.get("winner") == opt) else None
        trec = runs.get(test_rid) if test_rid else None
        note = "" if v["n90"] == len(v["recs"]) else f"steps_to_90pct available for {v['n90']}/{len(v['recs'])} seeds"
        rows.append([opt_cfg["optimisers"][opt]["label"], _setting_text(first) if first else "", len(v["recs"]), _blank(v["am"]), _blank(v["as_"]),
                     _blank(v["f1m"]), _blank(v["f1s"]), _blank(v["tm"]), _blank(v["ts"]), _blank(v["time"]),
                     "Yes" if opt == best_opt else "", real, _blank(test_rid),
                     _blank(trec.get("test_acc") if trec else None), _blank(trec.get("test_macro_f1") if trec else None), note])
    return T22S_HEADER, rows


# ------------------------------------------------------------------------------------- writing
def write_csv(path: str, header: list, rows: list) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- Tables 2.3 and 2.4
T23_HEADER = ["Model", "Run_ID", "N_Generated", "FID_Fitted_Gaussian", "FID_Class_Conditional", "Classifier_Agreement_Pct",
              "Val_Recon_MSE", "Diversity_vs_TRAIN", "Copy_Check_Min_L2", "Copy_Check_Median_L2", "Train_Time_Sec", "Step5_Generator", "Notes"]


def build_table_2_3(runs: dict, metrics: dict, generator: dict) -> tuple:
    """VAE against VAE-GAN, from the metrics file of src/generation_compare.py."""
    rows = []
    for name, label in (("vae", "VAE (Milestone 1)"), ("vaegan", "VAE-GAN")):
        m, rid = metrics[name], metrics["run_ids"][name]
        note = f"judge {metrics['judge']}" + ("; training time excludes the M1 VAE it starts from and the FID points" if name == "vaegan" else "")
        rows.append([label, rid, m["n_generated"], m["fid_fitted"], m["fid_class_conditional"], m["agreement"]["agreement_pct"],
                     m["val_recon_mse"], m["diversity_ratio"], round(m["copy_check"]["generated"]["min"], 3),
                     round(m["copy_check"]["generated"]["median"], 3), _blank(_get(runs.get(rid, {}), "total_train_time_sec", "training_time_seconds")),
                     "Yes" if generator.get("generator") == name else "", note])
    return T23_HEADER, rows


T24_HEADER = ["Ratio", "Run_IDs", "N_Seeds", "N_Real", "N_Generated", "Generator",
              "Val_Acc_Mean", "Val_Acc_Std", "Val_MacroF1_Mean", "Val_MacroF1_Std",
              "Test_Acc_Mean", "Test_Acc_Std", "Test_MacroF1_Mean", "Test_MacroF1_Std", "Real_Diff_Val_vs_Ratio0", "Real_Diff_Test_vs_Ratio0"]


def build_table_2_4(runs: dict, prefix: str = "m2_syn") -> tuple:
    """Ratio 0 against ratio 1 at 10 % of the labels, mean and std over the completed seeds."""
    by_ratio = {}
    for rid, r in sorted(runs.items()):
        if rid.startswith(prefix + "_") and r.get("status") == "completed":
            by_ratio.setdefault(r["config"]["ratio"], []).append((rid, r))
    keys = ("selected_val_acc", "best_val_macro_f1", "test_acc", "test_macro_f1")
    stats = {ratio: {k: mean_std([r[k] for _, r in rs]) for k in keys} for ratio, rs in by_ratio.items()}
    rows = []
    for ratio, rs in sorted(by_ratio.items()):
        c, s = rs[0][1]["config"], stats[ratio]
        real = ["", ""]
        if ratio != 0 and 0 in stats:
            real = ["yes" if is_real_difference(*s[k], *stats[0][k]) else "no (within seed spread)" for k in ("best_val_macro_f1", "test_macro_f1")]
        rows.append([ratio, "|".join(rid for rid, _ in rs), len(rs), c["n_train"] - c["n_generated"], c["n_generated"], c["generator"] or "",
                     *[round(v, 6) for k in keys for v in s[k]], *real])
    return T24_HEADER, rows


def build_all(runs_dir="results/runs", profiles_dir="results/profiles", selection_path="results/selection_classifiers.json",
              out_dir="results/tables", cfg_path="configs/m2/classifiers.yaml", opt_cfg_path="configs/m2/optimisers.yaml",
              opt_state_dir="results/optim_state", opt_selection_path="results/selection_optimisers.json",
              gen_metrics_path="results/gen_compare/metrics.json", generator_path="results/selection_generator.json") -> list:
    runs, profiles = load_runs(runs_dir), load_profiles(profiles_dir)
    selection = load_selection(selection_path) if os.path.exists(selection_path) else None
    cfg = load_classifier_config(cfg_path)
    tables = {
        "table_2_1_classifiers.csv": build_table_2_1(runs, profiles, selection, cfg),
        "table_2_1_trials.csv": build_table_2_1_trials(runs, selection, cfg),
        "table_2_6_cost.csv": build_table_2_6(runs, profiles, selection, cfg),
    }
    if os.path.exists(opt_cfg_path) and any(k.startswith("m2_opt_") for k in runs):   # Step 2 has started
        from src.optim_study import load_optimiser_config, load_selection_optimisers
        opt_cfg = load_optimiser_config(opt_cfg_path)
        tables["table_2_2_optimisers.csv"] = build_table_2_2(runs, opt_cfg, opt_state_dir)
        sel_opt = load_selection_optimisers(opt_selection_path) if os.path.exists(opt_selection_path) else None
        tables["table_2_2_summary.csv"] = build_table_2_2_summary(runs, opt_cfg, opt_state_dir, sel_opt)
    if os.path.exists(gen_metrics_path):
        with open(gen_metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
        generator = {}
        if os.path.exists(generator_path):
            with open(generator_path, encoding="utf-8") as f:
                generator = json.load(f)
        tables["table_2_3_generation.csv"] = build_table_2_3(runs, metrics, generator)
    if any(k.startswith("m2_syn_") for k in runs):
        tables["table_2_4_synthetic.csv"] = build_table_2_4(runs)
    written = []
    for name, (header, rows) in tables.items():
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
    ap.add_argument("--opt-config", default="configs/m2/optimisers.yaml")
    ap.add_argument("--opt-state", default="results/optim_state")
    ap.add_argument("--opt-selection", default="results/selection_optimisers.json")
    a = ap.parse_args(argv)
    for p in build_all(a.runs, a.profiles, a.selection, a.out, a.config, a.opt_config, a.opt_state, a.opt_selection):
        print("wrote", p)


if __name__ == "__main__":
    main()
