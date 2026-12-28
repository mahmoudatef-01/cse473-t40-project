"""LaTeX tables and numbers of the Milestone 2 report, generated from the result files.

    python -m src.report_tables [--out report/m2_generated.tex]

report/milestone2_report.tex reads this file. A table whose data does not exist yet prints a visible
"pending" box, so an unfinished report cannot look finished.
"""
import argparse
import csv
import json
import os

PENDING = r"\pending{%s}"
SHORT = {"Linear probe on frozen VAE (mu)": "Linear probe (M1)", "Fine-tuned VAE encoder": "Fine-tuned encoder (M1)",
         "Supervised baseline (M1 encoder, random init)": "Supervised baseline (M1)",
         "ResNet-18, ImageNet-1k weights, 224x224 input": "Pretrained ResNet-18", "AdamW (from scratch)": "AdamW (ours)"}


def esc(s) -> str:
    return "".join({"_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#"}.get(c, c) for c in str(s))


def rows_of(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pm(row: dict, key: str, digits: int, spread: bool = True) -> str:
    """mean, or mean ± std when the row has several seeds."""
    if not row.get(f"{key}_Mean"):
        return "--"
    out = f"{float(row[f'{key}_Mean']):.{digits}f}"
    std = row.get(f"{key}_Std")
    return f"${out} \\pm {float(std):.{digits}f}$" if std and spread else out


def table(cols: str, header: list, body: list) -> str:
    lines = [r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}" + cols + r"@{}}", r"\toprule",
             " & ".join(rf"\textbf{{{h}}}" for h in header) + r" \\", r"\midrule"]
    lines += [r"\midrule" if r is None else " & ".join(r) + r" \\" for r in body]
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}}"])


def table_21(rows: list) -> str:
    body, group = [], None
    for r in rows:
        if group is not None and r["Group"] != group:
            body.append(None)
        group = r["Group"]
        ref = r["Group"].startswith("Pretrained")                 # it saw the VAL images: compared on TEST only
        body.append([esc(SHORT.get(r["Model"], r["Model"])) + (r" \textbf{(selected)}" if r["Chosen"] else ""), r["N_Seeds"],
                     "--" if ref else pm(r, "Val_Acc", 1), "--" if ref else pm(r, "Val_MacroF1", 3), pm(r, "Test_Acc", 1), pm(r, "Test_MacroF1", 3),
                     f"{int(r['Params']) / 1e6:.2f}", f"{float(r['Train_Time_Sec_Mean']):.0f}", f"{float(r['Peak_GPU_MB']):.0f}", f"{float(r['Infer_ms_per_img']):.3f}"])
    return table("lrccccrrrr", ["Model", "Seeds", "VAL \\%", "VAL F1", "TEST \\%", "TEST F1", "Params (M)", "Train (s)", "GPU (MB)", "ms/image"], body)


def table_trials(rows: list) -> str:
    body, fam = [], None
    for r in rows:
        if fam is not None and r["Family"] != fam:
            body.append(None)
        fam = r["Family"]
        arch = json.loads(r["Arch_Overrides"]) if r["Arch_Overrides"] else {}
        body.append([esc(r["Family"]), r["Trial"], f"{float(r['LR']):g}", f"{float(r['Weight_Decay']):g}",
                     esc(", ".join(f"{k} {v}" for k, v in arch.items())) or "--", f"{float(r['Val_Acc']):.1f}", f"{float(r['Val_MacroF1']):.3f}", "yes" if r["Selected"] else ""])
    return table("llrrlrrl", ["Model", "Trial", "Learning rate", "Weight decay", "Other", "VAL acc. (\\%)", "VAL macro-F1", "Selected"], body)


def table_22(summary: list, runs: list) -> str:
    body = []
    for r in summary:
        sweep = [float(x["Val_Acc"]) for x in runs if x["Optimiser"] == r["Optimiser"] and x["Stage"] == "stage1" and x["Status"] == "completed"]
        body.append([esc(SHORT.get(r["Optimiser"], r["Optimiser"])) + (r" \textbf{(best)}" if r["Best_Mean"] else ""), esc(r["Best_Setting"]), pm(r, "Val_Acc", 1), pm(r, "Val_MacroF1", 3),
                     f"{float(r['Steps_to_90pct_Mean']):.0f}", f"{min(sweep):.1f} to {max(sweep):.1f}", f"{float(r['Train_Time_Sec_Mean']):.0f}",
                     f"{float(r['Test_Acc']):.1f} / {float(r['Test_MacroF1']):.3f}" if r["Test_Acc"] else "--"])
    return table("llccrcrc", ["Optimiser", "Best setting", "VAL \\%", "VAL F1", "Steps to 90\\%", "VAL \\% over 5 rates", "Train (s)", "TEST \\% / F1"], body)


def table_23(rows: list) -> str:
    body = [[esc(r["Model"]) + (r" \textbf{(used in Step 5)}" if r["Step5_Generator"] else ""), f"{float(r['FID_Fitted_Gaussian']):.1f}", f"{float(r['FID_Class_Conditional']):.1f}",
             f"{float(r['Classifier_Agreement_Pct']):.1f}", f"{float(r['Val_Recon_MSE']):.5f}", f"{float(r['Train_Time_Sec']):.0f}"] for r in rows]
    return table("lrrrrr", ["Model", "FID, fitted Gaussian", "FID, per class", "Agreement (\\%)", "VAL MSE per pixel", "Train (s)"], body)


def table_24(rows: list) -> str:
    body = [[r["Ratio"], r["N_Seeds"], r["N_Real"], r["N_Generated"], pm(r, "Val_Acc", 1), pm(r, "Val_MacroF1", 3), pm(r, "Test_Acc", 1), pm(r, "Test_MacroF1", 3),
             esc(r["Real_Diff_Val_vs_Ratio0"]) or "--"] for r in rows]
    return table("rrrrccccl", ["Ratio", "Seeds", "Real", "Generated", "VAL acc. (\\%)", "VAL macro-F1", "TEST acc. (\\%)", "TEST macro-F1", "Real difference (VAL)"], body)


def table_contribution(rows: list) -> str:
    body = [[esc(r["Member"]), r["Commits"], r["Merges"], r["Active_Days"], f"+{r['Code_Added']} / -{r['Code_Removed']}", f"+{r['Notebook_Added']} / -{r['Notebook_Removed']}",
             f"+{r['Other_Added']} / -{r['Other_Removed']}", r"\parbox[t]{6cm}{\raggedright\scriptsize " + esc(r["Main_Files"].replace("; ", ", ")) + "}"] for r in rows]
    return table("lrrrrrrl", ["Member", "Commits", "Merges", "Active days", "Code lines", "Notebook lines", "Other lines", "Main code files"], body)


def build(results: str = "results") -> str:
    t = lambda name: rows_of(os.path.join(results, "tables", name))
    winner_path = os.path.join(results, "runs", "m2_opt_adamw_best_s44.json")
    winner = json.load(open(winner_path, encoding="utf-8"))
    repaired = "retrained_because" in winner["config"]
    parts = {
        "TableClassifiers": table_21(t("table_2_1_classifiers.csv")),
        "TableTrials": table_trials(t("table_2_1_trials.csv")),
        "TableOptimisers": table_22(t("table_2_2_summary.csv"), t("table_2_2_optimisers.csv")),
        "TableGeneration": table_23(t("table_2_3_generation.csv")) if t("table_2_3_generation.csv") else PENDING % "Table 2.3: run notebook 08",
        "TableSynthetic": table_24(t("table_2_4_synthetic.csv")) if t("table_2_4_synthetic.csv") else PENDING % "Table 2.4: run notebook 08",
        "TableContribution": table_contribution(t("contribution.csv")) if t("contribution.csv") else PENDING % "run src.git\\_contrib",
        "WinnerTestNote": "" if repaired else PENDING % "The TEST score of AdamW was measured on a stale checkpoint; repair it with notebook 08",
        "WinnerTest": f"{winner['test_acc']:.1f}\\%",
    }
    return "% Generated by src/report_tables.py. Do not edit.\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in parts.items()) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report/m2_generated.tex")
    a = ap.parse_args(argv)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(build(a.results))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
