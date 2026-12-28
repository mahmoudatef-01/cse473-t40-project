"""Figures for the optimiser study (Step 2), drawn only from run JSONs and the stage-lock files.

    python -m src.plot_optimisers [--runs results/runs] [--state results/optim_state] [--out results/figures]

fig_2_2_optimiser_lr_sweep.png    left: stage-1 VAL accuracy against learning rate (log axis), one line per optimiser;
                                  a diverged run is drawn as a cross on the bottom edge.
                                  right: VAL macro-F1 against step for each optimiser's locked best setting (seed 42 run).
"""
import argparse
import os

from src.build_tables import load_runs
from src.optim_study import load_optimiser_config, load_state

COLORS = {"sgd": "#2c5f8a", "rmsprop": "#c0392b", "adam": "#2e8b57", "adamw": "#b9770e", "nadam": "#7d3c98"}


def plot_lr_sweep(runs: dict, cfg: dict, state_dir: str, path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    swept = [runs.get(f"{cfg['study']['run_id_prefix']}_{o}_lr{i + 1}") for o, c in cfg["optimisers"].items() for i in range(len(c["lrs"]))]
    floor = min([r["selected_val_acc"] for r in swept if r and r["status"] == "completed"], default=0.0) - 3
    for opt, ocfg in cfg["optimisers"].items():
        xs, ys, bad = [], [], []
        for i, lr in enumerate(ocfg["lrs"]):
            r = runs.get(f"{cfg['study']['run_id_prefix']}_{opt}_lr{i + 1}")
            if not r:
                continue
            if r["status"] == "completed":
                xs.append(lr); ys.append(r["selected_val_acc"])
            else:
                bad.append(lr)
        a.plot(xs, ys, "-o", color=COLORS[opt], label=ocfg["label"], ms=4)
        a.plot(bad, [floor] * len(bad), "x", color=COLORS[opt], ms=8)
        bs = load_state(state_dir, opt).get("best_setting")
        if bs and bs["run_id"] in runs:
            r = runs[bs["run_id"]]
            b.plot([h["step"] for h in r["val_history"]], [h["val_macro_f1"] for h in r["val_history"]],
                   color=COLORS[opt], label=f"{ocfg['label']} ({bs['run_id'].split('_', 3)[-1]})")
    a.set_xscale("log"); a.set_ylim(bottom=floor - 1)
    a.set_xlabel("learning rate (log scale)"); a.set_ylabel("VAL accuracy, % (selected checkpoint)")
    a.set_title("Stage 1: learning-rate sweep (x = diverged)"); a.legend(fontsize=8)
    b.set_xlabel("step"); b.set_ylabel("VAL macro-F1"); b.set_title("Best setting of each optimiser (seed 42)"); b.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--state", default="results/optim_state")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--config", default="configs/m2/optimisers.yaml")
    a = ap.parse_args(argv)
    print("wrote", plot_lr_sweep(load_runs(a.runs), load_optimiser_config(a.config), a.state,
                                  os.path.join(a.out, "fig_2_2_optimiser_lr_sweep.png")))


if __name__ == "__main__":
    main()
