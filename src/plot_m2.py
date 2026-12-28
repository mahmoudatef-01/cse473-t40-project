"""Milestone 2 figures.

    python -m src.plot_m2 [--runs results/runs] [--out results/figures]

The command redraws every figure that needs only run records (no GPU, no dataset): classifier curves,
VAE-GAN loss curves, and ratio 0 against ratio 1. The image figures are drawn by the Colab notebook.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.build_tables import FAMILY_LABEL, load_runs
from src.stats import mean_std
from src.vae_gen_eval import _make_mosaic, _to_hwc

BLUE, ORANGE, GREEN = "#2c5f8a", "#c8501e", "#2e8b57"
FAMILY_COLOR = {"resnet18": BLUE, "mobilenetv2": GREEN, "vit": ORANGE}


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def classifier_curves(runs: dict, selection: dict, path: str) -> str:
    """Training loss and VAL macro-F1 of the three locked classifiers: mean and range over the seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for fam, sel in selection["families"].items():
        hs = [runs[r]["val_history"] for r in [sel["run_id"], *sel["seed_run_ids"]] if r in runs]
        n = min(map(len, hs))                                    # early stopping makes some runs shorter
        steps = [h["step"] for h in hs[0][:n]]
        for ax, key in zip(axes, ("train_loss", "val_macro_f1")):
            v = np.array([[h[key] for h in hist[:n]] for hist in hs])
            ax.plot(steps, v.mean(0), color=FAMILY_COLOR[fam], label=f"{FAMILY_LABEL[fam]} ({len(hs)} seeds)")
            ax.fill_between(steps, v.min(0), v.max(0), color=FAMILY_COLOR[fam], alpha=0.18, lw=0)
    axes[0].set(xlabel="step", ylabel="training loss (cross-entropy)", title="Training", ylim=(0, None))
    axes[1].set(xlabel="step", ylabel="VAL macro-F1", title="Validation")
    for ax in axes:
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
    return _save(fig, path)


def vaegan_curves(runs: dict, run_ids: list, path: str, chosen: str = None) -> str:
    """One row per run, failed runs included: losses, what the discriminator believes, FID and VAL MSE."""
    ids = [r for r in run_ids if runs.get(r, {}).get("history")]
    fig, axes = plt.subplots(len(ids), 4, figsize=(15, 2.7 * len(ids)), squeeze=False)
    for row, rid in zip(axes, ids):
        h = runs[rid]["history"]
        s = [e["step"] for e in h]
        pts = [e for e in h if e.get("fid") is not None]
        row[0].plot(s, [e["d_loss"] for e in h], color=BLUE, label="discriminator")
        row[0].plot(s, [e["adv"] for e in h], color=ORANGE, label="adversarial (decoder)")
        row[1].plot(s, [e["rec"] for e in h], color=GREEN, label="reconstruction (sum per image)")
        row[2].plot(s, [e["p_real"] for e in h], color=BLUE, label="real images")
        row[2].plot(s, [e["p_fake"] for e in h], color=ORANGE, label="generated images")
        row[2].axhline(0.5, color="grey", lw=0.8, ls="--")
        row[2].set_ylim(0, 1)
        row[3].plot([e["step"] for e in pts], [e["fid"] for e in pts], "-o", ms=3, color=BLUE, label="FID (2,048 images)")
        row[0].set_ylabel(rid.replace("m2_vaegan_", "") + (" (chosen)" if rid == chosen else ""), fontweight="bold")
        for ax in row:
            ax.grid(alpha=0.25); ax.legend(fontsize=7)
    for ax, t in zip(axes[0], ("Losses", "Reconstruction loss", "Mean P(real)", "FID during training")):
        ax.set_title(t)
    for ax in axes[-1]:
        ax.set_xlabel("step")
    fig.tight_layout()
    return _save(fig, path)


def synthetic_bars(runs: dict, prefix: str, path: str) -> str:
    """VAL and TEST macro-F1 at ratio 0 and 1: mean, standard deviation, and every seed as a dot."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, key, title in zip(axes, ("best_val_macro_f1", "test_macro_f1"), ("VAL", "TEST")):
        for i, (ratio, color) in enumerate(((0, BLUE), (1, ORANGE))):
            v = [r[key] for rid, r in sorted(runs.items()) if rid.startswith(f"{prefix}_r{ratio}_") and r["status"] == "completed"]
            m, sd = mean_std(v)
            ax.bar(i, m, yerr=sd, color=color, alpha=0.75, width=0.6, capsize=5)
            ax.plot([i] * len(v), v, "o", color="black", ms=4)
            ax.text(i, m / 2, f"{m:.3f}\n± {sd:.3f}", ha="center", color="white", fontweight="bold")
        ax.set_xticks([0, 1], ["ratio 0\nreal only", "ratio 1\nreal + generated"])
        ax.set_title(f"{title} macro-F1 at 10 % of the labels")
        ax.grid(axis="y", alpha=0.25)
    return _save(fig, path)


def _strips(rows: list, row_labels: list, title: str, path: str) -> str:
    """One horizontal strip of images per row, with a label on the left."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(len(rows[0]) * 1.0 + 1.6, len(rows) * 1.05 + 0.5), squeeze=False)
    for ax, imgs, label in zip(axes[:, 0], rows, row_labels):
        ax.imshow(_make_mosaic(_to_hwc(imgs), 1, len(imgs)))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    return _save(fig, path)


def reconstructions(x_val, rec_vae, rec_gan, path: str) -> str:
    return _strips([x_val, rec_vae, rec_gan], ["VAL image", "VAE", "VAE-GAN"],
                   "The same VAL images (one per class) rebuilt by both models", path)


def class_samples(by_class_vae, by_class_gan, y, names: list, path: str, k: int = 6) -> str:
    """k samples of every class: VAE on the left, VAE-GAN on the right of a blank column."""
    import torch

    y = torch.as_tensor(y)
    gap = torch.full((1, *by_class_vae.shape[1:]), 255, dtype=torch.uint8)
    rows = [torch.cat([by_class_vae[y == c][:k], gap, by_class_gan[y == c][:k]]) for c in range(len(names))]
    return _strips(rows, names, "Class-conditional samples: VAE (left) and VAE-GAN (right)", path)


def main(argv=None):
    import json

    from src.vaegan_train import load_vaegan_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--selection", default="results/selection_classifiers.json")
    ap.add_argument("--vaegan-selection", default="results/selection_vaegan.json")
    a = ap.parse_args(argv)
    runs, cfg = load_runs(a.runs), load_vaegan_config()
    print("wrote", classifier_curves(runs, json.load(open(a.selection, encoding="utf-8")), os.path.join(a.out, "fig_2_1_classifier_curves.png")))
    ids = list(cfg["vaegan"]["runs"])
    if any(runs.get(r, {}).get("history") for r in ids):
        chosen = json.load(open(a.vaegan_selection, encoding="utf-8"))["run_id"] if os.path.exists(a.vaegan_selection) else None
        print("wrote", vaegan_curves(runs, ids, os.path.join(a.out, "fig_2_4_vaegan_curves.png"), chosen))
    prefix = cfg["synthetic"]["run_id_prefix"]
    if sum(r.startswith(prefix) and runs[r]["status"] == "completed" for r in runs) == 6:
        print("wrote", synthetic_bars(runs, prefix, os.path.join(a.out, "fig_2_5_synthetic_ratio.png")))


if __name__ == "__main__":
    main()
