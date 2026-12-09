import csv
import os
import shutil
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.classifier import DownstreamClassifier
from src.run_logger import get_git_hash, log_run
from src.train_vae import upsert_checkpoint_csv
from src.vae import compute_sha256, seed_everything

SHORT_CLASS_NAMES = [
    "bulbul",
    "crayfish",
    "basset",
    "beagle",
    "patas",
    "binder",
    "helmet",
    "lens cap",
    "arch",
    "hip",
]

CLASSIFIER_RUN_CONFIGS = [
    {"run_id": "cls_frozen_100pct",   "regime": "frozen",   "label_pct": 100, "lr_enc": 0.0,  "lr_head": 1e-3},
    {"run_id": "cls_finetune_100pct", "regime": "finetune", "label_pct": 100, "lr_enc": 3e-4, "lr_head": 1e-3},
    {"run_id": "cls_scratch_100pct",  "regime": "scratch",  "label_pct": 100, "lr_enc": 1e-3, "lr_head": 1e-3},
    {"run_id": "cls_frozen_10pct",    "regime": "frozen",   "label_pct": 10,  "lr_enc": 0.0,  "lr_head": 1e-3},
    {"run_id": "cls_finetune_10pct",  "regime": "finetune", "label_pct": 10,  "lr_enc": 3e-4, "lr_head": 1e-3},
    {"run_id": "cls_scratch_10pct",   "regime": "scratch",  "label_pct": 10,  "lr_enc": 1e-3, "lr_head": 1e-3},
]


def load_classification_dataloaders(npz_path: str, label_pct: int = 100, batch_size: int = 128):
    """Loads 100% or fixed-seed 10% stratified TRAIN split alongside VAL and TEST."""
    data = np.load(npz_path)
    X_train_full = data["X_train"]
    y_train_full = data["y_train"]

    if label_pct == 10:
        idx_10 = data["train_10pct_idx"]
        X_tr_np = X_train_full[idx_10]
        y_tr_np = y_train_full[idx_10]
    else:
        X_tr_np = X_train_full
        y_tr_np = y_train_full

    X_train = torch.from_numpy(X_tr_np).permute(0, 3, 1, 2).float() / 255.0
    y_train = torch.from_numpy(y_tr_np).long()
    X_val = torch.from_numpy(data["X_val"]).permute(0, 3, 1, 2).float() / 255.0
    y_val = torch.from_numpy(data["y_val"]).long()
    X_test = torch.from_numpy(data["X_test"]).permute(0, 3, 1, 2).float() / 255.0
    y_test = torch.from_numpy(data["y_test"]).long()

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader, len(y_tr_np)


@torch.no_grad()
def evaluate_classifier(model: DownstreamClassifier, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits, all_targets = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        all_logits.append(logits.cpu())
        all_targets.append(y)

    logits_cat = torch.cat(all_logits, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)

    top1_preds = logits_cat.argmax(dim=1)
    top1_acc = (top1_preds == targets_cat).float().mean().item() * 100.0

    top5_preds = logits_cat.topk(5, dim=1).indices
    top5_acc = (top5_preds == targets_cat.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0

    y_true_np = targets_cat.numpy()
    y_pred_np = top1_preds.numpy()
    macro_f1 = float(f1_score(y_true_np, y_pred_np, average="macro"))
    cm = confusion_matrix(y_true_np, y_pred_np, labels=list(range(10)))

    return {
        "top1": top1_acc,
        "top5": top5_acc,
        "macro_f1": macro_f1,
        "cm": cm,
    }


def train_single_classifier_run(
    run_cfg: dict,
    npz_path: str,
    pretrained_vae_ckpt: str,
    checkpoints_dir: str,
    cloud_folder_label: str,
    member: str = "Mahmoud Atef Mohamed",
    epochs: int = 30,
    batch_size: int = 128,
    seed: int = 42,
):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    vae_meta = torch.load(pretrained_vae_ckpt, map_location="cpu")
    latent_dim = int(vae_meta["config"]["latent_dim"])

    run_id = run_cfg["run_id"]
    regime = run_cfg["regime"]
    label_pct = run_cfg["label_pct"]

    train_loader, val_loader, test_loader, n_train_samples = load_classification_dataloaders(
        npz_path, label_pct=label_pct, batch_size=batch_size
    )

    model = DownstreamClassifier(
        latent_dim=latent_dim,
        num_classes=10,
        freeze_encoder=(regime == "frozen"),
    ).to(device)

    if regime in ("frozen", "finetune"):
        model.load_pretrained_encoder(pretrained_vae_ckpt, device)
        if regime == "frozen":
            model.set_encoder_frozen(True)

    if regime == "frozen":
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=run_cfg["lr_head"], weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": model.encoder_conv.parameters(), "lr": run_cfg["lr_enc"]},
                {"params": model.fc_mu.parameters(), "lr": run_cfg["lr_enc"]},
                {"params": model.head.parameters(), "lr": run_cfg["lr_head"]},
            ],
            weight_decay=1e-4,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(checkpoints_dir, exist_ok=True)
    ckpt_filename = f"{run_id}_best.pt"
    ckpt_path = os.path.join(checkpoints_dir, ckpt_filename)

    best_val_top1 = -1.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_eval = evaluate_classifier(model, val_loader, device)
        if val_eval["top1"] > best_val_top1:
            best_val_top1 = val_eval["top1"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": run_cfg,
                    "latent_dim": latent_dim,
                    "epoch": epoch,
                    "seed": seed,
                },
                ckpt_path,
            )

    elapsed = time.time() - start_time
    peak_gpu_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    best_ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_val = evaluate_classifier(model, val_loader, device)
    final_test = evaluate_classifier(model, test_loader, device)

    sha256 = compute_sha256(ckpt_path)
    upsert_checkpoint_csv(
        "results/checkpoints.csv",
        {
            "checkpoint_filename": ckpt_filename,
            "model_name": f"Classifier ({regime}, {label_pct}% labels, d_z={latent_dim})",
            "milestone": "Milestone 1",
            "cloud_link": f"{cloud_folder_label}/{ckpt_filename}",
            "sha256_hash": sha256,
            "member": member,
            "commit_hash": get_git_hash(),
        },
    )

    metrics = {
        "best_epoch": int(best_ckpt["epoch"]),
        "n_train_samples": n_train_samples,
        "val_top1": round(final_val["top1"], 2),
        "val_top5": round(final_val["top5"], 2),
        "val_macro_f1": round(final_val["macro_f1"], 4),
        "test_top1": round(final_test["top1"], 2),
        "test_top5": round(final_test["top5"], 2),
        "test_macro_f1": round(final_test["macro_f1"], 4),
    }

    full_config = {
        **run_cfg,
        "latent_dim": latent_dim,
        "pretrained_vae": os.path.basename(pretrained_vae_ckpt),
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "AdamW",
    }
    log_run(
        run_id=run_id,
        member=member,
        config=full_config,
        seed=seed,
        gpu_name=gpu_name,
        session_seconds=elapsed,
        peak_gpu_mb=peak_gpu_mb,
        metrics=metrics,
        runs_dir="results/runs",
    )

    print(
        f"[{run_id}] Val Top-1={metrics['val_top1']:.2f}% | Test Top-1={metrics['test_top1']:.2f}% | "
        f"Test Top-5={metrics['test_top5']:.2f}% | Macro-F1={metrics['test_macro_f1']:.4f} | Time={elapsed:.1f}s"
    )
    return {
        "config": run_cfg,
        "metrics": metrics,
        "time_s": round(elapsed, 1),
        "test_cm": final_test["cm"],
    }


def generate_phase3_artifacts(all_results: list, results_dir: str = "results"):
    """Generates Table 1.3 CSV and Figure 6 (Accuracy Comparison + Confusion Matrix)."""
    os.makedirs(results_dir, exist_ok=True)

    regime_labels = {
        "frozen": "Frozen VAE + Probe",
        "finetune": "Fine-Tuned VAE Encoder",
        "scratch": "Supervised Baseline (Random Init)",
    }

    # 1. Table 1.3 CSV
    table_path = os.path.join(results_dir, "table_1_3_classifiers.csv")
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Run_ID", "Model_Regime", "Label_Budget",
            "Val_Top1_Pct", "Test_Top1_Pct", "Test_Top5_Pct", "Test_Macro_F1", "Train_Time_Seconds"
        ])
        for res in all_results:
            c, m = res["config"], res["metrics"]
            budget_str = f"{c['label_pct']}% ({m['n_train_samples']:,})"
            writer.writerow([
                c["run_id"],
                regime_labels[c["regime"]],
                budget_str,
                f"{m['val_top1']:.2f}",
                f"{m['test_top1']:.2f}",
                f"{m['test_top5']:.2f}",
                f"{m['test_macro_f1']:.4f}",
                f"{res['time_s']:.1f}",
            ])

    # 2. Figure 6: Left = Grouped Bar Chart (100% vs 10%), Right = Normalized Test Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    regimes = ["frozen", "finetune", "scratch"]
    x_pos = np.arange(len(regimes))
    width = 0.35

    acc_100 = [next(r["metrics"]["test_top1"] for r in all_results if r["config"]["regime"] == reg and r["config"]["label_pct"] == 100) for reg in regimes]
    acc_10 = [next(r["metrics"]["test_top1"] for r in all_results if r["config"]["regime"] == reg and r["config"]["label_pct"] == 10) for reg in regimes]

    bars1 = axes[0].bar(x_pos - width / 2, acc_100, width, label="100% Labels (11,700)", color="#1f4e78")
    bars2 = axes[0].bar(x_pos + width / 2, acc_10, width, label="10% Labels (1,170)", color="#5b9bd5")

    axes[0].set_ylabel("Test Top-1 Accuracy (%)")
    axes[0].set_title("Downstream Classification: 100% vs. 10% Label Efficiency")
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(["Frozen VAE\n+ Probe", "Fine-Tuned\nVAE Encoder", "Supervised\nBaseline"])
    axes[0].set_ylim(0, max(acc_100) + 12)
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    # Best overall model on VAL for confusion matrix
    best_res = max(all_results, key=lambda r: r["metrics"]["val_top1"])
    cm = best_res["test_cm"].astype(np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    im = axes[1].imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title(f"Normalized Test Confusion Matrix ({best_res['config']['run_id']})")
    axes[1].set_xticks(range(10))
    axes[1].set_yticks(range(10))
    axes[1].set_xticklabels(SHORT_CLASS_NAMES, rotation=45, ha="right", fontsize=8.5)
    axes[1].set_yticklabels(SHORT_CLASS_NAMES, fontsize=8.5)
    axes[1].set_ylabel("True Class")
    axes[1].set_xlabel("Predicted Class")

    for i in range(10):
        for j in range(10):
            val = cm_norm[i, j]
            axes[1].text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if val > 0.5 else "black",
                fontsize=7.5,
            )

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig_6_classifier_eval.png"), dpi=150)
    plt.close(fig)


def run_all_phase3_experiments(
    npz_path: str,
    pretrained_vae_ckpt: str,
    checkpoints_dir: str,
    cloud_folder_label: str = "GoogleDrive/CSE473_T40/checkpoints",
    member: str = "Mahmoud Atef Mohamed",
    epochs: int = 30,
    batch_size: int = 128,
    seed: int = 42,
):
    all_results = []
    for cfg in CLASSIFIER_RUN_CONFIGS:
        res = train_single_classifier_run(
            run_cfg=cfg,
            npz_path=npz_path,
            pretrained_vae_ckpt=pretrained_vae_ckpt,
            checkpoints_dir=checkpoints_dir,
            cloud_folder_label=cloud_folder_label,
            member=member,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        )
        all_results.append(res)

    generate_phase3_artifacts(all_results, results_dir="results")

    # Package lightweight Git-tracked files for 1-click download from Colab
    os.makedirs("/content/phase3_export/results/runs", exist_ok=True)
    for fn in ["table_1_3_classifiers.csv", "checkpoints.csv", "fig_6_classifier_eval.png"]:
        shutil.copy2(os.path.join("results", fn), os.path.join("/content/phase3_export/results", fn))
    for fn in os.listdir("results/runs"):
        if fn.startswith("cls_") and fn.endswith(".json"):
            shutil.copy2(os.path.join("results/runs", fn), os.path.join("/content/phase3_export/results/runs", fn))

    shutil.make_archive("/content/t40_phase3_results", "zip", "/content/phase3_export")
    print("\nALL 6 CLASSIFIER RUNS COMPLETE! Packaged /content/t40_phase3_results.zip")
    return all_results