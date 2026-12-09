import csv
import os
import shutil
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, TensorDataset

from src.run_logger import get_git_hash, log_run
from src.vae import ConvVAE, compute_sha256, count_active_units, seed_everything, vae_loss_function

CLASS_NAMES = [
    "0: bulbul",
    "1: crayfish",
    "2: basset",
    "3: beagle",
    "4: patas",
    "5: binder",
    "6: football helmet",
    "7: lens cap",
    "8: triumphal arch",
    "9: hip",
]

# Mandatory 6 Conv-VAE Runs (ablation over latent_dim, beta_max, and KL warm-up)
VAE_RUN_CONFIGS = [
    {"run_id": "vae_run1_baseline", "latent_dim": 64,  "beta_max": 1.0, "warmup_epochs": 10, "loss_type": "mse"},
    {"run_id": "vae_run2_z32",      "latent_dim": 32,  "beta_max": 1.0, "warmup_epochs": 10, "loss_type": "mse"},
    {"run_id": "vae_run3_z128",     "latent_dim": 128, "beta_max": 1.0, "warmup_epochs": 10, "loss_type": "mse"},
    {"run_id": "vae_run4_beta01",   "latent_dim": 64,  "beta_max": 0.1, "warmup_epochs": 10, "loss_type": "mse"},
    {"run_id": "vae_run5_beta40",   "latent_dim": 64,  "beta_max": 4.0, "warmup_epochs": 10, "loss_type": "mse"},
    {"run_id": "vae_run6_nowarmup", "latent_dim": 64,  "beta_max": 4.0, "warmup_epochs": 0,  "loss_type": "mse"},
]


def load_t40_dataloaders(npz_path: str, batch_size: int = 128):
    """Loads t40_dataset.npz into float32 [0, 1] NCHW tensors without data leakage."""
    data = np.load(npz_path)
    X_train = torch.from_numpy(data["X_train"]).permute(0, 3, 1, 2).float() / 255.0
    y_train = torch.from_numpy(data["y_train"]).long()
    X_val = torch.from_numpy(data["X_val"]).permute(0, 3, 1, 2).float() / 255.0
    y_val = torch.from_numpy(data["y_val"]).long()
    X_test = torch.from_numpy(data["X_test"]).permute(0, 3, 1, 2).float() / 255.0
    y_test = torch.from_numpy(data["y_test"]).long()

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate_vae(model: ConvVAE, loader: DataLoader, device: torch.device, beta: float, loss_type: str):
    model.eval()
    total_elbo, total_recon, total_kl, n_samples = 0.0, 0.0, 0.0, 0
    mu_list, y_list = [], []

    for x, y in loader:
        x = x.to(device)
        recon_x, mu, logvar = model(x)
        elbo, recon_mse, kl = vae_loss_function(recon_x, x, mu, logvar, beta=beta, loss_type=loss_type)
        bs = x.size(0)
        total_elbo += elbo.item() * bs
        total_recon += recon_mse.item() * bs
        total_kl += kl.item() * bs
        n_samples += bs
        mu_list.append(mu.cpu().numpy())
        y_list.append(y.numpy())

    mu_all = np.concatenate(mu_list, axis=0)
    y_all = np.concatenate(y_list, axis=0)
    return {
        "elbo": total_elbo / n_samples,
        "recon_mse": total_recon / n_samples,
        "kl": total_kl / n_samples,
        "mu_all": mu_all,
        "y_all": y_all,
    }


def upsert_checkpoint_csv(csv_path: str, row_dict: dict):
    """Updates or appends a checkpoint entry in results/checkpoints.csv without duplicates."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    fieldnames = ["checkpoint_filename", "model_name", "milestone", "cloud_link", "sha256_hash", "member", "commit_hash"]
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if r.get("checkpoint_filename") != row_dict["checkpoint_filename"]:
                    rows.append(r)
    rows.append(row_dict)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_single_vae_run(
    run_cfg: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    checkpoints_dir: str,
    cloud_folder_label: str,
    member: str = "Mahmoud Atef Mohamed",
    epochs: int = 30,
    lr: float = 1e-3,
    seed: int = 42,
):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    run_id = run_cfg["run_id"]
    latent_dim = run_cfg["latent_dim"]
    beta_max = run_cfg["beta_max"]
    warmup_epochs = run_cfg["warmup_epochs"]
    loss_type = run_cfg["loss_type"]

    model = ConvVAE(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_elbo": [], "val_elbo": [], "val_recon": [], "val_kl": []}
    best_val_score = float("inf")
    os.makedirs(checkpoints_dir, exist_ok=True)
    ckpt_filename = f"{run_id}_best.pt"
    ckpt_path = os.path.join(checkpoints_dir, ckpt_filename)

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        beta_t = beta_max * min(1.0, epoch / warmup_epochs) if warmup_epochs > 0 else beta_max
        tr_elbo, n_tr = 0.0, 0

        for x, _ in train_loader:
            x = x.to(device)
            optimizer.zero_grad()
            recon_x, mu, logvar = model(x)
            loss, _, _ = vae_loss_function(recon_x, x, mu, logvar, beta=beta_t, loss_type=loss_type)
            loss.backward()
            optimizer.step()
            tr_elbo += loss.item() * x.size(0)
            n_tr += x.size(0)

        train_elbo_avg = tr_elbo / n_tr
        val_stats = evaluate_vae(model, val_loader, device, beta=beta_max, loss_type=loss_type)

        history["train_elbo"].append(train_elbo_avg)
        history["val_elbo"].append(val_stats["elbo"])
        history["val_recon"].append(val_stats["recon_mse"])
        history["val_kl"].append(val_stats["kl"])

        # Save best checkpoint once warm-up finishes (or best overall if no warm-up)
        if epoch >= max(1, warmup_epochs) and val_stats["elbo"] < best_val_score:
            best_val_score = val_stats["elbo"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": run_cfg,
                    "epoch": epoch,
                    "seed": seed,
                },
                ckpt_path,
            )

    elapsed = time.time() - start_time
    peak_gpu_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    # Reload best checkpoint for final VAL & TEST evaluation
    best_ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_val = evaluate_vae(model, val_loader, device, beta=beta_max, loss_type=loss_type)
    final_test = evaluate_vae(model, test_loader, device, beta=beta_max, loss_type=loss_type)
    active_units = count_active_units(final_val["mu_all"], threshold=0.01)

    sha256 = compute_sha256(ckpt_path)
    upsert_checkpoint_csv(
        "results/checkpoints.csv",
        {
            "checkpoint_filename": ckpt_filename,
            "model_name": f"ConvVAE (d_z={latent_dim}, beta={beta_max}, warmup={warmup_epochs > 0})",
            "milestone": "Milestone 1",
            "cloud_link": f"{cloud_folder_label}/{ckpt_filename}",
            "sha256_hash": sha256,
            "member": member,
            "commit_hash": get_git_hash(),
        },
    )

    metrics = {
        "best_epoch": int(best_ckpt["epoch"]),
        "val_elbo": round(final_val["elbo"], 4),
        "val_recon_mse": round(final_val["recon_mse"], 5),
        "val_kl": round(final_val["kl"], 4),
        "test_elbo": round(final_test["elbo"], 4),
        "test_recon_mse": round(final_test["recon_mse"], 5),
        "test_kl": round(final_test["kl"], 4),
        "active_units": active_units,
        "latent_dim": latent_dim,
    }

    full_config = {**run_cfg, "epochs": epochs, "batch_size": train_loader.batch_size, "lr": lr, "optimizer": "Adam"}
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
        f"[{run_id}] Val Recon={metrics['val_recon_mse']:.5f} | Val KL={metrics['val_kl']:.2f} | "
        f"Test Recon={metrics['test_recon_mse']:.5f} | Active={active_units}/{latent_dim} | Time={elapsed:.1f}s"
    )
    return {
        "config": run_cfg,
        "metrics": metrics,
        "time_s": round(elapsed, 1),
        "history": history,
        "ckpt_path": ckpt_path,
        "val_mu": final_val["mu_all"],
        "val_y": final_val["y_all"],
    }


def generate_phase2_artifacts(all_results: list, test_loader: DataLoader, results_dir: str = "results"):
    """Generates Table 1.2 CSV and Figures 2, 3, 4, and 5."""
    os.makedirs(results_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Table 1.2 CSV
    table_path = os.path.join(results_dir, "table_1_2_vae_runs.csv")
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Run_ID", "Latent_Dim", "Beta_Max", "Warmup", "Loss",
            "Val_Recon_MSE", "Val_KL", "Test_Recon_MSE", "Active_Units", "Time_Seconds"
        ])
        for res in all_results:
            c, m = res["config"], res["metrics"]
            writer.writerow([
                c["run_id"],
                c["latent_dim"],
                c["beta_max"],
                "Yes" if c["warmup_epochs"] > 0 else "No",
                c["loss_type"].upper(),
                f"{m['val_recon_mse']:.5f}",
                f"{m['val_kl']:.2f}",
                f"{m['test_recon_mse']:.5f}",
                f"{m['active_units']}/{c['latent_dim']}",
                f"{res['time_s']:.1f}",
            ])

    # 2. Figure 2: Training & Validation Convergence Curves across Runs 1-6
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for res in all_results:
        rid = res["config"]["run_id"].replace("vae_", "")
        h = res["history"]
        epochs_x = range(1, len(h["val_elbo"]) + 1)
        axes[0].plot(epochs_x, h["val_elbo"], label=rid)
        axes[1].plot(epochs_x, h["val_recon"], label=rid)
        axes[2].plot(epochs_x, h["val_kl"], label=rid)

    axes[0].set_title("Validation Total Negative ELBO")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Validation Reconstruction MSE")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Per-Pixel MSE")
    axes[2].set_title("Validation KL Divergence")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("KL (nats)")
    axes[2].legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig_2_vae_curves.png"), dpi=150)
    plt.close(fig)

    # Use Run 1 (baseline d_z=64, beta=1.0) for qualitative visualizations
    baseline_res = all_results[0]
    ckpt = torch.load(baseline_res["ckpt_path"], map_location=device)
    model = ConvVAE(latent_dim=baseline_res["config"]["latent_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 3. Figure 3: Test Set Originals vs Reconstructions (10 classes x 2 columns = 20 panels)
    test_x, test_y = next(iter(test_loader))
    chosen_imgs = []
    for cls_id in range(10):
        idx = (test_y == cls_id).nonzero(as_tuple=True)[0][0]
        chosen_imgs.append(test_x[idx])
    batch_imgs = torch.stack(chosen_imgs).to(device)
    with torch.no_grad():
        recon_imgs, _, _ = model(batch_imgs)

    fig, axes = plt.subplots(2, 10, figsize=(15, 3.6))
    for col in range(10):
        axes[0, col].imshow(batch_imgs[col].cpu().permute(1, 2, 0).numpy())
        axes[0, col].axis("off")
        axes[0, col].set_title(f"C{col}", fontsize=8)
        axes[1, col].imshow(recon_imgs[col].cpu().permute(1, 2, 0).numpy())
        axes[1, col].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=9)
    axes[1, 0].set_ylabel("Recon", fontsize=9)
    plt.suptitle("Test Set Originals (Top) vs. Conv-VAE Reconstructions (Bottom)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig_3_vae_reconstructions.png"), dpi=150)
    plt.close(fig)

    # 4. Figure 4: 2D t-SNE Projection of Validation Latent Means
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, init="pca", learning_rate="auto")
    z_2d = tsne.fit_transform(baseline_res["val_mu"])
    val_y = baseline_res["val_y"]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    cmap = plt.get_cmap("tab10")
    for cls_id in range(10):
        mask = val_y == cls_id
        ax.scatter(z_2d[mask, 0], z_2d[mask, 1], s=14, alpha=0.75, color=cmap(cls_id), label=CLASS_NAMES[cls_id])
    ax.set_title("2D t-SNE of Conv-VAE Validation Latent Means (Run 1, d_z=64)")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig_4_latent_tsne.png"), dpi=150)
    plt.close(fig)

    # 5. Figure 5: Latent Space Interpolations & Random Prior Samples z ~ N(0, I)
    with torch.no_grad():
        mu_pair, _ = model.encode(batch_imgs[:2])
        alphas = torch.linspace(0, 1, steps=8, device=device).unsqueeze(1)
        z_interp = (1.0 - alphas) * mu_pair[0:1] + alphas * mu_pair[1:2]
        interp_imgs = model.decode(z_interp).cpu()

        torch.manual_seed(42)
        z_prior = torch.randn(8, baseline_res["config"]["latent_dim"], device=device)
        prior_imgs = model.decode(z_prior).cpu()

    fig, axes = plt.subplots(2, 8, figsize=(13, 3.6))
    for i in range(8):
        axes[0, i].imshow(interp_imgs[i].permute(1, 2, 0).numpy())
        axes[0, i].axis("off")
        axes[1, i].imshow(prior_imgs[i].permute(1, 2, 0).numpy())
        axes[1, i].axis("off")
    axes[0, 0].set_title("Latent Interpolation (Class 0 -> Class 1)", loc="left", fontsize=9, fontweight="bold")
    axes[1, 0].set_title("Prior Samples z ~ N(0, I)", loc="left", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "fig_5_latent_interpolations.png"), dpi=150)
    plt.close(fig)


def run_all_phase2_experiments(
    npz_path: str,
    checkpoints_dir: str,
    cloud_folder_label: str = "GoogleDrive/CSE473_T40/checkpoints",
    member: str = "Mahmoud Atef Mohamed",
    epochs: int = 30,
    batch_size: int = 128,
    seed: int = 42,
):
    train_loader, val_loader, test_loader = load_t40_dataloaders(npz_path, batch_size=batch_size)
    all_results = []
    for cfg in VAE_RUN_CONFIGS:
        res = train_single_vae_run(
            run_cfg=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            checkpoints_dir=checkpoints_dir,
            cloud_folder_label=cloud_folder_label,
            member=member,
            epochs=epochs,
            seed=seed,
        )
        all_results.append(res)

    generate_phase2_artifacts(all_results, test_loader, results_dir="results")

    # Package all lightweight Git-tracked files for 1-click download from Colab
    os.makedirs("/content/phase2_export/results/runs", exist_ok=True)
    for fn in ["table_1_2_vae_runs.csv", "checkpoints.csv", "fig_2_vae_curves.png", "fig_3_vae_reconstructions.png", "fig_4_latent_tsne.png", "fig_5_latent_interpolations.png"]:
        shutil.copy2(os.path.join("results", fn), os.path.join("/content/phase2_export/results", fn))
    for fn in os.listdir("results/runs"):
        if fn.endswith(".json"):
            shutil.copy2(os.path.join("results/runs", fn), os.path.join("/content/phase2_export/results/runs", fn))

    shutil.make_archive("/content/t40_phase2_results", "zip", "/content/phase2_export")
    print("\nALL 6 CONV-VAE RUNS COMPLETE! Packaged /content/t40_phase2_results.zip")
    return all_results