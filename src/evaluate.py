"""Reproduce a table metric from a listed checkpoint.

    python -m src.evaluate --checkpoint <path.pt> --split val|test [--npz t40_dataset.npz]
                           [--verify-sha results/checkpoints.csv] [--out metrics.json]

Handles Milestone 2 checkpoints (they carry a model spec), Milestone 1 classifiers (cls_*) and
Milestone 1 VAEs (vae_*; reports reconstruction MSE per pixel on [0, 1] images). Evaluation is
deterministic: eval mode, fp32, no augmentation. Choosing --split test is a final evaluation: never
use it to make a decision.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

from src.ckpt_registry import sha256_file
from src.data import iter_eval, load_t40
from src.trainer import evaluate_model


def verify_sha(checkpoint: str, csv_path: str) -> dict:
    """Compare the file's SHA-256 with its row in checkpoints.csv (matched by relative path or name)."""
    actual = sha256_file(checkpoint)
    base = os.path.basename(checkpoint)
    parent = os.path.basename(os.path.dirname(checkpoint))
    keys = {base, f"{parent}/{base}"}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["checkpoint_filename"] in keys:
                return {"listed": True, "sha256": actual, "expected": row["sha256_hash"], "match": actual == row["sha256_hash"]}
    return {"listed": False, "sha256": actual, "expected": None, "match": False}


@torch.no_grad()
def _eval_vae(model, x, device) -> dict:
    model.eval()
    se, n = 0.0, 0
    for xb, _ in iter_eval(x, torch.zeros(len(x), dtype=torch.long), 500):
        xb = xb.to(device)
        recon, _, _ = model(xb)  # eval mode -> z = mu
        se += float(((recon - xb) ** 2).sum())
        n += xb.numel()
    return {"recon_mse_per_pixel": se / n, "n": int(len(x))}


def evaluate_checkpoint(checkpoint: str, split: str, npz: str, device="cpu") -> dict:
    from src.classifier import DownstreamClassifier
    from src.models.registry import build_model
    from src.vae import ConvVAE

    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")
    device = torch.device(device)
    data = load_t40(npz, device)
    x, y = (data.val_x, data.val_y) if split == "val" else (data.test_x, data.test_y)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})

    if "spec" in ck:
        model = build_model(ck["spec"], load_init=False)
        model.load_state_dict(ck["model_state_dict"])
        kind = "m2"
    elif str(cfg.get("run_id", "")).startswith(("vae_", "m2_vaegan_")):
        model = ConvVAE(latent_dim=int(cfg["latent_dim"]))
        model.load_state_dict(ck["model_state_dict"])
        model.to(device)
        return {"checkpoint": os.path.basename(checkpoint), "kind": "m1_vae" if cfg["run_id"].startswith("vae_") else "m2_vaegan", "split": split, **_eval_vae(model, x, device)}
    elif str(cfg.get("run_id", "")).startswith("cls_"):
        model = DownstreamClassifier(latent_dim=int(ck["latent_dim"]), freeze_encoder=(cfg.get("regime") == "frozen"))
        model.load_state_dict(ck["model_state_dict"])
        kind = "m1_classifier"
    else:
        raise ValueError(f"unrecognised checkpoint format: {checkpoint}")

    model.to(device)
    m = evaluate_model(model, x, y, device, amp=False)
    return {
        "checkpoint": os.path.basename(checkpoint), "kind": kind, "split": split, "n": int(len(x)),
        "top1": round(m["top1"], 4), "top5": round(m["top5"], 4), "macro_f1": round(m["macro_f1"], 6),
        "step": ck.get("step"), "run_id": ck.get("run_id", cfg.get("run_id")),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--npz", default="t40_dataset.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--verify-sha", default=None, help="path to results/checkpoints.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    result = evaluate_checkpoint(args.checkpoint, args.split, args.npz, args.device)
    code = 0
    if args.verify_sha:
        result["sha"] = verify_sha(args.checkpoint, args.verify_sha)
        if not result["sha"]["match"]:
            code = 2
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
    return code


if __name__ == "__main__":
    sys.exit(main())
