"""Step 5 - do generated images help a classifier that has 10 % of the labels?

Ratio r adds r generated images per labelled real image, in equal numbers per class. The autoencoder was
trained without labels, so it may have used all TRAIN images; the class Gaussians need labels, so they are
fitted on the codes of the labelled 10 % only. Model, optimiser setting and step budget are the locked
ones of the optimiser study. Each seed also draws its own generated images, so the spread over seeds
includes the randomness of the generator.
"""
import numpy as np

from src.data import concat_synthetic
from src.latent_gaussians import encode_mu, fit_class_gaussians, sample_class_balanced
from src.optim_study import _model_spec, _opt_spec, load_state, train_config
from src.trainer import train_run
from src.vae_gen_eval import decode_latents_to_uint8


def synthetic_runs(cfg: dict) -> list:
    """[(run_id, ratio, seed)] in the order they are trained."""
    s = cfg["synthetic"]
    return [(f"{s['run_id_prefix']}_r{r}_s{seed}", r, int(seed)) for seed in s["seeds"] for r in s["ratios"]]


def labelled_set(data, vae, ratio: float, seed: int, cfg: dict, device):
    """(x, y, n_generated): the labelled 10 % of TRAIN plus the generated images of this ratio and seed."""
    import torch

    x, y = data.train_subset(cfg["synthetic"]["label_pct"])
    if ratio == 0:
        return x, y, 0
    n_classes = int(data.train_y.max()) + 1
    gaussians = fit_class_gaussians(encode_mu(vae, x, device), y.cpu().numpy(), num_classes=n_classes,
                                    method=cfg["synthetic"]["class_cov_method"], source_split="train_10pct")
    per_class = int(round(ratio * len(x) / n_classes))
    z, y_new = sample_class_balanced(gaussians, per_class, np.random.default_rng(seed))
    x_all, y_all = concat_synthetic(x, y, decode_latents_to_uint8(vae, z, device), torch.from_numpy(y_new))
    return x_all, y_all, len(y_new)


def run_study(cfg: dict, opt_cfg: dict, cls_cfg: dict, data, vae, generator: dict, *, ckpt_dir: str, runs_dir: str,
              opt_state_dir: str, member: str, device, train_cfg=None) -> list:
    """Train the six runs (finished ones are skipped, a cut one resumes). TEST is scored once per run."""
    opt = cfg["synthetic"]["optimiser"]
    best = load_state(opt_state_dir, opt)["best_setting"]
    opt_spec = _opt_spec(opt_cfg["optimisers"][opt], best["lr"], best.get("key"), best.get("value"))
    model_spec = _model_spec(opt_cfg, cls_cfg, data.mean, data.std)
    out = []
    for rid, ratio, seed in synthetic_runs(cfg):
        x, y, n_new = labelled_set(data, vae, ratio, seed, cfg, device)
        out.append(train_run(
            rid, model_spec, opt_spec, (x, y), (data.val_x, data.val_y), (data.test_x, data.test_y),
            ckpt_dir=ckpt_dir, runs_dir=runs_dir, cfg=train_cfg or train_config(opt_cfg), seed=seed, final_test=True,
            member=member, device=device,
            extra_config={"study": "synthetic", "label_pct": cfg["synthetic"]["label_pct"], "ratio": ratio,
                          "n_generated": n_new, "generator": generator["generator"] if ratio else None,
                          "generator_run_id": generator["run_id"] if ratio else None,
                          "class_cov_method": cfg["synthetic"]["class_cov_method"] if ratio else None}))
    return out
