import csv
import json

import pytest
import torch

from src.ckpt_registry import sha256_file
from src.data import load_t40
from src.evaluate import evaluate_checkpoint, main, verify_sha
from src.models.linear_probe import build_mu_cache
from src.profiling import count_params, find_checkpoints, measure_inference_ms, profile_checkpoint
from src.trainer import TrainConfig, train_run
from src.vae import ConvVAE

SPEC = {"name": "m1_classifier", "kwargs": {"regime": "scratch", "latent_dim": 16}}
OPT = {"name": "adamw", "lr": 1e-3, "weight_decay": 1e-4}


@pytest.fixture(scope="module")
def trained(tmp_path_factory, fake_npz):
    tmp = tmp_path_factory.mktemp("ev")
    d = load_t40(fake_npz)
    cfg = TrainConfig(max_steps=20, batch_size=16, eval_every=10, patience=100, amp=False)
    rec = train_run("ev_run", SPEC, OPT, (d.train_x, d.train_y), (d.val_x, d.val_y), (d.test_x, d.test_y),
                    ckpt_dir=str(tmp / "ckpt"), runs_dir=str(tmp / "runs"), cfg=cfg, seed=1, device="cpu", final_test=True)
    return rec, str(tmp / "ckpt" / "ev_run" / "best.pt")


def test_evaluate_reproduces_logged_val_and_test(trained, fake_npz):
    rec, ckpt = trained
    v = evaluate_checkpoint(ckpt, "val", fake_npz)
    t = evaluate_checkpoint(ckpt, "test", fake_npz)
    assert v["top1"] == pytest.approx(rec["selected_val_acc"], abs=1e-3)
    assert v["macro_f1"] == pytest.approx(rec["best_val_macro_f1"], abs=1e-5)
    assert t["top1"] == pytest.approx(rec["test_acc"], abs=1e-3)
    assert t["macro_f1"] == pytest.approx(rec["test_macro_f1"], abs=1e-5)
    assert v["n"] == 100 and t["n"] == 50


def test_evaluate_rejects_bad_split(trained, fake_npz):
    with pytest.raises(ValueError):
        evaluate_checkpoint(trained[1], "train", fake_npz)


def test_cli_and_sha_verification(trained, fake_npz, tmp_path, capsys):
    _, ckpt = trained
    csv_path = tmp_path / "checkpoints.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["checkpoint_filename", "model_name", "milestone", "cloud_link", "sha256_hash", "member", "commit_hash"])
        w.writerow(["ev_run/best.pt", "x", "M2", "", sha256_file(ckpt), "m", "c"])
    assert main(["--checkpoint", ckpt, "--split", "val", "--npz", fake_npz, "--device", "cpu", "--verify-sha", str(csv_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["sha"]["match"] is True and "top1" in out
    assert verify_sha(ckpt, str(tmp_path / "checkpoints.csv"))["listed"] is True
    rows = list(csv.reader(open(csv_path)))
    rows[1][4] = "0" * 64
    csv.writer(open(csv_path, "w", newline="")).writerows(rows)
    assert main(["--checkpoint", ckpt, "--split", "val", "--npz", fake_npz, "--device", "cpu", "--verify-sha", str(csv_path)]) == 2


def test_evaluate_linear_probe_checkpoint_on_raw_images(tmp_path, fake_npz, fake_vae_ckpt):
    cache = build_mu_cache(fake_npz, fake_vae_ckpt, str(tmp_path / "mu.npz"))
    t = lambda a: torch.from_numpy(a)
    cfg = TrainConfig(max_steps=20, batch_size=16, eval_every=10, patience=100, amp=False)
    spec = {"name": "linear_probe", "kwargs": {"latent_dim": 128, "init_ckpt": fake_vae_ckpt}}
    rec = train_run("pr", spec, OPT, (t(cache["mu_train"]), t(cache["y_train"])), (t(cache["mu_val"]), t(cache["y_val"])),
                    (t(cache["mu_test"]), t(cache["y_test"])), ckpt_dir=str(tmp_path / "c"), runs_dir=str(tmp_path / "r"),
                    cfg=cfg, device="cpu", augment=False,
                    post_build=lambda m: m.set_standardisation(cache["mu_mean"], cache["mu_std"]))
    ev = evaluate_checkpoint(str(tmp_path / "c" / "pr" / "best.pt"), "val", fake_npz)  # images -> encoder -> standardise -> linear
    assert ev["macro_f1"] == pytest.approx(rec["best_val_macro_f1"], abs=1e-3)


def test_evaluate_m1_vae_reports_reconstruction_mse(tmp_path, fake_npz):
    vae = ConvVAE(latent_dim=16)
    p = tmp_path / "vae_x_best.pt"
    torch.save({"model_state_dict": vae.state_dict(), "config": {"run_id": "vae_x", "latent_dim": 16}}, p)
    r = evaluate_checkpoint(str(p), "val", fake_npz)
    assert r["kind"] == "m1_vae" and 0 < r["recon_mse_per_pixel"] < 1


# ------------------------------------------------------------------------------------ profiling
def test_profiling_counts_and_timing_on_cpu(trained):
    _, ckpt = trained
    m = torch.nn.Linear(10, 2, bias=False)
    m.weight.requires_grad = False
    assert count_params(m) == (20, 0)
    prof = profile_checkpoint(ckpt, "cpu", batch_size=4, warmup=1, iters=2)
    assert prof["kind"] == "classifier" and prof["params"] > 0 and prof["infer_ms_per_img"] > 0
    assert measure_inference_ms(torch.nn.Conv2d(3, 4, 3), "cpu", batch_size=4, warmup=1, iters=2) > 0


def test_find_checkpoints_matches_both_layouts(tmp_path):
    (tmp_path / "cls_a_best.pt").write_bytes(b"x")
    (tmp_path / "m2_run").mkdir()
    (tmp_path / "m2_run" / "best.pt").write_bytes(b"x")
    (tmp_path / "m2_run" / "last.pt").write_bytes(b"x")
    names = [n for n, _ in find_checkpoints([str(tmp_path)])]
    assert names == ["cls_a", "m2_run"]
    assert [n for n, _ in find_checkpoints([str(tmp_path)], include="m2_*")] == ["m2_run"]
