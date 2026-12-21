import numpy as np
import pytest
import torch

from src.data import load_t40
from src.models.linear_probe import (LinearProbe, build_mu_cache, encode_uint8, load_mu_cache, verify_mu_cache)
from src.models.m1_classifiers import build as build_m1
from src.models.pretrained_ref import IMAGENET_MEAN, PretrainedResNet18
from src.models.registry import build_model
from src.trainer import TrainConfig, train_run


# --------------------------------------------------------------------------------- M1 wrappers
def test_m1_wrapper_shapes_and_unchanged_architecture():
    m = build_m1("scratch", latent_dim=128)
    assert m(torch.rand(2, 3, 64, 64)).shape == (2, 10)
    # same layers as the untouched M1 DownstreamClassifier: 4 convs, fc_mu, 2-layer head
    assert sum(1 for x in m.net.encoder_conv if isinstance(x, torch.nn.Conv2d)) == 4
    assert [type(x).__name__ for x in m.net.head] == ["Linear", "ReLU", "Dropout", "Linear"]


def test_finetune_loads_vae_encoder_and_scales_encoder_lr(fake_vae_ckpt):
    m = build_m1("finetune", 128, init_ckpt=fake_vae_ckpt)
    sd = torch.load(fake_vae_ckpt, weights_only=False)["model_state_dict"]
    assert torch.equal(m.net.fc_mu.weight, sd["fc_mu.weight"])
    assert torch.equal(m.net.encoder_conv[0].weight, sd["encoder_conv.0.weight"])
    g = m.param_groups()
    assert [x["lr_scale"] for x in g] == [0.3, 1.0]
    assert build_m1("scratch").param_groups()[0]["lr_scale"] == 1.0
    with pytest.raises(ValueError):
        build_m1("finetune", 128, init_ckpt=None)


def test_registry_unknown_and_load_init_false(fake_vae_ckpt):
    with pytest.raises(KeyError):
        build_model({"name": "nope"})
    spec = {"name": "m1_classifier", "kwargs": {"regime": "finetune", "latent_dim": 128, "init_ckpt": "does_not_exist.pt"}}
    assert build_model(spec, load_init=False)(torch.rand(1, 3, 64, 64)).shape == (1, 10)  # evaluation never needs init files


# ---------------------------------------------------------------------------- pretrained ref
def test_pretrained_ref_pipeline_without_download():
    pytest.importorskip("torchvision")  # present on Colab; optional locally
    m = PretrainedResNet18(pretrained=False)
    out = m(torch.rand(2, 3, 64, 64))
    assert out.shape == (2, 10)
    assert m.im_mean.flatten().tolist() == pytest.approx(list(IMAGENET_MEAN))
    groups = m.param_groups()
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))  # partition: every parameter exactly once
    assert [g["lr_scale"] for g in groups] == [0.1, 1.0]
    spec = {"name": "pretrained_r18", "kwargs": {}}
    assert build_model(spec, load_init=False).input_size == 224


# ----------------------------------------------------------------------------- linear probe
def test_probe_trainable_params_are_exactly_nn_linear_128_10(fake_vae_ckpt):
    p = LinearProbe(128)
    p.load_vae_encoder(fake_vae_ckpt)
    train = [n for n, q in p.named_parameters() if q.requires_grad]
    assert sorted(train) == ["fc.bias", "fc.weight"]
    assert p.fc.weight.shape == (10, 128) and sum(q.numel() for q in p.parameters() if q.requires_grad) == 1290
    p.train()
    assert not p.encoder_conv.training  # frozen BatchNorm statistics


def test_probe_standardisation_lives_in_the_checkpoint(fake_vae_ckpt):
    p = LinearProbe(128)
    mean, std = torch.randn(128), torch.rand(128) + 0.5
    p.set_standardisation(mean, std)
    fresh = LinearProbe(128)  # what evaluate.py builds: defaults zeros/ones
    assert not torch.equal(fresh.mu_mean, mean)
    fresh.load_state_dict(p.state_dict())
    assert torch.equal(fresh.mu_mean, mean) and torch.equal(fresh.mu_std, std)
    z = torch.randn(4, 128)
    assert torch.equal(fresh(z), p(z))


def test_mu_cache_is_clean_and_consistent(tmp_path, fake_npz, fake_vae_ckpt):
    out = str(tmp_path / "mu_vae_run3.npz")
    build_mu_cache(fake_npz, fake_vae_ckpt, out)
    cache = load_mu_cache(out)
    assert verify_mu_cache(cache, fake_npz, fake_vae_ckpt)
    d = np.load(fake_npz)
    assert cache["mu_train"].shape == (200, 128) and cache["mu_val"].shape == (100, 128) and cache["mu_test"].shape == (50, 128)
    assert np.allclose(cache["mu_mean"], cache["mu_train"].mean(0), atol=1e-5)  # TRAIN-only statistics
    assert not np.allclose(cache["mu_mean"], cache["mu_val"].mean(0), atol=1e-4)
    bad = dict(cache, mu_mean=cache["mu_val"].mean(0))
    with pytest.raises(AssertionError):
        verify_mu_cache(bad, fake_npz, fake_vae_ckpt)
    # raw (un-augmented) encoding is deterministic
    p = LinearProbe(128)
    p.load_vae_encoder(fake_vae_ckpt)
    assert np.array_equal(encode_uint8(p, d["X_val"][:16]), encode_uint8(p, d["X_val"][:16]))


def test_probe_on_images_equals_probe_on_cached_codes(tmp_path, fake_npz, fake_vae_ckpt):
    out = str(tmp_path / "mu.npz")
    cache = build_mu_cache(fake_npz, fake_vae_ckpt, out)
    p = LinearProbe(128)
    p.load_vae_encoder(fake_vae_ckpt)
    p.set_standardisation(cache["mu_mean"], cache["mu_std"])
    p.eval()
    d = load_t40(fake_npz)
    with torch.no_grad():
        from_img = p(d.val_x[:20].float() / 255.0)
        from_codes = p(torch.from_numpy(cache["mu_val"][:20]))
    assert torch.allclose(from_img, from_codes, atol=1e-3)


def test_probe_trains_on_codes_with_early_stopping(tmp_path, fake_npz, fake_vae_ckpt):
    cache = build_mu_cache(fake_npz, fake_vae_ckpt, str(tmp_path / "mu.npz"))
    t = lambda a: torch.from_numpy(a)
    tr = (t(cache["mu_train"]), t(cache["y_train"]))
    va = (t(cache["mu_val"]), t(cache["y_val"]))
    te = (t(cache["mu_test"]), t(cache["y_test"]))
    cfg = TrainConfig(max_steps=60, batch_size=16, eval_every=10, patience=1, amp=False)
    spec = {"name": "linear_probe", "kwargs": {"latent_dim": 128, "init_ckpt": fake_vae_ckpt}}
    zero_lr = {"name": "adamw", "lr": 0.0, "weight_decay": 0.0}  # constant model -> no VAL improvement after eval 1
    rec = train_run("probe_es", spec, zero_lr, tr, va, te, ckpt_dir=str(tmp_path / "c"), runs_dir=str(tmp_path / "r"),
                    cfg=cfg, device="cpu", augment=False,
                    post_build=lambda m: m.set_standardisation(cache["mu_mean"], cache["mu_std"]))
    assert rec["early_stopped"] is True and rec["steps_run"] == 20
    assert rec["params_trainable"] == 1290
    ck = torch.load(tmp_path / "c" / "probe_es" / "best.pt", weights_only=False)
    assert torch.allclose(ck["model_state_dict"]["mu_mean"], torch.from_numpy(cache["mu_mean"]))
