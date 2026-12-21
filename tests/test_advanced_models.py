import pytest
import torch
import torch.nn as nn

from src.data import load_t40
from src.evaluate import evaluate_checkpoint
from src.models.common import DropPath, split_decay_groups
from src.models.registry import build_model
from src.trainer import TrainConfig, build_optimizer, train_run

MEAN, STD = [0.5, 0.4, 0.3], [0.25, 0.2, 0.15]
SPECS = {
    "resnet18_64": {"name": "resnet18_64", "kwargs": {"width": 32, "mean": MEAN, "std": STD}},
    "mobilenetv2_64": {"name": "mobilenetv2_64", "kwargs": {"width_mult": 1.0, "dropout": 0.2, "mean": MEAN, "std": STD}},
    "vit_small_64": {"name": "vit_small_64", "kwargs": {"drop_path": 0.1, "mean": MEAN, "std": STD}},
}
PARAM_RANGE = {"resnet18_64": (2.6e6, 3.0e6), "mobilenetv2_64": (2.0e6, 2.4e6), "vit_small_64": (2.5e6, 2.9e6)}


@pytest.fixture(scope="module", params=list(SPECS))
def arch(request):
    torch.manual_seed(0)
    return request.param, build_model(SPECS[request.param])


def test_forward_backward_and_capacity_match(arch):
    name, m = arch
    m.train()
    out = m(torch.rand(4, 3, 64, 64))
    assert out.shape == (4, 10)
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    lo, hi = PARAM_RANGE[name]
    n = sum(p.numel() for p in m.parameters())
    assert lo < n < hi, f"{name}: {n:,} params outside [{lo:,.0f}, {hi:,.0f}]"


def test_normalisation_is_inside_the_model_and_in_state_dict(arch):
    name, m = arch
    sd = m.state_dict()
    assert torch.allclose(sd["input_norm.mean"].flatten(), torch.tensor(MEAN))
    assert torch.allclose(sd["input_norm.std"].flatten(), torch.tensor(STD))
    x = torch.rand(2, 3, 64, 64)
    assert torch.allclose(m.input_norm(x), (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1))
    fresh = build_model(SPECS[name], load_init=False)
    fresh.load_state_dict(sd)
    m.eval(), fresh.eval()
    assert torch.equal(m(x), fresh(x))  # eval is deterministic and the rebuild is exact


def test_decay_groups_partition_all_params(arch):
    name, m = arch
    groups = split_decay_groups(m)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))
    nodecay = {id(p) for g in groups if g.get("no_decay") for p in g["params"]}
    for pname, p in m.named_parameters():
        expect = p.ndim <= 1 or pname.endswith(("pos_embed", "cls_token"))
        assert (id(p) in nodecay) == expect, pname
    opt = build_optimizer({"name": "adamw", "lr": 1e-3, "weight_decay": 0.05}, groups)
    assert [g["weight_decay"] for g in opt.param_groups] == [0.05, 0.0]


def test_no_decay_flag_applies_to_every_optimiser():
    p1, p2 = nn.Parameter(torch.zeros(3, 3)), nn.Parameter(torch.zeros(3))
    groups = [{"params": [p1]}, {"params": [p2], "no_decay": True}]
    for name in ("sgd", "rmsprop", "adam", "adamw", "nadam"):
        opt = build_optimizer({"name": name, "lr": 0.1, "weight_decay": 0.01}, groups)
        assert [g["weight_decay"] for g in opt.param_groups] == [0.01, 0.0], name


def test_drop_path_is_identity_in_eval_and_scales_in_train():
    dp = DropPath(0.5)
    x = torch.ones(2000, 4)
    dp.eval()
    assert torch.equal(dp(x), x)
    dp.train()
    y = dp(x)
    assert set(y.unique().tolist()) <= {0.0, 2.0}
    assert abs(y.mean().item() - 1.0) < 0.1  # expectation preserved


def test_resnet_is_the_64px_variant():
    m = build_model(SPECS["resnet18_64"])
    assert not any(isinstance(x, nn.MaxPool2d) for x in m.modules())  # no initial max-pool
    stem_conv = m.stem[0]
    assert stem_conv.kernel_size == (3, 3) and stem_conv.stride == (1, 1) and stem_conv.out_channels == 32
    feats = m.layers(m.stem(torch.rand(1, 3, 64, 64)))
    assert feats.shape[1:] == (256, 8, 8)


def test_mobilenet_has_depthwise_inverted_residuals():
    m = build_model(SPECS["mobilenetv2_64"])
    dw = [x for x in m.modules() if isinstance(x, nn.Conv2d) and x.groups > 1 and x.groups == x.in_channels]
    assert len(dw) == 17
    assert m.features(torch.rand(1, 3, 64, 64)).shape[2:] == (4, 4)


def test_vit_tokens_and_heads():
    m = build_model(SPECS["vit_small_64"])
    assert m.pos_embed.shape == (1, 65, 192)  # 64 patch tokens + CLS
    assert len(m.blocks) == 6 and m.blocks[0].attn.heads == 3
    dps = [b.drop_path.p for b in m.blocks]
    assert dps[0] == 0.0 and dps[-1] == pytest.approx(0.1) and dps == sorted(dps)


@pytest.mark.parametrize("name", list(SPECS))
def test_trainer_and_evaluate_roundtrip(name, tmp_path, fake_npz):
    d = load_t40(fake_npz)
    cfg = TrainConfig(max_steps=6, batch_size=8, eval_every=3, patience=100, amp=False)
    rec = train_run(f"adv_{name}", SPECS[name], {"name": "adamw", "lr": 1e-3, "weight_decay": 0.05},
                    (d.train_x, d.train_y), (d.val_x, d.val_y), (d.test_x, d.test_y),
                    ckpt_dir=str(tmp_path / "c"), runs_dir=str(tmp_path / "r"), cfg=cfg, device="cpu")
    assert rec["status"] == "completed" and rec["test_evaluated"] is False
    ev = evaluate_checkpoint(str(tmp_path / "c" / f"adv_{name}" / "best.pt"), "val", fake_npz)
    assert ev["macro_f1"] == pytest.approx(rec["best_val_macro_f1"], abs=1e-5)
