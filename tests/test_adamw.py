"""AdamWScratch must reproduce torch.optim.AdamW step by step (CPU)."""
import copy

import pytest
import torch

from src.optim_adamw_scratch import AdamWScratch
from src.trainer import TrainConfig, build_optimizer, train_run


def _mlp(dtype, seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)).to(dtype)


def _data(dtype, n=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 6, generator=g).to(dtype), torch.randint(0, 3, (n,), generator=g)


def _states_close(opt_a, opt_b, params_a, params_b, atol, rtol):
    for pa, pb in zip(params_a, params_b):
        torch.testing.assert_close(pa, pb, atol=atol, rtol=rtol)
        sa, sb = opt_a.state[pa], opt_b.state[pb]
        torch.testing.assert_close(sa["exp_avg"], sb["exp_avg"], atol=atol, rtol=rtol)
        torch.testing.assert_close(sa["exp_avg_sq"], sb["exp_avg_sq"], atol=atol, rtol=rtol)
        assert float(sa["step"]) == float(sb["step"])


def _groups(model, lr, wd):
    """One decayed group (weights) and one no-decay group (biases) with different lr, like the trainer builds."""
    w = [p for n, p in model.named_parameters() if p.dim() > 1]
    b = [p for n, p in model.named_parameters() if p.dim() == 1]
    return [{"params": w, "lr": lr, "weight_decay": wd}, {"params": b, "lr": lr * 0.5, "weight_decay": 0.0}]


@pytest.mark.parametrize("dtype,atol,rtol", [(torch.float64, 1e-12, 1e-10), (torch.float32, 1e-6, 1e-5)])
@pytest.mark.parametrize("lr,betas,eps,wd", [(1e-3, (0.9, 0.999), 1e-8, 1e-2), (3e-2, (0.9, 0.99), 1e-6, 0.1),
                                              (1e-2, (0.8, 0.9999), 1e-8, 0.0)])
def test_matches_torch_adamw_every_step(dtype, atol, rtol, lr, betas, eps, wd):
    ma, mb = _mlp(dtype), _mlp(dtype)
    mb.load_state_dict(ma.state_dict())
    oa = torch.optim.AdamW(_groups(ma, lr, wd), lr=lr, betas=betas, eps=eps)
    ob = AdamWScratch(_groups(mb, lr, wd), lr=lr, betas=betas, eps=eps)
    x, y = _data(dtype)
    for step in range(60):
        for m, o in ((ma, oa), (mb, ob)):
            o.zero_grad()
            torch.nn.functional.cross_entropy(m(x), y).backward()
            o.step()
        _states_close(oa, ob, list(ma.parameters()), list(mb.parameters()), atol, rtol)


def test_first_step_hand_computation():
    p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    p.grad = torch.tensor([0.5], dtype=torch.float64)
    AdamWScratch([p], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01).step()
    # decay: 1 * (1 - 0.1 * 0.01) = 0.999 ; step 1 of Adam moves by exactly lr * g / (|g| + eps) = 0.1 (bias-corrected)
    assert p.item() == pytest.approx(0.999 - 0.1 * 0.5 / (0.5 + 1e-8), abs=1e-12)


def test_decay_is_decoupled_from_the_gradient():
    """With zero gradient Adam does not move the weight, only the decay shrinks it by (1 - lr*wd)."""
    p = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
    p.grad = torch.zeros(1, dtype=torch.float64)
    AdamWScratch([p], lr=0.1, weight_decay=0.5).step()
    assert p.item() == pytest.approx(2.0 * (1 - 0.1 * 0.5))


def test_state_dict_roundtrip_continues_identically():
    dtype = torch.float64
    x, y = _data(dtype)

    def run(model, opt, n):
        for _ in range(n):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x), y).backward()
            opt.step()

    m1 = _mlp(dtype)
    o1 = AdamWScratch(_groups(m1, 1e-2, 0.05))
    run(m1, o1, 10)
    m2 = copy.deepcopy(m1)
    o2 = AdamWScratch(_groups(m2, 1e-2, 0.05))
    o2.load_state_dict(copy.deepcopy(o1.state_dict()))
    run(m1, o1, 10)
    run(m2, o2, 10)  # resumed copy
    for a, b in zip(m1.parameters(), m2.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_is_independent_of_torch_adamw():
    assert not isinstance(AdamWScratch([torch.nn.Parameter(torch.zeros(1))]), torch.optim.AdamW)


def test_build_optimizer_applies_no_decay_mask_and_library_defaults():
    w, b = torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(3))
    opt = build_optimizer({"name": "adamw_scratch", "lr": 1e-3, "weight_decay": 0.01},
                          [{"params": [w]}, {"params": [b], "no_decay": True}])
    assert isinstance(opt, AdamWScratch)
    assert [g["weight_decay"] for g in opt.param_groups] == [0.01, 0.0]
    assert opt.defaults["betas"] == (0.9, 0.999) and opt.defaults["eps"] == 1e-8
    w.grad, b.grad = torch.zeros(3), torch.zeros(3)
    opt.step()
    assert torch.allclose(b, torch.ones(3)) and torch.allclose(w, torch.full((3,), 1 - 1e-5))


def test_trainer_runs_with_adamw_scratch_and_resumes(tmp_path, fake_npz, tiny_cfg):
    from src.data import load_t40
    d = load_t40(fake_npz)
    spec = {"name": "m1_classifier", "kwargs": {"regime": "scratch", "latent_dim": 16}}
    opt = {"name": "adamw_scratch", "lr": 1e-3, "weight_decay": 0.01}
    kw = dict(ckpt_dir=str(tmp_path / "c"), runs_dir=str(tmp_path / "r"), cfg=tiny_cfg, seed=3, device="cpu")
    part = train_run("t_scratch", spec, opt, (d.train_x, d.train_y), (d.val_x, d.val_y), (d.test_x, d.test_y),
                     max_session_steps=20, **kw)
    assert part["status"] == "running"
    rec = train_run("t_scratch", spec, opt, (d.train_x, d.train_y), (d.val_x, d.val_y), (d.test_x, d.test_y), **kw)
    assert rec["status"] == "completed" and rec["steps_run"] == 40
