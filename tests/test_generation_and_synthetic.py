"""Steps 4-5: selection locks, model comparison, the 10 % label budget, tables and figures (tiny data, CPU)."""
import json
import os

import numpy as np
import pytest
import torch

import src.synthetic_study as syn
from src.build_tables import build_all, build_table_2_4, load_runs
from src.data import load_t40
from src.generation_compare import lock_generator, lock_vaegan, measure_generator
from src.m2_config import load_classifier_config
from src.optim_study import load_optimiser_config
from src.trainer import TrainConfig
from src.vae_gen_eval import load_m2_classifier_from_ckpt
from src.vaegan_train import load_vae, load_vaegan_config

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def data(fake_npz):
    return load_t40(fake_npz)


@pytest.fixture()
def cfg():
    c = load_vaegan_config()
    c["compare"].update(n_fid=40, copy_check_n=20)
    return c


def _record(path, rid, **kw):
    os.makedirs(path, exist_ok=True)
    json.dump({"run_id": rid, **kw}, open(os.path.join(path, f"{rid}.json"), "w"))


def test_lock_vaegan_needs_every_run_and_is_written_once(cfg, tmp_path):
    runs, out = str(tmp_path / "runs"), str(tmp_path / "sel.json")
    ok = dict(status="completed", selected_step=910)
    _record(runs, "m2_vaegan_naive", fid_2048=80, val_recon_mse=0.050, **ok)          # best FID, but breaks the limit
    _record(runs, "m2_vaegan_a10", fid_2048=150, val_recon_mse=0.015, **ok)
    _record(runs, "m2_vaegan_a30", fid_2048=120, val_recon_mse=0.017, **ok)
    with pytest.raises(RuntimeError, match="m2_vaegan_a100"):
        lock_vaegan(cfg, runs, out)
    _record(runs, "m2_vaegan_a100", status="failed", failure_notes="non-finite loss before step 91")
    assert lock_vaegan(cfg, runs, out)["run_id"] == "m2_vaegan_a30"
    _record(runs, "m2_vaegan_a10", fid_2048=1, val_recon_mse=0.015, **ok)
    assert lock_vaegan(cfg, runs, out)["run_id"] == "m2_vaegan_a30"


def test_classifier_loader_rebuilds_a_saved_model(tmp_path):
    from src.models.registry import build_model
    spec = {"name": "resnet18_64", "kwargs": {"width": 8}}
    m = build_model(spec)
    torch.save({"model_state_dict": m.state_dict(), "spec": spec}, tmp_path / "best.pt")
    loaded, _ = load_m2_classifier_from_ckpt(str(tmp_path / "best.pt"), CPU)
    x = torch.rand(2, 3, 64, 64)
    assert torch.allclose(loaded(x), m.eval()(x))


def test_measure_generator_and_table_2_3(cfg, data, fake_vae_ckpt, tmp_path):
    vae = load_vae(fake_vae_ckpt, "cpu")
    judge = lambda x: torch.nn.functional.one_hot(torch.zeros(len(x), dtype=torch.long), 10).float()
    judge_model = torch.nn.Module(); judge_model.forward = judge
    seen = []
    m, img = measure_generator(vae, data, judge_model, lambda x: seen.append(len(x)) or 50.0, cfg, CPU)
    assert seen == [40, 40] and len(img["prior"]) == len(img["by_class"]) + 24 == 64
    assert m["agreement"]["agreement_pct"] == 10.0                       # a judge that always says class 0
    assert m["copy_check"]["train_to_train"]["min"] > 0                  # an image is not its own neighbour
    again, _ = measure_generator(vae, data, judge_model, lambda x: 50.0, cfg, CPU)
    assert again == m
    metrics = {"vae": m, "vaegan": {**m, "fid_fitted": 40.0}, "judge": "j", "run_ids": {"vae": "vae_run3_z128", "vaegan": "m2_vaegan_a30"}}
    gen = lock_generator(metrics, "m2_vaegan_a30", str(tmp_path / "gen.json"))
    assert gen["generator"] == "vaegan" and gen["run_id"] == "m2_vaegan_a30"
    json.dump(metrics, open(tmp_path / "metrics.json", "w"))
    out = build_all(out_dir=str(tmp_path / "t"), gen_metrics_path=str(tmp_path / "metrics.json"), generator_path=str(tmp_path / "gen.json"))
    text = open(next(p for p in out if "table_2_3_generation" in p), encoding="utf-8").read()
    assert "VAE (Milestone 1),vae_run3_z128,40,50.0" in text and "90.34" in text


def test_labels_outside_the_ten_percent_are_never_used(cfg, data, fake_vae_ckpt, monkeypatch):
    vae, got = load_vae(fake_vae_ckpt, "cpu"), {}
    real_fit = syn.fit_class_gaussians
    monkeypatch.setattr(syn, "fit_class_gaussians", lambda mu, y, **k: got.update(n=len(mu), y=y, **k) or real_fit(mu, y, **k))
    x, y, n = syn.labelled_set(data, vae, 1, 42, cfg, CPU)
    x10, y10 = data.train_subset(10)
    assert got["n"] == len(x10) == 20 and np.array_equal(got["y"], y10.numpy()) and got["method"] == "diagonal"
    assert n == 20 and len(x) == 40 and torch.equal(x[:20], x10)
    assert torch.bincount(y[20:]).tolist() == [2] * 10                   # equal numbers per class
    assert not torch.equal(x[20:], syn.labelled_set(data, vae, 1, 43, cfg, CPU)[0][20:])
    x0, _, n0 = syn.labelled_set(data, None, 0, 42, cfg, CPU)
    assert n0 == 0 and torch.equal(x0, x10)


def test_six_runs_table_2_4_and_figure(cfg, data, fake_vae_ckpt, tmp_path):
    from src.plot_m2 import synthetic_bars
    assert [r[0] for r in syn.synthetic_runs(cfg)] == [f"m2_syn_r{r}_s{s}" for s in (42, 43, 44) for r in (0, 1)]
    cls_cfg, opt_cfg = load_classifier_config(), load_optimiser_config()
    cls_cfg["architectures"]["resnet18"]["arch"] = {"width": 4}
    small = TrainConfig(max_steps=4, batch_size=16, eval_every=2, amp=False)
    runs = str(tmp_path / "runs")
    recs = syn.run_study(cfg, opt_cfg, cls_cfg, data, load_vae(fake_vae_ckpt, "cpu"), {"generator": "vaegan", "run_id": "m2_vaegan_a30"},
                         ckpt_dir=str(tmp_path / "ck"), runs_dir=runs, opt_state_dir="results/optim_state", member="tester", device=CPU, train_cfg=small)
    assert len(recs) == 6 and all(r["status"] == "completed" and r["test_evaluated"] for r in recs)
    assert recs[0]["config"]["optimizer"] == {"name": "adamw_scratch", "lr": 0.003, "weight_decay": 0.1}
    header, rows = build_table_2_4(load_runs(runs))
    row = dict(zip(header, rows[1]))
    assert len(rows) == 2 and row["N_Seeds"] == 3 and row["N_Real"] == row["N_Generated"] == 20 and row["Real_Diff_Val_vs_Ratio0"]
    assert os.path.getsize(synthetic_bars(load_runs(runs), "m2_syn", str(tmp_path / "f.png"))) > 5000


def test_figures_from_records_and_images(tmp_path):
    from src.plot_m2 import class_samples, classifier_curves, reconstructions, vaegan_curves
    entry = {"d_loss": 1.0, "adv": 0.7, "rec": 180.0, "p_real": 0.6, "p_fake": 0.4}
    runs = {"a": {"history": [{"step": s, **entry, "fid": 100.0 if s == 2 else None} for s in (1, 2)]}, "b": {"status": "failed"}}
    x = torch.randint(0, 255, (20, 3, 64, 64), dtype=torch.uint8)
    y = np.repeat(np.arange(10), 2)
    sel = json.load(open("results/selection_classifiers.json"))
    for p in (vaegan_curves(runs, ["a", "b"], str(tmp_path / "1.png"), "a"), reconstructions(x[:10], x[:10], x[:10], str(tmp_path / "2.png")),
              class_samples(x, x, y, [str(i) for i in range(10)], str(tmp_path / "3.png"), k=2),
              classifier_curves(load_runs("results/runs"), sel, str(tmp_path / "4.png"))):
        assert os.path.getsize(p) > 5000


def test_architecture_diagram_counts_every_parameter():
    from src.models.registry import build_model
    from src.plot_architectures import STAGES, describe
    cfg = load_classifier_config()["architectures"]
    for fam, (_, stages, _) in STAGES.items():
        m = build_model({"name": cfg[fam]["model"], "kwargs": dict(cfg[fam]["arch"])}, load_init=False)
        assert sum(n for _, _, n in describe(m, stages(m))) == sum(p.numel() for p in m.parameters())


def test_frechet_distance_matches_the_formula():
    from src.vae_gen_eval import _matrix_sqrt, frechet_distance
    g = torch.Generator().manual_seed(0)
    a = torch.randn(500, 6, generator=g, dtype=torch.float64) @ torch.randn(6, 6, generator=g, dtype=torch.float64)
    b = torch.randn(400, 6, generator=g, dtype=torch.float64) + 2
    ref = lambda x: (x.mean(0), torch.cov(x.T), _matrix_sqrt(torch.cov(x.T)))
    assert frechet_distance(a, *ref(a)) == pytest.approx(0, abs=1e-8)
    assert frechet_distance(a + 3, *ref(a)) == pytest.approx(6 * 9)          # a pure shift
    ca, cb = np.cov(a.numpy().T), np.cov(b.numpy().T)
    direct = ((a.mean(0) - b.mean(0)) ** 2).sum().item() + np.trace(ca) + np.trace(cb) - 2 * np.sqrt(np.linalg.eigvals(ca @ cb).real).sum()
    assert frechet_distance(a, *ref(b)) == pytest.approx(direct)
