import csv
import json
import os

from src.colab_setup import export_zip, fill_m1_links, register_m2_checkpoints
from src.ckpt_registry import sha256_file


def _rows(p):
    return {r["checkpoint_filename"]: r for r in csv.DictReader(open(p, newline="", encoding="utf-8"))}


def test_register_m2_checkpoints_keeps_placeholder_when_drive_id_missing(tmp_path):
    ck, runs, csvp = tmp_path / "ck", tmp_path / "runs", str(tmp_path / "checkpoints.csv")
    for rid in ("m2_adv_vit_t1", "bench_adv_vit", "no_json_run"):
        (ck / rid).mkdir(parents=True)
        (ck / rid / "best.pt").write_bytes(rid.encode())
    runs.mkdir()
    json.dump({"member": "M", "commit_hash": "abc", "config": {"model": {"name": "vit_small_64"}}}, open(runs / "m2_adv_vit_t1.json", "w"))
    json.dump({"member": "M"}, open(runs / "bench_adv_vit.json", "w"))
    assert register_m2_checkpoints(csvp, str(ck), str(runs)) == 1  # benchmark and json-less runs skipped
    row = _rows(csvp)["m2_adv_vit_t1/best.pt"]
    assert row["sha256_hash"] == sha256_file(str(ck / "m2_adv_vit_t1" / "best.pt"))
    assert row["cloud_link"] == "GoogleDrive/CSE473_T40/checkpoints_m2/m2_adv_vit_t1/best.pt"  # no crash without user.drive.id
    assert row["milestone"] == "Milestone 2" and "vit_small_64" in row["model_name"]
    assert register_m2_checkpoints(csvp, str(ck), str(runs)) == 1 and len(_rows(csvp)) == 1  # idempotent


def test_fill_m1_links_never_changes_listed_sha(tmp_path):
    m1 = tmp_path / "m1"
    m1.mkdir()
    (m1 / "vae_a_best.pt").write_bytes(b"new bytes")
    csvp = str(tmp_path / "checkpoints.csv")
    with open(csvp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["checkpoint_filename", "model_name", "milestone", "cloud_link", "sha256_hash", "member", "commit_hash"])
        w.writerow(["vae_a_best.pt", "VAE A", "Milestone 1", "GoogleDrive/x/vae_a_best.pt", "listed-sha", "m", "c"])
    fill_m1_links(csvp, str(m1))
    r = _rows(csvp)["vae_a_best.pt"]
    assert r["sha256_hash"] == "listed-sha" and r["model_name"] == "VAE A"  # immutable M1 row, only the link may change


def test_export_zip_contains_runs_profiles_csv_and_extras(tmp_path):
    from types import SimpleNamespace
    d = tmp_path / "drive"
    for sub in ("results/runs", "results/profiles"):
        (d / sub).mkdir(parents=True)
    (d / "results/runs/r.json").write_text("{}")
    (d / "results/profiles/p.json").write_text("{}")
    (d / "results/checkpoints.csv").write_text("a\n")
    (d / "results/selection_classifiers.json").write_text("{}")
    S = SimpleNamespace(DRIVE=str(d), RUNS_DIR=str(d / "results/runs"), PROFILES=str(d / "results/profiles"),
                        CKPT_CSV=str(d / "results/checkpoints.csv"))
    import zipfile
    z = export_zip(S, "t", {"results/selection_classifiers.json": str(d / "results/selection_classifiers.json"),
                            "results/missing.json": str(d / "nope.json")})
    names = set(zipfile.ZipFile(z).namelist())
    assert {"results/runs/r.json", "results/profiles/p.json", "results/checkpoints.csv",
            "results/selection_classifiers.json"} <= names and "results/missing.json" not in names


def test_empty_checkpoints_are_reported_and_not_registered(tmp_path, capsys):
    import csv
    import json

    from src.colab_setup import empty_checkpoints, register_m2_checkpoints
    runs = tmp_path / "runs"
    runs.mkdir()
    for rid, content in (("m2_ok", b"weights"), ("m2_empty", b"")):
        (tmp_path / "ck" / rid).mkdir(parents=True)
        (tmp_path / "ck" / rid / "best.pt").write_bytes(content)
        (runs / f"{rid}.json").write_text(json.dumps({"run_id": rid, "member": "tester"}))
    assert empty_checkpoints(str(tmp_path / "ck")) == ["m2_empty"]
    path = tmp_path / "checkpoints.csv"
    path.write_text("checkpoint_filename,model_name,milestone,cloud_link,sha256_hash,member,commit_hash\n")
    assert register_m2_checkpoints(str(path), str(tmp_path / "ck"), str(runs)) == 1
    assert [r["checkpoint_filename"] for r in csv.DictReader(open(path))] == ["m2_ok/best.pt"]
    assert "m2_empty" in capsys.readouterr().out
