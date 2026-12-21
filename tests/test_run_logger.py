import csv
import json
import os

from src.ckpt_registry import drive_file_id, upsert_checkpoint_row
from src.run_logger import REQUIRED_FIELDS, RunRecord, steps_to_fraction


def test_new_record_has_every_required_field(tmp_path):
    rec = RunRecord("r1", str(tmp_path))
    rec.save()
    data = json.load(open(tmp_path / "r1.json"))
    assert [k for k in REQUIRED_FIELDS if k not in data] == []
    assert data["status"] == "running" and data["val_history"] == []


def test_training_time_accumulates_across_sessions(tmp_path):
    a = RunRecord("r2", str(tmp_path))
    a.add_time(10.0)
    a.note_peak_mb(500)
    a.save()
    b = RunRecord("r2", str(tmp_path))  # a later session
    assert b["total_train_time_sec"] == 10.0
    b.add_time(5.5)
    b.note_peak_mb(300)  # peak keeps the max
    b.save()
    c = RunRecord("r2", str(tmp_path))
    assert c["total_train_time_sec"] == 15.5 and c["peak_gpu_mb"] == 500


def test_m1_style_time_key_is_read(tmp_path):
    json.dump({"run_id": "old", "training_time_seconds": 42.0}, open(tmp_path / "old.json", "w"))
    assert RunRecord("old", str(tmp_path))["total_train_time_sec"] == 42.0


def test_save_is_atomic_no_tmp_left(tmp_path):
    rec = RunRecord("r3", str(tmp_path))
    rec.save()
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]


def test_steps_to_fraction():
    h = [{"step": 91, "val_acc": 30.0}, {"step": 182, "val_acc": 60.0}, {"step": 273, "val_acc": 70.0}, {"step": 364, "val_acc": 80.0}]
    assert steps_to_fraction(h, 0.9) == 364  # threshold 0.9 * 80 = 72; 70 at step 273 is not enough
    assert steps_to_fraction([], 0.9) is None
    assert steps_to_fraction(h, 0.9, ref_acc=60.0) == 182  # threshold 54 (study-level reference)


def test_checkpoint_csv_upsert_has_no_duplicates(tmp_path):
    p = str(tmp_path / "checkpoints.csv")
    upsert_checkpoint_row(p, {"checkpoint_filename": "a.pt", "sha256_hash": "1"})
    upsert_checkpoint_row(p, {"checkpoint_filename": "b.pt", "sha256_hash": "2"})
    upsert_checkpoint_row(p, {"checkpoint_filename": "a.pt", "sha256_hash": "3"})
    rows = list(csv.DictReader(open(p, newline="")))
    assert [r["checkpoint_filename"] for r in rows] == ["b.pt", "a.pt"]
    assert rows[1]["sha256_hash"] == "3"


def test_drive_file_id_never_raises(tmp_path):
    f = tmp_path / "x.pt"
    f.write_bytes(b"x")
    assert drive_file_id(str(f)) is None  # no user.drive.id here: warns, returns None
