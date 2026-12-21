"""results/checkpoints.csv helpers: SHA-256, Google Drive file id/URL, upsert of one row.

`drive_file_id` never raises: Colab's Drive mount does not always expose the `user.drive.id`
extended attribute (or the `xattr` binary), in which case it warns and returns None and the caller
keeps the filename placeholder link.
"""
import csv
import hashlib
import os
import subprocess

FIELDNAMES = ["checkpoint_filename", "model_name", "milestone", "cloud_link", "sha256_hash", "member", "commit_hash"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def drive_file_id(path: str):
    """Drive file id of a file on a mounted Drive, or None (with a warning) if unavailable."""
    try:
        out = subprocess.run(["xattr", "-p", "user.drive.id", path], capture_output=True, text=True, timeout=30)
        fid = out.stdout.strip()
        if out.returncode == 0 and fid:
            return fid
        reason = out.stderr.strip() or "attribute empty"
    except Exception as exc:  # xattr missing, timeout, ...
        reason = f"{type(exc).__name__}: {exc}"
    print(f"[ckpt_registry] WARNING: no Drive id for {os.path.basename(path)} ({reason}); keeping placeholder link")
    return None


def drive_url(file_id: str) -> str:
    return f"https://drive.google.com/file/d/{file_id}/view"


def upsert_checkpoint_row(csv_path: str, row: dict):
    """Insert or replace the row with the same checkpoint_filename (no duplicates)."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("checkpoint_filename") != row["checkpoint_filename"]]
    rows.append({k: row.get(k, "") for k in FIELDNAMES})
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, csv_path)
