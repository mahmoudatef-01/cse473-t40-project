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


def _is_url(link: str) -> bool:
    return bool(link) and link.startswith("https://")


def _read_rows(csv_path: str) -> list:
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_rows(csv_path: str, rows: list):
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerows([{k: r.get(k, "") for k in FIELDNAMES} for r in rows])
    os.replace(tmp, csv_path)


def upsert_checkpoint_row(csv_path: str, row: dict):
    """Insert or replace the row with the same checkpoint_filename (no duplicates).

    A real https link already in the file is never replaced by a placeholder link.
    """
    rows, old = [], None
    if os.path.exists(csv_path):
        for r in _read_rows(csv_path):
            if r.get("checkpoint_filename") == row["checkpoint_filename"]:
                old = r
            else:
                rows.append(r)
    new = {k: row.get(k, "") for k in FIELDNAMES}
    if old and _is_url(old.get("cloud_link", "")) and not _is_url(new["cloud_link"]):
        new["cloud_link"] = old["cloud_link"]
    rows.append(new)
    _write_rows(csv_path, rows)


# ------------------------------------------------------------------------ cloud-link overrides
# results/checkpoint_links.csv (columns: checkpoint_filename, cloud_link) is where real Drive share URLs
# are pasted by hand. It is the persistent source for links: notebooks regenerate checkpoints.csv, and
# `--apply` copies the links back in. Only the cloud_link column is ever written; SHA-256 hashes and every
# other column are left exactly as they are.
LINK_FIELDS = ["checkpoint_filename", "cloud_link"]


def write_links_template(csv_path: str, links_path: str) -> int:
    """Create/extend the links file with one row per checkpoint (existing entries are kept)."""
    have = {}
    if os.path.exists(links_path):
        with open(links_path, newline="", encoding="utf-8") as f:
            have = {r["checkpoint_filename"]: r["cloud_link"] for r in csv.DictReader(f)}
    out = []
    for r in _read_rows(csv_path):
        fn = r["checkpoint_filename"]
        out.append({"checkpoint_filename": fn, "cloud_link": have.get(fn) or (r["cloud_link"] if _is_url(r["cloud_link"]) else "")})
    with open(links_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LINK_FIELDS)
        w.writeheader()
        w.writerows(out)
    return len(out)


def apply_link_overrides(csv_path: str, links_path: str) -> dict:
    """Copy https links from the links file into checkpoints.csv (cloud_link column only)."""
    with open(links_path, newline="", encoding="utf-8") as f:
        links = [r for r in csv.DictReader(f) if (r.get("cloud_link") or "").strip()]
    rows = _read_rows(csv_path)
    by_name = {r["checkpoint_filename"]: r for r in rows}
    summary = {"applied": [], "unchanged": [], "unknown": [], "invalid": []}
    for l in links:
        fn, url = l["checkpoint_filename"], l["cloud_link"].strip()
        if fn not in by_name:
            summary["unknown"].append(fn)  # never creates rows: a link cannot invent a checkpoint
        elif not _is_url(url):
            summary["invalid"].append(fn)
        elif by_name[fn]["cloud_link"] == url:
            summary["unchanged"].append(fn)
        else:
            by_name[fn]["cloud_link"] = url
            summary["applied"].append(fn)
    if summary["applied"]:
        _write_rows(csv_path, rows)
    return summary


def missing_links(csv_path: str) -> list:
    """Checkpoints still without a real https link (run before submission)."""
    return [r["checkpoint_filename"] for r in _read_rows(csv_path) if not _is_url(r["cloud_link"])]


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Manage real cloud links for results/checkpoints.csv (hashes are never touched).")
    ap.add_argument("--csv", default="results/checkpoints.csv")
    ap.add_argument("--links", default="results/checkpoint_links.csv")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--template", action="store_true", help="create/extend the links file with one row per checkpoint")
    g.add_argument("--apply", action="store_true", help="copy links from the links file into checkpoints.csv")
    g.add_argument("--check", action="store_true", help="list checkpoints without an https link (exit 1 if any)")
    a = ap.parse_args(argv)
    if a.template:
        print(f"{write_links_template(a.csv, a.links)} rows in {a.links}; paste each share URL into cloud_link")
        return 0
    if a.apply:
        s = apply_link_overrides(a.csv, a.links)
        print({k: len(v) for k, v in s.items()})
        for k in ("unknown", "invalid"):
            for fn in s[k]:
                print(f"  {k}: {fn}")
        return 1 if s["unknown"] or s["invalid"] else 0
    miss = missing_links(a.csv)
    print(f"{len(miss)} checkpoint(s) without an https link" + (":" if miss else ""))
    for fn in miss:
        print("  ", fn)
    return 1 if miss else 0


if __name__ == "__main__":
    raise SystemExit(main())
