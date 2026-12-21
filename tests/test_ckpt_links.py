import csv

from src.ckpt_registry import (FIELDNAMES, apply_link_overrides, main, missing_links, upsert_checkpoint_row, write_links_template)

URL = "https://drive.google.com/file/d/abc123/view"


def _make(tmp_path):
    p = tmp_path / "checkpoints.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        w.writerow({"checkpoint_filename": "a_best.pt", "model_name": "A", "milestone": "Milestone 1",
                    "cloud_link": "GoogleDrive/x/a_best.pt", "sha256_hash": "AAA", "member": "m", "commit_hash": "c1"})
        w.writerow({"checkpoint_filename": "run/best.pt", "model_name": "R", "milestone": "Milestone 2",
                    "cloud_link": "GoogleDrive/x/run/best.pt", "sha256_hash": "BBB", "member": "m", "commit_hash": "c2"})
    return str(p), str(tmp_path / "checkpoint_links.csv")


def _rows(p):
    return {r["checkpoint_filename"]: r for r in csv.DictReader(open(p, newline="", encoding="utf-8"))}


def test_template_lists_every_checkpoint_and_keeps_existing_entries(tmp_path):
    p, links = _make(tmp_path)
    assert write_links_template(p, links) == 2
    rows = _rows(links)
    assert set(rows) == {"a_best.pt", "run/best.pt"} and all(r["cloud_link"] == "" for r in rows.values())
    rows["a_best.pt"]["cloud_link"] = URL  # the user pastes a URL...
    with open(links, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["checkpoint_filename", "cloud_link"])
        w.writeheader()
        w.writerows(rows.values())
    write_links_template(p, links)  # ...and regenerating the template must not erase it
    assert _rows(links)["a_best.pt"]["cloud_link"] == URL


def test_apply_changes_only_the_link_column_never_the_hashes(tmp_path):
    p, links = _make(tmp_path)
    before = _rows(p)
    write_links_template(p, links)
    r = _rows(links)
    r["a_best.pt"]["cloud_link"] = URL
    with open(links, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["checkpoint_filename", "cloud_link"])
        w.writeheader()
        w.writerows(r.values())
    s = apply_link_overrides(p, links)
    assert s["applied"] == ["a_best.pt"]
    after = _rows(p)
    assert after["a_best.pt"]["cloud_link"] == URL
    for fn in before:
        for col in FIELDNAMES:
            if not (fn == "a_best.pt" and col == "cloud_link"):
                assert after[fn][col] == before[fn][col], (fn, col)  # sha256_hash and the rest untouched
    assert apply_link_overrides(p, links)["unchanged"] == ["a_best.pt"]  # idempotent


def test_unknown_and_non_https_links_are_rejected_not_applied(tmp_path):
    p, links = _make(tmp_path)
    with open(links, "w", newline="") as f:
        f.write("checkpoint_filename,cloud_link\nghost.pt," + URL + "\na_best.pt,not-a-url\nrun/best.pt," + URL + "\n")
    s = apply_link_overrides(p, links)
    assert s["unknown"] == ["ghost.pt"] and s["invalid"] == ["a_best.pt"] and s["applied"] == ["run/best.pt"]
    rows = _rows(p)
    assert "ghost.pt" not in rows and rows["a_best.pt"]["cloud_link"] == "GoogleDrive/x/a_best.pt"


def test_upsert_never_replaces_a_real_link_with_a_placeholder(tmp_path):
    p, links = _make(tmp_path)
    with open(links, "w", newline="") as f:
        f.write("checkpoint_filename,cloud_link\na_best.pt," + URL + "\n")
    apply_link_overrides(p, links)
    upsert_checkpoint_row(p, {"checkpoint_filename": "a_best.pt", "model_name": "A", "milestone": "Milestone 1",
                              "cloud_link": "GoogleDrive/x/a_best.pt", "sha256_hash": "AAA", "member": "m", "commit_hash": "c1"})
    assert _rows(p)["a_best.pt"]["cloud_link"] == URL
    upsert_checkpoint_row(p, {"checkpoint_filename": "a_best.pt", "cloud_link": "https://example.com/new", "sha256_hash": "AAA"})
    assert _rows(p)["a_best.pt"]["cloud_link"] == "https://example.com/new"  # a real new link may replace


def test_check_and_cli(tmp_path, capsys):
    p, links = _make(tmp_path)
    assert missing_links(p) == ["a_best.pt", "run/best.pt"]
    assert main(["--csv", p, "--links", links, "--check"]) == 1
    assert main(["--csv", p, "--links", links, "--template"]) == 0
    with open(links, "w", newline="") as f:
        f.write("checkpoint_filename,cloud_link\na_best.pt," + URL + "\nrun/best.pt," + URL + "\n")
    assert main(["--csv", p, "--links", links, "--apply"]) == 0
    assert main(["--csv", p, "--links", links, "--check"]) == 0
    assert "0 checkpoint(s)" in capsys.readouterr().out
