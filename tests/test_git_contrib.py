"""Contribution script on a small throwaway repository with known history."""
import subprocess

import pytest

from src.git_contrib import HEADER, load_members, read_history, summarise, weekly

MEMBERS = {"a@x.org": ("Aya", "aya"), "a2@x.org": ("Aya", "aya"), "b@x.org": ("Badr", "badr")}


@pytest.fixture()
def repo(tmp_path):
    def git(*args, email="a@x.org", day="2026-12-01"):
        env = {"GIT_AUTHOR_NAME": "n", "GIT_COMMITTER_NAME": "n", "GIT_AUTHOR_EMAIL": email, "GIT_COMMITTER_EMAIL": email,
               "GIT_AUTHOR_DATE": f"{day}T12:00:00", "GIT_COMMITTER_DATE": f"{day}T12:00:00", "GIT_CONFIG_GLOBAL": str(tmp_path / "none")}
        import os
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True, env={**os.environ, **env})

    def commit(files, **kw):
        for name, text in files.items():
            (tmp_path / name).write_text(text)
        git("add", *files)
        git("commit", "-m", "x", **kw)

    git("init", "-b", "main")
    commit({"m.py": "1\n2\n3\n", "n.ipynb": "{}\n"})
    commit({"m.py": "1\n2\n", "r.csv": "a\nb\n"}, email="a2@x.org", day="2026-12-02")
    git("switch", "-c", "side")
    commit({"c.yaml": "k: 1\n"}, email="stranger@x.org", day="2026-12-16")
    git("switch", "main")
    git("merge", "--no-ff", "side", "-m", "merge", day="2026-12-16")
    return str(tmp_path)


def test_table_counts_lines_by_kind_and_hides_nobody(repo):
    rows = {r[0]: dict(zip(HEADER, r)) for r in summarise(read_history("HEAD", repo), MEMBERS)}
    aya = rows["Aya"]                                                       # two emails, one member
    assert (aya["Commits"], aya["Merges"], aya["Active_Days"]) == (2, 1, 3)
    assert (aya["Code_Added"], aya["Code_Removed"], aya["Notebook_Added"], aya["Other_Added"]) == (3, 1, 1, 2)
    assert aya["Main_Files"] == "m.py"
    assert rows["Badr"]["Commits"] == 0
    assert rows["n (unlisted: stranger@x.org)"]["Code_Added"] == 1


def test_weeks_without_commits_stay_in_the_chart(repo):
    weeks, counts = weekly(read_history("HEAD", repo), MEMBERS)
    assert [str(w) for w in weeks] == ["2026-11-30", "2026-12-07", "2026-12-14"]
    assert counts["Aya"] == [2, 0, 0] and counts["Badr"] == [0, 0, 0] and counts["n (unlisted)"] == [0, 0, 1]


def test_members_file_maps_both_emails_to_one_member():
    m = load_members()
    assert m["mahmoudatef127@gmail.com"] == m["238755639+mahmoudatef-01@users.noreply.github.com"]
