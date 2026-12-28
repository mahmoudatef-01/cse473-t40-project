"""Contribution table and weekly chart, generated from the git history.

    python -m src.git_contrib [--ref HEAD] [--since-tag m1-final]
                              [--out results/tables/contribution.csv]
                              [--figure results/figures/fig_contribution_weekly.png]

Per member: commits, active days, code lines added and removed, notebook lines, lines of other files, and
the code files they changed most. Code means .py .sh .yaml .yml .toml .cfg .ini. Merge commits are counted in
their own column and add no lines. Members are identified by email (configs/members.yaml); an unknown email
gets its own row, so no work is hidden.
"""
import argparse
import csv
import os
import subprocess
from collections import Counter, defaultdict
from datetime import date, timedelta

import yaml

CODE = (".py", ".sh", ".yaml", ".yml", ".toml", ".cfg", ".ini")
HEADER = ["Member", "GitHub", "Commits", "Merges", "Active_Days", "Code_Added", "Code_Removed", "Notebook_Added", "Notebook_Removed",
          "Other_Added", "Other_Removed", "Main_Files"]


def kind(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return "code" if ext in CODE else "notebook" if ext == ".ipynb" else "other"


def load_members(path: str = "configs/members.yaml") -> dict:
    """{email: (name, github)}"""
    with open(path, encoding="utf-8") as f:
        members = yaml.safe_load(f)
    return {e.lower(): (name, m.get("github", "")) for name, m in members.items() for e in m["emails"]}


def read_history(rev: str, repo: str = ".") -> list:
    """[{email, name, day, merge, files: [(added, removed, path)]}]. Binary files add no lines."""
    out = subprocess.run(["git", "-C", repo, "-c", "core.quotepath=off", "log", rev, "--no-renames", "--numstat", "--date=short",
                          "--format=%x1e%ae%x1f%an%x1f%ad%x1f%P"], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    commits = []
    for block in out.split("\x1e")[1:]:
        head, *lines = block.strip("\n").split("\n")
        email, name, day, parents = head.split("\x1f")
        files = [(int(a), int(r), p) for a, r, p in (l.split("\t") for l in lines if l.strip()) if a != "-"]
        commits.append({"email": email.lower(), "name": name, "day": date.fromisoformat(day), "merge": len(parents.split()) > 1, "files": files})
    return commits


def summarise(commits: list, members: dict) -> list:
    """Table rows, most commits first. Members without a commit are listed with zeros."""
    who = lambda c: members.get(c["email"], (f"{c['name']} (unlisted: {c['email']})", ""))
    groups = defaultdict(list, {m: [] for m in members.values()})
    for c in commits:
        groups[who(c)].append(c)
    rows = []
    for (name, github), cs in groups.items():
        lines, touched = Counter(), Counter()
        for c in cs:
            for a, r, p in c["files"]:
                lines[kind(p), "+"] += a
                lines[kind(p), "-"] += r
                if kind(p) == "code":
                    touched[p] += a + r
        rows.append([name, github, sum(not c["merge"] for c in cs), sum(c["merge"] for c in cs), len({c["day"] for c in cs}),
                     *[lines[k, s] for k in ("code", "notebook", "other") for s in "+-"], "; ".join(p for p, _ in touched.most_common(4))])
    return sorted(rows, key=lambda r: (-r[2], r[0]))


def weekly(commits: list, members: dict) -> tuple:
    """(Mondays, {member: commits per week}); weeks without a commit are kept, merges are not counted."""
    monday = lambda d: d - timedelta(days=d.weekday())
    first, last = (monday(f(c["day"] for c in commits)) for f in (min, max))
    weeks = [first + timedelta(weeks=i) for i in range((last - first).days // 7 + 1)]
    counts = {name: [0] * len(weeks) for name, _ in members.values()}
    for c in commits:
        if not c["merge"]:
            name = members.get(c["email"], (f"{c['name']} (unlisted)", ""))[0]
            counts.setdefault(name, [0] * len(weeks))[weeks.index(monday(c["day"]))] += 1
    return weeks, counts


def plot(weeks: list, counts: dict, path: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.8 / len(counts)
    for i, (name, n) in enumerate(counts.items()):
        bars = ax.bar([k + (i - (len(counts) - 1) / 2) * w for k in range(len(weeks))], n, w, label=name)
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(range(len(weeks)), [f"week of\n{d:%d %b}" for d in weeks])
    ax.set(ylabel="commits (without merges)", title="Commits per member and week")
    ax.margins(y=0.15)
    ax.legend(fontsize=8)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--since-tag", default=None, help="count only the commits after this tag, e.g. m1-final")
    ap.add_argument("--members", default="configs/members.yaml")
    ap.add_argument("--out", default="results/tables/contribution.csv")
    ap.add_argument("--figure", default="results/figures/fig_contribution_weekly.png")
    a = ap.parse_args(argv)
    members = load_members(a.members)
    commits = read_history(f"{a.since_tag}..{a.ref}" if a.since_tag else a.ref)
    rows = summarise(commits, members)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    print("wrote", a.out, "and", plot(*weekly(commits, members), a.figure))


if __name__ == "__main__":
    main()
