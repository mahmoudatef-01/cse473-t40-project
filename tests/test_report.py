"""The report's generated tables and the structure of its source."""
import re

from src.report_tables import build


def test_generated_tables_follow_the_result_files():
    tex = build("results")
    assert r"ResNet18-64 \textbf{(selected)} & 3 & $87.6 \pm 0.5$" in tex
    ref = next(l for l in tex.splitlines() if l.startswith("Pretrained ResNet-18"))
    assert ref.count("--") == 2                                             # VAL scores of the pretrained reference are not shown
    assert tex.count(r"\begin{tabular}") == tex.count(r"\end{tabular}")


def test_missing_results_show_as_pending(tmp_path):
    import shutil
    shutil.copytree("results/runs", tmp_path / "runs")
    (tmp_path / "tables").mkdir()
    for n in ("table_2_1_classifiers", "table_2_1_trials", "table_2_2_summary", "table_2_2_optimisers"):
        shutil.copy(f"results/tables/{n}.csv", tmp_path / "tables")
    tex = build(str(tmp_path))
    assert r"\newcommand{\TableGeneration}{\pending" in tex and r"\newcommand{\TableSynthetic}{\pending" in tex


def test_report_source_is_well_formed():
    src = re.sub(r"(?<!\\)%.*", "", open("report/milestone2_report.tex", encoding="utf-8").read())
    stack = []
    for kind, env in re.findall(r"\\(begin|end)\{(\w+\*?)\}", src):
        if kind == "begin":
            stack.append(env)
        else:
            assert stack.pop() == env
    assert not stack
    plain = re.sub(r"\\[{}\\]", "", src)
    assert plain.count("{") == plain.count("}")
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", src + build("results")))
    assert set(re.findall(r"\\((?:Table|Winner)\w+)", src)) <= defined
