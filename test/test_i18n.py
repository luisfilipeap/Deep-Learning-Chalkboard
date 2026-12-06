"""The three languages: the debugger's sentences, and translated copies that run
the same code as the English originals."""

import ast
import json
import re
from pathlib import Path

import pytest

from learn.i18n import CATALOG, FOLDERS, LANGS, T, examples_dir, language_of, set_language
from learn.trace import examples, trace_example

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = {"en": ("exercises", "research"), "pt": ("exercicios", "pesquisa"),
             "es": ("ejercicios", "investigacion")}


def _sentences():
    """Every literal passed to T(...) in learn/."""
    found = set()
    for path in (ROOT / "learn").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "T"
                    and node.args and isinstance(node.args[0], ast.Constant)):
                found.add(node.args[0].value)
    # sentences T() receives through a variable (Binding descriptions, legend kinds…)
    return found | {"Next", "Previous", "Play/Pause", "Reset", "Quit", "parameter", "constant",
                    "operation", "no gradient flows: {names} is a constant",
                    "no gradient flows: {names} are constants"}


@pytest.mark.parametrize("lang", ("pt", "es"))
def test_every_sentence_is_translated(lang):
    missing = sorted(s for s in _sentences() if s not in CATALOG[lang])
    assert not missing, missing


@pytest.mark.parametrize("lang", ("pt", "es"))
def test_translations_keep_every_placeholder(lang):
    for en, text in CATALOG[lang].items():
        assert set(re.findall(r"{\w+}", en)) == set(re.findall(r"{\w+}", text)), en


def code_of_source(src: str) -> str:
    """What the code runs: its AST without docstrings (comments never reach it)."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree)


def code_of(path: Path) -> str:
    return code_of_source(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("lang", ("pt", "es"))
def test_translated_examples_run_the_same_code(lang):
    assert examples(lang).keys() == examples("en").keys()
    for name, path in examples("en").items():
        assert code_of(examples(lang)[name]) == code_of(path), f"{lang}: {name}"


def _strip_comments(src: str) -> str:
    try:
        return code_of_source(src)
    except SyntaxError:                                  # IPython syntax: compare line by line
        return "\n".join(l.split("#")[0].rstrip() for l in src.splitlines() if l.split("#")[0].strip())


def _notebooks(lang):
    return {p.name: p for folder in NOTEBOOKS[lang] for p in sorted((ROOT / f"DLCB-{lang}" / folder).glob("*.ipynb"))}


@pytest.mark.parametrize("lang", ("pt", "es"))
def test_translated_notebooks_run_the_same_code(lang):
    """Only the prose and the comments change; the cells, in order, run the same code."""
    english = _notebooks("en")
    assert _notebooks(lang).keys() == english.keys()
    for name, path in _notebooks(lang).items():
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        original = json.loads(english[name].read_text(encoding="utf-8"))["cells"]
        assert [c["cell_type"] for c in cells] == [c["cell_type"] for c in original], name
        for k, (c, o) in enumerate(zip(cells, original)):
            if c["cell_type"] == "code":
                assert _strip_comments("".join(c["source"])) == _strip_comments("".join(o["source"])), \
                    f"{lang}/{name}, cell {k}"


def test_language_follows_the_folder():
    assert language_of(examples_dir("pt") / "02_square.py") == "pt"
    assert language_of(ROOT / "dlcb" / "engine.py") is None
    for lang, folder in FOLDERS.items():
        assert (ROOT / folder).is_dir(), lang


def test_the_chalkboard_speaks_portuguese_and_spanish():
    pt = trace_example("02_square", "pt")
    assert pt.steps[0].derivation[0] == "x é uma entrada (uma folha do grafo)"
    assert any(l == "acumulado: ∂y/∂x = 3 + 3 = 6" for s in pt.steps for l in s.derivation)
    assert pt.steps[-1].title.startswith("FIM · linha 13")
    es = trace_example("02_square", "es")
    assert any("caminos" in s.title or "camino" in s.title for s in es.steps)
    assert es.steps[-1].derivation[0] == "el script llegó hasta el final"
    set_language("en")
    assert T("result: ") == "result: "


def test_numbers_do_not_depend_on_the_language():
    from learn.trace import name_of
    import numpy as np

    def finals(t):
        """Every tensor's gradient at the end of each backward pass, by name."""
        out, last = [], None
        for s in t.steps + [None]:
            if last is not None and last.phase == "backward" and (s is None or s.phase != "backward"):
                out.append({name_of(t.nodes[k]): v for k, v in last.grads.items()})
            last = s
        return out

    english = finals(trace_example("06_train_classification", "en"))
    for lang in ("pt", "es"):
        other = finals(trace_example("06_train_classification", lang))
        assert len(other) == len(english) == 3
        for a, b in zip(english, other):
            assert a.keys() == b.keys() and all(np.allclose(a[k], b[k]) for k in a)


def test_tui_in_portuguese():
    pytest.importorskip("textual")
    import asyncio
    from learn.debugger import DebuggerApp

    async def run():
        app = DebuggerApp(str(examples("pt")["02_square"]), interval=0.01)
        async with app.run_test(size=(140, 40)) as pilot:
            assert app.lang == "pt" and app.title.endswith("debugger matemático")
            assert str(app.query_one("#graph").border_title) == "Grafo computacional"
            assert str(app.query_one("#play").label) == "▶ Tocar"
            assert all(p.startswith(str(examples_dir("pt"))) for p in app.scripts)
            await pilot.press("alt+right")
            assert "linha" in str(app.query_one("#status").render())
    asyncio.run(run())
