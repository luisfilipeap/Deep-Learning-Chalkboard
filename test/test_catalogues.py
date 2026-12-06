"""The language catalogues (README.md, DLCB-pt/en/es): every link opens, every
``#Lnn`` lands on the definition it names, and the three offer the same entries."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LANGS = ("pt", "es", "en")
PAGES = [ROOT / "README.md"] + [ROOT / f"DLCB-{lang}" / "README.md" for lang in LANGS]
LINK = re.compile(r"\]\(([^)#\s]+)(?:#L(\d+))?\)")
ENGINE = re.compile(r"\[`([^`]+)`\]\(([^)#\s]+)#L(\d+)\)")      # [`nn.Linear`](../dlcb/nn.py#L133)


def links(page):
    return [(m.group(1), m.group(2)) for m in LINK.finditer(page.read_text(encoding="utf-8"))
            if not m.group(1).startswith("http")]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_relative_link_opens(page):
    for target, _ in links(page):
        assert (page.parent / target).resolve().exists(), f"{page.name}: {target}"


@pytest.mark.parametrize("lang", LANGS)
def test_line_anchors_land_on_the_definition(lang):
    page = ROOT / f"DLCB-{lang}" / "README.md"
    found = ENGINE.findall(page.read_text(encoding="utf-8"))
    assert len(found) >= 15, "the topic tables should link the engine"
    for name, target, number in found:
        line = (page.parent / target).read_text(encoding="utf-8").splitlines()[int(number) - 1]
        word = name.split(".")[-1]                        # "Tensor.backward" → backward
        assert re.search(rf"\b(def|class) {re.escape(word)}\b", line), f"{target}#L{number}: {line.strip()}"


FOLDERS = {"pt": {"exemplos": "examples", "exercicios": "exercises", "pesquisa": "research"},
           "es": {"ejemplos": "examples", "ejercicios": "exercises", "investigacion": "research"},
           "en": {}}


def test_the_three_catalogues_offer_the_same_entries():
    def entries(lang):
        text = (ROOT / f"DLCB-{lang}" / "README.md").read_text(encoding="utf-8")
        out = []
        for t, line in links(ROOT / f"DLCB-{lang}" / "README.md"):
            if t.endswith("README.md"):
                continue
            head, _, rest = t.partition("/")
            out.append((FOLDERS[lang].get(head, head) + "/" + rest, line))
        return out, text.count("\n## ")
    english = entries("en")
    for lang in ("pt", "es"):
        assert entries(lang) == english, lang


@pytest.mark.parametrize("lang", ("pt", "es"))
def test_catalogue_links_stay_in_its_language(lang):
    """pt/es link their own translated examples and notebooks, never DLCB-en's."""
    for target, _ in links(ROOT / f"DLCB-{lang}" / "README.md"):
        assert "DLCB-en/" not in target or target.endswith("README.md"), target


def test_every_example_is_in_the_catalogue():
    from learn.trace import examples
    text = (ROOT / "DLCB-en" / "README.md").read_text(encoding="utf-8")
    for name in examples():
        assert f"`{name}`" in text and f"examples/{name}.py" in text


def test_each_catalogue_links_to_the_other_two():
    for lang in LANGS:
        others = {f"../DLCB-{o}/README.md" for o in LANGS if o != lang}
        assert others <= {t for t, _ in links(ROOT / f"DLCB-{lang}" / "README.md")}, lang


@pytest.mark.parametrize("lang", LANGS)
def test_debugger_links_land_on_the_command_in_that_language(lang):
    """Each Debugger cell links to a heading whose code block runs that example in that language."""
    from learn.trace import examples
    text = (ROOT / f"DLCB-{lang}" / "README.md").read_text(encoding="utf-8")
    targets = set(re.findall(r"\]\(#([\w-]+)\)", text))
    assert targets, "the topic tables should link the debugger commands"
    for name in examples(lang):
        assert name in targets, f"{name} is not linked from any topic"
    for name in targets:
        section = re.search(rf"^#### {re.escape(name)}\n(.*?)(?=^#|\Z)", text, re.M | re.S)
        assert section, f"no heading for #{name}"
        assert f"python -m learn.debugger --lang {lang} --example {name}\n" in section.group(1)


@pytest.mark.parametrize("lang", LANGS)
def test_every_paper_row_cites_title_venue_and_year(lang):
    """Rows of the 📄 area name the paper: [*title*](url), then authors · venue · year, and nothing else."""
    text = (ROOT / f"DLCB-{lang}" / "README.md").read_text(encoding="utf-8")
    area = re.search(r"^### 📄.*?(?=^#)", text, re.M | re.S).group(0)
    rows = [r for r in area.splitlines() if r.startswith("| **")]
    assert rows
    for row in rows:
        assert re.search(r"<br>\[\*[^*]+\*\]\(https?://[^)]+\)<br>[^<|]+ · [^<|]+ · (19|20)\d\d \|", row), row
