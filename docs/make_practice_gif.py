"""Record Exercise 06 as a notebook, scrolled, for the README's Practice section.

    python docs/make_practice_gif.py                          # runs the notebook (~7 min)
    python docs/make_practice_gif.py --executed run.ipynb     # reuse a run already made

The notebook DLCB-en/exercises/q06_image_segmentation.ipynb is executed as it is (a copy;
the file in the repository keeps no outputs), then cut down to the cells that tell the
exercise: the task, the U-Net, the training loop and its log, the result on a test page
and the scores. That notebook is exported with JupyterLab's dark look (nbconvert), shot by a
headless Chrome, and scrolled through, pausing on each cell; the training log is written
out line by line. Every output is the real one. Writes docs/practice_q06_segmentation.gif.
Needs nbclient, nbconvert, Pillow, ImageMagick (`convert`) and Google Chrome or Chromium.
"""
import argparse
import copy
import json
import pathlib
import re
import shutil
import subprocess
import tempfile

import nbformat
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "DLCB-en" / "exercises" / "q06_image_segmentation.ipynb"
OUT = ROOT / "docs" / "practice_q06_segmentation.gif"
PAGE = 920            # browser width, px
VIEW = 640            # height of the GIF's window on the notebook, px (before scaling)
WIDTH = 720           # GIF width
FPS = 12
THEME = "dark"        # JupyterLab's theme: "light" or "dark"

# the cells kept, found by how their source starts (so a reworded markdown cell still fits)
KEEP = [
    ("# Exercise 06", "title"),
    ("def show_pair", "task"),
    ("class InkNet", "model"),
    ("## 5. Training", None),
    ("STEPS =", "train"),
    ("A test page", None),
    ("def show_result", "result"),
    ("## 7. How good", None),
    ("def scores", "scores"),
]

# Chrome writes where each cell landed into the DOM it dumps
MEASURE = """<style>
/* every output whole, as on a page: no scrolled or clipped output areas */
.jp-OutputArea, .jp-OutputArea-child, .jp-OutputArea-output {
  max-height: none !important; overflow: visible !important; }
</style>
<script>
window.addEventListener('load', () => {
  const cells = [...document.querySelectorAll('.jp-Cell')].map(c => {
    const r = c.getBoundingClientRect(), o = c.querySelector('.jp-OutputArea');
    const ro = o ? o.getBoundingClientRect() : null;
    return {top: r.top + scrollY, bottom: r.bottom + scrollY,
            out: ro ? [ro.top + scrollY, ro.bottom + scrollY] : null};
  });
  const pre = document.createElement('pre');
  pre.id = 'measured'; pre.style.display = 'none';
  pre.textContent = JSON.stringify(cells);
  document.body.appendChild(pre);
});
</script>"""


def execute(path: pathlib.Path) -> None:
    from nbclient import NotebookClient
    nb = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(nb, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    nbformat.write(nb, path)


def cut(executed: pathlib.Path) -> tuple:
    """The exercise told in a few cells; returns the notebook and each cell's role."""
    nb = nbformat.read(executed, as_version=4)
    cells, roles = [], []
    for start, role in KEEP:
        cell = copy.deepcopy(next(c for c in nb.cells if c.source.lstrip().startswith(start)))
        if cell.cell_type == "markdown":                        # its first paragraph is enough
            parts = cell.source.split("\n\n")
            cell.source = parts[0] if start != "# Exercise 06" else "\n\n".join(
                [parts[0]] + [p for p in parts if p.startswith("The data")][:1])
        if role == "task":                                      # the page, not its close-up
            cell.outputs = [o for o in cell.outputs if "image/png" in o.get("data", {})][:1]
        cells.append(cell)
        roles.append(role)
    nb.cells = cells
    return nb, roles


def shoot(nb, folder: pathlib.Path) -> tuple:
    """The notebook as one tall PNG, and where each cell (and its output) sits on it."""
    from nbconvert import HTMLExporter
    html, _ = HTMLExporter(template_name="lab", theme=THEME).from_notebook_node(nb)
    page = folder / "notebook.html"
    page.write_text(html.replace("</body>", MEASURE + "</body>"))
    chrome = next(shutil.which(c) for c in ("google-chrome", "chromium", "chromium-browser")
                  if shutil.which(c))
    flags = [chrome, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
             "--force-device-scale-factor=1", "--virtual-time-budget=15000"]
    dom = subprocess.run(flags + [f"--window-size={PAGE},12000", "--dump-dom", page.as_uri()],
                         capture_output=True, text=True, check=True).stdout
    cells = json.loads(re.search(r'<pre id="measured"[^>]*>(.*?)</pre>', dom, re.S).group(1))
    height = int(max(c["bottom"] for c in cells)) + 140
    png = folder / "notebook.png"
    subprocess.run(flags + [f"--window-size={PAGE},{height}", f"--screenshot={png}",
                            page.as_uri()], capture_output=True, check=True)
    return Image.open(png).convert("RGB"), cells


def ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def frames(image: Image.Image, cells: list, roles: list, train_lines: int) -> list:
    """(frame, milliseconds) pairs: scroll to each cell, hold, and write the training log."""
    top_max = image.height - VIEW
    paper = image.getpixel((5, image.height - 5))                # the page's background
    at = {role: cells[k] for k, role in enumerate(roles) if role}

    def view(y: float, hide_below=None) -> Image.Image:
        y = int(max(0, min(top_max, y)))
        f = image.crop((0, y, image.width, y + VIEW))
        if hide_below is not None:                               # the log not yet written
            ImageDraw.Draw(f).rectangle((0, hide_below - y, f.width, at["train"]["out"][1] - y),
                                        fill=paper)
        return f.resize((WIDTH, round(VIEW * WIDTH / image.width)), Image.LANCZOS)

    stops = [  # (top of the window, hold in s)
        (0, 2.2),
        (at["task"]["out"][1] - VIEW + 20, 2.0),
        (at["model"]["top"] - 20, 2.0),
        (at["train"]["out"][1] - VIEW + 40, None),               # the log is written here
        (at["result"]["out"][1] - VIEW + 20, 3.2),
        (top_max, 3.0),
    ]
    out, y0 = [], 0.0
    for y, hold in stops:
        y = max(0, min(top_max, y))
        n = max(4, round(abs(y - y0) / 120))                     # scroll: about 120 px a frame
        for k in range(1, n + 1):
            out.append((view(y0 + (y - y0) * ease(k / n)), 1000 // FPS))
        y0 = y
        if hold is not None:
            out.append((view(y), int(hold * 1000)))
            continue
        top, bottom = at["train"]["out"]                         # the log: one line at a time
        line = (bottom - top - 10) / train_lines
        out.append((view(y, hide_below=top), 900))
        for k in range(1, train_lines + 1):
            out.append((view(y, hide_below=top + 5 + k * line), 450))
        out.append((view(y), 1600))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--executed", type=pathlib.Path,
                        help="a run of the notebook to reuse instead of running it again")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        executed = args.executed
        if executed is None:
            executed = tmp / "executed.ipynb"
            print("running the notebook (about 7 minutes)…", flush=True)
            execute(executed)
        nb, roles = cut(executed)
        train = nb.cells[roles.index("train")]
        lines = sum(o.get("text", "").count("\n") for o in train.outputs)
        image, cells = shoot(nb, tmp)
        shots = frames(image, cells, roles, lines)
        cmd = ["convert", "-loop", "0"]
        for k, (f, ms) in enumerate(shots):
            f.save(tmp / f"{k:03d}.png")
            cmd += ["-delay", str(round(ms / 10)), str(tmp / f"{k:03d}.png")]
        # one palette for all frames, then only the changed rectangle of each frame stored
        subprocess.run(cmd + ["+dither", "-colors", "128", "-layers", "Optimize", str(OUT)],
                       check=True)
    print(f"{OUT.relative_to(ROOT)}: {len(shots)} frames, "
          f"{sum(ms for _, ms in shots) / 1000:.1f} s, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
