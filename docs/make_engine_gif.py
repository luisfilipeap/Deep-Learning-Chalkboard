"""Record a tour of dlcb/engine.py in a dark editor, for the README's Engine inspection.

    python docs/make_engine_gif.py          # docs/engine_inspection.gif

The engine's source is highlighted by Pygments (GitHub's dark theme, comments upright so
the ASCII diagrams stay sharp), drawn as one tall image, and scrolled through, stopping on
the parts of the file that read like a blackboard: the graph of the header, the matmul,
the reductions, the activations, the backward pass. Every stop is found by a line of the
source, so the tour follows the file when it changes. Needs Pygments, Pillow and
ImageMagick (`convert`).
"""
import pathlib
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont
from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import PythonLexer
from pygments.styles import get_style_by_name
from pygments.token import Comment, String

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / "dlcb" / "engine.py"
OUT = ROOT / "docs" / "engine_inspection.gif"
FONT = "DejaVu Sans Mono"
FONT_FILE = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
SIZE = 15             # font size, px
ROWS = 44             # lines in the window
COLS = 100            # characters in the window
WIDTH = 860           # GIF width

# Each stop: (a line of the source to find, how many lines above it to start, hold in s).
STOPS = [
    ('"""dlcb.engine', 0, 3.5),                       # the header: graph, micrograd
    ("Full reduction: ``out = z.sum()``", 3, 3.0),    # _expand_reduced
    ("One example, start to finish", 3, 3.5),         # Tensor: the graph and its backward
    ("def __matmul__", 0, 3.0),                       # the shapes of the matmul gradients
    ("def tanh", 0, 3.0),                             # tanh and relu, drawn
    ("def backward", 0, 3.5),                         # sort, sweep, free
    ("def __getitem__", 0, 2.8),                      # repeated rows add up
    ("Forward places, backward cuts", 4, 3.2),        # cat and the bias trick
]


def style():
    """GitHub dark, with comments and docstrings upright and bright enough to read."""
    base = get_style_by_name("github-dark")

    class Board(base):
        styles = dict(base.styles)
        styles[Comment] = "#9da7b3"
        styles[Comment.Single] = "#9da7b3"
        styles[String.Doc] = "#c9d1d9"
    return Board


def render(source: str) -> tuple:
    """The whole file as one tall image, and the y of every line."""
    fmt = ImageFormatter(style=style(), font_name=FONT, font_size=SIZE, line_numbers=True,
                         line_number_bg="#0d1117", line_number_fg="#6e7681",
                         line_number_separator=False, line_number_chars=4,
                         line_number_pad=10, line_pad=3, image_pad=12)
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        f.write(highlight(source, PythonLexer(), fmt))
        f.flush()
        image = Image.open(f.name).convert("RGB")
    return image, (lambda n: fmt._get_line_y(n)), fmt._get_line_height()


def chrome(view: Image.Image, first: int, last: int) -> Image.Image:
    """An editor's tab bar above the code."""
    bar = 34
    frame = Image.new("RGB", (view.width, view.height + bar), "#010409")
    draw = ImageDraw.Draw(frame)
    for k, c in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        draw.ellipse((12 + 18 * k, 12, 22 + 18 * k, 22), fill=c)
    font = ImageFont.truetype(FONT_FILE, 13)
    draw.rectangle((76, 6, 300, bar), fill="#0d1117")
    draw.text((88, 11), "dlcb/engine.py", font=font, fill="#e6edf3")
    draw.text((view.width - 140, 11), f"lines {first}–{last}", font=font, fill="#6e7681")
    frame.paste(view, (0, bar))
    return frame


def main() -> None:
    lines = SOURCE.read_text().splitlines()
    image, line_y, line_h = render("\n".join(lines))
    width = min(image.width, int(COLS * SIZE * 0.61) + 60)
    height = ROWS * line_h

    def at(text: str) -> int:
        return next(i for i, line in enumerate(lines) if text in line)    # 0-based

    def view(y: float) -> Image.Image:
        y = int(max(0, min(image.height - height, y)))
        first = round(y / line_h) + 1
        crop = image.crop((0, y, width, y + height))
        return chrome(crop, first, min(len(lines), first + ROWS - 1))

    shots, y0 = [], None
    for text, above, hold in STOPS:
        y = line_y(max(0, at(text) - above)) - 6
        if y0 is not None:                                   # scroll there, eased
            n = max(4, min(7, round(abs(y - y0) / 600)))
            for k in range(1, n):
                t = k / n
                shots.append((view(y0 + (y - y0) * t * t * (3 - 2 * t)), 70))
        shots.append((view(y), int(hold * 1000)))
        y0 = y

    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["convert", "-loop", "0"]
        for k, (frame, ms) in enumerate(shots):
            path = pathlib.Path(tmp) / f"{k:03d}.png"
            frame.resize((WIDTH, round(frame.height * WIDTH / frame.width)), Image.LANCZOS).save(path)
            cmd += ["-delay", str(round(ms / 10)), str(path)]
        subprocess.run(cmd + ["+dither", "-colors", "64", "-layers", "Optimize", str(OUT)],
                       check=True)
    print(f"{OUT.relative_to(ROOT)}: {len(shots)} frames, "
          f"{sum(ms for _, ms in shots) / 1000:.1f} s, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
