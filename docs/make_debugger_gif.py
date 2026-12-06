"""Record the math debugger stepping through an example, as an animated GIF.

    python docs/make_debugger_gif.py                      # 03_neuron_loss in en, pt and es
    python docs/make_debugger_gif.py --example 02_square --lang pt

Each step of the debugger is exported by Textual as an SVG, turned into a PNG by Inkscape
and assembled by ImageMagick, so both must be installed (`inkscape`, `convert`).
"""
import argparse
import asyncio
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from learn.debugger import DebuggerApp  # noqa: E402
from learn.i18n import LANGS  # noqa: E402
from learn.trace import examples  # noqa: E402


async def capture(lang: str, name: str, folder: pathlib.Path, size=(150, 42)) -> list:
    """One SVG per step, from the first step to the END step."""
    app = DebuggerApp(str(examples(lang)[name]), interval=3600, lang=lang)
    frames, previous = [], None
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        while True:
            svg = folder / f"{len(frames):03d}.svg"
            svg.write_text(app.export_screenshot())
            frames.append(svg)
            await pilot.press("alt+right")
            await pilot.pause()
            status = str(app.query_one("#status").render())
            if status == previous:                      # Next did nothing: last step
                return frames
            previous = status


def make_gif(lang: str, name: str, out: pathlib.Path, step_ms: int, end_ms: int, width: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        svgs = asyncio.run(capture(lang, name, pathlib.Path(tmp)))
        pngs = []
        for svg in svgs:
            png = svg.with_suffix(".png")
            subprocess.run(["inkscape", str(svg), "-o", str(png)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            pngs.append(str(png))
        subprocess.run(["convert", "-delay", str(step_ms // 10), *pngs[:-1],
                        "-delay", str(end_ms // 10), pngs[-1],
                        "-resize", f"{width}x", "-layers", "Optimize", "-loop", "0", str(out)],
                       check=True)
    print(f"{out.relative_to(ROOT)}: {len(svgs)} steps, {out.stat().st_size // 1024} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--example", default="03_neuron_loss")
    parser.add_argument("--lang", choices=LANGS, action="append",
                        help="repeat for several languages (default: all)")
    parser.add_argument("--step-ms", type=int, default=1600)
    parser.add_argument("--end-ms", type=int, default=4500)
    parser.add_argument("--width", type=int, default=1200)
    args = parser.parse_args()
    for tool in ("inkscape", "convert"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found: install Inkscape and ImageMagick")
    for lang in args.lang or LANGS:
        out = ROOT / "docs" / f"debugger_{args.example}_{lang}.gif"
        make_gif(lang, args.example, out, args.step_ms, args.end_ms, args.width)


if __name__ == "__main__":
    main()
