"""A mathematical debugger for the autograd engine, in the terminal.

Pick an example script in the menu — or edit it right there —
and follow it in three places at once: the script's **code**, the **graph**
the engine builds, and the **chalkboard**, where every step writes its maths
with the real numbers, matrices in their shape. It only "steps over" the
script: one forward step per tensor created, top to bottom; a backward pass
only where the script calls ``.backward()``, walking the lines back up::

    python -m learn.debugger                          # opens the first example
    python -m learn.debugger --example 02_square      # y = x * x: 3 + 3 = 6
    python -m learn.debugger path/to/my_script.py     # any script of yours
    python -m learn.debugger --lang pt                # the examples of DLCB-pt, in Portuguese
    python -m learn.debugger --precision float32

The screen and the chalkboard speak English, Portuguese or Spanish (``--lang``);
a script from a language's folder (``DLCB-es/ejemplos/...``) opens in its language.

Editing the code re-runs it a moment after you stop typing; graph and
chalkboard follow. Edits stay in the debugger (the file is not saved).

Keys, anywhere (also while typing in the editor): alt+→ next · alt+← previous ·
alt+p play/pause · alt+r reset · ctrl+q quit. Outside the editor (esc leaves
it) also → / ← / space / r. F10 / F9 / F5 work too where the terminal lets them
through (VS Code's terminal keeps them for its own debugger). Click a node to
find its line and maths.

Every number on screen comes from running the engine (see ``learn/trace.py``,
which records the run, and ``learn/chalkboard.py``, which writes it out).
Needs ``textual`` (``pip install "textual[syntax]"``), visualisation only.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from rich.segment import Segment
    from rich.style import Style
    from rich.text import Text
    from textual.strip import Strip
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, VerticalScroll
    from textual.widgets import Button, Footer, Label, OptionList, Select, Static, TextArea
    from textual.widgets.option_list import Option
except ImportError as exc:  # pragma: no cover - exercised only without textual
    raise SystemExit(
        'learn.debugger needs the \'textual\' package: pip install "textual[syntax]"'
    ) from exc

from dlcb import engine as cpu
from learn.chalkboard import math, render, space
from learn.i18n import LANGS, T, language, language_of, set_language
from learn.nodes import fmt, kind_of, name_of
from learn.trace import Step, Trace, describe, examples, trace_source


# Colours: the node in focus, the edges it is using, and everything else.
FOCUS = "bold black on #f5d90a"   # the node in focus: yellow, like the line in the editor
UPDATED = "bold black on #ff9e3b" # a parameter the optimizer just changed
RECEIVES = "bold black on #7ee787" # the operand a backward step adds (+=) a gradient to
EDGE = "bold #ffffff"             # connectors of the edges being used
DIM = "grey50"
# Each kind of node has its colour and its marker (the shape helps without colour).
KINDS = {
    "parameter": ("#ff9e3b", "■"),   # a leaf that wants a gradient: w, layer.weight
    "constant": ("#c792ea", "◆"),    # a leaf with requires_grad=False: data, -1
    "operation": ("#4fc1ff", "●"),   # computed from operands: @, tanh, +
}
def legend() -> str:
    return "  ".join(f"[{c}]{m} {T(k)}[/]" for k, (c, m) in KINDS.items())
CHALK = "#ecebe4"          # the step being written
CHALK_OLD = "#8fa89a"      # steps already on the board
EDIT_DELAY = 0.6           # seconds after the last keystroke before re-running
EXEC_LINE = Style(bgcolor="#f5d90a", color="black", bold=True)   # where the run is


class CodeEditor(TextArea):
    """A Python editor that paints the line being executed in yellow.

    The mark is separate from the cursor and the selection: click and type
    anywhere, and the yellow line still shows where the run is.
    """

    exec_line: Optional[int] = None        # 1-based line of the current step

    def show_exec_line(self, line: Optional[int]) -> None:
        self.exec_line = line
        self.refresh()

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        if self.exec_line is None:
            return strip
        try:
            index, _ = self.wrapped_document._offset_to_line_info[self.scroll_offset.y + y]
        except (IndexError, TypeError):
            return strip
        if index != self.exec_line - 1:
            return strip
        segments = [Segment(seg.text, (seg.style or Style()) + EXEC_LINE, seg.control)
                    for seg in strip]
        return Strip(segments, strip.cell_length)


class DebuggerApp(App):
    """Editor, graph and chalkboard over a recorded :class:`~learn.trace.Trace`."""

    TITLE = "DL ChalkBoard · math debugger"

    CSS = """
    #status   { height: 1; padding: 0 1; background: $boost; text-style: bold; }
    #toolbar  { height: 3; padding: 0 1; background: $panel; }
    #pick     { width: auto; padding: 1 1 0 0; text-style: bold; color: $accent; }
    #example  { width: 1fr; max-width: 90; }
    #example > SelectCurrent { border: tall $accent; }
    #transport { width: auto; dock: right; padding: 1 0 0 0; }
    #transport Button { margin: 0 0 0 1; min-width: 10; text-style: bold; }
    #main     { height: 1fr; }
    #code     { width: 1fr; border: round $primary; }
    #graph    { width: 1fr; border: round $primary; }
    #board    { height: 1fr; border: round $primary; background: #1d3b2a; overflow-x: auto; }
    #chalk    { width: auto; padding: 0 1; background: #1d3b2a; }
    """

    BINDINGS = [
        # alt+… reach the app even while the editor has focus; F-keys only in
        # terminals that do not keep them (VS Code's keeps F5/F9/F10).
        Binding("alt+right,f10", "next", "Next", key_display="alt+→", priority=True),
        Binding("alt+left,f9", "previous", "Previous", key_display="alt+←", priority=True),
        Binding("alt+p,f5", "play", "Play/Pause", key_display="alt+p", priority=True),
        Binding("alt+r", "reset", "Reset", key_display="alt+r", priority=True),
        Binding("right,n", "next", show=False),
        Binding("left,p", "previous", show=False),
        Binding("space", "play", show=False),
        Binding("r", "reset", show=False),
        Binding("escape", "leave_editor", show=False),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    def __init__(self, path, interval: float = 1.2, lang: Optional[str] = None) -> None:
        super().__init__()
        set_language(lang or language_of(path) or language())
        self.lang = language()
        self.title = T(self.TITLE)
        keys = self._bindings.key_to_bindings          # a shallow copy: new lists, never in place
        for key, bindings in list(keys.items()):       # the footer, translated
            keys[key] = [dataclasses.replace(b, description=T(b.description)) if b.description else b
                         for b in bindings]
        self.scripts = {str(p): describe(p) for p in examples(self.lang).values()}
        self.scripts.setdefault(str(path), describe(path))
        self.path = str(path)
        self.interval = interval
        self.playing = False
        self.index = 0
        self.inspected: Optional[int] = None   # node clicked in the graph, if any
        self.problem: Optional[str] = None     # a syntax error in the edited code
        self._edit_timer = None
        self._use(self._trace(Path(self.path).read_text(encoding="utf-8")))

    def _trace(self, code: str) -> Trace:
        return trace_source(code, self.path, self.lang)

    def _use(self, recorded: Trace) -> None:
        self.trace = recorded
        self.code = recorded.code
        self.index = min(self.index, max(len(recorded.steps) - 1, 0))
        self.inspected = None
        self._boards: Dict[int, List[str]] = {}

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #
    def compose(self) -> ComposeResult:
        with Horizontal(id="toolbar"):
            yield Label(T("Choose an example ({n}) ▾", n=len(self.scripts)), id="pick")
            yield Select([(f"{Path(p).stem} · {d}", p) for p, d in self.scripts.items()],
                         value=self.path, allow_blank=False, id="example",
                         tooltip=T("Choose another example script"))
            with Horizontal(id="transport"):
                yield Button(T("↺ Reset"), id="reset", compact=True, flat=True,
                             tooltip=T("Back to the first step (alt+r)"))
                yield Button(T("◀ Prev"), id="previous", compact=True, flat=True, tooltip=T("Previous step (alt+←)"))
                yield Button(T("▶ Play"), id="play", variant="success", compact=True, flat=True,
                             tooltip=T("Play / pause (alt+p)"))
                yield Button(T("Next ▶"), id="next", variant="primary", compact=True, flat=True,
                             tooltip=T("Next step (alt+→)"))
        yield Static(id="status")
        with Horizontal(id="main"):
            yield CodeEditor.code_editor(self.code, language="python", id="code",
                                         soft_wrap=False, theme="vscode_dark")
            yield OptionList(id="graph")
        with VerticalScroll(id="board"):
            yield Static(id="chalk")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#graph").border_title = T("Computational graph")
        self.query_one("#graph").border_subtitle = legend()
        self.query_one("#board").border_title = T("Chalkboard")
        self.timer = self.set_interval(self.interval, self._tick, pause=True)
        editor = self.query_one("#code", CodeEditor)
        if not editor.is_syntax_aware:         # tree-sitter missing: plain text
            editor.border_subtitle = T('no colours: pip install "textual[syntax]"')
            self.notify(T('For colours in the editor: pip install "textual[syntax]"'), timeout=15)
        self.render_step()

    # ------------------------------------------------------------------ #
    # Drawing one step
    # ------------------------------------------------------------------ #
    @property
    def step(self) -> Step:
        return self.trace.steps[self.index]

    @property
    def _rows(self):
        """The rows of the graph the current step is in."""
        if not self.trace.steps:
            return []
        return self.trace.trees[self.step.tree]

    @staticmethod
    def _short(a) -> str:
        """A value for the graph: numbers and vectors in full, matrices by their space."""
        a = np.asarray(a)
        if a.ndim == 2 and min(a.shape) > 1 or a.ndim > 2:
            return space(a.shape)
        return fmt(a, 3)

    @staticmethod
    def _label(node) -> str:
        """The node's name and, for an operation, the op that made it: ``y ← tanh``.

        Skipped when the name already shows it (``(t * -1)``, ``e**2``, ``wᵀ``).
        """
        name, op = name_of(node), node._op
        if not node._prev or op in name or (op == "transpose" and name.endswith("ᵀ")):
            return math(name)
        return math(f"{name} ← {T('power') if op.startswith('**') else op}")

    def _graph_rows(self, step: Step) -> list:
        nodes = self.trace.nodes
        width = max(len(r.prefix) + len(self._label(nodes[r.node])) for r in self._rows) + 4
        vwidth = max(len(self._short(n.data)) for n in nodes.values()) + 2
        room = self.query_one("#graph", OptionList).scrollable_content_region.width - 1
        options = []
        for i, row in enumerate(self._rows):
            node = nodes[row.node]
            if row.node not in step.visible:
                options.append(Option(Text(""), id=f"row{i}", disabled=True))
                continue
            in_focus = row.node == step.focus and not row.ref
            # A backward step adds along one path: light that row only (x * x has two).
            on_path = step.path is not None and (row.parent, row.node, row.slot) == step.path
            on_edge = on_path or (step.path is None and (row.parent, row.node) in step.active)
            text = Text(no_wrap=True, overflow="ellipsis")
            text.append(row.prefix, style=EDGE if on_edge else DIM)
            colour, marker = KINDS[kind_of(node)]
            updated = in_focus and step.phase == "update"
            if updated:
                marker = "✎"
            label = f"{'↺' if row.ref else marker} {self._label(node)}"
            focus_style = UPDATED if updated else FOCUS
            style = RECEIVES if on_path else focus_style if in_focus else (f"bold {colour}" if on_edge else colour)
            text.append(label, style=style)
            text.append(" " * max(1, width - len(row.prefix) - len(label)))
            # A repeated row (↺) is the same tensor reached by another path: it
            # shows the same value and gradient, so both paths can be followed.
            text.append(self._short(step.values.get(row.node, node.data)).ljust(vwidth),
                        style=DIM if row.ref else "")
            if row.node in step.grads:
                g = "∇ " + self._short(step.grads[row.node])
                k, n = step.arrived.get(row.node, (0, 0))
                if row.node not in step.complete and n:
                    g += f"  [{k}/{n} {T('paths')}]"
                elif n > 1:
                    g += f"  [{n}/{n} ✓]"
                text.append(g, style="bold green" if on_path else "green")
            else:
                text.append("∇ -", style=DIM)
            if room > 0:                     # never wrap: a row is one line of the graph
                text.truncate(room, overflow="ellipsis")
            options.append(Option(text, id=f"row{i}"))
        return options

    def _board_lines(self, j: int) -> List[str]:
        """Step ``j`` as it is written on the chalkboard (cached)."""
        if j not in self._boards:
            lines = [math(self.trace.steps[j].title)]
            for eq in self.trace.steps[j].board:
                lines += ["  " + line for line in render(eq)]
            self._boards[j] = lines + [""]
        return self._boards[j]

    def _inspected_block(self) -> Optional[int]:
        """The last step so far that wrote about the clicked node."""
        if self.inspected is None:
            return None
        for j in range(self.index, -1, -1):
            if self.trace.steps[j].focus == self.inspected:
                return j
        return None

    def _status(self) -> str:
        if not self.trace.steps:
            head = T("This script creates no tensors.")
        else:
            head = f"{math(self.step.title)}      [{self.index + 1}/{len(self.trace.steps)}]"
        if self.playing:
            head += "   " + T("▶ playing")
        if self.problem:
            head += f"   ✗ {self.problem} " + T("(showing the last run that worked)")
        elif self.trace.error:
            head += f"   ✗ {self.trace.error}"
        return head

    def render_step(self, move_cursor: bool = True) -> None:
        self._editor_title()
        status = self.query_one("#status", Static)
        status.update(Text(self._status(), style="bold red" if (self.problem or self.trace.error) else ""))
        graph = self.query_one("#graph", OptionList)
        chalk = self.query_one("#chalk", Static)
        board = self.query_one("#board", VerticalScroll)
        graph.clear_options()
        if not self.trace.steps:
            chalk.update(Text(""))
            return
        step = self.step

        graph.add_options(self._graph_rows(step))
        many = len(self.trace.trees)
        graph.border_title = T("Computational graph") + (T(" · {k} of {n}", k=step.tree + 1, n=many)
                                                         if many > 1 else "")
        target = self.inspected if self.inspected is not None else step.focus
        for i, row in enumerate(self._rows):
            if row.node == target and not row.ref:
                graph.highlighted = i
                break

        # The chalkboard: every step so far, the current one (or the clicked
        # node's) written brightest.
        mark = self._inspected_block()
        bright = mark if mark is not None else self.index
        text, offset = Text(no_wrap=True), 0
        for j in range(self.index + 1):
            lines = self._board_lines(j)
            if j == bright:
                offset = len(text.plain.splitlines())
            style = CHALK if j == bright else CHALK_OLD
            text.append(lines[0] + "\n", style=("bold yellow" if j == bright else "bold " + CHALK_OLD))
            text.append("\n".join(lines[1:]) + "\n", style=style)
        chalk.update(text)
        if mark is None:
            self.call_after_refresh(board.scroll_end, animate=False)
        else:
            self.call_after_refresh(board.scroll_to, y=offset, animate=False)

        if move_cursor:
            self._show_line(self._line_for(target))
        else:
            self.query_one("#code", CodeEditor).show_exec_line(self._line_for(target))

    def _editor_title(self) -> None:
        editor = self.query_one("#code", CodeEditor)
        edited = editor.text != Path(self.path).read_text(encoding="utf-8")
        editor.border_title = Path(self.path).name + (T("  · edited (not saved)") if edited else "")

    def _line_for(self, node_id: int) -> Optional[int]:
        step = self.step
        if node_id == step.focus and step.source:
            return step.source.focus[0]
        for info in (self.trace.backward_info, self.trace.forward_info):
            src = info.get(node_id, (None, ()))[0]
            if src:
                return src.focus[0]
        return None

    def _show_line(self, line: Optional[int]) -> None:
        """Paint the step's line yellow; scroll to it unless the user is typing."""
        editor = self.query_one("#code", CodeEditor)
        editor.show_exec_line(line)
        if line is None or (editor.has_focus and self._edit_timer is not None):
            return
        top = max(0, line - 1 - editor.scrollable_content_region.height // 2)
        editor.scroll_to(y=top, animate=False)

    # ------------------------------------------------------------------ #
    # Editing and choosing a script
    # ------------------------------------------------------------------ #
    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.text == self.code:          # loaded, not typed
            return
        if self._edit_timer is not None:
            self._edit_timer.stop()
        self._edit_timer = self.set_timer(EDIT_DELAY, self.rerun)

    def rerun(self) -> None:
        """Run the editor's code again; graph and chalkboard follow."""
        self._edit_timer = None
        code = self.query_one("#code", CodeEditor).text
        try:
            recorded = self._trace(code)
        except SyntaxError as exc:
            self.problem = T("line {line}: ", line=exc.lineno) + f"SyntaxError: {exc.msg}"
            self.render_step(move_cursor=False)
            return
        self.problem = None
        self._use(recorded)
        self.code = code
        self.render_step(move_cursor=False)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.value == self.path:
            return
        self._set_playing(False)
        self.path, self.index, self.problem = event.value, 0, None
        self._use(self._trace(Path(self.path).read_text(encoding="utf-8")))
        self.query_one("#code", CodeEditor).load_text(self.code)
        self.render_step()

    # ------------------------------------------------------------------ #
    # Controls
    # ------------------------------------------------------------------ #
    def go(self, index: int) -> None:
        self.index = max(0, min(index, len(self.trace.steps) - 1)) if self.trace.steps else 0
        self.inspected = None
        self.render_step()

    def action_next(self) -> None:
        self.go(self.index + 1)

    def action_previous(self) -> None:
        self.go(self.index - 1)

    def action_leave_editor(self) -> None:
        """esc: leave the editor, so the plain keys (→ ← space r) step again."""
        self.query_one("#graph", OptionList).focus()

    def action_reset(self) -> None:
        self._set_playing(False)
        self.go(0)

    def action_play(self) -> None:
        if not self.playing and self.index == len(self.trace.steps) - 1:
            self.go(0)
        self._set_playing(not self.playing)

    def _set_playing(self, playing: bool) -> None:
        self.playing = playing
        self.query_one("#play", Button).label = T("⏸ Pause") if playing else T("▶ Play")
        (self.timer.resume if playing else self.timer.pause)()
        self.render_step()

    def _tick(self) -> None:
        if self.index >= len(self.trace.steps) - 1:
            self._set_playing(False)
        else:
            self.action_next()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        {"previous": self.action_previous, "next": self.action_next,
         "play": self.action_play, "reset": self.action_reset}[event.button.id]()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        row = self._rows[int(event.option.id[3:])]
        self.inspected = row.node
        if self._inspected_block() is None:
            self.notify(T("{name} has not been computed yet", name=name_of(self.trace.nodes[row.node])))
        self.render_step()


# ====================================================================== #
# Standalone entry point
# ====================================================================== #
def main(argv=None) -> None:
    """Parse the options, configure the engine and open the TUI."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    names = examples("en")                  # the same names in every language
    parser.add_argument("script", nargs="?", help="a script to follow instead of an example")
    parser.add_argument("--example", choices=sorted(names), default=next(iter(names)),
                        help="example to open (default: the first)")
    parser.add_argument("--lang", choices=LANGS, default=None,
                        help="language of the screen, the chalkboard and the examples "
                             "(default: the script's folder, else en)")
    parser.add_argument("--precision", default="float64",
                        help="NumPy float dtype for the engine (e.g. float32, float64)")
    parser.add_argument("--interval", type=float, default=1.2,
                        help="seconds per step when playing (default 1.2)")
    args = parser.parse_args(argv)

    try:
        dtype = np.dtype(args.precision)
    except TypeError as exc:
        parser.error(f"unknown precision {args.precision!r}: {exc}")
    if not np.issubdtype(dtype, np.floating):
        parser.error(f"precision must be a floating type, got {args.precision!r}")
    cpu.default_dtype = dtype.type

    lang = args.lang or (language_of(args.script) if args.script else None) or "en"
    path = args.script or examples(lang)[args.example]
    DebuggerApp(path, interval=args.interval, lang=lang).run()


if __name__ == "__main__":
    main()
