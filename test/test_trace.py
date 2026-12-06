"""Tests for ``learn/trace.py`` (the model behind ``learn.debugger``) and the TUI.

The trace is checked the way the rest of the suite checks the engine: every
number it records must match an independent run of the same script (plain
``runpy``, nothing observed), and the hand-computable case ``y = x * x`` at
``x = 3`` must show the two contributions 3 + 3 = 6.
"""

import asyncio
import runpy

import numpy as np
import pytest

from dlcb import engine as cpu
from learn.chalkboard import render
from learn.trace import Val, examples, fmt, name_of, record, trace_example, trace_source

EXAMPLES = sorted(examples())


def _plain(example):
    """The script's variables after running it normally."""
    return runpy.run_path(str(examples()[example]), run_name="__main__")


def _by_name(t):
    return {name_of(n): n for n in t.nodes.values()}


def test_the_examples_folder_is_found():
    assert EXAMPLES[:4] == ["01_neuron", "02_square", "03_neuron_loss", "04_two_layers"]


@pytest.mark.parametrize("example", EXAMPLES)
def test_values_and_gradients_match_a_plain_run(example):
    t = trace_example(example)
    ref = _plain(example)
    nodes = _by_name(t)
    last = t.steps[-1]
    for var, value in ref.items():
        if isinstance(value, cpu.Tensor) and not var.startswith("_"):
            np.testing.assert_allclose(nodes[var].data, value.data)
            if id(nodes[var]) in last.grads:
                np.testing.assert_allclose(last.grads[id(nodes[var])], value.grad)


@pytest.mark.parametrize("example", EXAMPLES)
def test_forward_steps_show_the_engines_values(example):
    t = trace_example(example)
    for s in t.steps:
        if s.phase == "forward":
            value = s.values[s.focus]                 # the value at that step, not the final one
            assert fmt(value) in s.derivation[-1]


def test_training_shows_the_weights_of_each_step():
    """The optimizer changes W in place: each graph must show W as it was then."""
    t = trace_example("05_train_regression")
    W = _by_name(t)["model.weight"]
    seeds = [s for s in t.steps if s.phase == "backward" and s.index == 1]
    assert len(t.trees) == len(seeds) == 3 and [s.tree for s in seeds] == [0, 1, 2]
    values = [s.values[id(W)] for s in seeds]
    assert not np.allclose(values[0], values[1]) and not np.allclose(values[1], values[2])
    assert all(id(W) not in s.grads for s in seeds)        # zero_grad() cleared it


def test_optimizer_steps_are_update_steps():
    """optimizer.step() is a step of its own: W ← W + ΔW, with the learning rate."""
    t = trace_example("05_train_regression")
    W = _by_name(t)["model.weight"]
    updates = [s for s in t.steps if s.phase == "update"]
    assert len(updates) == 3 and all(s.focus == id(W) for s in updates)
    for s in updates:
        (line,) = s.source.focus
        assert "optimizer.step()" in s.source.code.splitlines()[line - 1]
        assert "−0.05 · ∂J/∂model.weight" in s.derivation[1]
    # the value after the update is the one the next forward pass uses
    nxt = next(s for s in t.steps if s.tree == 1 and s.phase == "forward")
    np.testing.assert_array_equal(nxt.values[id(W)], updates[0].values[id(W)])


def test_the_last_step_shows_the_end_and_what_was_printed():
    t = trace_example("03_neuron_loss")
    end = t.steps[-1]
    (line,) = end.source.focus
    assert end.phase == "end" and line == len(end.source.code.splitlines())   # the last print
    assert end.derivation[0] == "the script ran to the end"
    assert any(l.strip().startswith("loss = 0.0182") for l in end.derivation)


def test_no_backward_call_means_no_backward_steps():
    t = trace_example("01_neuron")
    assert {s.phase for s in t.steps} == {"forward", "end"}
    assert all(not s.grads for s in t.steps)


def test_backward_starts_at_the_backward_call():
    t = trace_example("03_neuron_loss")
    seed = next(s for s in t.steps if s.phase == "backward")
    (line,) = seed.source.focus
    assert "loss.backward()" in seed.source.code.splitlines()[line - 1]
    assert list(seed.grads) == [id(t.roots[0])]


def test_every_backward_step_writes_the_chain_rule():
    """∂L/∂a += ∂L/∂n · ∂n/∂a, then the local derivative, then the numbers."""
    t = trace_example("03_neuron_loss")
    z_step = next(s for s in t.steps if s.phase == "backward" and name_of(t.nodes[s.focus]) == "y")
    assert z_step.derivation[:3] == (
        "∂loss/∂z += ∂loss/∂y · ∂y/∂z",
        "         = ∂loss/∂y · (1 − y²)      [∂y/∂z = 1 − tanh(z)² = 1 − y²]",
        "         = 0.2703 · (1 − 0.6351²) = 0.1613")


def test_square_shows_two_contributions():
    """y = x · x: x is reached along two paths, so two steps, each one += ."""
    t = trace_example("02_square")
    x = _by_name(t)["x"]
    first, second = [s for s in t.steps if s.path is not None]
    assert first.path[2] == 0 and second.path[2] == 1              # one row of the graph each
    assert first.arrived[id(x)] == (1, 2) and second.arrived[id(x)] == (2, 2)
    assert float(first.grads[id(x)]) == 3.0 and float(second.grads[id(x)]) == 6.0
    assert id(x) not in first.complete and id(x) in second.complete
    for s in (first, second):
        assert s.derivation[0] == "∂y/∂x += ∂y/∂y · ∂y/∂x"
    assert "so far: ∂y/∂x = 3" in first.derivation
    assert "accumulated: ∂y/∂x = 3 + 3 = 6" in second.derivation
    assert second.derivation[-1].startswith("[path 2 of 2 into x: all paths arrived")


def test_cost_is_the_mean_of_the_per_example_losses():
    t = trace_example("05_train_regression")
    seed = next(s for s in t.steps if s.phase == "backward")
    assert seed.derivation[0].startswith("∂J/∂J = 1")
    mean = t.steps[t.steps.index(seed) + 1]
    assert "J = (1/4) Σᵢ lossᵢ" in mean.derivation[1]
    assert mean.derivation[-2] == "result: ∂J/∂loss = [0.25, 0.25, 0.25, 0.25]"


def test_compound_names_keep_their_parentheses():
    from learn.chalkboard import math
    assert math("∂J/∂(e**2)") == "∂J/∂(e²)" and math("x**(-1)") == "x⁻¹"


def test_notation_is_maths_not_python():
    t = trace_example("03_neuron_loss")
    board = "\n".join(line for s in t.steps for line in s.derivation)
    assert "*" not in board and "@" not in board
    assert "loss = e² = 0.1351² = 0.01827" in board
    assert "z = wᵀ · x" in board


def test_contributions_are_the_engines_deltas():
    """Each printed contribution is grad(after) − grad(before) of the engine's _backward."""
    t = trace_example("03_neuron_loss")
    ref = _plain("03_neuron_loss")
    z_step = next(s for s in t.steps if s.phase == "backward" and name_of(t.nodes[s.focus]) == "z")
    shown = [eq[-1].value for eq in z_step.board if isinstance(eq[-1], Val) and eq[0].strip() == "="]
    assert len(shown) == 1                       # x is data: no gradient for it
    np.testing.assert_allclose(shown[0], ref["w"].grad.T)


def test_a_wrong_engine_shows_up_in_the_derivation():
    """If the kernel's rule were wrong, the debugger must show the kernel's number, not ours."""
    def script(namespace):
        x = cpu.Tensor(np.array(3.0))
        y = x * x
        original = y._backward

        def make(self, other):
            def _backward():
                original()
                self.grad += 0 * other.grad + 1.0     # a deliberate bug: 3 + 3 + 1
            return _backward
        y._backward = make(x, x)
        y.backward()
        namespace.update(x=x, y=y)

    t = record(script, __file__)
    last = [s for s in t.steps if s.phase == "backward"][-1]
    assert "⚠ the engine added 7 to ∂y/∂x, not 3 + 3" in last.derivation
    assert float(last.grads[id(_by_name(t)["x"])]) == 7.0


def test_forward_grows_and_backward_keeps_the_topology():
    t = trace_example("03_neuron_loss")
    forward = [s for s in t.steps if s.phase == "forward"]
    backward = [s for s in t.steps if s.phase == "backward"]
    assert [len(s.visible) for s in forward] == list(range(1, len(t.nodes) + 1))
    assert all(s.visible == frozenset(t.nodes) for s in backward)
    for before, after in zip(backward, backward[1:]):    # grads are only ever filled in
        assert set(before.grads) <= set(after.grads)


def test_nodes_are_operations_parameters_or_constants():
    from learn.trace import kind_of
    t = trace_example("03_neuron_loss")
    kinds = {name_of(n): kind_of(n) for n in t.nodes.values()}
    assert kinds["w"] == "parameter" and kinds["x"] == kinds["t"] == kinds["-1"] == "constant"
    assert kinds["z"] == kinds["loss"] == "operation"


def test_nodes_are_named_after_assignments_in_any_scope():
    code = ("from dlcb import engine as cpu\n"
            "def main():\n"
            "    x = cpu.Tensor([[1.0], [2.0]])\n"
            "    h = x.tanh()\n"
            "    a, b = h * 2.0, h.exp()\n"
            "    loss = (a + b).sum()\n"
            "    loss.backward()\n"
            "if __name__ == '__main__':\n"
            "    main()\n")
    t = trace_source(code, examples()["02_square"])
    names = {name_of(n) for n in t.nodes.values()}
    assert {"x", "h", "a", "b", "loss"} <= names


RULE_CASES = {
    "tanh": lambda a: a.tanh(), "relu": lambda a: a.relu(), "exp": lambda a: a.exp(),
    "log": lambda a: (a * a).log(), "sqrt": lambda a: (a * a).sqrt(),
    "softmax": lambda a: a.softmax(axis=0), "**": lambda a: a ** 3,
    "transpose": lambda a: a.T, "reshape": lambda a: a.reshape(1, 3),
    "cat": lambda a: cat_with_constant(a),
}


def cat_with_constant(a):
    from dlcb.engine import cat
    return cat([cpu.Tensor(np.ones((1, 1)), requires_grad=False), a], axis=0)


@pytest.mark.parametrize("op", sorted(RULE_CASES))
def test_each_rule_matches_the_engines_backward(op):
    """A rule's own contribution must equal what the engine's _backward adds."""
    from learn.rules import edge_terms
    rng = np.random.default_rng(0)
    a = cpu.Tensor(rng.normal(size=(3, 1)) + 2.0)
    out = RULE_CASES[op](a)
    node = out                                       # the op under test is the last one
    parent = next(t for t in node._prev if t.requires_grad)
    upstream = rng.normal(size=node.data.shape)
    fn = node._backward
    terms = [t for t in edge_terms(node, upstream, fn) if t[0] is parent]
    parent.grad = np.zeros_like(parent.data)
    node.grad = upstream
    fn()
    assert terms and terms[0][-1] is not None
    np.testing.assert_allclose(sum(t[-1] for t in terms), parent.grad, rtol=1e-6)


def test_layout_names_nodes_after_the_variables():
    t = trace_example("01_neuron")
    names = [r.prefix + name_of(t.nodes[r.node]) for r in t.rows]
    assert names == ["y", "└─ z", "   ├─ wᵀ", "   │  └─ w", "   └─ x"]


@pytest.mark.parametrize("example", EXAMPLES)
def test_every_step_points_at_a_line_of_the_script(example):
    t = trace_example(example)
    for s in t.steps:
        assert s.source.path == str(examples()[example])
        (line,) = s.source.focus
        assert s.source.code.splitlines()[line - 1].strip(), s.title


def test_forward_walks_down_and_backward_walks_back_up():
    t = trace_example("03_neuron_loss")
    forward = [s.source.focus[0] for s in t.steps if s.phase == "forward"]
    backward = [s.source.focus[0] for s in t.steps if s.phase == "backward"]
    assert forward == sorted(forward)
    assert [name_of(t.nodes[s.focus]) for s in t.steps if s.phase == "forward"][:5] == \
        ["x", "w", "t", "wᵀ", "z"]
    assert backward[0] == max(backward)          # the .backward() line comes last in the file


def test_chalkboard_writes_small_matrices_and_names_big_ones():
    small = render(("z = ", Val(np.array([[1.0], [0.5], [-1.5]]), "x")))
    assert small == ["    ⎡    1 ⎤", "z = ⎢  0.5 ⎥", "    ⎣ -1.5 ⎦"]
    assert render((Val(np.array([[1.0, 2.0]])),)) == ["[ 1  2 ]"]
    assert render(("h = ", Val(np.zeros((5, 1)), "x"))) == ["h = x ∈ ℝ⁵"]
    assert render((Val(np.zeros((3, 5)), "W"),)) == ["W ∈ ℝ³ˣ⁵"]


def test_edited_code_is_traced_and_errors_keep_what_ran():
    path = examples()["02_square"]
    t = trace_source("from dlcb import engine as cpu\nx = cpu.Tensor(2.0)\ny = x * x * x\ny.backward()\n", path)
    assert float(t.steps[-1].grads[id(_by_name(t)["x"])]) == 12.0
    broken = trace_source("from dlcb import engine as cpu\nx = cpu.Tensor(2.0)\ny = x @ undefined\n", path)
    assert broken.error == "line 3: NameError: name 'undefined' is not defined"
    assert [name_of(broken.nodes[s.focus]) for s in broken.steps if s.phase == "forward"] == ["x"]
    assert broken.steps[-1].title == "STOPPED · line 3: NameError: name 'undefined' is not defined"
    with pytest.raises(SyntaxError):
        trace_source("y = (", path)


def test_tui_navigation_menu_and_editing():
    """alt+→/alt+←/alt+r/alt+p move through the steps (even from the editor); the menu swaps scripts; edits re-run."""
    pytest.importorskip("textual")
    from learn.debugger import EDIT_DELAY, DebuggerApp

    async def run():
        app = DebuggerApp(str(examples()["02_square"]), interval=0.01)
        async with app.run_test(size=(140, 40)) as pilot:
            chalk = lambda: str(app.query_one("#chalk").render())
            assert app.index == 0
            await pilot.press("alt+right", "alt+right", "alt+right", "alt+right")
            assert app.index == 4 and "accumulated" in chalk()   # path 2 of 2 into x
            assert "x is an input" in chalk()               # earlier steps stay on the board
            await pilot.press("alt+left")
            assert app.index == 3 and "accumulated" not in chalk()
            await pilot.press("alt+r")
            assert app.index == 0
            await pilot.click("#next")
            assert app.index == 1
            await pilot.press("alt+p")
            await pilot.pause(0.3)
            assert app.index == len(app.trace.steps) - 1 and not app.playing

            editor = app.query_one("#code")
            assert editor.exec_line == app.step.source.focus[0]      # the yellow line
            editor.focus()
            editor.cursor_location = (0, 0)                          # the user clicks elsewhere
            await pilot.press("alt+left")
            assert editor.exec_line == app.step.source.focus[0] and editor.cursor_location == (0, 0)
            assert editor.is_syntax_aware
            editor.text = editor.text.replace("cpu.Tensor(3.0)", "cpu.Tensor(5.0)")
            await pilot.pause(EDIT_DELAY + 0.3)
            assert any("5 + 5 = 10" in str(s.derivation) for s in app.trace.steps)
            editor.text = editor.text.replace("y = x * x", "y = x *")
            await pilot.pause(EDIT_DELAY + 0.3)
            assert app.problem.startswith("line ") and any("5 + 5 = 10" in str(s.derivation) for s in app.trace.steps)

            app.query_one("#example").value = str(examples()["01_neuron"])
            await pilot.pause()
            assert app.index == 0 and {s.phase for s in app.trace.steps} == {"forward", "end"}
            assert app.problem is None and "w.T @ x" in editor.text

    asyncio.run(run())


def test_attention_row_becomes_a_weighted_average_of_the_values():
    t = trace_example("07_attention")
    n = _by_name(t)
    w, V, ctx = n["weights"].data, n["V"].data, n["context"].data
    assert np.isclose(w.sum(), 1.0) and np.allclose(ctx, w @ V)
    assert any(line.startswith("context = weights · V") for s in t.steps for line in s.derivation)
