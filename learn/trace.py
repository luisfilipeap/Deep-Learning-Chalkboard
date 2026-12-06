"""Record what an example script does with the engine, as a list of snapshots.

This is the model behind the terminal debugger (``learn/debugger.py``), kept free
of any user-interface code so it can be tested on its own. ``trace_file(path)``
runs one of the example scripts (``DLCB-en/examples/``...) and only *observes* the engine —
nothing is recomputed in its place:

- **forward** — every ``Tensor`` the script creates is one step, in the order
  the engine created it, pointing at the script line that created it. Values
  are the engine's own ``.data``.
- **backward** — only if the script calls ``.backward()``. The engine's own
  ``Tensor.backward`` runs; each node's ``_backward`` closure is wrapped so the
  gradients of its operands are copied before and after the call. One step per
  closure, plus one for the seed ``grad(root) = 1``, on the ``.backward()`` line.

The debugger only ever "steps over": the code panel stays on the script, and
each step carries a derivation — the rule, the rule with numbers, the result.
"""

from __future__ import annotations

import ast
import dataclasses
import contextlib
import io
import os
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from dlcb import engine as cpu
from learn.nodes import (closure_vars, fmt, kind_of, name_of, operands,  # noqa: F401 (re-exported)
                         topological_order, transposed)
from learn.i18n import T, examples_dir, language_of, set_language
from learn.rules import (Equation, Val, backward_derivation, backward_paths, flat,  # noqa: F401
                         forward_derivation, inputs, partial)


# ====================================================================== #
# Where in the source code
# ====================================================================== #
@dataclass(frozen=True)
class Source:
    """A block of real source code and the lines to highlight in it."""

    path: str          # file the code lives in
    title: str         # e.g. "dlcb/engine.py · Tensor.tanh"
    start: int         # line number of ``code``'s first line
    code: str          # the block itself
    focus: Tuple[int, ...]  # absolute line numbers to highlight


def _rel(path: str) -> str:
    parts = path.replace("\\", "/").split("/")
    return "/".join(parts[-2:])


# ====================================================================== #
# The trace
# ====================================================================== #
@dataclass(frozen=True)
class Row:
    """One line of the graph drawing: a node, or a back-reference to one."""

    node: int          # id of the node on this line
    prefix: str        # tree connectors, e.g. "│  └─ "
    parent: Optional[int]  # id of the consumer this line hangs under
    ref: bool = False  # True if the node was already drawn above
    slot: int = 0      # which use of the node by ``parent`` (x * x: 0 and 1)


@dataclass(frozen=True)
class Step:
    """Everything the debugger needs to draw one moment of the run."""

    phase: str                      # "forward" or "backward"
    index: int                      # 1 for a backward seed; position otherwise
    title: str                      # one-line headline
    focus: int                      # id of the node in focus
    visible: frozenset              # ids of nodes drawn so far
    grads: Dict[int, np.ndarray]    # gradient of every node reached so far
    complete: frozenset             # ids whose gradient has all its contributions
    active: frozenset               # (consumer, operand) id pairs being used
    source: Optional[Source]
    board: Tuple[Equation, ...]     # what this step writes on the chalkboard
    tree: int = 0                   # which graph (one per .backward() / output) it is in
    values: Dict[int, np.ndarray] = field(default_factory=dict)   # every node's value then
    # One backward step is one ``+=``: the path (op → operand, slot) it adds along,
    # and for every node how many of its paths have arrived out of how many.
    path: Optional[Tuple[int, int, int]] = None                    # (op id, operand id, slot)
    arrived: Dict[int, Tuple[int, int]] = field(default_factory=dict)

    @property
    def derivation(self) -> Tuple[str, ...]:
        """The board as plain one-line strings."""
        return tuple(flat(eq) for eq in self.board)


@dataclass
class Trace:
    """The recorded run: the graph layout, the nodes and the steps."""

    roots: List[cpu.Tensor]
    nodes: Dict[int, cpu.Tensor]
    rows: List[Row]                 # every graph, one after the other
    steps: List[Step] = field(default_factory=list)
    error: Optional[str] = None     # how the script failed, if it did
    code: str = ""                  # the script's text, as it was run
    trees: List[List[Row]] = field(default_factory=list)   # each graph on its own
    forward_info: Dict[int, Tuple[Optional[Source], Tuple[Equation, ...]]] = field(default_factory=dict)
    backward_info: Dict[int, Tuple[Optional[Source], Tuple[Equation, ...]]] = field(default_factory=dict)


def layout(roots: List[cpu.Tensor], kids_of: Callable = operands) -> List[Row]:
    """The graphs as ``git log --graph``-style rows, computed once.

    Each output sits on top and its operands hang below it, one row per use
    (``x * x`` hangs ``x`` twice). A node reached again is drawn once and then
    as a back-reference (↺), so every path has its own row and every row keeps
    its position for the whole run.
    """
    rows: List[Row] = []
    drawn: set = set()

    def walk(node, prefix, connector, parent, slot):
        if id(node) in drawn:
            rows.append(Row(id(node), prefix + connector, parent, ref=True, slot=slot))
            return
        drawn.add(id(node))
        rows.append(Row(id(node), prefix + connector, parent, slot=slot))
        kids = kids_of(node)
        child_prefix = prefix + ("" if not connector else ("│  " if connector == "├─ " else "   "))
        for i, child in enumerate(kids):
            slot = sum(k is child for k in kids[:i])
            walk(child, child_prefix, "└─ " if i == len(kids) - 1 else "├─ ", id(node), slot)

    for root in roots:
        walk(root, "", "", None, 0)
    return rows


# ====================================================================== #
# Recording a script
# ====================================================================== #
def _grad(t: cpu.Tensor) -> np.ndarray:
    return np.zeros_like(t.data) if t.grad is None else t.grad.copy()


def _label_value(var: str, value: object) -> None:
    """Name ``value`` after variable ``var`` — a tensor, or a module's parameters
    (``layer1.weight``) — unless it already has a name."""
    if var.startswith("_"):
        return
    if isinstance(value, cpu.Tensor):
        if not getattr(value, "label", None):
            value.label = var
        return
    named = getattr(value, "named_parameters", None)
    if callable(named) and not isinstance(value, type):
        try:
            params = list(named())
        except Exception:                    # not a dlcb module after all
            return
        for pname, param in params:
            if isinstance(param, cpu.Tensor) and not getattr(param, "label", None):
                param.label = f"{var}.{pname}"


def _assignment_targets(code: str) -> Dict[int, Tuple[int, Tuple[str, ...]]]:
    """For every line of an assignment, ``(first line, names assigned)``.

    ``y = z.tanh()`` → ``{n: (n, ("y",))}``; ``a, b = f(x)`` names both.
    Works in any scope: functions, loops, ``if __name__ == "__main__":``.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    out: Dict[int, Tuple[int, Tuple[str, ...]]] = {}
    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            targets = [stmt.target]
        else:
            continue
        names = tuple(e.id for t in targets
                      for e in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t])
                      if isinstance(e, ast.Name))
        if names:
            for line in range(stmt.lineno, (stmt.end_lineno or stmt.lineno) + 1):
                out[line] = (stmt.lineno, names)
    return out


def update_derivation(n: str, old: np.ndarray, new: np.ndarray,
                      grad: Optional[np.ndarray], L: str = "L") -> Tuple[Equation, ...]:
    """A parameter changed in place: ``W ← W + ΔW``, ΔW read from the engine.

    When ΔW is a fixed multiple of the gradient (plain SGD), the learning rate
    is shown too: ``ΔW = −lr · ∂L/∂W``.
    """
    delta = new - old
    eqs: List[Equation] = [(f"{n} ← {n} + Δ{n} = ", Val(old, n), " + ", Val(delta, f"Δ{n}"),
                            " = ", Val(new, n))]
    if grad is not None and np.any(grad != 0):
        used = grad != 0
        lr = float(np.median(-delta[used] / grad[used]))
        if lr > 0 and np.allclose(delta, -lr * grad, rtol=1e-5, atol=1e-12):
            d = partial(L, n)
            eqs.append((f"Δ{n} = −{lr:.4g} · {d} = −{lr:.4g} · ", Val(grad, d),
                        "      " + T("[gradient descent: step against {d}, learning rate {lr}]",
                                      d=d, lr=f"{lr:.4g}")))
            return tuple(eqs)
    eqs.append((T("Δ{n} = new − old: the optimizer's own rule (momentum, Adam, ...)", n=n),))
    return tuple(eqs)


def _name_nodes(created: List[cpu.Tensor], namespace: Dict[str, object],
                closures: Dict[int, Callable]) -> None:
    """Label nodes after the script's variables, so the graph reads like the code.

    A variable names the tensor it holds (and ``model.weight`` the parameters
    of a module). The rest are named after how they were made — ``wᵀ``,
    ``(t * -1)``, a constant's value — falling back to the op's name.
    """
    for var, value in namespace.items():
        _label_value(var, value)
    for node in created:                     # creation order: operands come first
        if getattr(node, "label", None):
            continue
        kids = operands(node)
        fv = closure_vars(closures.get(id(node), node._backward))
        a, b = fv.get("self"), fv.get("other")
        if not kids:
            name = fmt(node.data, 3) if node.data.size == 1 else (
                "const" if not getattr(node, "requires_grad", True) else "")
        elif node._op == "transpose":
            name = transposed(name_of(kids[0]))
        elif node._op.startswith("**"):
            name = f"{name_of(kids[0])}{node._op}"
        elif node._op in ("+", "*", "@") and isinstance(a, cpu.Tensor) and isinstance(b, cpu.Tensor):
            name = f"({name_of(a)} {node._op} {name_of(b)})"
        else:
            args = fv.get("tensors") if isinstance(fv.get("tensors"), (list, tuple)) else kids
            name = f"{node._op}({', '.join(name_of(k) for k in args)})"
        if name and len(name) <= 20:
            node.label = name


MAX_TENSORS = 5000      # a script that loops for ever is stopped here


class _TooLong(Exception):
    pass


def record(run: Callable[[Dict[str, object]], None], filename: str,
           code: Optional[str] = None, output: Optional[io.StringIO] = None) -> Trace:
    """Run ``run(namespace)`` and record what the engine does on behalf of ``filename``.

    ``run`` executes the code, leaving its variables in ``namespace`` (they name
    the nodes); ``filename`` is the file whose lines the steps point at, and
    ``code`` its text (read from disk if omitted). Tensors are recorded when
    created from that file's code — directly or inside a library call made from
    it — and ``.backward()`` calls are observed, not replaced. If the script
    fails, what ran until then is kept and ``Trace.error`` says why.
    """
    filename = os.path.abspath(filename)
    if code is None:
        try:
            with open(filename, encoding="utf-8") as fh:
                code = fh.read()
        except OSError:
            code = ""
    title = _rel(filename)
    # ("create", node, line, value) | ("backward", root, line, topo, start, ops)
    # | ("value", node, new, old, line) — a leaf changed in place (an optimizer step)
    # | ("grad", node, grad)   — a leaf's gradient changed outside backward (zero_grad)
    events: list = []
    closures: Dict[int, Callable] = {}
    busy = [False]                    # inside the engine's backward: not the script's tensors
    leaves: List[cpu.Tensor] = []     # parameters seen so far, watched for in-place changes
    seen_value: Dict[int, np.ndarray] = {}
    seen_grad: Dict[int, np.ndarray] = {}

    def sync(line: Optional[int] = None) -> None:
        """Note every parameter the script changed since the last check;
        ``line`` is the statement that just ran (``optimizer.step()``)."""
        for leaf in leaves:
            if not np.array_equal(leaf.data, seen_value[id(leaf)]):
                old, seen_value[id(leaf)] = seen_value[id(leaf)], leaf.data.copy()
                events.append(("value", leaf, seen_value[id(leaf)], old, line))
            if not np.array_equal(_grad(leaf), seen_grad[id(leaf)]):
                seen_grad[id(leaf)] = _grad(leaf)
                events.append(("grad", leaf, seen_grad[id(leaf)]))

    def watch(t: cpu.Tensor) -> None:
        if not t._prev and getattr(t, "requires_grad", True) and id(t) not in seen_value:
            leaves.append(t)
            seen_value[id(t)], seen_grad[id(t)] = t.data.copy(), _grad(t)

    def line_here() -> Optional[int]:
        f = sys._getframe(2)
        while f is not None:
            if os.path.abspath(f.f_code.co_filename) == filename:
                return f.f_lineno
            f = f.f_back
        return None

    tensor_init, tensor_backward = cpu.Tensor.__init__, cpu.Tensor.backward

    def init(self, *args, **kwargs):
        tensor_init(self, *args, **kwargs)
        if not busy[0]:
            line = line_here()
            if line is not None:
                sync(line)
                events.append(("create", self, line, self.data.copy()))
                watch(self)
                if len(events) > MAX_TENSORS:
                    raise _TooLong(f"stopped after {MAX_TENSORS} tensors")

    def backward(self, *args, **kwargs):
        line = line_here()
        topo = topological_order(self)
        for v in topo:
            watch(v)
        sync(line)
        start = {id(v): _grad(v) for v in topo}
        ops: list = []
        for v in topo:
            original = v._backward
            closures[id(v)] = original
            if not v._prev:
                continue

            def observed(v=v, original=original):
                kids = list(v._prev)
                before = {id(c): _grad(c) for c in kids}
                upstream = _grad(v)
                original()
                ops.append((v, upstream, before, {id(c): _grad(c) for c in kids}))
            v._backward = observed
        busy[0] = True
        try:
            tensor_backward(self, *args, **kwargs)
        finally:
            busy[0] = False
            for v in topo:                    # retain_graph=True: give the closures back
                if getattr(v._backward, "__name__", "") == "observed":
                    v._backward = closures[id(v)]
        events.append(("backward", self, line, topo, start, ops))
        for v in topo:                        # what backward wrote is not a change to report
            if id(v) in seen_grad:
                seen_grad[id(v)] = _grad(v)

    # Name tensors as the script assigns them, in any scope: after each
    # assignment statement runs, look its target up in the frame's variables.
    targets = _assignment_targets(code)
    pending: Dict[object, Tuple[int, Tuple[str, ...]]] = {}
    ours: Dict[object, bool] = {}

    last_line: Dict[object, int] = {}
    reached = [None]                  # the last line of the script that ran

    def on_line(frame, event, arg):
        if event in ("line", "return"):
            # The statement that just finished may have changed a parameter.
            finished = frame.f_lineno if event == "return" else last_line.get(frame)
            if finished is not None:
                sync(finished)
            if event == "line":
                last_line[frame] = frame.f_lineno
                reached[0] = frame.f_lineno
            else:
                last_line.pop(frame, None)
            done = pending.pop(frame, None)
            if done is not None:
                scope = frame.f_locals
                for var in done[1]:
                    if var in scope:
                        _label_value(var, scope[var])
            if event == "line" and frame.f_lineno in targets:
                pending[frame] = targets[frame.f_lineno]
        return on_line

    def on_call(frame, event, arg):
        code_obj = frame.f_code
        if code_obj not in ours:
            ours[code_obj] = os.path.abspath(code_obj.co_filename) == filename
        return on_line if ours[code_obj] else None

    namespace: Dict[str, object] = {}
    error = None
    error_line = None
    previous_trace = sys.gettrace()
    cpu.Tensor.__init__, cpu.Tensor.backward = init, backward
    sys.settrace(on_call)
    try:
        run(namespace)
        sync()
    except Exception as exc:                       # keep what ran until then
        lines_hit = [f.lineno for f in traceback.extract_tb(exc.__traceback__)
                     if os.path.abspath(f.filename) == filename]
        error_line = lines_hit[-1] if lines_hit else None
        where = T("line {line}: ", line=lines_hit[-1]) if lines_hit else ""
        error = f"{where}{type(exc).__name__}: {exc}" if not isinstance(exc, _TooLong) else f"{where}{exc}"
    finally:
        sys.settrace(previous_trace)
        cpu.Tensor.__init__, cpu.Tensor.backward = tensor_init, tensor_backward

    # ---- which nodes to draw -------------------------------------------
    created = [e[1] for e in events if e[0] == "create"]
    for node in created:
        closures.setdefault(id(node), node._backward)
    _name_nodes(created, namespace, closures)
    named = {id(v) for v in namespace.values() if isinstance(v, cpu.Tensor)}
    in_backward = {id(v) for e in events if e[0] == "backward" for v in e[3]}
    events = [e for e in events if e[0] in ("create", "backward") or id(e[1]) in {id(n) for n in created}]
    keep: Dict[int, cpu.Tensor] = {}

    def add(node):
        if id(node) not in keep:
            keep[id(node)] = node
            for c in node._prev:
                add(c)
    for node in created:          # a tensor that only fed a library call is noise
        if node._prev or id(node) in named or id(node) in in_backward:
            add(node)
    for e in events:
        if e[0] == "backward":
            add(e[1])
    consumed = {id(c) for n in keep.values() for c in n._prev}
    order = {id(n): i for i, n in enumerate(created)}
    roots = sorted((n for n in keep.values() if id(n) not in consumed),
                   key=lambda n: order.get(id(n), -1))
    def kids_of(node):
        return inputs(node, closures.get(id(node)))

    t = Trace(roots, keep, layout(roots, kids_of), error=error, code=code)

    def src(line):
        return Source(filename, title, 1, code, (line,)) if code and line else None

    # ---- the steps, in the order things happened -----------------------
    # A parameter changes in place as training goes on (and ``.T`` is a view
    # of it), so while writing each step every node is given back the value it
    # had at that moment; the live values are restored at the end.
    lines = {id(e[1]): e[2] for e in events if e[0] == "create"}
    visible = {nid for nid in keep if nid not in lines}      # made before the script ran
    live = {nid: n.data for nid, n in keep.items()}
    state: Dict[int, np.ndarray] = {nid: n.data.copy() for nid, n in keep.items() if nid not in lines}
    grads: Dict[int, np.ndarray] = {}
    complete: set = set()
    last_loss = "L"                  # what the last .backward() differentiated

    def at_this_moment() -> None:
        for nid, value in state.items():
            keep[nid].data = value

    for e in events:
        if e[0] == "value":
            node, new, old, line = e[1:]
            if id(node) in keep:
                state[id(node)] = new
                if id(node) in visible:
                    n = name_of(node)
                    board = update_derivation(n, old, new, grads.get(id(node)), last_loss)
                    t.steps.append(Step("update", 1, T("UPDATE · line {line} — {n} ← {n} + Δ{n}", line=line, n=n),
                                        id(node), frozenset(visible), dict(grads), frozenset(complete),
                                        frozenset(), src(line), board, values=dict(state)))
            continue
        if e[0] == "grad":
            if id(e[1]) in keep:
                if np.any(e[2] != 0):
                    grads[id(e[1])] = e[2]
                else:
                    grads.pop(id(e[1]), None)
            continue
        if e[0] == "create":
            node, line = e[1], e[2]
            if id(node) not in keep or id(node) in visible:
                continue
            state[id(node)] = e[3]
            at_this_moment()
            visible.add(id(node))
            der = forward_derivation(node, closures.get(id(node)))
            t.forward_info[id(node)] = (src(line), der)
            what = T("input") if not node._prev else T("op '{op}'", op=node._op)
            t.steps.append(Step("forward", len(t.steps) + 1,
                                T("FORWARD · line {line} — compute {name} ({what})",
                                  line=line, name=name_of(node), what=what),
                                id(node), frozenset(visible), dict(grads), frozenset(complete),
                                frozenset((id(node), id(c)) for c in operands(node)),
                                src(line), der, values=dict(state)))
            continue

        root, line, topo, start, ops = e[1:]
        at_this_moment()
        rname = name_of(root)
        consumers = {id(n): set() for n in topo}
        for n in topo:
            for c in n._prev:
                consumers[id(c)].add(id(n))
        complete -= set(consumers)
        for v in topo:
            if np.any(start[id(v)] != 0):
                grads[id(v)] = start[id(v)]
            else:
                grads.pop(id(v), None)
        grads[id(root)] = np.ones_like(root.data) + start[id(root)]
        complete.add(id(root))
        last_loss = rname
        # How many paths lead into each node: one per use by an op (x * x: two).
        paths = {id(n): 0 for n in topo}
        for n in topo:
            for c in inputs(n, closures.get(id(n))):
                if getattr(c, "requires_grad", True):
                    paths[id(c)] += 1
        arrived = {id(root): (1, 1)}
        seed = partial(rname, rname)
        t.steps.append(Step("backward", 1, T("BACKWARD · line {line} — {r}.backward(): seed {seed} = 1", line=line, r=rname, seed=seed),
                            id(root), frozenset(visible), dict(grads), frozenset(complete), frozenset(),
                            src(line),
                            ((f"{seed} = ", Val(grads[id(root)], seed),
                              "      " + T("[the seed: {r} changes one-for-one with itself]", r=rname)),),
                            values=dict(state), arrived=dict(arrived)))
        for v, upstream, before, after in ops:
            fn = closures.get(id(v))
            vline = lines.get(id(v))
            t.backward_info[id(v)] = (src(vline), backward_derivation(v, upstream, before, after, fn, rname))
            for p in backward_paths(v, upstream, before, after, fn, rname):
                board = p.board
                if p.child is None:
                    title = T("BACKWARD · line {line} — through {v}: no gradient flows", line=vline, v=name_of(v))
                    path, active = None, frozenset()
                else:
                    c = id(p.child)
                    k = arrived.get(c, (0, paths[c]))[0] + 1
                    arrived[c] = (k, paths[c])
                    grads[c] = p.total
                    if k >= paths[c]:
                        complete.add(c)
                    name = name_of(p.child)
                    note = (T("path {k} of {n} into {name}: ", k=k, n=paths[c], name=name)
                            + (T("all paths arrived, {d} is complete", d=partial(rname, name))
                               if k >= paths[c] else T("{m} more to come, so +=, not =", m=paths[c] - k)))
                    result = T("result: ")
                    if k < paths[c] and isinstance(board[-1][0], str) and board[-1][0].startswith(result):
                        board = board[:-1] + ((T("so far: ") + board[-1][0][len(result):],) + board[-1][1:],)
                    board = board + ((f"[{note}]",),)
                    title = T("BACKWARD · line {line} — through {v} into {name}   (path {k} of {n})",
                              line=vline, v=name_of(v), name=name, k=k, n=paths[c])
                    path, active = (id(v), c, p.slot), frozenset({(id(v), c)})
                t.steps.append(Step("backward", len(t.steps) + 1, title, id(v), frozenset(visible),
                                    dict(grads), frozenset(complete), active, src(vline), board,
                                    values=dict(state), path=path, arrived=dict(arrived)))
    for nid, value in live.items():
        keep[nid].data = value
    # The end: the last line that ran, and what the script printed — so it is
    # clear the run is over even when the last tensor step is far up the file.
    if t.steps:
        last = t.steps[-1]
        printed = output.getvalue().splitlines() if output is not None else []
        if error:
            end_line = error_line or reached[0]
            title = (T("STOPPED · {error}", error=error) if error_line
                     else T("STOPPED · line {line} — {error}", line=end_line, error=error))
            board: Tuple[Equation, ...] = ((T("the script stopped: {error}", error=error),),)
        else:
            end_line = reached[0]
            title = T("END · line {line} — the script ran to the end", line=end_line)
            board = ((T("the script ran to the end"),),)
        board += (((T("it printed:"),),) + tuple(("    " + p,) for p in printed[-12:])
                  if printed else ((T("it printed nothing"),),))
        t.steps.append(dataclasses.replace(last, phase="end", index=1, title=title, active=frozenset(),
                                           path=None, source=src(end_line), board=board))

    # A training loop builds one graph per step: the debugger shows the graph
    # the current step is in (a node shared by several, like a weight, keeps
    # the graph already on screen).
    t.trees = [layout([r], kids_of) for r in roots]
    members = [{row.node for row in rows} for rows in t.trees]
    current = 0
    for k, s in enumerate(t.steps):
        found = [i for i, m in enumerate(members) if s.focus in m]
        if found and current not in found:
            current = next((i for i in found if i > current), found[0])
        t.steps[k] = dataclasses.replace(s, tree=current)
    return t


# ====================================================================== #
# The example scripts
# ====================================================================== #
def examples(lang: Optional[str] = None) -> Dict[str, Path]:
    """The example scripts of ``lang`` (``DLCB-pt/exemplos/``...), by name: the foundations
    (``01_neuron``, ...) first, then the recent papers (``p01_ternary_weights``, ...)."""
    folder = examples_dir(lang)
    return {p.stem: p for pattern in ("[0-9]*.py", "p[0-9]*.py") for p in sorted(folder.glob(pattern))}


def describe(path: Path) -> str:
    """First line of a script's docstring, for the menu."""
    doc = ast.get_docstring(ast.parse(Path(path).read_text(encoding="utf-8"))) or ""
    return doc.strip().splitlines()[0] if doc.strip() else Path(path).stem


def trace_source(code: str, path, lang: Optional[str] = None) -> Trace:
    """Run ``code`` as if it were the script at ``path``, and record it.

    The debugger calls this with the editor's text, so edits take effect
    without saving. A ``SyntaxError`` is raised before anything runs. The
    chalkboard is written in ``lang``; by default, the language of the folder
    the script is in (``DLCB-pt/...``), else the current one.
    """
    lang = lang or language_of(path)
    if lang:
        set_language(lang)
    path = os.path.abspath(path)
    compiled = compile(code, path, "exec")

    printed = io.StringIO()

    def run(namespace):
        namespace.update(__name__="__main__", __file__=path)
        with contextlib.redirect_stdout(printed):        # keep prints off the TUI
            exec(compiled, namespace)
    return record(run, path, code, printed)


def trace_file(path, lang: Optional[str] = None) -> Trace:
    """Run the script at ``path`` (as ``python path`` would) and record it."""
    return trace_source(Path(path).read_text(encoding="utf-8"), path, lang)


def trace_example(name: str, lang: str = "en") -> Trace:
    """Trace the example script ``name`` of ``lang`` (a key of :func:`examples`)."""
    return trace_file(examples(lang)[name], lang)
