"""Reading a node of the engine's graph: its name, kind, operands and value.

Small helpers shared by ``learn/rules.py`` (the formulas), ``learn/trace.py``
(the recording) and ``learn/debugger.py`` (the screen).
"""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np

from dlcb import engine as cpu


# ====================================================================== #
# Small helpers
# ====================================================================== #
def topological_order(root: cpu.Tensor) -> List[cpu.Tensor]:
    """Nodes of ``root``'s graph, every operand before its consumer.

    The same depth-first order ``Tensor.backward`` builds, so replaying it in
    reverse reproduces the engine's backward pass exactly.
    """
    topo: List[cpu.Tensor] = []
    visited: set = set()

    def build(v: cpu.Tensor) -> None:
        if v not in visited:
            visited.add(v)
            for child in operands(v):
                build(child)
            topo.append(v)

    build(root)
    return topo


def operands(node: cpu.Tensor) -> List[cpu.Tensor]:
    """A node's operands in a stable order (``_prev`` is an unordered set)."""
    return sorted(node._prev, key=lambda c: (name_of(c), id(c)))


def name_of(node: cpu.Tensor) -> str:
    """The node's ``label`` if it has one, else its op, else ``leaf``."""
    return getattr(node, "label", None) or node._op or "leaf"


def kind_of(node: cpu.Tensor) -> str:
    """``operation`` (it has operands), ``parameter`` (a leaf that wants a
    gradient) or ``constant`` (a leaf with ``requires_grad=False``)."""
    if node._prev:
        return "operation"
    return "parameter" if getattr(node, "requires_grad", True) else "constant"


def transposed(name: str) -> str:
    """``x`` -> ``xᵀ`` and ``xᵀ`` -> ``x``: a transpose cancels itself."""
    return name[:-1] if name.endswith("ᵀ") else name + "ᵀ"


def fmt(a: np.ndarray, digits: int = 4) -> str:
    """One-line rendering of a value: scalars bare, column vectors with ``ᵀ``."""
    a = np.asarray(a)
    num = lambda v: f"{float(v):.{digits}g}"
    if a.size == 1:
        return num(a.ravel()[0])
    if a.ndim == 1:
        return "[" + ", ".join(num(v) for v in a) + "]"
    if a.ndim == 2 and a.shape[1] == 1:
        return "[" + ", ".join(num(v) for v in a[:, 0]) + "]ᵀ"
    if a.ndim == 2:
        return "[" + "; ".join(", ".join(num(v) for v in row) for row in a) + "]"
    return f"<array {a.shape}>"


def closure_vars(fn: Callable) -> Dict[str, object]:
    """The free variables a closure captured (``self``, ``other``, ``out``, ...)."""
    cells = fn.__closure__ or ()
    return {name: cell.cell_contents for name, cell in zip(fn.__code__.co_freevars, cells)}
