"""The chain rule of every engine op, written out for the chalkboard.

An *equation* is a tuple of pieces — text, or a :class:`Val` (a value with a
name) — that ``learn/chalkboard.py`` lays out. This module only *writes* the
maths: the numbers it shows as the result of a backward step are always read
from the engine (see :func:`backward_derivation`).

Adding an op means adding one function to the registry::

    @rule("exp")
    def _(c):                    # c: a Ctx with the node, its grad and operands
        return [term(c.a, f"{c.up} · {c.n}",                       # ∂L/∂n · n
                     f"{c.local(c.a)} = exp({c.name(c.a)}) = {c.n}",  # why
                     (c.g, " · ", c.val(c.node)),                   # with numbers
                     c.grad * c.node.data)]                         # contribution

Each step is written as the chain rule ``∂L/∂a += ∂L/∂n · ∂n/∂a``, then the
op's local derivative, then the numbers. Each term is ``(operand, how, why,
numbers, contribution)``. The
contribution recomputed here is used only to split the engine's total when one
tensor fills two slots (``x * x``); it may be ``None``. An op with no rule gets
the generic ``grad(a) += grad(n) · ∂n/∂a`` — still with the engine's numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from dlcb import engine as cpu
from learn.chalkboard import math
from learn.nodes import closure_vars, fmt, name_of, operands, transposed


# ====================================================================== #
# Equations
# ====================================================================== #
@dataclass(frozen=True, eq=False)
class Val:
    """A value inside an equation; ``name`` says what it is (``x``, ``grad(z)``)."""

    value: np.ndarray
    name: str = ""


Equation = Tuple[object, ...]          # pieces: str or Val


def flat(eq: Equation) -> str:
    """An equation on one line, as the chalkboard writes it (``·``, superscripts)."""
    return math("".join(p if isinstance(p, str) else fmt(p.value) for p in eq))


def _num(p) -> str:
    return f"{p:g}"


# ====================================================================== #
# Forward: how a value was computed
# ====================================================================== #
INFIX = ("+", "*", "@")


def inputs(node: cpu.Tensor, fn: Optional[Callable] = None) -> List[cpu.Tensor]:
    """The operands in the order the op received them, once per slot (``x * x``
    gives ``[x, x]``); ``fn`` is the node's original ``_backward``."""
    if not node._prev:
        return []
    return _inputs(node, closure_vars(fn or node._backward))


def _inputs(node: cpu.Tensor, fv: Dict[str, object]) -> List[cpu.Tensor]:
    """The operands in the order the op received them."""
    if isinstance(fv.get("tensors"), (list, tuple)):                  # cat
        return list(fv["tensors"])
    found = [fv.get(k) for k in ("self", "other") if isinstance(fv.get(k), cpu.Tensor)]
    return found or operands(node)


def forward_derivation(node: cpu.Tensor, fn: Optional[Callable] = None) -> Tuple[Equation, ...]:
    """How ``node``'s value was computed; ``fn`` is its original ``_backward``."""
    n, out = name_of(node), Val(node.data, name_of(node))
    if not node._prev:
        return ((f"{n} is an input (a leaf of the graph)",), (f"{n} = ", out))
    fv = closure_vars(fn or node._backward)
    op, args = node._op, _inputs(node, fv)
    vals = [Val(a.data, name_of(a)) for a in args]
    if op in INFIX and len(args) == 2:
        a, b = args
        return ((f"{n} = {name_of(a)} {op} {name_of(b)} = ", vals[0], f" {op} ", vals[1], " = ", out),)
    if op.startswith("**") and args:
        return ((f"{n} = {name_of(args[0])}{op} = ", vals[0], f"{op} = ", out),)
    call = f"{op}({', '.join(name_of(a) for a in args)})"
    where = f" along axis {fv['axis']}" if op in ("cat", "softmax") and "axis" in fv else ""
    numbers: list = [f"{op}("]
    for i, v in enumerate(vals):
        numbers += ([", "] if i else []) + [v]
    head = f"{n} = {call}{where} = " if n != call else f"{n}{where} = "
    return ((head,) + tuple(numbers) + (") = ", out),)


# ====================================================================== #
# Backward: the registry of chain-rule formulas
# ====================================================================== #
_SIMPLE = re.compile(r"[\w.ᵀ]+")


def wrap(name: str) -> str:
    """``x`` stays ``x``; a compound name gets parentheses: ``(E**2)``."""
    return name if _SIMPLE.fullmatch(name) else f"({name})"


def partial(top: str, of: str) -> str:
    """``∂loss/∂x``, with parentheses where a name needs them: ``∂loss/∂(E**2)``."""
    return f"∂{wrap(top)}/∂{wrap(of)}"


@dataclass
class Ctx:
    """What a rule needs: the node, its upstream gradient, its operands, the loss."""

    node: cpu.Tensor
    grad: np.ndarray                  # upstream gradient ∂L/∂node
    fv: Dict[str, object]             # the closure's captured variables
    L: str = "L"                      # the name of what is differentiated (the loss)

    @property
    def n(self) -> str:
        return name_of(self.node)

    @property
    def up(self) -> str:
        """The upstream gradient, in symbols: ``∂loss/∂y``."""
        return partial(self.L, self.n)

    @property
    def g(self) -> Val:
        return Val(self.grad, self.up)

    @property
    def a(self):
        return self.fv.get("self")

    @property
    def b(self):
        return self.fv.get("other")

    name = staticmethod(name_of)

    def local(self, of) -> str:
        """The local derivative in symbols: ``∂y/∂z``."""
        return partial(self.n, name_of(of))

    @staticmethod
    def val(t: cpu.Tensor) -> Val:
        return Val(t.data, name_of(t))

    @staticmethod
    def val_t(t: cpu.Tensor) -> Val:
        return Val(np.swapaxes(t.data, -1, -2), transposed(name_of(t)))


# (operand, the chain rule in symbols, why — the op's local derivative,
#  the same with numbers, contribution recomputed or None)
Term = Tuple[Optional[cpu.Tensor], str, str, Tuple[object, ...], Optional[np.ndarray]]
RULES: Dict[str, Callable[[Ctx], List[Term]]] = {}


def rule(*ops: str):
    """Register the chain rule of ``ops`` (``"**"`` covers ``**2``, ``**0.5``...)."""
    def register(fn):
        for op in ops:
            RULES[op] = fn
        return fn
    return register


def term(child, how: str, why: str, numbers: Tuple[object, ...], contribution=None) -> Term:
    return (child, how, why, numbers, contribution)


def _generic(c: Ctx) -> List[Term]:
    return [term(t, f"{c.up} · {c.local(t)}", "", (c.g, f" · {c.local(t)}"))
            for t in _inputs(c.node, c.fv)]


@rule("+")
def _(c):
    return [term(t, c.up, f"{c.local(t)} = 1", (c.g,), c.grad) for t in (c.a, c.b)]


@rule("*")
def _(c):
    a, b = c.a, c.b
    return [term(a, f"{c.up} · {c.name(b)}", f"{c.local(a)} = {c.name(b)}", (c.g, " · ", c.val(b)), c.grad * b.data),
            term(b, f"{c.up} · {c.name(a)}", f"{c.local(b)} = {c.name(a)}", (c.g, " · ", c.val(a)), c.grad * a.data)]


@rule("@")
def _(c):
    a, b = c.a, c.b
    na, nb = c.name(a), c.name(b)
    return [term(a, f"{c.up} @ {transposed(nb)}",
                 f"{c.n} = {na} @ {nb}: {c.local(a)} is {nb}, applied on the right as @ {transposed(nb)}",
                 (c.g, " @ ", c.val_t(b)), c.grad @ np.swapaxes(b.data, -1, -2)),
            term(b, f"{transposed(na)} @ {c.up}",
                 f"{c.n} = {na} @ {nb}: {c.local(b)} is {na}, applied on the left as {transposed(na)} @",
                 (c.val_t(a), " @ ", c.g), np.swapaxes(a.data, -1, -2) @ c.grad)]


@rule("**")
def _(c):
    p, a = c.b, c.a
    na = wrap(c.name(a))
    power = "" if p - 1 == 1 else f"**{_num(p - 1)}"
    return [term(a, f"{c.up} · {_num(p)}·{na}{power}", f"{c.local(a)} = {_num(p)}·{na}{power}",
                 (c.g, f" · {_num(p)}·", c.val(a), power), c.grad * p * a.data ** (p - 1))]


@rule("tanh")
def _(c):
    return [term(c.a, f"{c.up} · (1 − {c.n}²)", f"{c.local(c.a)} = 1 − tanh({c.name(c.a)})² = 1 − {c.n}²",
                 (c.g, " · (1 − ", c.val(c.node), "²)"), c.grad * (1.0 - c.node.data ** 2))]


@rule("relu")
def _(c):
    a = c.a
    mask = Val((a.data > 0).astype(float), f"[{c.name(a)} > 0]")
    return [term(a, f"{c.up} · [{c.name(a)} > 0]", f"{c.local(a)} = 1 where {c.name(a)} > 0, else 0",
                 (c.g, " · ", mask), c.grad * (a.data > 0))]


@rule("gelu")
def _(c):
    return [term(c.a, f"{c.up} · gelu′({c.name(c.a)})", f"{c.local(c.a)} = gelu′({c.name(c.a)})",
                 (c.g, " · gelu′(", c.val(c.a), ")"))]


@rule("exp")
def _(c):
    return [term(c.a, f"{c.up} · {c.n}", f"{c.local(c.a)} = exp({c.name(c.a)}) = {c.n}",
                 (c.g, " · ", c.val(c.node)), c.grad * c.node.data)]


@rule("log")
def _(c):
    return [term(c.a, f"{c.up} / {c.name(c.a)}", f"{c.local(c.a)} = 1 / {c.name(c.a)}",
                 (c.g, " / ", c.val(c.a)), c.grad / c.a.data)]


@rule("sqrt")
def _(c):
    return [term(c.a, f"{c.up} / (2·{c.n})", f"{c.local(c.a)} = 1 / (2·√{c.name(c.a)}) = 1 / (2·{c.n})",
                 (c.g, " / (2·", c.val(c.node), ")"), c.grad / (2 * c.node.data))]


@rule("softmax")
def _(c):
    s, axis = c.node.data, c.fv.get("axis", -1)
    dot = (c.grad * s).sum(axis=axis, keepdims=True)
    return [term(c.a, f"{c.n} ⊙ ({c.up} − Σ {c.up} ⊙ {c.n})",
                 f"{c.local(c.a)} is softmax's Jacobian, diag({c.n}) − {c.n}{c.n}ᵀ, applied to {c.up}",
                 (c.val(c.node), " ⊙ (", c.g, " − ", Val(dot, f"Σ {c.up} ⊙ {c.n}"), ")"),
                 s * (c.grad - dot))]


@rule("sum")
def _(c):
    return [term(c.a, f"{c.up}, copied to every element", f"{c.local(c.a)}ᵢ = 1 for every element", (c.g,))]


@rule("mean")
def _(c):
    count = c.a.data.size // max(c.node.data.size, 1)
    return [term(c.a, f"{c.up} / {count}, copied to every element",
                 f"{c.n} = (1/{count}) Σᵢ {c.name(c.a)}ᵢ, so {c.local(c.a)}ᵢ = 1/{count}: "
                 f"each of the {count} terms counts 1/{count}", (c.g, f" / {count}"))]


@rule("transpose")
def _(c):
    return [term(c.a, f"({c.up})ᵀ", f"{c.n} = transpose({c.name(c.a)}): the gradient is transposed back",
                 ("transpose(", c.g, ")"),
                 np.swapaxes(c.grad, -1, -2) if c.grad.ndim >= 2 else c.grad)]


@rule("reshape")
def _(c):
    shape = "×".join(map(str, c.a.shape))
    return [term(c.a, f"{c.up}, reshaped back to {shape}", "reshape only moves values: each gets its own back",
                 ("reshape(", c.g, f", {shape})"), c.grad.reshape(c.a.shape))]


@rule("cat")
def _(c):
    parts, axis = _inputs(c.node, c.fv), c.fv.get("axis", 0)
    pieces = np.split(c.grad, np.cumsum([t.shape[axis] for t in parts])[:-1], axis=axis)
    return [term(t, f"piece {i + 1} of {c.up}, cut along axis {axis}",
                 f"{c.name(t)} is piece {i + 1} of {c.n}: it gets that piece of the gradient back",
                 (Val(p, f"piece {i + 1}"),), p)
            for i, (t, p) in enumerate(zip(parts, pieces))]


def edge_terms(node: cpu.Tensor, grad: np.ndarray, fn: Callable, L: str = "L") -> List[Term]:
    """The terms of ``node``'s chain rule; ``fn`` is its original ``_backward``."""
    op = node._op
    key = "**" if op.startswith("**") else op
    return RULES.get(key, _generic)(Ctx(node, grad, closure_vars(fn), L))


@dataclass(frozen=True)
class PathStep:
    """One ``+=``: the gradient one path brings into one operand."""

    child: Optional[cpu.Tensor]       # the operand that receives it (None: nothing flows)
    slot: int                         # which occurrence of it in the op (x * x: 0, then 1)
    board: Tuple[Equation, ...]       # chain rule, local derivative, numbers, running total
    total: Optional[np.ndarray]       # the operand's gradient after this ``+=``


def backward_paths(node: cpu.Tensor, grad: np.ndarray,
                   before: Dict[int, np.ndarray], after: Dict[int, np.ndarray],
                   fn: Optional[Callable] = None, L: str = "L") -> List[PathStep]:
    """The backward step of ``node``, one :class:`PathStep` per operand slot::

        ∂L/∂a += ∂L/∂n · ∂n/∂a          the chain rule, always
               = ∂L/∂n · (1 − n²)       the op's local derivative   [why]
               = numbers = contribution
        ∂L/∂a = 3 + 3 = 6               when it adds to what was already there

    The ``+=`` is the point: a tensor used along several paths gets one term
    per path, and its gradient is their sum. Contributions are read from the
    engine (``grad`` of the operand after ``node._backward()`` minus before);
    only when one tensor fills two slots (``x * x``) does the engine add both
    terms in one call — then the split comes from the rule, checked against
    the engine's total.
    """
    terms = [t for t in edge_terms(node, grad, fn or node._backward, L)
             if t[0] is None or getattr(t[0], "requires_grad", True)]   # constants get none
    seen: List[cpu.Tensor] = []
    for child, *_ in terms:
        if child is not None and all(child is not c for c in seen):
            seen.append(child)
    if not seen:
        names = ", ".join(name_of(c) for c in operands(node))
        return [PathStep(None, 0, ((f"no gradient flows: {names} "
                                    f"{'is a constant' if len(node._prev) == 1 else 'are constants'}",),), None)]
    delta = {id(c): after[id(c)] - before[id(c)] for c in seen}
    slots = {id(c): sum(t[0] is c for t in terms) for c in seen}
    n = name_of(node)

    running = {id(c): before[id(c)] for c in seen}
    used = {id(c): 0 for c in seen}
    splits: Dict[int, List[np.ndarray]] = {id(c): [] for c in seen}
    out: List[PathStep] = []
    for child, how, why, numbers, recomputed in terms:
        cid = id(child)
        k = used[cid]
        used[cid] += 1
        last = used[cid] == slots[cid]
        if slots[cid] == 1:
            contrib = delta[cid]
        elif recomputed is not None:
            contrib = recomputed
        else:                                      # no rule to split it: share it evenly
            contrib = delta[cid] / slots[cid]
        splits[cid].append(contrib)
        target = partial(L, name_of(child))
        pad = " " * (len(target) + 1)
        eqs: List[Equation] = [(f"{target} += {partial(L, n)} · {partial(n, name_of(child))}",)]
        if why:
            eqs.append((f"{pad}= {how}      [{why}]",))
        tail = (" = ", Val(contrib, f"Δ{target}"))
        if (len(numbers) == 1 and isinstance(numbers[0], Val)
                and np.shape(numbers[0].value) == np.shape(contrib) and np.allclose(numbers[0].value, contrib)):
            tail = ()                                 # "= 0.27 = 0.27" says nothing
        eqs.append((f"{pad}= ",) + tuple(numbers) + tail)

        total = after[cid] if last else running[cid] + contrib
        if last and slots[cid] > 1 and not np.allclose(sum(splits[cid]), delta[cid]):
            eqs.append(("⚠ the engine added ", Val(delta[cid]), f" to {target}, not ")
                       + _plus(splits[cid]))
        if np.any(running[cid] != 0):
            eqs.append((f"accumulated: {target} = ", Val(running[cid]), " + ", Val(contrib),
                        " = ", Val(total, target)))
        else:
            eqs.append((f"result: {target} = ", Val(total, target)))
        running[cid] = total
        out.append(PathStep(child, k, tuple(eqs), total))
    return out


def _plus(values) -> Tuple[object, ...]:
    out: list = []
    for i, p in enumerate(values):
        out += ([" + "] if i else []) + [Val(p)]
    return tuple(out)


def backward_derivation(node: cpu.Tensor, grad: np.ndarray,
                        before: Dict[int, np.ndarray], after: Dict[int, np.ndarray],
                        fn: Optional[Callable] = None, L: str = "L") -> Tuple[Equation, ...]:
    """Every path of ``node``'s backward step, one after the other."""
    return tuple(eq for p in backward_paths(node, grad, before, after, fn, L) for eq in p.board)
