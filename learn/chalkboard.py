"""Write equations on the chalkboard: values drawn as matrices, as in LaTeX.

An equation is a tuple of pieces — text, or a :class:`~learn.trace.Val` — laid
out side by side and centred vertically, so a matrix keeps its shape::

    z = wᵀ @ x = [ 0.1  0.4  -0.3 ] @ ⎡   1 ⎤ = 0.75
                                     ⎢ 0.5 ⎥
                                     ⎣-1.5 ⎦

Values up to 4 × 4 are written out in full; bigger ones only by their space,
``x ∈ ℝ⁵`` or ``W ∈ ℝ³ˣ⁵``. Plain text, no UI: the debugger colours it.
"""

from __future__ import annotations

import re
from typing import List

import numpy as np

MAX = 4                                     # largest rows/cols written out in full
_SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


# ``**2``, ``**-1.0`` or ``**(-1)`` — a ")" is taken only with its "(", so
# ``(e**2)`` keeps its closing parenthesis.
_POWER = re.compile(r"\*\*(?:\((-?\d+(?:\.\d+)?)\)|(-?\d+(?:\.\d+)?))")
_SUP_SIGNED = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def _superscript(m: re.Match) -> str:
    text = m.group(1) or m.group(2)
    p = float(text)
    return str(int(p)).translate(_SUP_SIGNED) if p.is_integer() else "^" + text


def math(text: str) -> str:
    """Python into maths: every product (``*`` and ``@``) is ``·``, every power
    a superscript — ``E**2`` → ``E²``, ``x**-1.0`` → ``x⁻¹``."""
    text = _POWER.sub(_superscript, text)
    return text.replace(" @ ", " · ").replace("@", "·").replace(" * ", " · ").replace("*", "·")


def space(shape) -> str:
    """``ℝ⁵`` for a vector (a column ``(5, 1)`` too), ``ℝ³ˣ⁵`` for a matrix."""
    dims = list(shape)
    if len(dims) == 2 and dims[1] == 1:
        dims = dims[:1]
    return "ℝ" + "ˣ".join(str(d).translate(_SUP) for d in dims)


def _num(v) -> str:
    return f"{float(v):.4g}"


def block(piece) -> List[str]:
    """One piece as lines of text, all of the same width."""
    if isinstance(piece, str):
        return [math(piece)]
    a = np.asarray(piece.value)
    if a.size == 1:
        return [_num(a.ravel()[0])]
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim > 2 or a.shape[0] > MAX or a.shape[1] > MAX:
        where = space(np.asarray(piece.value).shape)
        return [f"{math(piece.name)} ∈ {where}" if piece.name else where]
    cells = [[_num(v) for v in row] for row in a]
    widths = [max(len(row[j]) for row in cells) for j in range(a.shape[1])]
    body = ["  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in cells]
    if len(body) == 1:
        return [f"[ {body[0]} ]"]
    last = len(body) - 1
    return [("⎡" if i == 0 else "⎣" if i == last else "⎢") + f" {line} "
            + ("⎤" if i == 0 else "⎦" if i == last else "⎥") for i, line in enumerate(body)]


def render(eq) -> List[str]:
    """An equation as lines: its pieces side by side, centred on one another."""
    blocks = [block(p) for p in eq]
    height = max((len(b) for b in blocks), default=1)
    lines = [""] * height
    for b in blocks:
        width = max(len(line) for line in b)
        top = (height - len(b)) // 2
        for i in range(height):
            j = i - top
            lines[i] += (b[j] if 0 <= j < len(b) else "").ljust(width)
    return [line.rstrip() for line in lines]
