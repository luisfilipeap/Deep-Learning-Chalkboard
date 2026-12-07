"""dlcb.engine — the whole autograd engine, on one board.

    ┌────────────────────────────────────────────────────────────────┐
    │   Tensor  =  a value (np.ndarray)                              │
    │           +  how it was made   (_prev, _op)                    │
    │           +  how to send the gradient back   (_backward)       │
    └────────────────────────────────────────────────────────────────┘

Forward builds the graph, one node per op. Backward walks it in reverse:

         forward  ──────────────────────────────────────────▶
      w ──┐
          ├──[ @ ]──▶ z ──[ sum ]──▶ out
      x ──┘
         ◀──────────────────────────────────────────  backward
      w.grad, x.grad  ◀──  z.grad = ∂out/∂z  ◀──  out.grad = 1

micrograd [1] did this for single numbers; dlcb does it for whole arrays:

      micrograd: one node per NUMBER           dlcb: one node per ARRAY

      a 2×2 @ 2×2 matmul =                     a 2×2 @ 2×2 matmul =
      ○ ○ ○ ○ ○ ○ ○ ○   8 multiplies           ┌───────┐
       ╲│ ╱ ╲│ ╱ ...    4 additions            │ [ @ ] │  1 node
        ○     ○        12 scalar nodes         └───────┘  NumPy runs the loops

* Same machinery as micrograd: build the graph, sort it topologically, call
  every node's ``_backward`` in reverse.
* What changes: a node holds an ``np.ndarray``, and the arithmetic runs in
  NumPy's compiled code, not in Python loops.
* That is how real frameworks are built: nodes are tensor ops, not scalars.

Map of this file
----------------

      default_dtype ............. precision of new tensors
      reset_flops / flop_count .. how much arithmetic a run really does
      set_seed .................. one seed for the whole project
      _expand_reduced ........... gradients of sum / mean / var / max
      no_grad ................... a forward pass without a graph
      Tensor .................... the node: every op and its backward rule
      zeros / ones / randn / cat  constructors and joining

References
----------
[1] https://github.com/karpathy/micrograd
"""


from __future__ import annotations

from typing import Callable, Iterable, Optional, Tuple, Union

import numpy as np

ArrayLike = Union["Tensor", np.ndarray, float, int]
Axis = Optional[Union[int, Tuple[int, ...]]]

# ═══════════════════════════════════════════════════════════════════════════ #
#  PRECISION                                                                  #
# ═══════════════════════════════════════════════════════════════════════════ #
#
#   default_dtype  →  the element type of every new tensor that is not
#                     already a float array
#
#       float64  ████████████████  ~16 digits   gradient checks pass (default)
#       float32  ████████           ~7 digits   half the memory, faster
#       float16  ████               ~3 digits   overflows past 65 504
#
#   * Why float64 by default: a finite-difference gradient check divides a
#     tiny difference by a tiny step. In low precision the round-off alone
#     makes a correct backward rule look wrong.
#   * Clarity and reliability first, speed second: this is a teaching engine.
#   * Change it for the whole library:
#
#         import dlcb.engine as engine
#         engine.default_dtype = np.float32
#
#   * Exotic types (float8, …) can work too, with a dtype object from a
#     package such as ``ml_dtypes``.

default_dtype: np.dtype = np.float64


# ═══════════════════════════════════════════════════════════════════════════ #
#  FLOP COUNTER: how much arithmetic did that really cost?                    #
# ═══════════════════════════════════════════════════════════════════════════ #
#
#       reset_flops()  ──▶  … a training step …  ──▶  flop_count()
#
#   One global tally (reported by exercises/q01_binary_classification.ipynb).
#   Counted in two places:
#
#       forward   →  Tensor.__init__   every op, from its label and output size
#       backward  →  __matmul__ only   the cost that dominates the backward pass
#
#   The conventions:
#
#               k                  n                  n
#             ┌───┐             ┌─────┐            ┌─────┐
#           m │ A │    @      k │  B  │    =     m │  C  │
#             └───┘             └─────┘            └─────┘
#
#       each of the m·n entries of C = k multiplies + k adds
#       ⇒  A @ B costs  2·m·n·k  FLOPs            (exact)
#
#       elementwise  (+, *, exp, …)      1 FLOP per output element
#       reshape / transpose / cat / [ ]  0 FLOPs: the data only moves
#
#   ⇒ exact where it matters (the matmuls), approximate for the cheap ops.

_flop_count: int = 0


def reset_flops() -> None:
    """Zero the global FLOP counter."""
    global _flop_count
    _flop_count = 0


def flop_count() -> int:
    """The FLOPs counted since the last ``reset_flops()``."""
    return _flop_count


def _add_flops(n: int) -> None:
    global _flop_count
    _flop_count += int(n)


# Ops that only move or compare data: nothing to tally.
_ZERO_FLOP_OPS = frozenset({"reshape", "transpose", "getitem", "cat", "max"})


def _forward_flops(op: str, out_data: np.ndarray, children) -> int:
    """FLOPs of one forward op, from its label, its output and its (ordered) operands."""
    if not op:
        return 0                                   # a leaf: nothing was computed
    n = out_data.size
    if op == "@":                                  # 2 · out_elements · shared dim k
        return 2 * n * children[0].data.shape[-1]
    if op in _ZERO_FLOP_OPS:
        return 0
    if op in ("sum", "mean", "var"):               # one add per INPUT element
        return children[0].data.size if children else n
    if op == "softmax":                            # exp + sum + divide, roughly
        return 3 * n
    if op == "gelu":                               # several mul/add + a tanh each
        return 8 * n
    return n                                       # elementwise: +, *, **k, exp, log, …


def set_seed(seed: int) -> None:
    """One seed for the whole project.

    Every random draw in dlcb goes through NumPy's *global* generator:

        set_seed(0) ──▶ np.random ──┬──▶ parameter initialisation (randn)
                                    ├──▶ dataset shuffling
                                    ├──▶ token masking
                                    ├──▶ dropout
                                    └──▶ negative sampling

    so one call makes the whole experiment repeat exactly.

    Why it matters
    --------------
    * Your score moved. Was it your new idea, or just another random draw?
      In regular deep learning frameworks that is hard to tell [2, 3].
    * On GPUs, thousands of cores add numbers in whatever order they finish,
      and floating-point addition is not associative [2, 4]:

          (1e16 + -1e16) + 1  =  1
           1e16 + (-1e16 + 1) =  0        ← the 1 is lost in rounding

      so the same seed can still give slightly different runs.
    * Here: one CPU, one NumPy generator, one order of operations
      ⇒ same seed, same numbers. Comparisons between model variants are
      controlled, which is what early prototyping needs.

    How to use it
    -------------
    Once, at the very start, before any tensor or data is made::

        import dlcb
        dlcb.set_seed(0)        # same seed -> identical run every time
        x = dlcb.randn(3, 4)    # reproducible

    * Another seed: a different run, just as repeatable.
    * No call at all: a fresh random run.
    * The sequence repeats only if the random calls happen in the same order.

    Parameters
    ----------
    seed : int
        Seed of NumPy's pseudo-random number generator.

    Returns
    -------
    None
        NumPy's global random state is set in place.

    References
    ----------
    [2] H. V. Pham, S. Qian, J. Wang, T. Lutellier, J. Rosenthal, L. Tan,
        Y. Yu, and N. Nagappan, "Problems and Opportunities in Training Deep
        Learning Software Systems: An Analysis of Variance," Proceedings of
        the 35th IEEE/ACM International Conference on Automated Software
        Engineering, pp. 771–783, 2020.
    [3] B. Chen, M. Wen, Y. Shi, D. Lin, G. K. Rajbahadur, and Z. M. Jiang,
        "Towards Training Reproducible Deep Learning Models,"
        Proceedings of the 44th International Conference on Software Engineering,
        2022.
    [4] D. Goldberg, "What Every Computer Scientist Should Know About
        Floating-Point Arithmetic," ACM Computing Surveys 23(1), pp. 5–48, 1991.
    """
    np.random.seed(seed)


def _expand_reduced(grad: np.ndarray, axis: Axis, keepdims: bool, target_shape: Tuple[int, ...]) -> np.ndarray:
    """Send a reduction's gradient back to the shape it came from.

    A reduction (sum, mean, var, max) makes an array SMALLER. Its gradient
    arrives with the small shape and must leave with the big one.

    Full reduction: ``out = z.sum()``
    ---------------------------------

        forward: shrink                       backward: expand

          z (2×3)                               ∂out/∂z (2×3)
        ┌─────────────┐                       ┌─────────────┐
        │ z00 z01 z02 │ ──sum──▶ out    g ──▶ │  g   g   g  │
        │ z10 z11 z12 │                       │  g   g   g  │
        └─────────────┘                       └─────────────┘

    * out = z00 + z01 + … + z12, so ∂out/∂z_ij = 1 for every entry.
    * Each entry receives the upstream gradient g unchanged (g = 1 when
      ``out.backward()`` starts here).
    * The copy is NumPy broadcasting [5]: ``np.broadcast_to(g, (2, 3))``.

    Partial reduction: ``out = z.sum(axis=1)``
    ------------------------------------------

        grad (2,)  ──expand_dims──▶  (2, 1)  ──broadcast_to──▶  (2, 3)

         [g0]                        [g0]                       [g0 g0 g0]
         [g1]                        [g1]                       [g1 g1 g1]

    * Step 1 puts the reduced axis back, as size 1: now it lines up with z.
    * Step 2 stretches it: each row of z gets its own row's gradient.

    The ``keepdims`` switch
    -----------------------

        z.sum(axis=1)                 → (2,)    step 1 needed
        z.sum(axis=1, keepdims=True)  → (2, 1)  already aligned: skip step 1
        z.sum()                       → ()      a scalar broadcasts anywhere

    * Rule: re-insert the axes  ⇔  ``axis is not None and not keepdims``.

    Parameters
    ----------
    grad : np.ndarray
        Upstream gradient, with the reduction's (smaller) output shape.
    axis : int, tuple of int, or None
        The axes that were reduced; ``None`` means all of them.
    keepdims : bool
        Whether the reduction kept them as size-1 axes.
    target_shape : tuple of int
        The reduction's input shape: where the gradient must go back to.

    Returns
    -------
    np.ndarray
        ``grad`` re-aligned (if needed) and broadcast to ``target_shape``.

    References
    ----------
    [5] NumPy Developers, "Broadcasting," NumPy User Guide:
    https://numpy.org/devdocs/user/basics.broadcasting.html
    """
    if axis is not None and not keepdims:
        # step 1: the dropped axes come back as size 1   (2,) -> (2, 1)
        grad = np.expand_dims(grad, axis)
    # step 2: stretch the size-1 axes to the input shape (2, 1) -> (2, 3)
    return np.broadcast_to(grad, target_shape)


def _no_backward() -> None:
    """The ``_backward`` of a leaf, and of every node once its graph is freed."""


# ═══════════════════════════════════════════════════════════════════════════ #
#  NO_GRAD: a forward pass that will never be differentiated                  #
# ═══════════════════════════════════════════════════════════════════════════ #
# True: every op records its node in the graph. no_grad switches it off for
# evaluation and prediction.
_grad_enabled: bool = True


class no_grad:
    """Run ops without building a graph, as ``torch.no_grad``.

        recorded node                       inside  with no_grad():

          out ──▶ out._backward               out   a plain constant
           ▲            │                           · no parents
           └────────────┘                           · no _backward
         a reference cycle                          · freed as soon as
         ⇒ only the cyclic GC frees it,               nothing points to it
           and it runs late

    * ``backward()`` breaks those cycles (see ``Tensor.backward``).
    * A forward with NO backward (accuracy, prediction) would leave every
      cycle for the garbage collector, and a CNN's activations pile up by
      gigabytes.
    * So wrap every evaluation::

          with no_grad():
              logits = model(cpu.Tensor(images))

    * FLOPs are still counted: the arithmetic is the same.
    """

    def __enter__(self) -> "no_grad":
        global _grad_enabled
        self._previous = _grad_enabled
        _grad_enabled = False
        return self

    def __exit__(self, *exc) -> None:
        global _grad_enabled
        _grad_enabled = self._previous


def is_grad_enabled() -> bool:
    """``False`` inside a ``no_grad`` block."""
    return _grad_enabled


class Tensor:
    """A node of the computational graph: an array that remembers where it came from.

    A gentle introduction to computational graphs, by Andrew Ng:
    https://youtu.be/hCP1vGoCdYU?si=DvIRDH0MucRckYcU

    One example, start to finish:  ``out = (w.T @ x).sum()``
    --------------------------------------------------------

        w (2×2)   x (2×3)
            ╲       ╱
           [  wᵀ @ x  ]   z (2×3)      @ is the MATRIX product, not *:
                │                      (m×k) @ (k×n) → (m×n)
             [ sum ]
                │
               out  (a scalar)

    The engine draws it the way the ``learn`` debugger does, output on top:

        ● out          (sum → scalar)
        └─ ● z          (@ → shape (2, 3))
           ├─ ● w
           └─ ● x

    Backward, one node at a time, from the top:

        1.  out.grad = 1                       ∂out/∂out = 1
        2.  sum:  z.grad = 1 everywhere        (_expand_reduced)
        3.  @:    x.grad += w @ z.grad         ∂out/∂x
                  w.grad += x @ z.gradᵀ        ∂out/∂w

    * Step 3 is the chain rule:  ∂out/∂x = (∂out/∂z)·(∂z/∂x), and ∂z/∂x is w.
    * The order of the factors is the one that makes the shapes fit.
    * Each op keeps its own rule: ``Tensor.__matmul__``, ``Tensor.sum``, …

    Why ``+=`` and never ``=``: one tensor, many paths
    -------------------------------------------------

        out = x**2 + 3*x

        ● out          (+)
        ├─ ● x²         (**2)
        │  └─ ● x
        └─ ● 3·x        (*)
           └─ ● x       ↑ the same x

        path 1:  x.grad += 2x        ┐
        path 2:  x.grad += 3         ┘  x.grad = 2x + 3  ✓

    * With ``=``, the second path would erase the first.
    * The sum rule of calculus: add the contributions of every path.

    What a Tensor holds
    -------------------

        Tensor
        ├─ data           np.ndarray   the value            z.data = w.dataᵀ @ x.data
        ├─ grad           np.ndarray   ∂out/∂(this)         same shape and dtype as data;
        │                                                   starts at 0, accumulates
        ├─ requires_grad  bool         False → a constant in the backward pass
        ├─ _prev          set          the parents          z._prev = {w, x}; empty for a leaf
        ├─ _op            str          "+", "*", "@", "sum" … for the debugger's drawings
        └─ _backward      closure      the op's local rule: takes self.grad (= ∂out/∂self),
                                       multiplies by the local derivatives, and adds the
                                       result into the parents' grads

    Inside ``z._backward``, ``self`` is z, so ``self.grad`` is ∂out/∂z: the
    gradient that arrived from above. The closure only adds the local part.
    """

    def __init__(
        self,
        data: ArrayLike,
        _children: Iterable["Tensor"] = (),
        _op: str = "",
        requires_grad: bool = True,
        dtype: Optional[np.dtype] = None,
    ) -> None:
        # A Tensor passed in: keep its numbers, never a Tensor inside a Tensor.
        if isinstance(data, Tensor):
            data = data.data

        # The element type, in order of priority:
        #
        #   explicit dtype=…            → always wins
        #   already a float array       → kept as is: the leaves' precision
        #                                 flows through every op unchanged
        #   anything else (lists,       → default_dtype (float64 unless changed)
        #   Python numbers, int arrays)
        if dtype is not None:
            self.data: np.ndarray = np.asarray(data, dtype=dtype)
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.floating):
            self.data = data
        else:
            self.data = np.asarray(data, dtype=default_dtype)

        # The gradient mirrors data: same shape, same dtype, starts at zero.
        self.grad: np.ndarray = np.zeros_like(self.data)
        self.requires_grad: bool = requires_grad
        self._backward: Callable[[], None] = lambda: None
        # The EDGES of the graph are recorded here:
        #
        #     out = a + b   →   Tensor(…, _children=(a, b))   →   out._prev = {a, b}
        #
        #           a ──┐
        #               ├──▶ out          a leaf passes nothing: _prev is empty,
        #           b ──┘                 and that is where backward stops
        #
        # Every op passes its operands, so the graph grows as the forward runs.
        self._prev: set = set(_children)
        self._op: str = _op

        # Count this op's forward FLOPs (0 for leaves and data movement).
        # ``_children`` is still ordered here: the matmul cost needs its first operand.
        _add_flops(_forward_flops(_op, self.data, tuple(_children)))

        # Under no_grad an op's result is a constant: no edges, no gradient.
        if self._prev and not _grad_enabled:
            self._prev = set()
            self.requires_grad = False

    # ══════════════════════════════════════════════════════════════════ #
    #  Internal helpers                                                   #
    # ══════════════════════════════════════════════════════════════════ #
    def _set_backward(self, fn: Callable[[], None]) -> None:
        """Attach an op's backward rule, unless the node records no graph.

        * Under ``no_grad`` the node has no parents: the closure would have
          nothing to do and would only create the ``out → _backward → out``
          cycle.
        """
        if self._prev:
            self._backward = fn

    @staticmethod
    def _as_tensor(x: ArrayLike) -> "Tensor":
        """A raw number or array becomes a constant tensor; a Tensor passes through."""
        return x if isinstance(x, Tensor) else Tensor(x, requires_grad=False)

    # ══════════════════════════════════════════════════════════════════ #
    #  Shape at a glance                                                  #
    # ══════════════════════════════════════════════════════════════════ #
    @property
    def shape(self) -> Tuple[int, ...]:
        """Shape of the array."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Number of axes."""
        return self.data.ndim

    @property
    def T(self) -> "Tensor":
        """Swap the last two axes: the matrix transpose, also on a batch of matrices.

            (b, m, n)  ──.T──▶  (b, n, m)        a 1-D tensor is returned as is
        """
        if self.data.ndim < 2:
            return self
        axes = list(range(self.data.ndim))
        axes[-1], axes[-2] = axes[-2], axes[-1]
        return self.transpose(*axes)

    # ══════════════════════════════════════════════════════════════════ #
    #  Elementwise binary ops                                             #
    #                                                                     #
    #  Every op below has the same three parts:                           #
    #                                                                     #
    #    1. out = Tensor(value, _children=(operands), _op=label)          #
    #    2. def _backward(): parent.grad += local derivative · out.grad   #
    #    3. out._set_backward(_backward)                                  #
    # ══════════════════════════════════════════════════════════════════ #
    def __add__(self, other: ArrayLike) -> "Tensor":
        """``a + b``, elementwise, with broadcasting.

            a ──┐                    ∂out/∂a = 1       a.grad += out.grad
                ├──[ + ]──▶ out
            b ──┘                    ∂out/∂b = 1       b.grad += out.grad

        * Addition copies the gradient to both sides, unchanged: a "distributor".
        * If ``b`` was broadcast (a bias row added to every example),
          ``_unbroadcast`` sums its copies back.
        """
        other = self._as_tensor(other)
        out = Tensor(
            data=self.data + other.data,
            # The operands this op consumed: stored as out._prev, this IS the
            # graph edge "out was made from self and other".
            _children=(self, other),
            _op="+",
            requires_grad=self.requires_grad or other.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += self._unbroadcast(out.grad, self.shape)
            if other.requires_grad:
                other.grad += self._unbroadcast(out.grad, other.shape)

        out._set_backward(_backward)
        return out

    def __mul__(self, other: ArrayLike) -> "Tensor":
        """``a * b``, elementwise, with broadcasting.

            a ──┐                    ∂out/∂a = b       a.grad += b · out.grad
                ├──[ * ]──▶ out
            b ──┘                    ∂out/∂b = a       b.grad += a · out.grad

        * Multiplication SWAPS: each side's gradient is scaled by the other side.
        * A big ``a`` makes ``b`` matter more, and vice versa.
        """
        other = self._as_tensor(other)
        out = Tensor(
            data=self.data * other.data,
            _children=(self, other),
            _op="*",
            requires_grad=self.requires_grad or other.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += self._unbroadcast(other.data * out.grad, self.shape)
            if other.requires_grad:
                other.grad += self._unbroadcast(self.data * out.grad, other.shape)

        out._set_backward(_backward)
        return out

    def __pow__(self, other: Union[int, float]) -> "Tensor":
        """``a ** n``, elementwise, for a constant exponent n.

            a ──[ **n ]──▶ out        ∂out/∂a = n · a^(n−1)

        * n = 2 → 2a ;  n = −1 → −1/a²  (that is how ``a / b`` gets its rule).
        * The exponent is a plain number: it receives no gradient.
        """
        assert isinstance(other, (int, float)), "exponent must be a scalar constant"
        out = Tensor(
            data=self.data ** other,
            _children=(self,),
            _op=f"**{other}",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (other * self.data ** (other - 1)) * out.grad

        out._set_backward(_backward)
        return out

    def __matmul__(self, other: "Tensor") -> "Tensor":
        """``A @ B``: the matrix product, also on batches of matrices.

                 k             n               n
               ┌───┐        ┌─────┐         ┌─────┐
             m │ A │  @   k │  B  │  =    m │  C  │      C_ij = Σ_k A_ik B_kj
               └───┘        └─────┘         └─────┘

        Backward: only one product of each pair has the right shape.

            ∂L/∂A  =  ∂L/∂C @ Bᵀ        (m×n) @ (n×k)  →  (m×k)   ✓ shape of A
            ∂L/∂B  =  Aᵀ @ ∂L/∂C        (k×m) @ (m×n)  →  (k×n)   ✓ shape of B

        * No need to memorise them: write the shapes, the product falls out.
        * ``np.swapaxes(…, -1, -2)`` is the transpose of the last two axes,
          so a batch ``(b, m, k)`` works the same way.
        * A batch axis that was broadcast is summed back by ``_unbroadcast``.
        * Each backward product costs as much as the forward one: it is
          added to the FLOP counter here.
        """
        other = self._as_tensor(other)
        out = Tensor(
            data=self.data @ other.data,
            _children=(self, other),
            _op="@",
            requires_grad=self.requires_grad or other.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                grad = out.grad @ np.swapaxes(other.data, -1, -2)   # dA = grad @ Bᵀ
                _add_flops(2 * self.data.size * out.grad.shape[-1])
                self.grad += self._unbroadcast(grad, self.shape)
            if other.requires_grad:
                grad = np.swapaxes(self.data, -1, -2) @ out.grad    # dB = Aᵀ @ grad
                _add_flops(2 * other.data.size * self.data.shape[-2])
                other.grad += self._unbroadcast(grad, other.shape)

        out._set_backward(_backward)
        return out

    # ══════════════════════════════════════════════════════════════════ #
    #  Unary ops and activations                                          #
    #                                                                     #
    #     x ──[ f ]──▶ y          x.grad += f'(x) · y.grad                #
    #                                                                     #
    #  Trick used below: when f' can be written with y = f(x),            #
    #  reuse y (already computed) instead of recomputing f.               #
    # ══════════════════════════════════════════════════════════════════ #
    def exp(self) -> "Tensor":
        """``eˣ``, elementwise.

            y = eˣ        y' = eˣ = y        ← the derivative IS the output
        """
        out = Tensor(
            data=np.exp(self.data),
            _children=(self,),
            _op="exp",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.data * out.grad

        out._set_backward(_backward)
        return out

    def log(self) -> "Tensor":
        """``ln x``, elementwise.

            y = ln x      y' = 1/x        ← steep near 0: tiny x, huge gradient
        """
        out = Tensor(
            data=np.log(self.data),
            _children=(self,),
            _op="log",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (1.0 / self.data) * out.grad

        out._set_backward(_backward)
        return out

    def sqrt(self) -> "Tensor":
        """``√x``, elementwise.

            y = √x        y' = 1/(2√x) = 0.5 / y
        """
        out = Tensor(
            data=np.sqrt(self.data),
            _children=(self,),
            _op="sqrt",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (0.5 / out.data) * out.grad

        out._set_backward(_backward)
        return out

    def tanh(self) -> "Tensor":
        """``tanh x``, elementwise.

              y                               y'
            1 ┤        ╭────────            1 ┤    ╭╮
              │       ╱                       │   ╱  ╲
            0 ┼──────╳──────── x              │  ╱    ╲
              │     ╱                         │ ╱      ╲
           −1 ┤────╯                        0 ┼──────────── x

            y' = 1 − y²

        * Near 0: slope 1, the gradient passes.
        * Far out (|y| → 1): slope → 0, the gradient fades ("saturation").
        """
        out = Tensor(
            data=np.tanh(self.data),
            _children=(self,),
            _op="tanh",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (1.0 - out.data ** 2) * out.grad

        out._set_backward(_backward)
        return out

    def relu(self) -> "Tensor":
        """``max(0, x)``, elementwise.

              y                               y'
              │      ╱                      1 ┤      ───────
              │     ╱                         │
              │    ╱                          │
            0 ┼───╯────── x                 0 ┼─────╯        x

        * x > 0: the gradient passes unchanged.
        * x ≤ 0: the gradient is blocked (×0).
        """
        out = Tensor(
            data=np.maximum(0.0, self.data),
            _children=(self,),
            _op="relu",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += (self.data > 0.0) * out.grad

        out._set_backward(_backward)
        return out

    def gelu(self) -> "Tensor":
        """GELU [6], in the tanh approximation BERT uses.

            gelu(x) = ½ x (1 + tanh(u)),     u = √(2/π) · (x + 0.044715 x³)

              y
              │       ╱                ≈ relu, but smooth at 0:
              │      ╱                 a small negative dip
            0 ┼───╮_╱──── x            instead of a corner
              │

        Backward, product rule + chain rule:

            gelu'(x) = ½ (1 + t)  +  ½ x (1 − t²) · u'(x)
                       └────┬───┘    └─────────┬────────┘
                       x's own factor   through tanh(u)

            with  t = tanh(u)  and  u'(x) = √(2/π) · (1 + 3 · 0.044715 x²)

        References
        ----------
        [6] D. Hendrycks and K. Gimpel, "Gaussian Error Linear Units (GELUs),"
            arXiv:1606.08415, 2016.
        """
        c = np.sqrt(2.0 / np.pi)
        x = self.data
        inner = c * (x + 0.044715 * x ** 3)
        t = np.tanh(inner)
        out = Tensor(
            data=0.5 * x * (1.0 + t),
            _children=(self,),
            _op="gelu",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                dinner = c * (1.0 + 3.0 * 0.044715 * x ** 2)               # u'(x)
                dgelu = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * dinner
                self.grad += dgelu * out.grad

        out._set_backward(_backward)
        return out

    # ══════════════════════════════════════════════════════════════════ #
    #  Shape ops: the numbers move, none changes                          #
    #  ⇒ backward just moves the gradient back to where each number was   #
    # ══════════════════════════════════════════════════════════════════ #
    def reshape(self, *shape: int) -> "Tensor":
        """The same numbers, in a new shape.

            (2, 3)                     (3, 2)
            [a b c]   ──reshape──▶     [a b]
            [d e f]                    [c d]
                                       [e f]
            backward: reshape the gradient back to (2, 3)
        """
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out = Tensor(
            data=self.data.reshape(shape),
            _children=(self,),
            _op="reshape",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += out.grad.reshape(self.data.shape)

        out._set_backward(_backward)
        return out

    def transpose(self, *axes: int) -> "Tensor":
        """Reorder the axes.

            axes = (2, 0, 1):   input (A, B, C)  ──▶  output (C, A, B)
                                     0  1  2

            backward: undo it with the INVERSE permutation, argsort(axes)

                argsort((2, 0, 1)) = (1, 2, 0):   (C, A, B) ──▶ (A, B, C)  ✓

        * No axes given: reverse them all, as ``np.transpose``.
        """
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        if len(axes) == 0:
            axes = tuple(reversed(range(self.data.ndim)))
        out = Tensor(
            data=self.data.transpose(axes),
            _children=(self,),
            _op="transpose",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                inv = tuple(np.argsort(axes))
                self.grad += out.grad.transpose(inv)

        out._set_backward(_backward)
        return out

    # ══════════════════════════════════════════════════════════════════ #
    #  Reductions: many numbers → one                                     #
    #  ⇒ backward: one gradient → back to the many (_expand_reduced)      #
    # ══════════════════════════════════════════════════════════════════ #
    def sum(self, axis: Axis = None, keepdims: bool = False) -> "Tensor":
        """Sum over ``axis`` (all axes if ``None``).

            x1 ──┐
            x2 ──┼──[ Σ ]──▶ out       ∂out/∂xi = 1   ⇒   every xi gets out.grad
            x3 ──┘
        """
        out = Tensor(
            data=self.data.sum(axis=axis, keepdims=keepdims),
            _children=(self,),
            _op="sum",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                self.grad += _expand_reduced(out.grad, axis, keepdims, self.shape)

        out._set_backward(_backward)
        return out

    def mean(self, axis: Axis = None, keepdims: bool = False) -> "Tensor":
        """Average over ``axis``.

            out = (x1 + … + xn) / n        ∂out/∂xi = 1/n

        * Like ``sum``, with each share divided by n, the number of entries
          averaged into one output.
        """
        out = Tensor(
            data=self.data.mean(axis=axis, keepdims=keepdims),
            _children=(self,),
            _op="mean",
            requires_grad=self.requires_grad,
        )
        # n: how many input entries were averaged into each output entry.
        n = self.data.size / out.data.size

        def _backward() -> None:
            if self.requires_grad:
                g = _expand_reduced(out.grad, axis, keepdims, self.shape)
                self.grad += g / n

        out._set_backward(_backward)
        return out

    def var(self, axis: Axis = None, keepdims: bool = False) -> "Tensor":
        """Variance over ``axis``, population form (ddof = 0); LayerNorm uses it.

            var = (1/n) Σ (xi − μ)²         ∂var/∂xi = (2/n) (xi − μ)

        * The μ terms cancel in the derivative: Σ (xi − μ) = 0.
        * Entries far from the mean pull hardest.
        """
        out = Tensor(
            data=self.data.var(axis=axis, keepdims=keepdims),
            _children=(self,),
            _op="var",
            requires_grad=self.requires_grad,
        )
        mu = self.data.mean(axis=axis, keepdims=True)
        n = self.data.size / out.data.size

        def _backward() -> None:
            if self.requires_grad:
                g = _expand_reduced(out.grad, axis, keepdims, self.shape)
                self.grad += (2.0 / n) * (self.data - mu) * g

        out._set_backward(_backward)
        return out

    def max(self, axis: Axis = None, keepdims: bool = False) -> "Tensor":
        """Maximum over ``axis`` (softmax uses it to stay stable).

            x = [ 1   5   3   5 ]      max = 5
            mask[ 0   1   0   1 ] / 2   ← a tie: the gradient is shared
            grad[ 0  g/2  0  g/2 ]

        * Only the winner moved the output, so only the winner gets gradient.
        * Ties split it evenly.
        """
        out = Tensor(
            data=self.data.max(axis=axis, keepdims=keepdims),
            _children=(self,),
            _op="max",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                md = self.data.max(axis=axis, keepdims=True)
                mask = (self.data == md).astype(self.data.dtype)
                mask /= mask.sum(axis=axis, keepdims=True)        # ties share
                g = _expand_reduced(out.grad, axis, keepdims, self.shape)
                self.grad += mask * g

        out._set_backward(_backward)
        return out

    # ══════════════════════════════════════════════════════════════════ #
    #  Composite ops: one node for a whole formula                        #
    # ══════════════════════════════════════════════════════════════════ #
    def softmax(self, axis: int = -1) -> "Tensor":
        """Scores → probabilities, along ``axis``.

            s_i = e^(x_i) / Σ_j e^(x_j)

            x = [ 2.0  1.0  0.1 ]  ──▶  s = [ 0.66  0.24  0.10 ]   sums to 1

        Stable: subtract the max first, the result does not change
        --------------------------------------------------------

            e^(x_i − m) / Σ e^(x_j − m)  =  e^(x_i) / Σ e^(x_j)

        * Without it, e^1000 overflows to inf; with it, the largest term is e^0 = 1.

        Backward, in one line
        ---------------------

            x.grad += s ⊙ (g − ⟨g, s⟩)          g = out.grad, ⟨g, s⟩ = Σ_j g_j s_j

        * Every s_i depends on every x_j (they share the denominator).
        * Raising one score lowers all the others: hence the ``− ⟨g, s⟩``.
        """
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(shifted)
        sm = e / e.sum(axis=axis, keepdims=True)
        out = Tensor(
            data=sm,
            _children=(self,),
            _op="softmax",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                dot = (out.grad * sm).sum(axis=axis, keepdims=True)      # ⟨g, s⟩
                self.grad += sm * (out.grad - dot)

        out._set_backward(_backward)
        return out

    # ══════════════════════════════════════════════════════════════════ #
    #  Autograd: the backward pass                                        #
    # ══════════════════════════════════════════════════════════════════ #
    def backward(self, retain_graph: bool = False) -> None:
        """Reverse-mode autodiff from this (scalar) tensor.

        1. Sort the graph: every node AFTER the nodes it was made from
        ----------------------------------------------------------------

                 w ──┐
                     ├──[ @ ]── z ──[ sum ]── out
                 x ──┘

            build(out), depth first:   topo = [ w, x, z, out ]

        2. Seed and sweep backwards
        ---------------------------

            out.grad = 1
            reversed(topo):   out ──▶ z ──▶ x ──▶ w
                              each _backward runs once, after every node
                              that uses it has added its share to its .grad

        3. Free the graph
        -----------------

            out ──▶ out._backward ──▶ out        each node: a reference cycle
             └──────────────────────┘

        * Reference counting cannot free a cycle; only the cyclic garbage
          collector can, and it runs when *objects* pile up, not *bytes*.
        * A graph has few objects but huge arrays: a CNN step keeps hundreds
          of MB of im2col columns alive ⇒ gigabytes over a training run.
        * So, like PyTorch, each ``_backward`` becomes a no-op once used:
          every cycle breaks, and the graph is freed when ``loss`` is reassigned.
        * ``_prev`` and ``_op`` stay: the graph can still be DRAWN, not
          differentiated again.
        * ``retain_graph=True`` keeps it differentiable, only to call
          ``backward`` twice. The second call adds into every ``.grad``
          (intermediate nodes too): zero them first.
        """
        topo: list = []
        visited: set = set()

        def build(v: "Tensor") -> None:
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)          # appended only after all its parents

        build(self)

        self.grad = np.ones_like(self.data)      # ∂out/∂out = 1
        for v in reversed(topo):
            v._backward()

        if not retain_graph:
            for v in topo:
                v._backward = _no_backward       # break out -> _backward -> out
        # ``build`` is a recursive closure: it refers to itself, and so keeps
        # ``topo`` and ``visited`` (every node) in a cycle of its own.
        # Emptying them releases the nodes now, not at the next GC pass.
        topo.clear()
        visited.clear()

    def zero_grad(self) -> None:
        """Reset this tensor's gradient to zeros (before the next backward)."""
        self.grad = np.zeros_like(self.data)

    # ══════════════════════════════════════════════════════════════════ #
    #  Broadcasting, undone                                               #
    # ══════════════════════════════════════════════════════════════════ #
    @staticmethod
    def _unbroadcast(grad: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
        """Sum ``grad`` back down to ``shape``: the reverse of NumPy broadcasting.

            forward: b (3,) is copied             backward: the copies' gradients
            onto every row of X (4, 3)            are summed back into one

              X + b                                 grad (4, 3)
            ┌──────────┐   ┌──────────┐            ┌──────────┐
            │ x x x    │ + │ b0 b1 b2 │ ← copy     │ g g g    │ ──Σ rows──▶ (3,)
            │ x x x    │   │ b0 b1 b2 │ ← copy     │ g g g    │
            │ …        │   │ …        │            │ …        │
            └──────────┘   └──────────┘            └──────────┘

        * One copy used 4 times ⇒ its gradient is the sum of the 4 (the
          "many paths" rule of ``Tensor``, again).
        * Two cases, in order:

              extra leading axes       (3,) used as (4, 3)  →  sum axis 0, drop it
              size-1 axes stretched    (1, 3) used as (4, 3) →  sum axis 0, keep it
        """
        # Case 1: axes that broadcasting prepended.
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)
        # Case 2: axes that were 1 and got stretched.
        for i, dim in enumerate(shape):
            if dim == 1 and grad.shape[i] != 1:
                grad = grad.sum(axis=i, keepdims=True)
        return grad

    # ══════════════════════════════════════════════════════════════════ #
    #  Derived operators: no new backward rule                            #
    #                                                                     #
    #     −a     =  a · (−1)               a − b  =  a + (−b)             #
    #     a / b  =  a · b^(−1)             2 + a, 2 · a: the reflected    #
    #                                      forms, for a number on the left#
    #                                                                     #
    #  Built from +, * and **, they get their gradients for free.         #
    # ══════════════════════════════════════════════════════════════════ #
    def __neg__(self) -> "Tensor":
        return self * -1.0

    def __radd__(self, other: ArrayLike) -> "Tensor":
        return self + other

    def __sub__(self, other: ArrayLike) -> "Tensor":
        return self + (-self._as_tensor(other))

    def __rsub__(self, other: ArrayLike) -> "Tensor":
        return (-self) + other

    def __rmul__(self, other: ArrayLike) -> "Tensor":
        return self * other

    def __truediv__(self, other: ArrayLike) -> "Tensor":
        return self * (self._as_tensor(other) ** -1.0)

    def __rtruediv__(self, other: ArrayLike) -> "Tensor":
        return (self ** -1.0) * other

    def __getitem__(self, idx) -> "Tensor":
        """Indexing and slicing; an embedding lookup is ``E[token_ids]``.

            E (vocab × d)        E[[2, 0, 2]]          backward
            row 0  ──────────▶   row 2                 row 2 gets g0 + g2
            row 1                row 0                 row 0 gets g1
            row 2  ──┬───────▶   row 2  (again)        row 1 gets nothing
                     └────────▶

        * A row picked twice must receive BOTH gradients.
        * ``grad[idx] += g`` would keep only one of them (NumPy writes each
          repeated index once); ``np.add.at`` adds every one.
        """
        out = Tensor(
            data=self.data[idx],
            _children=(self,),
            _op="getitem",
            requires_grad=self.requires_grad,
        )

        def _backward() -> None:
            if self.requires_grad:
                np.add.at(self.grad, idx, out.grad)     # repeated rows add up

        out._set_backward(_backward)
        return out

    def __repr__(self) -> str:
        return (
            f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}, "
            f"data={self.data!r})"
        )


# ═══════════════════════════════════════════════════════════════════════════ #
#  Constructors: leaves of the graph (no parents)                             #
#  dtype: given, or default_dtype                                             #
# ═══════════════════════════════════════════════════════════════════════════ #
def zeros(*shape: int, requires_grad: bool = True, dtype: Optional[np.dtype] = None) -> Tensor:
    """A tensor of zeros."""
    return Tensor(np.zeros(shape, dtype=dtype or default_dtype), requires_grad=requires_grad)


def ones(*shape: int, requires_grad: bool = True, dtype: Optional[np.dtype] = None) -> Tensor:
    """A tensor of ones."""
    return Tensor(np.ones(shape, dtype=dtype or default_dtype), requires_grad=requires_grad)


def randn(*shape: int, requires_grad: bool = True, dtype: Optional[np.dtype] = None) -> Tensor:
    """Samples of the standard normal N(0, 1), from the generator ``set_seed`` seeds."""
    return Tensor(np.random.randn(*shape).astype(dtype or default_dtype), requires_grad=requires_grad)


# ═══════════════════════════════════════════════════════════════════════════ #
#  Joining                                                                    #
# ═══════════════════════════════════════════════════════════════════════════ #
def cat(tensors: Iterable["Tensor"], axis: int = 0) -> Tensor:
    """Concatenate tensors along ``axis``, as one node of the graph.

    Forward places, backward cuts
    -----------------------------

        A ── rows 0…a−1 ──┐                     out.grad
                          ├──▶ out             ┌──────────┐ ─▶ A.grad
        B ── rows a…  ────┘                    ├──────────┤
                                               └──────────┘ ─▶ B.grad

    * Nothing is mixed or scaled: each input lands in its own slice.
    * So the gradient is cut back into the same slices, unchanged (the
      local derivative is the identity on each slice).

    Where it is used: the bias trick
    --------------------------------

            ┌ 1  ┐  ← x₀ = 1, a constant (requires_grad=False): no gradient
        x̃ = │ x₁ │
            └ x₂ ┘  ← the real features: their slice flows straight back

        z = w₀·1 + w₁x₁ + w₂x₂ = wᵀx̃       the bias is just one more weight

    Parameters
    ----------
    tensors : iterable of Tensor
        The tensors to join; same shape except along ``axis``.
    axis : int
        The axis to join along.

    Returns
    -------
    Tensor
        The joined tensor; each input receives its own slice of the gradient.
    """
    tensors = [Tensor._as_tensor(t) for t in tensors]
    out = Tensor(
        data=np.concatenate([t.data for t in tensors], axis=axis),
        _children=tuple(tensors),   # every input is a parent: one edge each
        _op="cat",
        requires_grad=any(t.requires_grad for t in tensors),
    )

    # Sizes along the axis → where to cut the output gradient.
    #   sizes = [2, 3]  →  split_points = [2]  →  rows 0:2 | rows 2:5
    sizes = [t.shape[axis] for t in tensors]
    split_points = np.cumsum(sizes)[:-1]

    def _backward() -> None:
        # Cut out.grad into the per-input blocks and send each one home.
        grads = np.split(out.grad, split_points, axis=axis)
        for t, g in zip(tensors, grads):
            if t.requires_grad:
                t.grad += g

    out._set_backward(_backward)
    return out
