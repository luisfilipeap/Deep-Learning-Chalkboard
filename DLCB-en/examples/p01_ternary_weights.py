"""Ternary weights (BitNet b1.58): the forward uses W restricted to {−1, 0, +1}·γ.

γ = mean |W| is the scale; each weight becomes round(W/γ) clipped to {−1, 0, +1},
times γ. Rounding has zero derivative almost everywhere, so the backward pretends it
was the identity (the straight-through estimator): w_q = w + correction, where the
correction = ternary − w is a constant. The forward sees the ternary values; ∂loss/∂w = ∂loss/∂w_q.
"""

import numpy as np

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # data: x_0 = 1, two features
w = cpu.Tensor([[0.6], [0.05], [-0.4]])                       # parameter: full precision
t = cpu.Tensor(0.5, requires_grad=False)                      # data: the target

gamma = np.abs(w.data).mean()                                 # absmean scale, 0.35
ternary = np.clip(np.round(w.data / gamma), -1, 1) * gamma    # [1, 0, -1] · γ
correction = cpu.Tensor(ternary - w.data, requires_grad=False)  # a constant: no gradient
w_q = w + correction                                          # forward: ternary values

y = (w_q.T @ x).tanh()
loss = (y - t) ** 2
loss.backward()

print("ternary w =", (ternary / gamma).ravel(), "x", round(gamma, 4))
print("loss =", loss.data.item())
print("dloss/dw =", w.grad.ravel())
