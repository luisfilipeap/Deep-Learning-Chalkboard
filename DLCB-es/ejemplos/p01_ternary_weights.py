"""Pesos ternarios (BitNet b1.58): el forward usa W restringido a {−1, 0, +1}·γ.

γ = media de |W| es la escala; cada peso se vuelve round(W/γ) recortado a {−1, 0, +1},
por γ. El redondeo tiene derivada cero en casi todo punto, así que el backward finge que
fue la identidad (el estimador straight-through): w_q = w + correction, donde
correction = ternario − w es una constante. El forward ve los valores ternarios; ∂loss/∂w = ∂loss/∂w_q.
"""

import numpy as np

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # dato: x_0 = 1, dos features
w = cpu.Tensor([[0.6], [0.05], [-0.4]])                       # parámetro: precisión completa
t = cpu.Tensor(0.5, requires_grad=False)                      # dato: el objetivo

gamma = np.abs(w.data).mean()                                 # escala absmean, 0.35
ternary = np.clip(np.round(w.data / gamma), -1, 1) * gamma    # [1, 0, -1] · γ
correction = cpu.Tensor(ternary - w.data, requires_grad=False)  # una constante: sin gradiente
w_q = w + correction                                          # forward: valores ternarios

y = (w_q.T @ x).tanh()
loss = (y - t) ** 2
loss.backward()

print("ternary w =", (ternary / gamma).ravel(), "x", round(gamma, 4))
print("loss =", loss.data.item())
print("dloss/dw =", w.grad.ravel())
