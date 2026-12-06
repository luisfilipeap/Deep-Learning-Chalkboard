"""Pesos ternários (BitNet b1.58): o forward usa W restrito a {−1, 0, +1}·γ.

γ = média de |W| é a escala; cada peso vira round(W/γ) cortado em {−1, 0, +1},
vezes γ. O arredondamento tem derivada zero em quase todo ponto, então o backward finge
que ele foi a identidade (o estimador straight-through): w_q = w + correction, em que
correction = ternário − w é uma constante. O forward vê os valores ternários; ∂loss/∂w = ∂loss/∂w_q.
"""

import numpy as np

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # dado: x_0 = 1, duas features
w = cpu.Tensor([[0.6], [0.05], [-0.4]])                       # parâmetro: precisão cheia
t = cpu.Tensor(0.5, requires_grad=False)                      # dado: o alvo

gamma = np.abs(w.data).mean()                                 # escala absmean, 0.35
ternary = np.clip(np.round(w.data / gamma), -1, 1) * gamma    # [1, 0, -1] · γ
correction = cpu.Tensor(ternary - w.data, requires_grad=False)  # uma constante: sem gradiente
w_q = w + correction                                          # forward: valores ternários

y = (w_q.T @ x).tanh()
loss = (y - t) ** 2
loss.backward()

print("ternary w =", (ternary / gamma).ravel(), "x", round(gamma, 4))
print("loss =", loss.data.item())
print("dloss/dw =", w.grad.ravel())
