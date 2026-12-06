"""Regularización de ortogonalidad (He et al.): mantener independientes las columnas de una tabla.

R = ‖WᵀW − I‖²_F es cero cuando las columnas de W son ortonormales. Sumada a una pérdida
con un peso λ, impide que las columnas colapsen en una sola dirección (colapso
dimensional). W aparece dos veces en WᵀW, así que su gradiente llega por dos caminos:
∂R/∂W = 4 · W · (WᵀW − I).
"""

import numpy as np

from dlcb import engine as cpu

W = cpu.Tensor([[1.0, 0.8], [0.0, 0.6], [0.5, 0.5]])          # parámetro: 3 palabras x 2 dimensiones, columnas lejos de ortogonales
I = cpu.Tensor(np.eye(2), requires_grad=False)

G = W.T @ W
R = ((G - I) ** 2).sum()
R.backward()

print("WtW =", G.data.round(3).tolist())
print("R =", round(R.data.item(), 4))
print("dR/dW =", W.grad.round(3).tolist())
