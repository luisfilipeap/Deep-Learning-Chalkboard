"""Orthogonality regularisation (He et al.): keep the columns of a table independent.

R = ‖WᵀW − I‖²_F is zero when the columns of W are orthonormal. Added to a loss with a
weight λ, it stops the columns from collapsing onto one direction (dimensional
collapse). W is used twice in WᵀW, so its gradient arrives by two paths:
∂R/∂W = 4 · W · (WᵀW − I).
"""

import numpy as np

from dlcb import engine as cpu

W = cpu.Tensor([[1.0, 0.8], [0.0, 0.6], [0.5, 0.5]])          # parameter: 3 words x 2 dimensions, columns far from orthogonal
I = cpu.Tensor(np.eye(2), requires_grad=False)

G = W.T @ W
R = ((G - I) ** 2).sum()
R.backward()

print("WtW =", G.data.round(3).tolist())
print("R =", round(R.data.item(), 4))
print("dR/dW =", W.grad.round(3).tolist())
