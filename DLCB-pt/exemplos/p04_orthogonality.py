"""Regularização de ortogonalidade (He et al.): manter independentes as colunas de uma tabela.

R = ‖WᵀW − I‖²_F é zero quando as colunas de W são ortonormais. Somada a uma loss com um
peso λ, ela impede que as colunas colapsem numa só direção (colapso dimensional). W
aparece duas vezes em WᵀW, então seu gradiente chega por dois caminhos:
∂R/∂W = 4 · W · (WᵀW − I).
"""

import numpy as np

from dlcb import engine as cpu

W = cpu.Tensor([[1.0, 0.8], [0.0, 0.6], [0.5, 0.5]])          # parâmetro: 3 palavras x 2 dimensões, colunas longe de ortogonais
I = cpu.Tensor(np.eye(2), requires_grad=False)

G = W.T @ W
R = ((G - I) ** 2).sum()
R.backward()

print("WtW =", G.data.round(3).tolist())
print("R =", round(R.data.item(), 4))
print("dR/dW =", W.grad.round(3).tolist())
