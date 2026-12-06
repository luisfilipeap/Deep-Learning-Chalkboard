"""Isotropia (Mickus et al.): os vetores se espalham igualmente em todas as direções?

C é a covariância dos vetores (um por linha). Eles são isotrópicos quando C é um
múltiplo da identidade, C = (tr C / D) · I: o mesmo espalhamento em todo eixo. A
penalidade ‖C − (tr C / D) · I‖²_F mede o quanto estão longe disso; descer pelo seu
gradiente puxa C na direção de um múltiplo de I.
"""

import numpy as np

from dlcb import engine as cpu

E = cpu.Tensor([[1.0, 0.2], [2.0, 0.1], [-1.0, -0.1], [-2.0, -0.2]])   # parâmetro: 4 palavras x 2 dimensões, espalhadas ao longo do primeiro eixo
I = cpu.Tensor(np.eye(2), requires_grad=False)

centred = E - E.mean(axis=0, keepdims=True)
C = (centred.T @ centred) * (1 / 4)                           # covariância, D x D
target = I * ((C * I).sum() * (1 / 2))                        # (tr C / D) * I
penalty = ((C - target) ** 2).sum()
penalty.backward()

print("C =", C.data.round(3).tolist())
print("penalty =", round(penalty.data.item(), 4))
print("dpenalty/dE =", E.grad.round(3).tolist())
