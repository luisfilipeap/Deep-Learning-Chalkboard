"""Isotropía (Mickus et al.): ¿los vectores se dispersan igual en todas las direcciones?

C es la covarianza de los vectores (uno por fila). Son isotrópicos cuando C es un
múltiplo de la identidad, C = (tr C / D) · I: la misma dispersión en cada eje. La
penalización ‖C − (tr C / D) · I‖²_F mide qué tan lejos están de eso; descender por su
gradiente lleva C hacia un múltiplo de I.
"""

import numpy as np

from dlcb import engine as cpu

E = cpu.Tensor([[1.0, 0.2], [2.0, 0.1], [-1.0, -0.1], [-2.0, -0.2]])   # parámetro: 4 palabras x 2 dimensiones, dispersas a lo largo del primer eje
I = cpu.Tensor(np.eye(2), requires_grad=False)

centred = E - E.mean(axis=0, keepdims=True)
C = (centred.T @ centred) * (1 / 4)                           # covarianza, D x D
target = I * ((C * I).sum() * (1 / 2))                        # (tr C / D) * I
penalty = ((C - target) ** 2).sum()
penalty.backward()

print("C =", C.data.round(3).tolist())
print("penalty =", round(penalty.data.item(), 4))
print("dpenalty/dE =", E.grad.round(3).tolist())
