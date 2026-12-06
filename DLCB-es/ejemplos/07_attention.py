"""Una fila de atención: una consulta se convierte en un vector de contexto.

Tres tokens, cada uno con una key y un value de 2 números. La consulta q pregunta
"¿qué tokens me importan?": su producto escalar con cada key es un puntaje, el
softmax convierte los puntajes en pesos que suman 1, y el contexto es el promedio
de los values ponderado por esos pesos. Son las mismas cuatro operaciones de
scaled_dot_product_attention en dlcb/attention.py, para una sola consulta.
"""

import numpy as np

from dlcb import engine as cpu

q = cpu.Tensor([[1.0, 0.5]], requires_grad=False)      # la consulta: un token, 2 números
K = cpu.Tensor([[1.0, 0.0],                            # una key por token (filas)
                [0.0, 1.0],
                [1.0, 1.0]], requires_grad=False)
V = cpu.Tensor([[1.0, 2.0],                            # un value por token (filas)
                [3.0, 4.0],
                [5.0, 6.0]], requires_grad=False)

scores = (q @ K.T) * (1.0 / np.sqrt(2))   # s_j = q · k_j / √d: cuánto se parece q al token j
weights = scores.softmax(axis=-1)         # positivos, suman 1: cuánto tomar de cada token
context = weights @ V                     # Σ_j weight_j · v_j: el vector de contexto

print("weights =", weights.data.ravel())
print("context =", context.data.ravel())
