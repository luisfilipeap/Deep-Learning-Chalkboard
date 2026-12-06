"""Uma linha de atenção: uma query vira um vetor de contexto.

Três tokens, cada um com uma key e um value de 2 números. A query q pergunta
"quais tokens importam para mim?": seu produto escalar com cada key é um score,
o softmax transforma os scores em pesos que somam 1, e o contexto é a média
dos values ponderada por esses pesos. São as mesmas quatro operações de
scaled_dot_product_attention em dlcb/attention.py, para uma única query.
"""

import numpy as np

from dlcb import engine as cpu

q = cpu.Tensor([[1.0, 0.5]], requires_grad=False)      # a query: um token, 2 números
K = cpu.Tensor([[1.0, 0.0],                            # uma key por token (linhas)
                [0.0, 1.0],
                [1.0, 1.0]], requires_grad=False)
V = cpu.Tensor([[1.0, 2.0],                            # um value por token (linhas)
                [3.0, 4.0],
                [5.0, 6.0]], requires_grad=False)

scores = (q @ K.T) * (1.0 / np.sqrt(2))   # s_j = q · k_j / √d: quanto q combina com o token j
weights = scores.softmax(axis=-1)         # positivos, somam 1: quanto tomar de cada token
context = weights @ V                     # Σ_j weight_j · v_j: o vetor de contexto

print("weights =", weights.data.ravel())
print("context =", context.data.ravel())
