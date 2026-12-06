"""Remoção de ruído auto-supervisionada (Noise2Noise; Positive2Negative, Li et al.): sem imagem limpa.

Duas cópias ruidosas de um sinal, y1 = x + n1 e y2 = x + n2, com ruídos independentes de
média zero. Treinar um filtro para levar y1 a y2 minimiza, em média, o erro contra o x
limpo mais uma constante: o ruído do alvo não pode ser previsto, então só se soma. O
Positive2Negative constrói esses pares a partir de uma única imagem ruidosa. x é
impresso, nunca usado.
"""

import numpy as np

from dlcb import engine as cpu

x = np.array([[0.0, 1.0, 1.0, 0.0, 1.0, 0.0]])                        # o sinal limpo: escondido, só impresso
y1 = cpu.Tensor([[0.2, 0.8, 1.3, -0.1, 0.9, 0.3]], requires_grad=False)  # dado: uma primeira cópia ruidosa
y2 = cpu.Tensor([[-0.3, 1.2, 0.7, 0.2, 1.1, -0.2]], requires_grad=False) # dado: uma segunda cópia ruidosa, ruído independente
k = cpu.Tensor([[0.2, 0.6, 0.2]])                                     # parâmetro: um filtro de 3 pesos que remove ruído

pred = y1[:, 0:4] * k[:, 0:1] + y1[:, 1:5] * k[:, 1:2] + y1[:, 2:6] * k[:, 2:3]
loss = ((pred - y2[:, 1:5]) ** 2).mean()                              # o alvo é a outra cópia ruidosa
loss.backward()

print("noisy-target loss =", round(loss.data.item(), 4))
print("error against the clean x =", ((pred.data - x[:, 1:5]) ** 2).mean().round(4))
print("dloss/dk =", k.grad.ravel().round(4))
