"""Eliminación de ruido autosupervisada (Noise2Noise; Positive2Negative, Li et al.): sin imagen limpia.

Dos copias ruidosas de una señal, y1 = x + n1 y y2 = x + n2, con ruidos independientes de
media cero. Entrenar un filtro para llevar y1 a y2 minimiza, en promedio, el error
contra la x limpia más una constante: el ruido del objetivo no se puede predecir, así que
solo se suma. Positive2Negative construye esos pares a partir de una sola imagen
ruidosa. x se imprime, nunca se usa.
"""

import numpy as np

from dlcb import engine as cpu

x = np.array([[0.0, 1.0, 1.0, 0.0, 1.0, 0.0]])                        # la señal limpia: oculta, solo se imprime
y1 = cpu.Tensor([[0.2, 0.8, 1.3, -0.1, 0.9, 0.3]], requires_grad=False)  # dato: una primera copia ruidosa
y2 = cpu.Tensor([[-0.3, 1.2, 0.7, 0.2, 1.1, -0.2]], requires_grad=False) # dato: una segunda copia ruidosa, ruido independiente
k = cpu.Tensor([[0.2, 0.6, 0.2]])                                     # parámetro: un filtro de 3 pesos que quita ruido

pred = y1[:, 0:4] * k[:, 0:1] + y1[:, 1:5] * k[:, 1:2] + y1[:, 2:6] * k[:, 2:3]
loss = ((pred - y2[:, 1:5]) ** 2).mean()                              # el objetivo es la otra copia ruidosa
loss.backward()

print("noisy-target loss =", round(loss.data.item(), 4))
print("error against the clean x =", ((pred.data - x[:, 1:5]) ** 2).mean().round(4))
print("dloss/dk =", k.grad.ravel().round(4))
