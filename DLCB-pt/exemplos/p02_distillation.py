"""Destilação (Hinton et al.): um aluno aprende com as probabilidades suavizadas de um professor.

Dividir os logits por uma temperatura T > 1 suaviza o softmax: os alvos suaves p do
professor dizem não só qual classe é a certa, mas como as erradas se comparam. A loss
do aluno é a entropia cruzada contra p, vezes T², para que seu gradiente tenha o tamanho
de uma loss comum: ∂loss/∂s = T · (q − p).
"""

import numpy as np

from dlcb import engine as cpu

T = 2.0                                                       # temperatura
teacher = np.array([[4.0], [1.0], [-1.0]])                    # dado: os logits do professor
soft = np.exp(teacher / T) / np.exp(teacher / T).sum()
p = cpu.Tensor(soft, requires_grad=False)                     # os alvos suaves do professor
s = cpu.Tensor([[1.0], [1.5], [0.0]])                         # parâmetro: os logits do aluno

q = (s * (1 / T)).softmax(axis=0)
loss = (p * q.log()).sum() * (-T * T)
loss.backward()

print("p =", p.data.ravel().round(4))
print("q =", q.data.ravel().round(4))
print("dloss/ds =", s.grad.ravel().round(4), " T*(q - p) =", (T * (q.data - p.data)).ravel().round(4))
