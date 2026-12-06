"""Destilación (Hinton et al.): un alumno aprende de las probabilidades suavizadas de un profesor.

Dividir los logits por una temperatura T > 1 suaviza el softmax: los objetivos suaves p
del profesor dicen no solo qué clase es la correcta, sino cómo se comparan las
equivocadas. La pérdida del alumno es la entropía cruzada contra p, por T², para que su
gradiente tenga el tamaño de una pérdida común: ∂loss/∂s = T · (q − p).
"""

import numpy as np

from dlcb import engine as cpu

T = 2.0                                                       # temperatura
teacher = np.array([[4.0], [1.0], [-1.0]])                    # dato: los logits del profesor
soft = np.exp(teacher / T) / np.exp(teacher / T).sum()
p = cpu.Tensor(soft, requires_grad=False)                     # los objetivos suaves del profesor
s = cpu.Tensor([[1.0], [1.5], [0.0]])                         # parámetro: los logits del alumno

q = (s * (1 / T)).softmax(axis=0)
loss = (p * q.log()).sum() * (-T * T)
loss.backward()

print("p =", p.data.ravel().round(4))
print("q =", q.data.ravel().round(4))
print("dloss/ds =", s.grad.ravel().round(4), " T*(q - p) =", (T * (q.data - p.data)).ravel().round(4))
