"""Distillation (Hinton et al.): a student learns from a teacher's softened probabilities.

Dividing logits by a temperature T > 1 softens a softmax: the teacher's soft targets p
say not only which class is right but how the wrong ones compare. The student's loss is
the cross-entropy against p, times T² so that its gradient keeps the size of an ordinary
loss: ∂loss/∂s = T · (q − p).
"""

import numpy as np

from dlcb import engine as cpu

T = 2.0                                                       # temperature
teacher = np.array([[4.0], [1.0], [-1.0]])                    # data: the teacher's logits
soft = np.exp(teacher / T) / np.exp(teacher / T).sum()
p = cpu.Tensor(soft, requires_grad=False)                     # the teacher's soft targets
s = cpu.Tensor([[1.0], [1.5], [0.0]])                         # parameter: the student's logits

q = (s * (1 / T)).softmax(axis=0)
loss = (p * q.log()).sum() * (-T * T)
loss.backward()

print("p =", p.data.ravel().round(4))
print("q =", q.data.ravel().round(4))
print("dloss/ds =", s.grad.ravel().round(4), " T*(q - p) =", (T * (q.data - p.data)).ravel().round(4))
