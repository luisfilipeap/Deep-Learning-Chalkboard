"""Isotropy (Mickus et al.): do the vectors spread equally in every direction?

C is the covariance of the vectors (one per row). They are isotropic when C is a
multiple of the identity, C = (tr C / D) · I: the same spread along every axis. The
penalty ‖C − (tr C / D) · I‖²_F measures how far they are from that; descending its
gradient pulls C towards a multiple of I.
"""

import numpy as np

from dlcb import engine as cpu

E = cpu.Tensor([[1.0, 0.2], [2.0, 0.1], [-1.0, -0.1], [-2.0, -0.2]])   # parameter: 4 words x 2 dimensions, spread along the first axis
I = cpu.Tensor(np.eye(2), requires_grad=False)

centred = E - E.mean(axis=0, keepdims=True)
C = (centred.T @ centred) * (1 / 4)                           # covariance, D x D
target = I * ((C * I).sum() * (1 / 2))                        # (tr C / D) * I
penalty = ((C - target) ** 2).sum()
penalty.backward()

print("C =", C.data.round(3).tolist())
print("penalty =", round(penalty.data.item(), 4))
print("dpenalty/dE =", E.grad.round(3).tolist())
