"""Self-supervised denoising (Noise2Noise; Positive2Negative, Li et al.): no clean image needed.

Two noisy copies of one signal, y1 = x + n1 and y2 = x + n2, with independent zero-mean
noise. Training a filter to map y1 to y2 minimises, on average, the error against the
clean x plus a constant: the noise of the target cannot be predicted, so it only adds.
Positive2Negative builds such pairs from a single noisy image. x is printed, never used.
"""

import numpy as np

from dlcb import engine as cpu

x = np.array([[0.0, 1.0, 1.0, 0.0, 1.0, 0.0]])                        # the clean signal: hidden, only printed
y1 = cpu.Tensor([[0.2, 0.8, 1.3, -0.1, 0.9, 0.3]], requires_grad=False)  # data: a first noisy copy
y2 = cpu.Tensor([[-0.3, 1.2, 0.7, 0.2, 1.1, -0.2]], requires_grad=False) # data: a second noisy copy, independent noise
k = cpu.Tensor([[0.2, 0.6, 0.2]])                                     # parameter: a 3-tap denoising filter

pred = y1[:, 0:4] * k[:, 0:1] + y1[:, 1:5] * k[:, 1:2] + y1[:, 2:6] * k[:, 2:3]
loss = ((pred - y2[:, 1:5]) ** 2).mean()                              # the target is the other noisy copy
loss.backward()

print("noisy-target loss =", round(loss.data.item(), 4))
print("error against the clean x =", ((pred.data - x[:, 1:5]) ** 2).mean().round(4))
print("dloss/dk =", k.grad.ravel().round(4))
