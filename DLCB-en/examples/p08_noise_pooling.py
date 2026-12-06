"""Noise through pooling (Kim et al.): what a pooling of 4 pixels does to Gaussian noise.

Average pooling adds four noisy pixels and divides by 4: independent noise of variance
σ² comes out with variance σ²/4, its spread halved. Max pooling keeps the largest of the
four: the spread is barely reduced and the mean moves up. Which pooling a CNN uses
decides how much unseen noise reaches the next layer. Only a forward pass.
"""

import numpy as np

from dlcb import engine as cpu

rng = np.random.RandomState(0)
noise = cpu.Tensor(rng.randn(4, 8).round(2), requires_grad=False)   # data: 8 windows of 4 pixels (one per column), noise with sigma = 1

avg = noise.mean(axis=0)                                      # average pooling of each window
top = noise.max(axis=0)                                       # max pooling of each window

print("one pixel:       mean %+.2f  std %.2f" % (noise.data.mean(), noise.data.std()))
print("average pooling: mean %+.2f  std %.2f" % (avg.data.mean(), avg.data.std()))
print("max pooling:     mean %+.2f  std %.2f" % (top.data.mean(), top.data.std()))
