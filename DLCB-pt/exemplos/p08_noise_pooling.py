"""Ruído pelo pooling (Kim et al.): o que um pooling de 4 pixels faz com ruído gaussiano.

O average pooling soma quatro pixels ruidosos e divide por 4: um ruído independente de
variância σ² sai com variância σ²/4, com o espalhamento reduzido à metade. O max pooling
fica com o maior dos quatro: o espalhamento quase não cai e a média sobe. O pooling que
uma CNN usa decide quanto ruído nunca visto chega à camada seguinte. Só forward.
"""

import numpy as np

from dlcb import engine as cpu

rng = np.random.RandomState(0)
noise = cpu.Tensor(rng.randn(4, 8).round(2), requires_grad=False)   # dado: 8 janelas de 4 pixels (uma por coluna), ruído com sigma = 1

avg = noise.mean(axis=0)                                      # average pooling de cada janela
top = noise.max(axis=0)                                       # max pooling de cada janela

print("one pixel:       mean %+.2f  std %.2f" % (noise.data.mean(), noise.data.std()))
print("average pooling: mean %+.2f  std %.2f" % (avg.data.mean(), avg.data.std()))
print("max pooling:     mean %+.2f  std %.2f" % (top.data.mean(), top.data.std()))
