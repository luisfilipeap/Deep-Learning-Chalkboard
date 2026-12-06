"""Ruido a través del pooling (Kim et al.): qué le hace un pooling de 4 píxeles al ruido gaussiano.

El average pooling suma cuatro píxeles ruidosos y divide por 4: un ruido independiente
de varianza σ² sale con varianza σ²/4, con la dispersión reducida a la mitad. El max
pooling se queda con el mayor de los cuatro: la dispersión casi no baja y la media sube.
El pooling que usa una CNN decide cuánto ruido nunca visto llega a la capa siguiente.
Solo forward.
"""

import numpy as np

from dlcb import engine as cpu

rng = np.random.RandomState(0)
noise = cpu.Tensor(rng.randn(4, 8).round(2), requires_grad=False)   # dato: 8 ventanas de 4 píxeles (una por columna), ruido con sigma = 1

avg = noise.mean(axis=0)                                      # average pooling de cada ventana
top = noise.max(axis=0)                                       # max pooling de cada ventana

print("one pixel:       mean %+.2f  std %.2f" % (noise.data.mean(), noise.data.std()))
print("average pooling: mean %+.2f  std %.2f" % (avg.data.mean(), avg.data.std()))
print("max pooling:     mean %+.2f  std %.2f" % (top.data.mean(), top.data.std()))
