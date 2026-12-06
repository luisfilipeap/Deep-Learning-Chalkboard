"""Entrenar sin negativos (Liu et al.): un regularizador de dimensión en lugar del muestreo negativo.

El skip-gram acerca una palabra y su contexto: −log σ(v · u). Sin nada más, todos los
vectores derivan hacia el mismo lugar. El muestreo negativo aleja pares aleatorios, un
producto escalar por par. Un regularizador de dimensión los aleja a todos a la vez
trabajando sobre las D columnas: aquí lleva la media de cada dimensión a 0, por eso
incluso la palabra que no está en ningún par (fila 3) recibe gradiente.
"""

from dlcb import engine as cpu

V = cpu.Tensor([[1.0, 0.5], [0.8, 0.9], [0.9, 0.7]])          # parámetro: 3 palabras x 2 dimensiones, todas del mismo lado
lam = 1.0                                                     # peso del regularizador

v, u = V[0:1], V[1:2]                                         # la palabra 1 y su contexto, la palabra 2
score = (v * u).sum()
attract = ((-score).exp() + 1.0).log()                        # -log sigma(score): acerca el par
spread = (V.mean(axis=0) ** 2).sum()                          # regularizador de dimensión: la media de cada columna, al cuadrado
loss = attract + spread * lam
loss.backward()

print("loss =", round(loss.data.item(), 4))
print("dloss/dV =", V.grad.round(3).tolist())
