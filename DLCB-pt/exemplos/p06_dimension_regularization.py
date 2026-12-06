"""Treinar sem negativos (Liu et al.): um regularizador de dimensão no lugar da amostragem negativa.

O skip-gram aproxima uma palavra e seu contexto: −log σ(v · u). Sem mais nada, todos os
vetores derivam para o mesmo lugar. A amostragem negativa afasta pares aleatórios, um
produto escalar por par. Um regularizador de dimensão afasta todos de uma vez trabalhando
nas D colunas: aqui ele leva a média de cada dimensão a 0, e por isso até a palavra que
não está em nenhum par (linha 3) recebe gradiente.
"""

from dlcb import engine as cpu

V = cpu.Tensor([[1.0, 0.5], [0.8, 0.9], [0.9, 0.7]])          # parâmetro: 3 palavras x 2 dimensões, todas do mesmo lado
lam = 1.0                                                     # peso do regularizador

v, u = V[0:1], V[1:2]                                         # a palavra 1 e seu contexto, a palavra 2
score = (v * u).sum()
attract = ((-score).exp() + 1.0).log()                        # -log sigma(score): aproxima o par
spread = (V.mean(axis=0) ** 2).sum()                          # regularizador de dimensão: a média de cada coluna, ao quadrado
loss = attract + spread * lam
loss.backward()

print("loss =", round(loss.data.item(), 4))
print("dloss/dV =", V.grad.round(3).tolist())
