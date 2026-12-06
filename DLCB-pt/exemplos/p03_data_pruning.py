"""Poda de dados com EL2N (Paul et al.): quão difícil é um exemplo, no começo do treino?

EL2N = ‖softmax(z) − y‖₂, a distância entre as probabilidades previstas e o rótulo
one-hot. Exemplos fáceis ficam perto de 0, os difíceis ou mal rotulados chegam a √2. A
poda de dados mantém uma fração do conjunto de treino escolhida por esse score. Calcular
o score só exige o forward: nada aqui chama .backward().
"""

from dlcb import engine as cpu

W = cpu.Tensor([[0.5, -0.5], [1.0, -1.0], [-0.5, 0.5]], requires_grad=False)   # um modelo depois de algumas épocas: linha do bias + 2 features -> 2 classes
X = cpu.Tensor([[1.0, 1.0], [2.0, -0.5], [-1.0, 0.5]], requires_grad=False)    # dado: dois exemplos, um por coluna (x_0 = 1)
Y = cpu.Tensor([[1.0, 1.0], [0.0, 0.0]], requires_grad=False)                  # rótulos one-hot: os dois são da classe 0

P = (W.T @ X).softmax(axis=0)
el2n = ((P - Y) ** 2).sum(axis=0) ** 0.5

print("P(class 0) =", P.data[0].round(3))
print("EL2N =", el2n.data.round(3))
