"""Dos capas Linear: ŷ = W2ᵀ @ [1; relu(W1ᵀ @ [1; x])], error cuadrático.

nn.Linear es una matriz con el sesgo incorporado como fila 0, así que cada capa
es un `cat` (antepone el 1) seguido de `@`. El backprop encadena ambas capas.
"""

from dlcb import engine as cpu
from dlcb import nn

cpu.set_seed(5)

x = cpu.Tensor([[0.5], [-1.0]], requires_grad=False)     # dato
t = cpu.Tensor([[1.0]], requires_grad=False)          # dato: el objetivo
layer1 = nn.Linear(2, 2)
layer2 = nn.Linear(2, 1)

z1 = layer1(x)
a1 = z1.relu()
y_hat = layer2(a1)
e = y_hat - t
loss = (e ** 2).sum()
loss.backward()

print("loss =", loss.data.item())
