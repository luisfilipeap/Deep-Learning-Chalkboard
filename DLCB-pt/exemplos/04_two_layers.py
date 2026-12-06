"""Duas camadas Linear: ŷ = W2ᵀ @ [1; relu(W1ᵀ @ [1; x])], erro quadrático.

nn.Linear é uma matriz com o bias incorporado como linha 0, então cada camada é
um `cat` (acrescenta o 1 no início) seguido de `@`. O backprop encadeia as duas camadas.
"""

from dlcb import engine as cpu
from dlcb import nn

cpu.set_seed(5)

x = cpu.Tensor([[0.5], [-1.0]], requires_grad=False)     # dado
t = cpu.Tensor([[1.0]], requires_grad=False)          # dado: o alvo
layer1 = nn.Linear(2, 2)
layer2 = nn.Linear(2, 1)

z1 = layer1(x)
a1 = z1.relu()
y_hat = layer2(a1)
e = y_hat - t
loss = (e ** 2).sum()
loss.backward()

print("loss =", loss.data.item())
