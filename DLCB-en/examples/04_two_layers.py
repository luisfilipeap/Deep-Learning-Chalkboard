"""Two Linear layers: ŷ = W2ᵀ @ [1; relu(W1ᵀ @ [1; x])], squared error.

nn.Linear is a matrix with the bias folded in as row 0, so each layer is a
`cat` (prepend the 1) followed by `@`. Backprop chains through both layers.
"""

from dlcb import engine as cpu
from dlcb import nn

cpu.set_seed(5)

x = cpu.Tensor([[0.5], [-1.0]], requires_grad=False)     # data
t = cpu.Tensor([[1.0]], requires_grad=False)          # data: the target
layer1 = nn.Linear(2, 2)
layer2 = nn.Linear(2, 1)

z1 = layer1(x)
a1 = z1.relu()
y_hat = layer2(a1)
e = y_hat - t
loss = (e ** 2).sum()
loss.backward()

print("loss =", loss.data.item())
