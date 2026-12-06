"""Um neurônio e um erro quadrático: loss = (tanh(wᵀ @ x) − t)².

O mesmo neurônio de 01_neuron.py, agora comparado com um alvo t. A chamada
loss.backward() preenche o gradiente de todos os tensores, inclusive dos pesos.
"""

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # dado: x_0 = 1, duas features
w = cpu.Tensor([[0.1], [0.4], [-0.3]])                        # parâmetro: w_0 é o bias
t = cpu.Tensor(0.5, requires_grad=False)                      # dado: o alvo

z = w.T @ x
y = z.tanh()
e = y - t
loss = e ** 2
loss.backward()

print("loss =", loss.data.item())
print("dloss/dw =", w.grad.ravel())
