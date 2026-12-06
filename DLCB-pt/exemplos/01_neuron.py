"""Um neurônio, só o forward: y = tanh(wᵀ @ x).

x_0 = 1 é o truque do bias: assim w_0 faz o papel do bias. Não há chamada
a .backward(), então nada é derivado — veja 03_neuron_loss.py.
"""

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # dado: x_0 = 1, duas features
w = cpu.Tensor([[0.1], [0.4], [-0.3]])                        # parâmetro: w_0 é o bias
z = w.T @ x
y = z.tanh()

print("y =", y.data.item())
