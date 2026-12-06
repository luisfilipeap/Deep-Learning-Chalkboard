"""Una neurona, solo el forward: y = tanh(wᵀ @ x).

x_0 = 1 es el truco del sesgo: así w_0 cumple el papel del sesgo. No hay llamada
a .backward(), así que no se deriva nada — mira 03_neuron_loss.py.
"""

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # dato: x_0 = 1, dos características
w = cpu.Tensor([[0.1], [0.4], [-0.3]])                        # parámetro: w_0 es el sesgo
z = w.T @ x
y = z.tanh()

print("y =", y.data.item())
