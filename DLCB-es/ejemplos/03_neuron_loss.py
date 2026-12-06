"""Una neurona y un error cuadrático: loss = (tanh(wᵀ @ x) − t)².

La misma neurona de 01_neuron.py, ahora comparada con un objetivo t. La llamada
loss.backward() llena el gradiente de todos los tensores, incluidos los pesos.
"""

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # dato: x_0 = 1, dos características
w = cpu.Tensor([[0.1], [0.4], [-0.3]])                        # parámetro: w_0 es el sesgo
t = cpu.Tensor(0.5, requires_grad=False)                      # dato: el objetivo

z = w.T @ x
y = z.tanh()
e = y - t
loss = e ** 2
loss.backward()

print("loss =", loss.data.item())
print("dloss/dw =", w.grad.ravel())
