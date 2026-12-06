"""One neuron and a squared error: loss = (tanh(wᵀ @ x) − t)².

The same neuron as 01_neuron.py, now compared with a target t. Calling
loss.backward() fills the gradient of every tensor, weights included.
"""

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # data: x_0 = 1, two features
w = cpu.Tensor([[0.1], [0.4], [-0.3]])                        # parameter: w_0 is the bias
t = cpu.Tensor(0.5, requires_grad=False)                      # data: the target

z = w.T @ x
y = z.tanh()
e = y - t
loss = e ** 2
loss.backward()

print("loss =", loss.data.item())
print("dloss/dw =", w.grad.ravel())
