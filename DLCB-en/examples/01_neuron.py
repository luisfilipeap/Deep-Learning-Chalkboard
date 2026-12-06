"""One neuron, forward only: y = tanh(wᵀ @ x).

x_0 = 1 is the bias trick: w_0 then plays the role of the bias. There is no
.backward() call, so nothing is differentiated — see 03_neuron_loss.py.
"""

from dlcb import engine as cpu

x = cpu.Tensor([[1.0], [0.5], [-1.5]], requires_grad=False)   # data: x_0 = 1, two features
w = cpu.Tensor([[0.1], [0.4], [-0.3]])                        # parameter: w_0 is the bias
z = w.T @ x
y = z.tanh()

print("y =", y.data.item())
