"""y = x * x at x = 3: one tensor reached by two paths, dy/dx = 3 + 3.

x is both operands of the product, so backprop sends it two contributions,
and its gradient is their sum.
"""

from dlcb import engine as cpu

x = cpu.Tensor(3.0)
y = x * x
y.backward()

print("dy/dx =", x.grad.item())
