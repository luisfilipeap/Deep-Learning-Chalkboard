"""Shifts (Wu et al.; ShiftwiseConv, Li et al.): a convolution as a sum of shifted copies.

A 3-tap convolution y_i = a·x_{i−1} + b·x_i + c·x_{i+1} is three shifted copies of x,
each scaled and added. The shifts are slices: they move numbers, have no parameters and
cost 0 FLOPs; only the products and the sums do arithmetic. ShiftwiseConv reaches as far
as a large kernel by combining small kernels with shifts.
"""

from dlcb import engine as cpu

cpu.reset_flops()
x = cpu.Tensor([[0.0, 1.0, 2.0, 1.0, 0.0]], requires_grad=False)   # data: a row of 5 pixels
k = cpu.Tensor([[0.25, 0.5, 0.25]])                                # parameter: a 3-tap kernel (a, b, c)
target = cpu.Tensor([[1.0, 1.0, 1.0]], requires_grad=False)

left, centre, right = x[:, 0:3], x[:, 1:4], x[:, 2:5]              # three shifts: slices, 0 FLOPs
y = left * k[:, 0:1] + centre * k[:, 1:2] + right * k[:, 2:3]
loss = ((y - target) ** 2).mean()
loss.backward()

print("y =", y.data.ravel())
print("dloss/dk =", k.grad.ravel().round(4))
print("FLOPs, forward and backward:", cpu.flop_count())
