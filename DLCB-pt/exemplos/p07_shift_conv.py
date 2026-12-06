"""Deslocamentos (Wu et al.; ShiftwiseConv, Li et al.): uma convolução como soma de cópias deslocadas.

Uma convolução de 3 pesos y_i = a·x_{i−1} + b·x_i + c·x_{i+1} são três cópias deslocadas
de x, cada uma escalada e somada. Os deslocamentos são fatias: movem números, não têm
parâmetros e custam 0 FLOPs; só os produtos e as somas fazem aritmética. A ShiftwiseConv
alcança tão longe quanto um kernel grande combinando kernels pequenos com deslocamentos.
"""

from dlcb import engine as cpu

cpu.reset_flops()
x = cpu.Tensor([[0.0, 1.0, 2.0, 1.0, 0.0]], requires_grad=False)   # dado: uma linha de 5 pixels
k = cpu.Tensor([[0.25, 0.5, 0.25]])                                # parâmetro: um kernel de 3 pesos (a, b, c)
target = cpu.Tensor([[1.0, 1.0, 1.0]], requires_grad=False)

left, centre, right = x[:, 0:3], x[:, 1:4], x[:, 2:5]              # três deslocamentos: fatias, 0 FLOPs
y = left * k[:, 0:1] + centre * k[:, 1:2] + right * k[:, 2:3]
loss = ((y - target) ** 2).mean()
loss.backward()

print("y =", y.data.ravel())
print("dloss/dk =", k.grad.ravel().round(4))
print("FLOPs, forward and backward:", cpu.flop_count())
