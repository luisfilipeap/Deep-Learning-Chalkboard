"""Desplazamientos (Wu et al.; ShiftwiseConv, Li et al.): una convolución como suma de copias desplazadas.

Una convolución de 3 pesos y_i = a·x_{i−1} + b·x_i + c·x_{i+1} son tres copias
desplazadas de x, cada una escalada y sumada. Los desplazamientos son cortes: mueven
números, no tienen parámetros y cuestan 0 FLOPs; solo los productos y las sumas hacen
aritmética. ShiftwiseConv llega tan lejos como un kernel grande combinando kernels
pequeños con desplazamientos.
"""

from dlcb import engine as cpu

cpu.reset_flops()
x = cpu.Tensor([[0.0, 1.0, 2.0, 1.0, 0.0]], requires_grad=False)   # dato: una fila de 5 píxeles
k = cpu.Tensor([[0.25, 0.5, 0.25]])                                # parámetro: un kernel de 3 pesos (a, b, c)
target = cpu.Tensor([[1.0, 1.0, 1.0]], requires_grad=False)

left, centre, right = x[:, 0:3], x[:, 1:4], x[:, 2:5]              # tres desplazamientos: cortes, 0 FLOPs
y = left * k[:, 0:1] + centre * k[:, 1:2] + right * k[:, 2:3]
loss = ((y - target) ** 2).mean()
loss.backward()

print("y =", y.data.ravel())
print("dloss/dk =", k.grad.ravel().round(4))
print("FLOPs, forward and backward:", cpu.flop_count())
