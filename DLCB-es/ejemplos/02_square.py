"""y = x * x en x = 3: un tensor alcanzado por dos caminos, dy/dx = 3 + 3.

x es los dos operandos del producto, así que el backprop le envía dos
contribuciones, y su gradiente es la suma de ambas.
"""

from dlcb import engine as cpu

x = cpu.Tensor(3.0)
y = x * x
y.backward()

print("dy/dx =", x.grad.item())
