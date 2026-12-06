"""y = x * x em x = 3: um tensor alcançado por dois caminhos, dy/dx = 3 + 3.

x é os dois operandos do produto, então o backprop lhe envia duas contribuições,
e seu gradiente é a soma delas.
"""

from dlcb import engine as cpu

x = cpu.Tensor(3.0)
y = x * x
y.backward()

print("dy/dx =", x.grad.item())
