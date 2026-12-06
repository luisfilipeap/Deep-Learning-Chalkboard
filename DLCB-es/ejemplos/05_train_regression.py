"""Entrenar una regresión: ŷ = Wᵀ @ [1; X], error cuadrático, tres pasos de SGD.

Cada muestra es una columna: X guarda 4 muestras de 2 características, Y sus 4
objetivos. La pérdida es el error de un ejemplo, lossᵢ = (ŷᵢ − yᵢ)²; el costo J
es lo que el entrenamiento minimiza, su promedio en el lote: J = (1/4) Σᵢ lossᵢ.
Cada paso construye un grafo nuevo — forward, J.backward(), y luego el
optimizador mueve W contra ∂J/∂W — por eso J baja de un paso al siguiente.
"""

from dlcb import engine as cpu
from dlcb import nn, optim

cpu.set_seed(0)

X = cpu.Tensor([[0.0, 1.0, 2.0, 3.0],                     # característica 1
                [1.0, 0.0, 1.0, 0.0]], requires_grad=False)   # característica 2
Y = cpu.Tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=False)  # un objetivo por muestra

model = nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.05)

for step in range(3):
    optimizer.zero_grad()
    Y_hat = model(X)                       # (1, 4): una predicción por columna
    E = Y_hat - Y
    loss = E ** 2                          # (1, 4): una pérdida por ejemplo
    J = loss.mean()                        # el costo: la pérdida promedio del lote
    J.backward()
    optimizer.step()                       # W ← W − lr · ∂J/∂W
    print(f"step {step}: J = {J.data.item():.4f}")
