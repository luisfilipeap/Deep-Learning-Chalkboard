"""Entrenar un clasificador: softmax sobre 3 clases, entropía cruzada, tres pasos de SGD.

Cada muestra es una columna: X guarda 4 muestras de 2 características, y Y sus
clases en one-hot — un 1 en la fila de la clase correcta. El softmax recorre cada
columna (axis=0), así que cada columna de P tiene las probabilidades de una muestra.
La pérdida de un ejemplo es lossᵢ = −log Pᵢ[clase correcta]; el costo J es su
promedio en el lote, J = (1/4) Σᵢ lossᵢ — la entropía cruzada.
"""

from dlcb import engine as cpu
from dlcb import nn, optim

cpu.set_seed(0)

X = cpu.Tensor([[ 1.0, 0.8, -1.0, 0.0],                   # característica 1
                [ 0.0, 0.2,  0.5, -1.0]], requires_grad=False)   # característica 2
Y = cpu.Tensor([[1.0, 1.0, 0.0, 0.0],                     # clase 0
                [0.0, 0.0, 1.0, 0.0],                     # clase 1
                [0.0, 0.0, 0.0, 1.0]], requires_grad=False)   # clase 2

hidden = nn.Linear(2, 3)
output = nn.Linear(3, 3)
optimizer = optim.SGD(hidden.parameters() + output.parameters(), lr=0.5)

for step in range(3):
    optimizer.zero_grad()
    H = hidden(X).tanh()                   # (3, 4)
    Z = output(H)                          # (3, 4): un puntaje por clase y muestra
    P = Z.softmax(axis=0)                  # cada columna suma 1
    loss = -(Y * P.log()).sum(axis=0)      # (4,): una pérdida por ejemplo
    J = loss.mean()                        # el costo: la pérdida promedio del lote
    J.backward()
    optimizer.step()                       # W ← W − lr · ∂J/∂W
    print(f"step {step}: J = {J.data.item():.4f}")
