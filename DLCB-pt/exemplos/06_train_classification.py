"""Treinando um classificador: softmax em 3 classes, entropia cruzada, três passos de SGD.

Cada amostra é uma coluna: X guarda 4 amostras de 2 features, e Y suas classes
em one-hot — um 1 na linha da classe certa. O softmax percorre cada coluna
(axis=0), então cada coluna de P traz as probabilidades das classes de uma amostra.
A loss de um exemplo é lossᵢ = −log Pᵢ[classe certa]; o custo J é a média delas
no batch, J = (1/4) Σᵢ lossᵢ — a entropia cruzada.
"""

from dlcb import engine as cpu
from dlcb import nn, optim

cpu.set_seed(0)

X = cpu.Tensor([[ 1.0, 0.8, -1.0, 0.0],                   # feature 1
                [ 0.0, 0.2,  0.5, -1.0]], requires_grad=False)   # feature 2
Y = cpu.Tensor([[1.0, 1.0, 0.0, 0.0],                     # classe 0
                [0.0, 0.0, 1.0, 0.0],                     # classe 1
                [0.0, 0.0, 0.0, 1.0]], requires_grad=False)   # classe 2

hidden = nn.Linear(2, 3)
output = nn.Linear(3, 3)
optimizer = optim.SGD(hidden.parameters() + output.parameters(), lr=0.5)

for step in range(3):
    optimizer.zero_grad()
    H = hidden(X).tanh()                   # (3, 4)
    Z = output(H)                          # (3, 4): um score por classe e amostra
    P = Z.softmax(axis=0)                  # cada coluna soma 1
    loss = -(Y * P.log()).sum(axis=0)      # (4,): uma loss por exemplo
    J = loss.mean()                        # o custo: a loss média no batch
    J.backward()
    optimizer.step()                       # W ← W − lr · ∂J/∂W
    print(f"step {step}: J = {J.data.item():.4f}")
