"""Treinando uma regressão: ŷ = Wᵀ @ [1; X], erro quadrático, três passos de SGD.

Cada amostra é uma coluna: X guarda 4 amostras de 2 features, Y seus 4 alvos.
A loss é o erro de um exemplo, lossᵢ = (ŷᵢ − yᵢ)²; o custo J é o que o treino
minimiza, a média delas no batch: J = (1/4) Σᵢ lossᵢ.
Cada passo constrói um grafo novo — forward, J.backward(), e então o otimizador
move W contra ∂J/∂W — por isso J diminui de um passo para o outro.
"""

from dlcb import engine as cpu
from dlcb import nn, optim

cpu.set_seed(0)

X = cpu.Tensor([[0.0, 1.0, 2.0, 3.0],                     # feature 1
                [1.0, 0.0, 1.0, 0.0]], requires_grad=False)   # feature 2
Y = cpu.Tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=False)  # um alvo por amostra

model = nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.05)

for step in range(3):
    optimizer.zero_grad()
    Y_hat = model(X)                       # (1, 4): uma previsão por coluna
    E = Y_hat - Y
    loss = E ** 2                          # (1, 4): uma loss por exemplo
    J = loss.mean()                        # o custo: a loss média no batch
    J.backward()
    optimizer.step()                       # W ← W − lr · ∂J/∂W
    print(f"step {step}: J = {J.data.item():.4f}")
