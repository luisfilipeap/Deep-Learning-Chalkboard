"""Training a regression: ŷ = Wᵀ @ [1; X], squared error, three SGD steps.

Each sample is a column: X holds 4 samples of 2 features, Y their 4 targets.
The loss is the error of one example, lossᵢ = (ŷᵢ − yᵢ)²; the cost J is what
training minimises, their mean over the batch: J = (1/4) Σᵢ lossᵢ.
Every step builds a new graph — forward, J.backward(), then the optimizer
moves W against ∂J/∂W — so J goes down from one step to the next.
"""

from dlcb import engine as cpu
from dlcb import nn, optim

cpu.set_seed(0)

X = cpu.Tensor([[0.0, 1.0, 2.0, 3.0],                     # feature 1
                [1.0, 0.0, 1.0, 0.0]], requires_grad=False)   # feature 2
Y = cpu.Tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=False)  # one target per sample

model = nn.Linear(2, 1)
optimizer = optim.SGD(model.parameters(), lr=0.05)

for step in range(3):
    optimizer.zero_grad()
    Y_hat = model(X)                       # (1, 4): one prediction per column
    E = Y_hat - Y
    loss = E ** 2                          # (1, 4): one loss per example
    J = loss.mean()                        # the cost: mean loss over the batch
    J.backward()
    optimizer.step()                       # W ← W − lr · ∂J/∂W
    print(f"step {step}: J = {J.data.item():.4f}")
