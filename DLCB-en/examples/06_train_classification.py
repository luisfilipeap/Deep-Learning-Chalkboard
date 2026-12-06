"""Training a classifier: softmax over 3 classes, cross-entropy, three SGD steps.

Each sample is a column: X holds 4 samples of 2 features, and Y their classes
one-hot — a 1 in the row of the right class. The softmax runs down each column
(axis=0), so every column of P is one sample's class probabilities.
The loss of one example is lossᵢ = −log Pᵢ[right class]; the cost J is their
mean over the batch, J = (1/4) Σᵢ lossᵢ — the cross-entropy.
"""

from dlcb import engine as cpu
from dlcb import nn, optim

cpu.set_seed(0)

X = cpu.Tensor([[ 1.0, 0.8, -1.0, 0.0],                   # feature 1
                [ 0.0, 0.2,  0.5, -1.0]], requires_grad=False)   # feature 2
Y = cpu.Tensor([[1.0, 1.0, 0.0, 0.0],                     # class 0
                [0.0, 0.0, 1.0, 0.0],                     # class 1
                [0.0, 0.0, 0.0, 1.0]], requires_grad=False)   # class 2

hidden = nn.Linear(2, 3)
output = nn.Linear(3, 3)
optimizer = optim.SGD(hidden.parameters() + output.parameters(), lr=0.5)

for step in range(3):
    optimizer.zero_grad()
    H = hidden(X).tanh()                   # (3, 4)
    Z = output(H)                          # (3, 4): one score per class and sample
    P = Z.softmax(axis=0)                  # each column sums to 1
    loss = -(Y * P.log()).sum(axis=0)      # (4,): one loss per example
    J = loss.mean()                        # the cost: mean loss over the batch
    J.backward()
    optimizer.step()                       # W ← W − lr · ∂J/∂W
    print(f"step {step}: J = {J.data.item():.4f}")
