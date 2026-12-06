"""Data pruning with EL2N (Paul et al.): how hard is an example, early in training?

EL2N = ‖softmax(z) − y‖₂, the distance between the predicted probabilities and the
one-hot label. Easy examples score near 0, hard or mislabelled ones up to √2. Data
pruning keeps a fraction of the training set chosen by this score. Scoring needs only a
forward pass: nothing here calls .backward().
"""

from dlcb import engine as cpu

W = cpu.Tensor([[0.5, -0.5], [1.0, -1.0], [-0.5, 0.5]], requires_grad=False)   # a model after a few epochs: bias row + 2 features -> 2 classes
X = cpu.Tensor([[1.0, 1.0], [2.0, -0.5], [-1.0, 0.5]], requires_grad=False)    # data: two examples, one per column (x_0 = 1)
Y = cpu.Tensor([[1.0, 1.0], [0.0, 0.0]], requires_grad=False)                  # one-hot labels: both are class 0

P = (W.T @ X).softmax(axis=0)
el2n = ((P - Y) ** 2).sum(axis=0) ** 0.5

print("P(class 0) =", P.data[0].round(3))
print("EL2N =", el2n.data.round(3))
