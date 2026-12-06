"""Training without negatives (Liu et al.): a dimension regulariser in place of negative sampling.

Skip-gram pulls a word and its context together: −log σ(v · u). With nothing else,
every vector drifts to the same place. Negative sampling pushes random pairs apart, one
dot product per pair. A dimension regulariser pushes them all at once by working on the
D columns: here it drives the mean of each dimension to 0, so even the word that is in
no pair (row 3) receives a gradient.
"""

from dlcb import engine as cpu

V = cpu.Tensor([[1.0, 0.5], [0.8, 0.9], [0.9, 0.7]])          # parameter: 3 words x 2 dimensions, all on the same side
lam = 1.0                                                     # weight of the regulariser

v, u = V[0:1], V[1:2]                                         # word 1 and its context, word 2
score = (v * u).sum()
attract = ((-score).exp() + 1.0).log()                        # -log sigma(score): pulls the pair together
spread = (V.mean(axis=0) ** 2).sum()                          # dimension regulariser: the mean of each column, squared
loss = attract + spread * lam
loss.backward()

print("loss =", round(loss.data.item(), 4))
print("dloss/dV =", V.grad.round(3).tolist())
