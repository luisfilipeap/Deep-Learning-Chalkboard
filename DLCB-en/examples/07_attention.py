"""One row of attention: a query becomes a context vector.

Three tokens, each with a key and a value of 2 numbers. The query q asks
"which tokens matter to me?": its dot product with every key is a score,
the softmax turns the scores into weights that add up to 1, and the context
is the weighted average of the values. The same four ops as
scaled_dot_product_attention in dlcb/attention.py, for a single query.
"""

import numpy as np

from dlcb import engine as cpu

q = cpu.Tensor([[1.0, 0.5]], requires_grad=False)      # the query: one token, 2 numbers
K = cpu.Tensor([[1.0, 0.0],                            # one key per token (rows)
                [0.0, 1.0],
                [1.0, 1.0]], requires_grad=False)
V = cpu.Tensor([[1.0, 2.0],                            # one value per token (rows)
                [3.0, 4.0],
                [5.0, 6.0]], requires_grad=False)

scores = (q @ K.T) * (1.0 / np.sqrt(2))   # s_j = q · k_j / √d: how well q matches token j
weights = scores.softmax(axis=-1)         # positive, sum to 1: how much of each token to take
context = weights @ V                     # Σ_j weight_j · v_j: the context vector

print("weights =", weights.data.ravel())
print("context =", context.data.ravel())
