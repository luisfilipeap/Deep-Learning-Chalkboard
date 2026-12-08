<div align="center">

# DL ChalkBoard

**Welcome** · 🌐

[Português](../DLCB-pt/README.md) · [Español](../DLCB-es/README.md) · **🌐 English**

</div>

Deep learning built from scratch, one derivation at a time: a NumPy-only engine, CPU only,
from a single neuron up to a BERT-style Transformer. Every activity below runs on a laptop.

The notebooks and examples come in English, Portuguese and Spanish; the engine (`dlcb`) and
the printed output stay in English. Corrections, translations and examples from your own
region are welcome — open an issue or a pull request.

## 🛠️ Install and run

```bash
# 1. create the environment
git clone https://github.com/luisfilipeap/BERT-cpu.git
cd BERT-cpu
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. run
python -m learn.debugger --lang en     # 🐞 debugger: pick an example from the menu
jupyter lab                            # ✍️ Practice and 🔬 research notebooks
pytest                                 # the test suite: everything should pass
```

The engine (`dlcb`) needs only NumPy; the other packages in `requirements.txt` are for the
debugger, the notebooks and the tests.

## 🗺️ Topics

Pick a topic and go where you like: **💡 Insight** opens a YouTube short with one algebraic
or geometric idea about the topic, **⚙️ Engine** the lines of `dlcb` that compute it,
**🐞 Debugger** a short script to step through in the terminal math debugger, **✍️ Practice** a
notebook that trains a real model on real data. Empty cells mean there is nothing of that
kind for the topic yet.

Rows in grey, tagged *coming soon*, are topics still to come.

### 🧱 Foundations

| Topic | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Practice |
|---|---|---|---|---|
| **A neuron and its graph**<br><sub>`y = tanh(wᵀ · x)`, op by op, as the computational graph grows</sub> | [<img src="../docs/NeuronInnerProductEN.gif" width="180" alt="Insight: the neuron is just a vector">](https://www.youtube.com/shorts/EUZf-s6URPU) | [`Tensor`](../dlcb/engine.py#L342)<br>[`Tensor.tanh`](../dlcb/engine.py#L701) | [`01_neuron`](#01_neuron) |  |
| **Backpropagation**<br><sub>The chain rule, step by step, from the loss back to the weights</sub> |  | [`Tensor.backward`](../dlcb/engine.py#L1009) | [`03_neuron_loss`](#03_neuron_loss) |  |
| **Gradients that add up**<br><sub>`y = x · x`: one tensor reached along two paths, so its gradient is `3 + 3`</sub> |  | [`Tensor.__mul__`](../dlcb/engine.py#L545)<br>[`Tensor.__add__`](../dlcb/engine.py#L515) | [`02_square`](#02_square) |  |
| **Fully connected layers**<br><sub>A matrix product with the bias folded into the weights; two layers stacked with a ReLU</sub> |  | [`nn.Linear`](../dlcb/nn.py#L133)<br>[`Tensor.__matmul__`](../dlcb/engine.py#L595)<br>[`Tensor.relu`](../dlcb/engine.py#L730) | [`04_two_layers`](#04_two_layers) | [q01 · Adult](exercises/q01_binary_classification.ipynb) |
| **Loss and cost**<br><sub>Each example has a loss; the cost `J` is their mean over the batch</sub> |  | [`Tensor.mean`](../dlcb/engine.py#L885) | [`05_train_regression`](#05_train_regression) |  |
| **Gradient descent**<br><sub>`W ← W − lr · ∂J/∂W`, three steps of a regression: `J` falls each time</sub> |  | [`SGD.step`](../dlcb/optim.py#L111) | [`05_train_regression`](#05_train_regression) |  |
| **Adam**<br><sub>Gradient descent with running averages of the gradient and of its square</sub> |  | [`Adam.step`](../dlcb/optim.py#L212) |  | [q01 · Adult](exercises/q01_binary_classification.ipynb)<br>[q02 · Flatland](exercises/q02_learn_embedding.ipynb) |
| **Regression**<br><sub>Predict a number: a linear model, squared error and three steps of gradient descent</sub> |  |  | [`05_train_regression`](#05_train_regression) |  |
| **Classification**<br><sub>Softmax turns scores into probabilities; cross-entropy scores them. Binary is the two-class case</sub> |  |  | [`06_train_classification`](#06_train_classification) | [q01 · Adult](exercises/q01_binary_classification.ipynb) |
| **Attention**<br><sub>A query's scores become weights, and the weights a context vector</sub> |  | [`scaled_dot_product_attention`](../dlcb/attention.py#L57)<br>[`MultiHeadAttention`](../dlcb/attention.py#L235) | [`07_attention`](#07_attention) | [q03 · miniBERT](exercises/q03_bert_training.ipynb) |
| $\color{gray}\textsf{Weight initialisation}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>Xavier and He: pick the starting scale so the signal neither fades nor explodes from layer to layer</sub> |  |  |  |  |
| $\color{gray}\textsf{Regularisation}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>Dropout and weight decay: keep the network from memorising the training data</sub> |  |  |  |  |
| $\color{gray}\textsf{Normalisation}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>BatchNorm and LayerNorm: centre and scale the activations, with a mean and a variance</sub> |  |  |  |  |
| $\color{gray}\textsf{Recurrent networks}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>A hidden state carried from step to step: the same weights read a whole sequence</sub> |  |  |  |  |
| $\color{gray}\textsf{Recurrent units}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>LSTM and GRU: gates that decide what to keep and what to forget, so memory lasts</sub> |  |  |  |  |
| $\color{gray}\textsf{Backpropagation Through Time}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>The recurrence unrolled into one long graph; the gradient goes back through every step — and vanishes or explodes</sub> |  |  |  |  |

### 💬 Language

| Topic | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Practice |
|---|---|---|---|---|
| $\color{gray}\textsf{Tokenization}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>From text to ids: characters, words and subwords (BPE, WordPiece)</sub> |  |  |  |  |
| **Word embeddings**<br><sub>word2vec learned from the text of *Flatland*: a table with one vector per word</sub> |  | [`nn.Embedding`](../dlcb/nn.py#L202) |  | [q02 · Flatland](exercises/q02_learn_embedding.ipynb) |
| $\color{gray}\textsf{Positional encoding}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>Attention does not see word order: sines and cosines added to the embeddings give it back</sub> |  |  |  |  |
| **BERT**<br><sub>A miniBERT pre-trained by filling in masked words</sub> |  | [`TransformerEncoder`](../dlcb/transformer.py#L117)<br>[`BERTForMaskedLM`](../dlcb/transformer.py#L380) |  | [q03 · miniBERT](exercises/q03_bert_training.ipynb) |

### 👁️ Vision

| Topic | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Practice |
|---|---|---|---|---|
| **Convolution and pooling**<br><sub>A small filter slides over the image and responds where it finds its pattern; pooling keeps the strongest response</sub> |  | [`Conv2d`](../dlcb/conv.py#L290)<br>[`MaxPool2d`](../dlcb/conv.py#L451) |  | [q04 · MNIST](exercises/q04_image_classification.ipynb) |
| **Image classification**<br><sub>A convolutional network that recognises handwritten digits (MNIST): from pixels to one of ten classes</sub> |  |  |  | [q04 · MNIST](exercises/q04_image_classification.ipynb) |
| **Object detection**<br><sub>A YOLO-style detector that finds and labels digits scattered on a canvas</sub> |  |  |  | [q05 · YOLO](exercises/q05_object_detection.ipynb) |
| **Segmentation**<br><sub>A U-Net that separates ink from paper in historical documents</sub> |  | [`ConvTranspose2d`](../dlcb/conv.py#L368) |  | [q06 · U-Net](exercises/q06_image_segmentation.ipynb) |
| $\color{gray}\textsf{Vision Transformer (ViT)}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>An image cut into patches and read as a sequence of tokens by a Transformer</sub> |  |  |  |  |

### 🚀 Advanced

| Topic | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Practice |
|---|---|---|---|---|
| $\color{gray}\textsf{Autoencoders}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>Compress into a small code and rebuild: the bottleneck learns what matters</sub> |  |  |  |  |
| $\color{gray}\textsf{VAE}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>A code that is a distribution: sampling it generates new data</sub> |  |  |  |  |
| $\color{gray}\textsf{GANs}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>A generator and a discriminator in a game: one forges, the other spots the forgery</sub> |  |  |  |  |
| $\color{gray}\textsf{DDPM}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>Diffusion: learn to remove noise step by step, and generate starting from pure noise</sub> |  |  |  |  |
| $\color{gray}\textsf{GPT}$ <img src="https://img.shields.io/badge/coming%20soon-lightgrey" alt="coming soon"><br><sub>A decoder-only Transformer that predicts the next token: causal attention and text generation</sub> |  |  |  |  |

### 📄 Recent papers

Each idea is assembled from the engine pieces above in a short script for the 🐞 debugger; **🔬 Research** opens a notebook with the question, the papers and a first experiment.

| Paper | 🐞 Debugger | 🔬 Research |
|---|---|---|
| **Ternary weights**<br>[*The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*](https://arxiv.org/abs/2402.17764)<br>Ma et al. · arXiv · 2024 | [`p01_ternary_weights`](#p01_ternary_weights) | [p01 · Adult](research/p01_ternary_weights.ipynb) |
| **Distillation**<br>[*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531)<br>Hinton et al. · arXiv · 2015 | [`p02_distillation`](#p02_distillation) | [p02 · Adult](research/p02_distillation.ipynb) |
| **Data pruning**<br>[*Deep Learning on a Data Diet: Finding Important Examples Early in Training*](https://arxiv.org/abs/2107.07075)<br>Paul et al. · NeurIPS · 2021 | [`p03_data_pruning`](#p03_data_pruning) | [p03 · Adult](research/p03_data_pruning.ipynb) |
| **Orthogonality regularisation**<br>[*Preventing Dimensional Collapse in Self-Supervised Learning via Orthogonality Regularization*](https://arxiv.org/abs/2411.00392)<br>He et al. · NeurIPS · 2024 | [`p04_orthogonality`](#p04_orthogonality) | [p04 · Flatland](research/p04_orthogonality.ipynb) |
| **Isotropy vs. clusters**<br>[*Isotropy, Clusters, and Classifiers*](https://arxiv.org/abs/2402.03191)<br>Mickus et al. · ACL · 2024 | [`p05_isotropy`](#p05_isotropy) | [p05 · Flatland](research/p05_isotropy.ipynb) |
| **Training without negatives**<br>[*Bypassing Skip-Gram Negative Sampling: Dimension Regularization as a More Efficient Alternative for Graph Embeddings*](https://arxiv.org/abs/2405.00172)<br>Liu et al. · KDD · 2025 | [`p06_dimension_regularization`](#p06_dimension_regularization) | [p06 · Flatland](research/p06_dimension_regularization.ipynb) |
| **Small kernels, large receptive fields**<br>[*ShiftwiseConv: Small Convolutional Kernel with Large Kernel Effect*](https://arxiv.org/abs/2401.12736)<br>Li et al. · CVPR · 2025 | [`p07_shift_conv`](#p07_shift_conv) | [p07 · MNIST](research/p07_shift_conv.ipynb) |
| **Noise-robust CNNs**<br>[*Unlocking Noise-Resistant Vision: Key Architectural Secrets for Robust Models Against Gaussian Noise*](https://proceedings.mlr.press/v306/kim26w.html)<br>Kim et al. · ICML · 2026 | [`p08_noise_pooling`](#p08_noise_pooling) | [p08 · MNIST](research/p08_noise_pooling.ipynb) |
| **Self-supervised denoising**<br>[*Positive2Negative: Breaking the Information-Lossy Barrier in Self-Supervised Single Image Denoising*](https://doi.org/10.1109/CVPR52734.2025.01670)<br>Li et al. · CVPR · 2025 | [`p09_self_supervised_denoising`](#p09_self_supervised_denoising) | [p09 · MNIST](research/p09_self_supervised_denoising.ipynb) |

### 🧮 Measuring cost

| Topic | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Practice |
|---|---|---|---|---|
| **Counting FLOPs**<br><sub>The counter of every arithmetic operation the engine executes; every research answer reports it</sub> |  | [`reset_flops`](../dlcb/engine.py#L115)<br>[`flop_count`](../dlcb/engine.py#L121)<br>[`benchmark`](../learn/benchmark.py) |  | [research 01](research/01_research_questions.ipynb)<br>[research 02](research/02_research_questions.ipynb) |

## 🐞 Debugger commands

Every Debugger link above lands here: the command that opens that script in the math debugger.

#### 01_neuron

One neuron, forward only: y = tanh(wᵀ @ x).

```bash
python -m learn.debugger --lang en --example 01_neuron
```

[View code](examples/01_neuron.py)

#### 02_square

y = x \* x at x = 3: one tensor reached by two paths, dy/dx = 3 + 3.

```bash
python -m learn.debugger --lang en --example 02_square
```

[View code](examples/02_square.py)

#### 03_neuron_loss

One neuron and a squared error: loss = (tanh(wᵀ @ x) − t)².

```bash
python -m learn.debugger --lang en --example 03_neuron_loss
```

[View code](examples/03_neuron_loss.py)

#### 04_two_layers

Two Linear layers: ŷ = W2ᵀ @ [1; relu(W1ᵀ @ [1; x])], squared error.

```bash
python -m learn.debugger --lang en --example 04_two_layers
```

[View code](examples/04_two_layers.py)

#### 05_train_regression

Training a regression: ŷ = Wᵀ @ [1; X], squared error, three SGD steps.

```bash
python -m learn.debugger --lang en --example 05_train_regression
```

[View code](examples/05_train_regression.py)

#### 06_train_classification

Training a classifier: softmax over 3 classes, cross-entropy, three SGD steps.

```bash
python -m learn.debugger --lang en --example 06_train_classification
```

[View code](examples/06_train_classification.py)

#### 07_attention

One row of attention: a query becomes a context vector.

```bash
python -m learn.debugger --lang en --example 07_attention
```

[View code](examples/07_attention.py)

#### p01_ternary_weights

Ternary weights (BitNet b1.58): the forward uses W restricted to {−1, 0, +1}·γ.

```bash
python -m learn.debugger --lang en --example p01_ternary_weights
```

[View code](examples/p01_ternary_weights.py)

#### p02_distillation

Distillation (Hinton et al.): a student learns from a teacher's softened probabilities.

```bash
python -m learn.debugger --lang en --example p02_distillation
```

[View code](examples/p02_distillation.py)

#### p03_data_pruning

Data pruning with EL2N (Paul et al.): how hard is an example, early in training?

```bash
python -m learn.debugger --lang en --example p03_data_pruning
```

[View code](examples/p03_data_pruning.py)

#### p04_orthogonality

Orthogonality regularisation (He et al.): keep the columns of a table independent.

```bash
python -m learn.debugger --lang en --example p04_orthogonality
```

[View code](examples/p04_orthogonality.py)

#### p05_isotropy

Isotropy (Mickus et al.): do the vectors spread equally in every direction?

```bash
python -m learn.debugger --lang en --example p05_isotropy
```

[View code](examples/p05_isotropy.py)

#### p06_dimension_regularization

Training without negatives (Liu et al.): a dimension regulariser in place of negative sampling.

```bash
python -m learn.debugger --lang en --example p06_dimension_regularization
```

[View code](examples/p06_dimension_regularization.py)

#### p07_shift_conv

Shifts (Wu et al.; ShiftwiseConv, Li et al.): a convolution as a sum of shifted copies.

```bash
python -m learn.debugger --lang en --example p07_shift_conv
```

[View code](examples/p07_shift_conv.py)

#### p08_noise_pooling

Noise through pooling (Kim et al.): what a pooling of 4 pixels does to Gaussian noise.

```bash
python -m learn.debugger --lang en --example p08_noise_pooling
```

[View code](examples/p08_noise_pooling.py)

#### p09_self_supervised_denoising

Self-supervised denoising (Noise2Noise; Positive2Negative, Li et al.): no clean image needed.

```bash
python -m learn.debugger --lang en --example p09_self_supervised_denoising
```

[View code](examples/p09_self_supervised_denoising.py)

## 🔬 Research projects

Every 📄 paper above is a research project: pick one and answer it experimentally in two to
five days. Each asks whether an idea from recent papers buys quality for its compute. The
protocol, the report template and the grading are in [research questions](research/01_research_questions.ipynb),
which also holds two questions without a debugger script:

| Question | Data | |
|---|---|---|
| Does whitening weighted by word frequency beat uniform whitening? | *Flatland* | [Open notebook](research/01_research_questions.ipynb#q7) |
| Is gender a linear direction in the *Flatland* vectors, and which words lie along it? | *Flatland* | [Open notebook](research/01_research_questions.ipynb#q8) |

The measuring device shared by every answer: [View code](../learn/benchmark.py).
