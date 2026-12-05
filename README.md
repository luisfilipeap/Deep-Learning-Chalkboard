# DL ChalkBoard

> *"What I cannot create, I do not understand.
> Know how to solve every problem that has been solved."*
> — Richard Feynman's blackboard at Caltech, at the time of his death (February 1988).

This project is built in that spirit, and its name comes from the Feynman's chalkboard: the surest
way to understand deep learning is to build it from scratch, one derivation at a time. Here, *from scratch* is meant literally — **NumPy is the only dependency
of the library, used only as an array computation backend**.


<p align="center">
  <img src="docs/feynman_blackboard.jpg" alt="Richard Feynman's blackboard at Caltech at the time of his death, February 1988. Top left: What I cannot create, I do not understand. Know how to solve every problem that has been solved." width="720">
</p>



<sub>**Photo:** *Richard Feynman's blackboard at time of his death*, 1988. Caltech Images
Collection, identifier 1.10-29. Courtesy of the Archives, California Institute of
Technology. Reproduced here for educational purposes; all rights remain with the Caltech
Archives and Special Collections.</sub>



## What is DL ChalkBoard?

DL ChalkBoard (`dlcb`) is a NumPy-only, CPU-only environment for learning how deep networks
— from an MLP to a BERT-style Transformer — are built and trained *from the autograd level
up*: no GPUs, no CUDA, no heavyweight framework. A chalkboard is the cheapest teaching tool
there is, and that is the point: **if you have a laptop, you have everything this project
needs**. It favours **clarity, reproducibility and inspectability** over raw performance. **Our engine is deliberately not meant to compete with PyTorch, TensorFlow, JAX or any other Deep Learning framework**.

Its real strength is that it makes the **learning machinery visible**. For
example, the didactic walkthrough turns the autograd engine inside out: it draws
the computational graph **vertically, the way `git log --graph` stacks commits**
(output on top, operands below), shows every node's forward value, then
**animates backpropagation step by step** — filling in each gradient with the
exact chain-rule formula used, all the way from the output seed back to the
inputs. The maths of training a network stops being a black box and becomes
something you can read line by line:

![Gradient-graph walkthrough](docs/demo.svg)

The same drawing scales up unchanged: a single `wᵀ @ x` op, or a whole stack of
`Linear` layers — it is always *a bigger graph of the same kind* (open
`04_two_layers` in `python -m learn.debugger` to see two layers chained together).

## Who is it for?

### For students

- **A democratic way to learn the maths.** See the full mathematics of training
  a network on any laptop — no GPU, CUDA, or cloud budget required. **The barrier to understanding deep learning becomes curiosity, not expensive hardware: the maths is the point, the hardware is not**.
- Study how a network is differentiated **from first principles**, seeing how a   `Tensor` stores its value, gradient, parent nodes, op label, and local   backward function.
- Watch the **computational graph** get built during the forward pass, and flow backward, one node at a time, with the chain-rule formula shown at each step.
- Connect mathematical formulas directly to executable NumPy code.

### For teaching

- Use the step-by-step walkthrough as a lecture artifact for courses on
  automatic differentiation, deep-learning fundamentals, and (as the higher
  layers land) Transformer models.
- Demonstrate each engine operation independently before assembling larger
  computations.
- Build exercises where students modify a single op or backward rule and
  immediately observe the effect on the gradients.
- Debug student implementations by comparing **analytic vs numerical**
  gradients.
- Write your own example script and step through it in the debugger
  (`python -m learn.debugger my_script.py --precision float32`).

### For researchers

- Validate that an idea is **mathematically and computationally sound** in a
  transparent setting before investing in a large-scale implementation.
- **Reproducibility:** one global seed (`dlcb.set_seed(0)`) makes a whole run
  repeatable end to end, with far fewer sources of randomness than large-scale
  GPU training.
- **Minimal stack:** only NumPy — no CUDA versions, GPU kernels, or distributed
  setup to reproduce, so experiments are easy to replicate on common hardware.
  Skip the infrastructure tax. Test fundamental "first-principles" hypotheses
  (e.g., alternative credit assignment, sparse topologies) instantly on **any machine**,
  without managing CUDA toolkits, dependency hell, or cluster allocations.
- **Full inspectability:** the entire computational path (values *and*
  gradients) is visible, which makes failures and learning dynamics easy to
  examine in small, controlled toy settings.
- **Precision control:** run the engine in float64 (stable, default) or
  float32/float16 to study the numerical behaviour of an idea.

## Requirements

- Python >= 3.8
- NumPy (the only runtime dependency)

## Setup

Create a virtual environment and install the dependencies:

```bash
# Create the virtual environment
python3 -m venv .venv

# Activate it
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows (PowerShell)

# Install the dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** if `python3 -m venv` fails with an `ensurepip is not available`
> error, your interpreter is missing the `venv` module. On Debian/Ubuntu install
> it with `apt install python3-venv`, or use a `pyenv`-managed Python.

### Check the install

```bash
pytest
```

Every test should pass (about ten seconds).

## Learning path (start here)

This project is meant to be *read and run* from the ground up. Everything a deep network does
eventually reduces to one idea: a graph of tensor operations through which gradients flow
backward. The three packages take you through that idea three times, each time asking more
of you — and a practical course walks them in this order:

| package | what you do there | how long |
|---|---|---|
| **`learn/`** | **Watch.** A terminal debugger that steps through small example scripts, drawing the computational graph and the maths of every forward and backward step | one sitting |
| **`exercises/`** | **Train.** Six notebooks, each a real model trained on real data: tabular classification, word embeddings, BERT, then image classification, detection and segmentation | one session each |
| **`research/`** | **Investigate.** Pick one of eight open questions and measure whether an idea from the literature buys accuracy for its FLOPs | 2–5 days |

Nothing here needs a GPU, an account, or a download: the whole path runs on the laptop you
installed it on.

### Step 1 — watch the gradient engine

`learn/` holds a math debugger for the terminal and a folder of short example scripts,
`learn/examples/`. Run it from the project root, with the virtual environment activated:

```bash
python -m learn.debugger                          # opens the menu on 01_neuron
python -m learn.debugger --example 03_neuron_loss
python -m learn.debugger my_script.py             # any script of yours
python -m learn.debugger --precision float32      # the engine's float dtype
```

Pick a script in the menu and follow it in three panels kept in sync: the script's
**code** (the current line highlighted), the **computational graph** the engine builds,
and the **chalkboard**, where the maths of each step is written out with the real
numbers. Like a debugger's *step over*, every tensor the script creates is one forward
step, top to bottom. There is a backward pass only where the script calls
`.backward()`: it starts on that line and walks the lines back up, one chain-rule step
per op. Every number comes from the engine itself.

| example | what to take away |
|---|---|
| `01_neuron` | the forward pass of one neuron, `y = tanh(wᵀ @ x)`, with the bias trick `x_0 = 1`; no `.backward()`, so no gradients |
| `02_square` | `y = x * x`: one tensor reached by two paths gets two contributions, 3 + 3 = 6 |
| `03_neuron_loss` | the same neuron with a squared-error loss; `loss.backward()` sends the chain rule back to the weights |
| `04_two_layers` | two `nn.Linear` layers: each is a matrix with the bias folded in as row 0, and backprop chains through both |
| `05_train_regression` | training on a batch of 4 samples (one per column): a loss per example, the cost `J` is their mean, and each `optimizer.step()` moves the weights against `∂J/∂W` |
| `06_train_classification` | the same for 3 classes: softmax down each column, cross-entropy as the mean of the per-example losses |

The code panel is an editor: change a number or a line and, a moment after you stop
typing, the script runs again and the graph and the chalkboard follow (edits stay in the
debugger; the file is not saved). On the chalkboard, values up to 4 × 4 are written out
as matrices, bigger ones by their space (`x ∈ ℝ⁵`).

`alt+→` next, `alt+←` previous, `alt+p` play/pause, `alt+r` reset, `ctrl+q` quit — these
work even while typing in the editor; outside it (`esc` leaves it) also `→`, `←`, `space`,
`r`. Click a node to find its line and maths. It needs
`textual[syntax]` (in `requirements.txt`, visualisation only).
Each example is also an ordinary script: `python -m learn.examples.01_neuron`.

### Step 2 — train real models

The six notebooks in `exercises/` are complete guided walkthroughs: nothing to fill in, the
maths beside the code, every model trained on real data on the CPU.

```bash
pip install jupyterlab                # not a runtime dependency; only the exercises need it
jupyter lab                           # then open exercises/q01_binary_classification.ipynb
```

- **q01–q03, text and tables** — an MLP on UCI Adult income, word2vec on *Flatland*,
  and a miniBERT pre-trained with masked language modelling.
- **q04–q06, images** — a CNN that classifies MNIST digits, a single-head grid detector
  that finds digits on a canvas, and a U-Net that segments ink on DIBCO document pages.

Details in [Exercises (Jupyter notebooks)](#exercises-jupyter-notebooks).

### Step 3 — investigate

Finally, `research/01_research_questions.ipynb` turns the engine into an instrument. Eight
open questions, each with the papers to read first; you pick **one** and spend two to five
days answering it experimentally, measuring **accuracy per FLOP** against the q01/q02
baselines. See [Research project](#research-project-pick-one-question).

The full testing reference is in
[Tests and didactic walkthroughs](#tests-and-didactic-walkthroughs).

## Usage

With the virtual environment activated, import the library from the project
root. The package directory is `dlcb` (the importable name),
while the distribution is named `dl-chalkboard`.

**The autograd engine.** Build an expression out of `Tensor`s and differentiate
it with `backward()`:

```python
from dlcb import engine as cpu

cpu.set_seed(0)                        # reproducible run

x = cpu.Tensor([[2.0], [-3.0]])        # input column vector (2, 1)
w = cpu.Tensor([[0.5], [1.5]])         # weight column vector (2, 1)
y = (w.T @ x).tanh()                   # forward pass: a tiny linear unit

y.backward()                           # reverse-mode autodiff
print(x.grad, w.grad)                  # gradients dy/dx, dy/dw
```

**An `nn.Linear` layer.** The first building block on top of the engine is in
place. It uses the column-vector "bias trick" (input augmented with `x_0 = 1`,
bias folded into row 0 of the weight), so a layer is just `Wᵀ @ x`:

```python
from dlcb import engine as cpu, nn

cpu.set_seed(0)

x = cpu.Tensor([[2.0], [-3.0]])        # input column vector (in_features, batch)
layer = nn.Linear(2, 4)                # weight is (in_features + 1, out_features)
y = layer(x).relu()                    # forward: relu(Wᵀ @ [1; x])

y.sum().backward()                     # gradients flow into layer.weight
print(layer.weight.grad)               # dL/dW (bias row included)
```

**A miniBERT.** Attention, the encoder and the masked-language-model head are built
from the same engine ops — no new backward rule anywhere. Activations are token-major,
`(batch, seq, d_model)`:

```python
import numpy as np
from dlcb import set_seed
from dlcb.transformer import BERTModel, BERTForMaskedLM, mask_tokens
from dlcb.loss import masked_lm_loss

set_seed(0)
bert = BERTModel(vocab_size=100, d_model=64, num_layers=2, num_heads=4, d_ff=256, max_len=32)
mlm = BERTForMaskedLM(bert, vocab_size=100)       # decoder tied to the token embeddings

ids = np.random.randint(5, 100, size=(8, 16))      # ids 0-4 are [PAD] [UNK] [CLS] [SEP] [MASK]
inputs, labels = mask_tokens(ids, mask_id=4, vocab_size=100)   # 15 %, then 80/10/10
loss = masked_lm_loss(mlm(inputs), labels)         # cross entropy on the masked tokens only
loss.backward()
```

`test/test_attention.py` and `test/test_model.py` check it five independent ways: against a
plain-NumPy reference written token by token, against properties the maths guarantees,
against finite differences for every parameter, against the masking recipe, and by
training it on a task that can only be solved by attending to the right tokens.

## Exercises (Jupyter notebooks)

The `exercises/` folder holds six **Jupyter notebooks**, each training a real model on real
data, with the theory rendered next to the code.

### Install the notebook dependencies

Jupyter is *not* a dependency of the library — it is only how the exercises are
delivered. With the virtual environment activated:

```bash
pip install jupyterlab
```

`matplotlib` comes with `requirements.txt`, for visualisation only: the notebooks plot
images and curves with it (Exercise 04 draws digits, filters and feature maps). The library
itself never imports it — `dlcb` computes with NumPy alone, and `setup.py` installs only
NumPy.

### Launch

Start Jupyter **from the project root** and open the first notebook:

```bash
jupyter lab                  # or: jupyter notebook
```

Then open `exercises/q01_binary_classification.ipynb`. Opening the `.ipynb` files directly in VS Code
(or any other notebook editor) works just as well — the first cell of every notebook puts
the project root on `sys.path`, so `import dlcb` resolves whether the kernel starts in
the project root or inside `exercises/`.

### The six exercises, in order

| # | Notebook | What you train |
|---|---|---|
| 01 | `q01_binary_classification.ipynb` | An MLP that classifies **UCI Adult** income: softmax, cross entropy, Adam, FLOPs (~8 s) |
| 02 | `q02_learn_embedding.ipynb` | **word2vec** on *Flatland* — skip-gram with negative sampling (~1.5 min) |
| 03 | `q03_bert_training.ipynb` | A **miniBERT** pre-trained with masked language modelling |
| 04 | `q04_image_classification.ipynb` | A **CNN** that classifies MNIST digits (`Conv2d`, `MaxPool2d`) |
| 05 | `q05_object_detection.ipynb` | A grid **detector** that finds and labels digits on a canvas, with an error analysis |
| 06 | `q06_image_segmentation.ipynb` | A **U-Net** that segments ink on DIBCO 2018 pages (`ConvTranspose2d`) |

Nothing to fill in: read a section, run its cell, and check the claim it makes. Each
section names the part of the *Neural Networks* lecture notes it puts to work. Datasets
download on first use and are checked by MD5.

## Research project (pick one question)

Once the exercises are done, `research/` turns the engine into an instrument. It holds
**eight open research questions** — the student picks **one** and spends two to five days
answering it experimentally, against the code this repository already contains.

```bash
jupyter lab                                  # then open:
research/01_research_questions.ipynb
```

They share one axis, the one the engine can measure about itself: **accuracy per FLOP**.
`dlcb/engine.py` counts the arithmetic it executes (`reset_flops()` / `flop_count()`),
so every question is a trade-off — *does this idea buy accuracy for its compute?* — rather
than the unanswerable *does this idea help?*. Three questions are on Adult (ternary
weights, distillation, data pruning) and five on the q02 word embeddings, all built on
papers from 2024 on (orthogonality regularisation, isotropy vs. clusters, training without
negatives, Zipfian whitening, linear representations). Each question is one sentence, the
papers to read, and what to measure.

The notebook also carries the **experimental protocol** the answers share (three seeds
minimum, mean ± standard deviation, never a claim inside the error bars, FLOPs reported
beside every score), the **report template**, and the **grading rubric**.

`research/benchmark.py` is the measuring device:

```python
from research.benchmark import run_adult, baseline_mlp, repeat, summarize

def my_variant(n_features):        # ← your idea goes here: any nn.Module
    return baseline_mlp(n_features)

rows  = repeat(lambda s: run_adult(baseline_mlp, seed=s, name="baseline"))
rows += repeat(lambda s: run_adult(my_variant, seed=s, name="my variant"))
print(summarize(rows, baseline="baseline"))   # mean ± std, FLOPs, and the delta
```

It runs the q01 loop (or the q02 one, via `run_sgns`) and returns the score *with* its
training and inference FLOPs, so students answering different questions
produce tables that can be read side by side. It is checked against the notebooks it
mirrors: `run_adult(baseline_mlp, seed=0)` reproduces q01's 0.8543 test accuracy and its
84,227,782,200 training FLOPs exactly.

## Tests and didactic walkthroughs

The project keeps two concerns cleanly apart:

1. **Software tests** (`test/`) — ordinary correctness checks (broadcasting,
   matmul, softmax, finite-difference gradient checks, the layers, the
   cross-layer chain rule). These only assert; they do not teach.
2. **Didactic tools** (`learn/`) — the terminal math debugger and its example
   scripts, which show what is happening internally: the computational graph
   and how reverse-mode autodiff propagates the chain rule back to the inputs.

First install the test dependency (already covered if you ran the setup above):

```bash
pip install pytest
```

### Run the software tests

```bash
pytest                                       # everything — all pass
pytest -v                                    # verbose, one line per test
pytest test/test_trace.py                    # the math debugger and its examples
```

Every test passes; any failure is a real problem.

### Run the math debugger

```bash
python -m learn.debugger                          # pick an example script in the menu
python -m learn.debugger --example 02_square      # open one directly
```

See [Step 1](#step-1--watch-the-gradient-engine) for what it shows.

> New here? Follow the [Learning path](#learning-path-start-here) above — it
> walks you through the math debugger first, since every other module is built
> on top of it.
