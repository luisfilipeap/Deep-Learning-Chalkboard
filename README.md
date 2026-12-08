<div align="center">

# DL ChalkBoard

[![Tests](https://github.com/luisfilipeap/Deep-Learning-Chalkboard/actions/workflows/tests.yml/badge.svg)](https://github.com/luisfilipeap/Deep-Learning-Chalkboard/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/github/license/luisfilipeap/Deep-Learning-Chalkboard)](LICENSE)
[![Release](https://img.shields.io/github/v/release/luisfilipeap/Deep-Learning-Chalkboard)](https://github.com/luisfilipeap/Deep-Learning-Chalkboard/releases)
![Python](https://img.shields.io/badge/python-%E2%89%A53.8-blue)
![dlcb engine: NumPy only](https://img.shields.io/badge/dlcb%20engine-NumPy%20only-informational)
![Languages](https://img.shields.io/badge/languages-PT%20%C2%B7%20ES%20%C2%B7%20EN-green)

### 💡 Insights on Chalkboard

<table>
  <tr>
    <td><a href="https://www.youtube.com/shorts/JefXT-gckg0"><img src="docs/NeuronInnerProductPT.gif" alt="Insight on Chalkboard, in Portuguese: the artificial neuron is just a vector. The neuron diagram becomes the weight vector w and the input x̃ with x0 = 1 for the bias; z = wᵀx̃ and ŷ = tanh(z); then x̃ turns around w and the output follows cos θ." width="260"></a></td>
    <td><a href="https://www.youtube.com/shorts/D36F8wEorbA"><img src="docs/NeuronInnerProductES.gif" alt="Insight on Chalkboard, in Spanish: the artificial neuron is just a vector. The neuron diagram becomes the weight vector w and the input x̃ with x0 = 1 for the bias; z = wᵀx̃ and ŷ = tanh(z); then x̃ turns around w and the output follows cos θ." width="260"></a></td>
    <td><a href="https://www.youtube.com/shorts/EUZf-s6URPU"><img src="docs/NeuronInnerProductEN.gif" alt="Insight on Chalkboard, in English: the artificial neuron is just a vector. The neuron diagram becomes the weight vector w and the input x̃ with x0 = 1 for the bias; z = wᵀx̃ and ŷ = tanh(z); then x̃ turns around w and the output follows cos θ." width="260"></a></td>
  </tr>
</table>

*Short vertical videos, one algebraic or geometric insight each, drawn on the same chalkboard.
Here: **the artificial neuron is just a vector** — its output measures how well the input
aligns with the weights. Made with Manim; the GIFs are quick previews: click one to watch
the video in that language.*

### 🐞 The math debugger

<img src="docs/debugger_03_neuron_loss_en.gif" alt="The DL ChalkBoard math debugger stepping through 03_neuron_loss: the forward pass builds the graph, then the backward pass writes the chain rule on the chalkboard from the loss back to the weights." width="900">

*A terminal debugger for the autograd engine: code, computational graph and chalkboard
move together — the engine's real numbers at every step.*<br>
`python -m learn.debugger --lang en` — pick one of the book's examples, or open your own script.

### ⚙️ Engine inspection

<img src="docs/engine_inspection.gif" alt="A tour of dlcb/engine.py in a dark editor: the comments are drawn like a blackboard — the computational graph with its forward and backward arrows, the shapes of the matmul gradients, tanh and ReLU plotted with their derivatives, the three steps of the backward pass, and the bias trick." width="860">

*The engine's source reads like a lecture: every op carries its ASCII diagram, its local
derivative and the shapes that make the chain rule fit, with the papers it builds on. The
catalogues link each concept straight to the lines of [`dlcb/engine.py`](dlcb/engine.py)
that do the work.*

### ✍️ Practice

<img src="docs/practice_q06_segmentation.gif" alt="The Jupyter notebook of Exercise 06, scrolled: the task (a handwritten page and its ink mask), the U-Net written with dlcb, the training loop printing its loss as it falls over 700 steps, the result on a test page, and the precision, recall and F-measure of every page." width="720">

*Jupyter notebooks where you train real models with the engine — classification, word
embeddings, a miniBERT, MNIST, a YOLO-style detector and a U-Net — then measure them and
read their errors. Here: Exercise 06 learning to separate the ink from the paper of
handwritten historical pages (H-DIBCO 2018).*

### 🇧🇷 [Português](DLCB-pt/README.md) · 🇪🇸 [Español](DLCB-es/README.md) · 🌐 [English](DLCB-en/README.md)

</div>

> *"What I cannot create, I do not understand.
> Know how to solve every problem that has been solved."*
> — Richard Feynman's blackboard at Caltech, at the time of his death (February 1988).

This project is built in that spirit, and its name comes from the Feynman's chalkboard: the surest
way to understand deep learning is to build it from scratch, one derivation at a time. Here, *from scratch* is meant literally — **NumPy is the only dependency
of the library, used only as an array computation backend**.
