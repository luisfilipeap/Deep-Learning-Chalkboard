<div align="center">

# DL ChalkBoard

**Bem-vindas e bem-vindos** · 🇦🇴 🇧🇷 🇨🇻 🇬🇼 🇲🇿 🇵🇹 🇸🇹 🇹🇱

**Português** · [Español](../DLCB-es/README.md) · [🌐 English](../DLCB-en/README.md)

</div>

Deep learning construído do zero, uma derivação de cada vez: uma engine que usa só NumPy,
roda só na CPU e vai de um único neurônio até um Transformer no estilo do BERT. Todas as
atividades abaixo rodam num computador comum.

Os notebooks e os exemplos estão em português, com textos e comentários traduzidos; a engine
(`dlcb`) e as mensagens impressas pelo código continuam em inglês. Correções, traduções e
exemplos da sua região são bem-vindos: abra uma issue ou um pull request.

## 🛠️ Instalar e rodar

```bash
# 1. crie o ambiente
git clone https://github.com/luisfilipeap/BERT-cpu.git
cd BERT-cpu
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. execute
python -m learn.debugger --lang pt     # 🐞 debugger: escolha um exemplo no menu
jupyter lab                            # ✍️ notebooks de Praticar e 🔬 de pesquisa
pytest                                 # a suíte de testes: tudo deve passar
```

A engine (`dlcb`) depende só do NumPy; os outros pacotes de `requirements.txt` servem ao
debugger, aos notebooks e aos testes.

## 🗺️ Tópicos

Escolha um tópico e vá aonde quiser: **💡 Insight** abre um short no YouTube com uma ideia
algébrica ou geométrica do tópico, **⚙️ Engine** as linhas da `dlcb` que o calculam,
**🐞 Debugger** um script curto para percorrer passo a passo no debugger matemático do
terminal, **✍️ Praticar** um notebook que treina um modelo real com dados reais. Célula vazia
quer dizer que ainda não há nada daquele tipo para o tópico.

Linhas em cinza, com o selo *em breve*, são tópicos que ainda estão por vir.

### 🧱 Fundamentos

| Tópico | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Praticar |
|---|---|---|---|---|
| **Um neurônio e seu grafo**<br><sub>`y = tanh(wᵀ · x)`, operação por operação, enquanto o grafo computacional cresce</sub> | [<img src="../docs/NeuronInnerProductPT.gif" width="240" alt="Insight: o neurônio é só um vetor">](https://www.youtube.com/shorts/JefXT-gckg0) | [`Tensor`](../dlcb/engine.py#L342)<br>[`Tensor.tanh`](../dlcb/engine.py#L701) | [`01_neuron`](#01_neuron) |  |
| **Backpropagation**<br><sub>A regra da cadeia, passo a passo, da loss de volta até os pesos</sub> |  | [`Tensor.backward`](../dlcb/engine.py#L1009) | [`03_neuron_loss`](#03_neuron_loss) |  |
| **Gradientes que se somam**<br><sub>`y = x · x`: um tensor alcançado por dois caminhos, por isso seu gradiente é `3 + 3`</sub> |  | [`Tensor.__mul__`](../dlcb/engine.py#L545)<br>[`Tensor.__add__`](../dlcb/engine.py#L515) | [`02_square`](#02_square) |  |
| **Camadas totalmente conectadas**<br><sub>Um produto de matrizes com o bias incorporado aos pesos; duas camadas empilhadas com uma ReLU</sub> |  | [`nn.Linear`](../dlcb/nn.py#L133)<br>[`Tensor.__matmul__`](../dlcb/engine.py#L595)<br>[`Tensor.relu`](../dlcb/engine.py#L730) | [`04_two_layers`](#04_two_layers) | [q01 · Adult](exercicios/q01_binary_classification.ipynb) |
| **Loss e custo**<br><sub>Cada exemplo tem uma loss; o custo `J` é a média delas no batch</sub> |  | [`Tensor.mean`](../dlcb/engine.py#L885) | [`05_train_regression`](#05_train_regression) |  |
| **Descida do gradiente**<br><sub>`W ← W − lr · ∂J/∂W`, três passos de uma regressão: `J` cai a cada vez</sub> |  | [`SGD.step`](../dlcb/optim.py#L111) | [`05_train_regression`](#05_train_regression) |  |
| **Adam**<br><sub>Descida do gradiente com médias móveis do gradiente e do seu quadrado</sub> |  | [`Adam.step`](../dlcb/optim.py#L212) |  | [q01 · Adult](exercicios/q01_binary_classification.ipynb)<br>[q02 · Flatland](exercicios/q02_learn_embedding.ipynb) |
| **Regressão**<br><sub>Prever um número: um modelo linear, erro quadrático e três passos de descida do gradiente</sub> |  |  | [`05_train_regression`](#05_train_regression) |  |
| **Classificação**<br><sub>O softmax transforma scores em probabilidades; a entropia cruzada as avalia. A binária é o caso de duas classes</sub> |  |  | [`06_train_classification`](#06_train_classification) | [q01 · Adult](exercicios/q01_binary_classification.ipynb) |
| **Atenção**<br><sub>Os scores de uma query viram pesos, e os pesos um vetor de contexto</sub> |  | [`scaled_dot_product_attention`](../dlcb/attention.py#L57)<br>[`MultiHeadAttention`](../dlcb/attention.py#L235) | [`07_attention`](#07_attention) | [q03 · miniBERT](exercicios/q03_bert_training.ipynb) |
| $\color{gray}\textsf{Inicialização de pesos}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Xavier e He: escolher a escala inicial para o sinal não sumir nem explodir de camada em camada</sub> |  |  |  |  |
| $\color{gray}\textsf{Regularização}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Dropout e weight decay: impedir que a rede decore os dados de treino</sub> |  |  |  |  |
| $\color{gray}\textsf{Normalização}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>BatchNorm e LayerNorm: centrar e escalar as ativações, com média e variância</sub> |  |  |  |  |
| $\color{gray}\textsf{Redes recorrentes}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Um estado oculto levado de passo em passo: os mesmos pesos leem uma sequência inteira</sub> |  |  |  |  |
| $\color{gray}\textsf{Unidades de recorrência}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>LSTM e GRU: portões que decidem o que guardar e o que esquecer, para a memória durar</sub> |  |  |  |  |
| $\color{gray}\textsf{Backpropagation Through Time}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>A recorrência desdobrada num grafo longo; o gradiente volta por cada passo — e some ou explode</sub> |  |  |  |  |

### 💬 Linguagem

| Tópico | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Praticar |
|---|---|---|---|---|
| $\color{gray}\textsf{Tokenização}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Do texto aos ids: caracteres, palavras e subpalavras (BPE, WordPiece)</sub> |  |  |  |  |
| **Embeddings de palavras**<br><sub>word2vec aprendido com o texto de *Flatland*: uma tabela com um vetor por palavra</sub> |  | [`nn.Embedding`](../dlcb/nn.py#L202) |  | [q02 · Flatland](exercicios/q02_learn_embedding.ipynb) |
| $\color{gray}\textsf{Codificação posicional}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>A atenção não vê a ordem das palavras: senos e cossenos somados aos embeddings a devolvem</sub> |  |  |  |  |
| **BERT**<br><sub>Um miniBERT pré-treinado completando palavras mascaradas</sub> |  | [`TransformerEncoder`](../dlcb/transformer.py#L117)<br>[`BERTForMaskedLM`](../dlcb/transformer.py#L380) |  | [q03 · miniBERT](exercicios/q03_bert_training.ipynb) |

### 👁️ Visão

| Tópico | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Praticar |
|---|---|---|---|---|
| **Convolução e pooling**<br><sub>Um filtro pequeno desliza pela imagem e responde onde encontra seu padrão; o pooling guarda a resposta mais forte</sub> |  | [`Conv2d`](../dlcb/conv.py#L290)<br>[`MaxPool2d`](../dlcb/conv.py#L451) |  | [q04 · MNIST](exercicios/q04_image_classification.ipynb) |
| **Classificação de imagens**<br><sub>Uma rede convolucional que reconhece dígitos escritos à mão (MNIST): dos pixels a uma de dez classes</sub> |  |  |  | [q04 · MNIST](exercicios/q04_image_classification.ipynb) |
| **Detecção de objetos**<br><sub>Um detector no estilo YOLO que encontra e rotula dígitos espalhados numa imagem</sub> |  |  |  | [q05 · YOLO](exercicios/q05_object_detection.ipynb) |
| **Segmentação**<br><sub>Uma U-Net que separa a tinta do papel em documentos históricos</sub> |  | [`ConvTranspose2d`](../dlcb/conv.py#L368) |  | [q06 · U-Net](exercicios/q06_image_segmentation.ipynb) |
| $\color{gray}\textsf{Vision Transformer (ViT)}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Uma imagem cortada em patches e lida como uma sequência de tokens por um Transformer</sub> |  |  |  |  |

### 🚀 Avançados

| Tópico | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Praticar |
|---|---|---|---|---|
| $\color{gray}\textsf{Autoencoders}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Comprimir num código pequeno e reconstruir: o gargalo aprende o que importa</sub> |  |  |  |  |
| $\color{gray}\textsf{VAE}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Um código que é uma distribuição: amostrá-lo gera dados novos</sub> |  |  |  |  |
| $\color{gray}\textsf{GANs}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Um gerador e um discriminador em jogo: um falsifica, o outro aponta a falsificação</sub> |  |  |  |  |
| $\color{gray}\textsf{DDPM}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Difusão: aprender a tirar o ruído passo a passo e gerar partindo do ruído puro</sub> |  |  |  |  |
| $\color{gray}\textsf{GPT}$ <img src="https://img.shields.io/badge/em%20breve-lightgrey" alt="em breve"><br><sub>Um Transformer só de decoder que prevê o próximo token: atenção causal e geração de texto</sub> |  |  |  |  |

### 📄 Papers recentes

Cada ideia é montada com as peças da engine acima num script curto para o 🐞 debugger; **🔬 Pesquisar** abre um notebook com a pergunta, os artigos e um primeiro experimento.

| Paper | 🐞 Debugger | 🔬 Pesquisar |
|---|---|---|
| **Pesos ternários**<br>[*The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*](https://arxiv.org/abs/2402.17764)<br>Ma et al. · arXiv · 2024 | [`p01_ternary_weights`](#p01_ternary_weights) | [p01 · Adult](pesquisa/p01_ternary_weights.ipynb) |
| **Destilação**<br>[*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531)<br>Hinton et al. · arXiv · 2015 | [`p02_distillation`](#p02_distillation) | [p02 · Adult](pesquisa/p02_distillation.ipynb) |
| **Poda de dados**<br>[*Deep Learning on a Data Diet: Finding Important Examples Early in Training*](https://arxiv.org/abs/2107.07075)<br>Paul et al. · NeurIPS · 2021 | [`p03_data_pruning`](#p03_data_pruning) | [p03 · Adult](pesquisa/p03_data_pruning.ipynb) |
| **Regularização de ortogonalidade**<br>[*Preventing Dimensional Collapse in Self-Supervised Learning via Orthogonality Regularization*](https://arxiv.org/abs/2411.00392)<br>He et al. · NeurIPS · 2024 | [`p04_orthogonality`](#p04_orthogonality) | [p04 · Flatland](pesquisa/p04_orthogonality.ipynb) |
| **Isotropia vs. grupos**<br>[*Isotropy, Clusters, and Classifiers*](https://arxiv.org/abs/2402.03191)<br>Mickus et al. · ACL · 2024 | [`p05_isotropy`](#p05_isotropy) | [p05 · Flatland](pesquisa/p05_isotropy.ipynb) |
| **Treinar sem negativos**<br>[*Bypassing Skip-Gram Negative Sampling: Dimension Regularization as a More Efficient Alternative for Graph Embeddings*](https://arxiv.org/abs/2405.00172)<br>Liu et al. · KDD · 2025 | [`p06_dimension_regularization`](#p06_dimension_regularization) | [p06 · Flatland](pesquisa/p06_dimension_regularization.ipynb) |
| **Kernels pequenos, campos receptivos grandes**<br>[*ShiftwiseConv: Small Convolutional Kernel with Large Kernel Effect*](https://arxiv.org/abs/2401.12736)<br>Li et al. · CVPR · 2025 | [`p07_shift_conv`](#p07_shift_conv) | [p07 · MNIST](pesquisa/p07_shift_conv.ipynb) |
| **CNNs robustas a ruído**<br>[*Unlocking Noise-Resistant Vision: Key Architectural Secrets for Robust Models Against Gaussian Noise*](https://proceedings.mlr.press/v306/kim26w.html)<br>Kim et al. · ICML · 2026 | [`p08_noise_pooling`](#p08_noise_pooling) | [p08 · MNIST](pesquisa/p08_noise_pooling.ipynb) |
| **Remoção de ruído auto-supervisionada**<br>[*Positive2Negative: Breaking the Information-Lossy Barrier in Self-Supervised Single Image Denoising*](https://doi.org/10.1109/CVPR52734.2025.01670)<br>Li et al. · CVPR · 2025 | [`p09_self_supervised_denoising`](#p09_self_supervised_denoising) | [p09 · MNIST](pesquisa/p09_self_supervised_denoising.ipynb) |

### 🧮 Medindo o custo

| Tópico | 💡 Insight | ⚙️ Engine | 🐞 Debugger | ✍️ Praticar |
|---|---|---|---|---|
| **Contando FLOPs**<br><sub>O contador de todas as operações aritméticas que a engine executa; toda resposta de pesquisa o reporta</sub> |  | [`reset_flops`](../dlcb/engine.py#L115)<br>[`flop_count`](../dlcb/engine.py#L121)<br>[`benchmark`](../learn/benchmark.py) |  | [pesquisa 01](pesquisa/01_research_questions.ipynb)<br>[pesquisa 02](pesquisa/02_research_questions.ipynb) |

## 🐞 Comandos do debugger

Todo link da coluna Debugger chega aqui: o comando que abre aquele script no debugger matemático.

#### 01_neuron

Um neurônio, só o forward: y = tanh(wᵀ @ x).

```bash
python -m learn.debugger --lang pt --example 01_neuron
```

[Ver código](exemplos/01_neuron.py)

#### 02_square

y = x \* x em x = 3: um tensor alcançado por dois caminhos, dy/dx = 3 + 3.

```bash
python -m learn.debugger --lang pt --example 02_square
```

[Ver código](exemplos/02_square.py)

#### 03_neuron_loss

Um neurônio e um erro quadrático: loss = (tanh(wᵀ @ x) − t)².

```bash
python -m learn.debugger --lang pt --example 03_neuron_loss
```

[Ver código](exemplos/03_neuron_loss.py)

#### 04_two_layers

Duas camadas Linear: ŷ = W2ᵀ @ [1; relu(W1ᵀ @ [1; x])], erro quadrático.

```bash
python -m learn.debugger --lang pt --example 04_two_layers
```

[Ver código](exemplos/04_two_layers.py)

#### 05_train_regression

Treinando uma regressão: ŷ = Wᵀ @ [1; X], erro quadrático, três passos de SGD.

```bash
python -m learn.debugger --lang pt --example 05_train_regression
```

[Ver código](exemplos/05_train_regression.py)

#### 06_train_classification

Treinando um classificador: softmax em 3 classes, entropia cruzada, três passos de SGD.

```bash
python -m learn.debugger --lang pt --example 06_train_classification
```

[Ver código](exemplos/06_train_classification.py)

#### 07_attention

Uma linha de atenção: uma query vira um vetor de contexto.

```bash
python -m learn.debugger --lang pt --example 07_attention
```

[Ver código](exemplos/07_attention.py)

#### p01_ternary_weights

Pesos ternários (BitNet b1.58): o forward usa W restrito a {−1, 0, +1}·γ.

```bash
python -m learn.debugger --lang pt --example p01_ternary_weights
```

[Ver código](exemplos/p01_ternary_weights.py)

#### p02_distillation

Destilação (Hinton et al.): um aluno aprende com as probabilidades suavizadas de um professor.

```bash
python -m learn.debugger --lang pt --example p02_distillation
```

[Ver código](exemplos/p02_distillation.py)

#### p03_data_pruning

Poda de dados com EL2N (Paul et al.): quão difícil é um exemplo, no começo do treino?

```bash
python -m learn.debugger --lang pt --example p03_data_pruning
```

[Ver código](exemplos/p03_data_pruning.py)

#### p04_orthogonality

Regularização de ortogonalidade (He et al.): manter independentes as colunas de uma tabela.

```bash
python -m learn.debugger --lang pt --example p04_orthogonality
```

[Ver código](exemplos/p04_orthogonality.py)

#### p05_isotropy

Isotropia (Mickus et al.): os vetores se espalham igualmente em todas as direções?

```bash
python -m learn.debugger --lang pt --example p05_isotropy
```

[Ver código](exemplos/p05_isotropy.py)

#### p06_dimension_regularization

Treinar sem negativos (Liu et al.): um regularizador de dimensão no lugar da amostragem negativa.

```bash
python -m learn.debugger --lang pt --example p06_dimension_regularization
```

[Ver código](exemplos/p06_dimension_regularization.py)

#### p07_shift_conv

Deslocamentos (Wu et al.; ShiftwiseConv, Li et al.): uma convolução como soma de cópias deslocadas.

```bash
python -m learn.debugger --lang pt --example p07_shift_conv
```

[Ver código](exemplos/p07_shift_conv.py)

#### p08_noise_pooling

Ruído pelo pooling (Kim et al.): o que um pooling de 4 pixels faz com ruído gaussiano.

```bash
python -m learn.debugger --lang pt --example p08_noise_pooling
```

[Ver código](exemplos/p08_noise_pooling.py)

#### p09_self_supervised_denoising

Remoção de ruído auto-supervisionada (Noise2Noise; Positive2Negative, Li et al.): sem imagem limpa.

```bash
python -m learn.debugger --lang pt --example p09_self_supervised_denoising
```

[Ver código](exemplos/p09_self_supervised_denoising.py)

## 🔬 Projetos de pesquisa

Cada 📄 paper acima é um projeto de pesquisa: escolha um e responda experimentalmente em dois
a cinco dias. Cada um pergunta se uma ideia de artigos recentes compra qualidade pelo custo
computacional que tem. O protocolo, o modelo de relatório e a avaliação estão em
[perguntas de pesquisa](pesquisa/01_research_questions.ipynb), que também traz duas perguntas sem script no debugger:

| Pergunta | Dados | |
|---|---|---|
| O whitening ponderado pela frequência das palavras supera o whitening uniforme? | *Flatland* | [Abrir notebook](pesquisa/01_research_questions.ipynb#q7) |
| Gênero é uma direção linear nos vetores de *Flatland*, e quais palavras ficam ao longo dela? | *Flatland* | [Abrir notebook](pesquisa/01_research_questions.ipynb#q8) |

O instrumento de medida comum a todas as respostas: [Ver código](../learn/benchmark.py).
