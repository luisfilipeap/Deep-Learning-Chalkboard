<div align="center">

# DL ChalkBoard

**Te damos la bienvenida** · 🇲🇽 🇬🇹 🇸🇻 🇭🇳 🇳🇮 🇨🇷 🇵🇦 🇨🇺 🇩🇴 🇵🇷 🇨🇴 🇻🇪 🇪🇨 🇵🇪 🇧🇴 🇵🇾 🇨🇱 🇦🇷 🇺🇾 🇬🇶 🇪🇸

[Português](../DLCB-pt/README.md) · **Español** · [🌐 English](../DLCB-en/README.md)

</div>

Deep learning construido desde cero, una derivación a la vez: un motor que usa solo NumPy,
funciona solo en la CPU y va de una sola neurona hasta un Transformer al estilo de BERT.
Todas las actividades de abajo funcionan en una computadora portátil común.

Los notebooks y los ejemplos están en español, con textos y comentarios traducidos; el motor
(`dlcb`) y los mensajes que imprime el código siguen en inglés. Las correcciones, traducciones
y ejemplos de tu región son bienvenidos: abre un issue o un pull request.

## 🛠️ Instalar y ejecutar

```bash
# 1. crea el entorno
git clone https://github.com/luisfilipeap/BERT-cpu.git
cd BERT-cpu
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. ejecuta
python -m learn.debugger --lang es     # 🐞 depurador: elige un ejemplo en el menú
jupyter lab                            # ✍️ notebooks de Practicar y 🔬 de investigación
pytest                                 # la batería de pruebas: todo debe pasar
```

El motor (`dlcb`) depende solo de NumPy; los demás paquetes de `requirements.txt` sirven
para el depurador, los notebooks y las pruebas.

## 🗺️ Temas

Elige un tema y ve adonde quieras: **💡 Insight** abre un short en YouTube con una idea
algebraica o geométrica del tema, **⚙️ Motor** las líneas de `dlcb` que lo calculan,
**🐞 Depurador** un script corto para recorrer paso a paso en el depurador matemático de la
terminal, **✍️ Practicar** un notebook que entrena un modelo real con datos reales. Una celda
vacía significa que todavía no hay nada de ese tipo para el tema.

Las filas en gris, con la etiqueta *próximamente*, son temas que todavía están por venir.

### 🧱 Fundamentos

| Tema | 💡 Insight | ⚙️ Motor | 🐞 Depurador | ✍️ Practicar |
|---|---|---|---|---|
| **Una neurona y su grafo**<br><sub>`y = tanh(wᵀ · x)`, operación por operación, mientras crece el grafo computacional</sub> | [<img src="../docs/NeuronInnerProductES.gif" width="140" alt="Insight: la neurona es solo un vector">](https://www.youtube.com/shorts/D36F8wEorbA) | [`Tensor`](../dlcb/engine.py#L342)<br>[`Tensor.tanh`](../dlcb/engine.py#L701) | [`01_neuron`](#01_neuron) |  |
| **Backpropagation**<br><sub>La regla de la cadena, paso a paso, desde la pérdida hasta los pesos</sub> |  | [`Tensor.backward`](../dlcb/engine.py#L1009) | [`03_neuron_loss`](#03_neuron_loss) |  |
| **Gradientes que se suman**<br><sub>`y = x · x`: un tensor alcanzado por dos caminos, por eso su gradiente es `3 + 3`</sub> |  | [`Tensor.__mul__`](../dlcb/engine.py#L545)<br>[`Tensor.__add__`](../dlcb/engine.py#L515) | [`02_square`](#02_square) |  |
| **Capas totalmente conectadas**<br><sub>Un producto de matrices con el sesgo incorporado a los pesos; dos capas apiladas con una ReLU</sub> |  | [`nn.Linear`](../dlcb/nn.py#L133)<br>[`Tensor.__matmul__`](../dlcb/engine.py#L595)<br>[`Tensor.relu`](../dlcb/engine.py#L730) | [`04_two_layers`](#04_two_layers) | [q01 · Adult](ejercicios/q01_binary_classification.ipynb) |
| **Pérdida y costo**<br><sub>Cada ejemplo tiene una pérdida; el costo `J` es su promedio en el lote</sub> |  | [`Tensor.mean`](../dlcb/engine.py#L885) | [`05_train_regression`](#05_train_regression) |  |
| **Descenso de gradiente**<br><sub>`W ← W − lr · ∂J/∂W`, tres pasos de una regresión: `J` baja cada vez</sub> |  | [`SGD.step`](../dlcb/optim.py#L111) | [`05_train_regression`](#05_train_regression) |  |
| **Adam**<br><sub>Descenso de gradiente con promedios móviles del gradiente y de su cuadrado</sub> |  | [`Adam.step`](../dlcb/optim.py#L212) |  | [q01 · Adult](ejercicios/q01_binary_classification.ipynb)<br>[q02 · Flatland](ejercicios/q02_learn_embedding.ipynb) |
| **Regresión**<br><sub>Predecir un número: un modelo lineal, error cuadrático y tres pasos de descenso de gradiente</sub> |  |  | [`05_train_regression`](#05_train_regression) |  |
| **Clasificación**<br><sub>El softmax convierte puntajes en probabilidades; la entropía cruzada los evalúa. La binaria es el caso de dos clases</sub> |  |  | [`06_train_classification`](#06_train_classification) | [q01 · Adult](ejercicios/q01_binary_classification.ipynb) |
| **Atención**<br><sub>Los puntajes de una consulta se vuelven pesos, y los pesos un vector de contexto</sub> |  | [`scaled_dot_product_attention`](../dlcb/attention.py#L57)<br>[`MultiHeadAttention`](../dlcb/attention.py#L235) | [`07_attention`](#07_attention) | [q03 · miniBERT](ejercicios/q03_bert_training.ipynb) |
| $\color{gray}\textsf{Inicialización de pesos}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Xavier y He: elegir la escala inicial para que la señal no se desvanezca ni explote de capa en capa</sub> |  |  |  |  |
| $\color{gray}\textsf{Regularización}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Dropout y weight decay: impedir que la red memorice los datos de entrenamiento</sub> |  |  |  |  |
| $\color{gray}\textsf{Normalización}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>BatchNorm y LayerNorm: centrar y escalar las activaciones, con media y varianza</sub> |  |  |  |  |
| $\color{gray}\textsf{Redes recurrentes}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Un estado oculto llevado de paso en paso: los mismos pesos leen una secuencia entera</sub> |  |  |  |  |
| $\color{gray}\textsf{Unidades de recurrencia}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>LSTM y GRU: compuertas que deciden qué guardar y qué olvidar, para que la memoria dure</sub> |  |  |  |  |
| $\color{gray}\textsf{Backpropagation Through Time}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>La recurrencia desplegada en un grafo largo; el gradiente vuelve por cada paso — y se desvanece o explota</sub> |  |  |  |  |

### 💬 Lenguaje

| Tema | 💡 Insight | ⚙️ Motor | 🐞 Depurador | ✍️ Practicar |
|---|---|---|---|---|
| $\color{gray}\textsf{Tokenización}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Del texto a los ids: caracteres, palabras y subpalabras (BPE, WordPiece)</sub> |  |  |  |  |
| **Embeddings de palabras**<br><sub>word2vec aprendido con el texto de *Flatland*: una tabla con un vector por palabra</sub> |  | [`nn.Embedding`](../dlcb/nn.py#L202) |  | [q02 · Flatland](ejercicios/q02_learn_embedding.ipynb) |
| $\color{gray}\textsf{Codificación posicional}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>La atención no ve el orden de las palabras: senos y cosenos sumados a los embeddings lo devuelven</sub> |  |  |  |  |
| **BERT**<br><sub>Un miniBERT preentrenado completando palabras enmascaradas</sub> |  | [`TransformerEncoder`](../dlcb/transformer.py#L117)<br>[`BERTForMaskedLM`](../dlcb/transformer.py#L380) |  | [q03 · miniBERT](ejercicios/q03_bert_training.ipynb) |

### 👁️ Visión

| Tema | 💡 Insight | ⚙️ Motor | 🐞 Depurador | ✍️ Practicar |
|---|---|---|---|---|
| **Convolución y pooling**<br><sub>Un filtro pequeño se desliza por la imagen y responde donde encuentra su patrón; el pooling guarda la respuesta más fuerte</sub> |  | [`Conv2d`](../dlcb/conv.py#L290)<br>[`MaxPool2d`](../dlcb/conv.py#L451) |  | [q04 · MNIST](ejercicios/q04_image_classification.ipynb) |
| **Clasificación de imágenes**<br><sub>Una red convolucional que reconoce dígitos escritos a mano (MNIST): de los píxeles a una de diez clases</sub> |  |  |  | [q04 · MNIST](ejercicios/q04_image_classification.ipynb) |
| **Detección de objetos**<br><sub>Un detector al estilo YOLO que encuentra y etiqueta dígitos dispersos en una imagen</sub> |  |  |  | [q05 · YOLO](ejercicios/q05_object_detection.ipynb) |
| **Segmentación**<br><sub>Una U-Net que separa la tinta del papel en documentos históricos</sub> |  | [`ConvTranspose2d`](../dlcb/conv.py#L368) |  | [q06 · U-Net](ejercicios/q06_image_segmentation.ipynb) |
| $\color{gray}\textsf{Vision Transformer (ViT)}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Una imagen cortada en parches y leída como una secuencia de tokens por un Transformer</sub> |  |  |  |  |

### 🚀 Avanzados

| Tema | 💡 Insight | ⚙️ Motor | 🐞 Depurador | ✍️ Practicar |
|---|---|---|---|---|
| $\color{gray}\textsf{Autoencoders}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Comprimir en un código pequeño y reconstruir: el cuello de botella aprende lo que importa</sub> |  |  |  |  |
| $\color{gray}\textsf{VAE}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Un código que es una distribución: muestrearlo genera datos nuevos</sub> |  |  |  |  |
| $\color{gray}\textsf{GANs}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Un generador y un discriminador en juego: uno falsifica, el otro detecta la falsificación</sub> |  |  |  |  |
| $\color{gray}\textsf{DDPM}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Difusión: aprender a quitar el ruido paso a paso y generar partiendo del ruido puro</sub> |  |  |  |  |
| $\color{gray}\textsf{GPT}$ <img src="https://img.shields.io/badge/pr%C3%B3ximamente-lightgrey" alt="próximamente"><br><sub>Un Transformer solo de decoder que predice el siguiente token: atención causal y generación de texto</sub> |  |  |  |  |

### 📄 Papers recientes

Cada idea se arma con las piezas del motor de arriba en un script corto para el 🐞 depurador; **🔬 Investigar** abre un notebook con la pregunta, los artículos y un primer experimento.

| Paper | 🐞 Depurador | 🔬 Investigar |
|---|---|---|
| **Pesos ternarios**<br>[*The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*](https://arxiv.org/abs/2402.17764)<br>Ma et al. · arXiv · 2024 | [`p01_ternary_weights`](#p01_ternary_weights) | [p01 · Adult](investigacion/p01_ternary_weights.ipynb) |
| **Destilación**<br>[*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531)<br>Hinton et al. · arXiv · 2015 | [`p02_distillation`](#p02_distillation) | [p02 · Adult](investigacion/p02_distillation.ipynb) |
| **Poda de datos**<br>[*Deep Learning on a Data Diet: Finding Important Examples Early in Training*](https://arxiv.org/abs/2107.07075)<br>Paul et al. · NeurIPS · 2021 | [`p03_data_pruning`](#p03_data_pruning) | [p03 · Adult](investigacion/p03_data_pruning.ipynb) |
| **Regularización de ortogonalidad**<br>[*Preventing Dimensional Collapse in Self-Supervised Learning via Orthogonality Regularization*](https://arxiv.org/abs/2411.00392)<br>He et al. · NeurIPS · 2024 | [`p04_orthogonality`](#p04_orthogonality) | [p04 · Flatland](investigacion/p04_orthogonality.ipynb) |
| **Isotropía vs. grupos**<br>[*Isotropy, Clusters, and Classifiers*](https://arxiv.org/abs/2402.03191)<br>Mickus et al. · ACL · 2024 | [`p05_isotropy`](#p05_isotropy) | [p05 · Flatland](investigacion/p05_isotropy.ipynb) |
| **Entrenar sin negativos**<br>[*Bypassing Skip-Gram Negative Sampling: Dimension Regularization as a More Efficient Alternative for Graph Embeddings*](https://arxiv.org/abs/2405.00172)<br>Liu et al. · KDD · 2025 | [`p06_dimension_regularization`](#p06_dimension_regularization) | [p06 · Flatland](investigacion/p06_dimension_regularization.ipynb) |
| **Kernels pequeños, campos receptivos grandes**<br>[*ShiftwiseConv: Small Convolutional Kernel with Large Kernel Effect*](https://arxiv.org/abs/2401.12736)<br>Li et al. · CVPR · 2025 | [`p07_shift_conv`](#p07_shift_conv) | [p07 · MNIST](investigacion/p07_shift_conv.ipynb) |
| **CNN robustas al ruido**<br>[*Unlocking Noise-Resistant Vision: Key Architectural Secrets for Robust Models Against Gaussian Noise*](https://proceedings.mlr.press/v306/kim26w.html)<br>Kim et al. · ICML · 2026 | [`p08_noise_pooling`](#p08_noise_pooling) | [p08 · MNIST](investigacion/p08_noise_pooling.ipynb) |
| **Eliminación de ruido autosupervisada**<br>[*Positive2Negative: Breaking the Information-Lossy Barrier in Self-Supervised Single Image Denoising*](https://doi.org/10.1109/CVPR52734.2025.01670)<br>Li et al. · CVPR · 2025 | [`p09_self_supervised_denoising`](#p09_self_supervised_denoising) | [p09 · MNIST](investigacion/p09_self_supervised_denoising.ipynb) |

### 🧮 Medir el costo

| Tema | 💡 Insight | ⚙️ Motor | 🐞 Depurador | ✍️ Practicar |
|---|---|---|---|---|
| **Contar FLOPs**<br><sub>El contador de todas las operaciones aritméticas que ejecuta el motor; toda respuesta de investigación lo reporta</sub> |  | [`reset_flops`](../dlcb/engine.py#L115)<br>[`flop_count`](../dlcb/engine.py#L121)<br>[`benchmark`](../learn/benchmark.py) |  | [investigación 01](investigacion/01_research_questions.ipynb)<br>[investigación 02](investigacion/02_research_questions.ipynb) |

## 🐞 Comandos del depurador

Cada enlace de la columna Depurador llega aquí: el comando que abre ese script en el depurador matemático.

#### 01_neuron

Una neurona, solo el forward: y = tanh(wᵀ @ x).

```bash
python -m learn.debugger --lang es --example 01_neuron
```

[Ver código](ejemplos/01_neuron.py)

#### 02_square

y = x \* x en x = 3: un tensor alcanzado por dos caminos, dy/dx = 3 + 3.

```bash
python -m learn.debugger --lang es --example 02_square
```

[Ver código](ejemplos/02_square.py)

#### 03_neuron_loss

Una neurona y un error cuadrático: loss = (tanh(wᵀ @ x) − t)².

```bash
python -m learn.debugger --lang es --example 03_neuron_loss
```

[Ver código](ejemplos/03_neuron_loss.py)

#### 04_two_layers

Dos capas Linear: ŷ = W2ᵀ @ [1; relu(W1ᵀ @ [1; x])], error cuadrático.

```bash
python -m learn.debugger --lang es --example 04_two_layers
```

[Ver código](ejemplos/04_two_layers.py)

#### 05_train_regression

Entrenar una regresión: ŷ = Wᵀ @ [1; X], error cuadrático, tres pasos de SGD.

```bash
python -m learn.debugger --lang es --example 05_train_regression
```

[Ver código](ejemplos/05_train_regression.py)

#### 06_train_classification

Entrenar un clasificador: softmax sobre 3 clases, entropía cruzada, tres pasos de SGD.

```bash
python -m learn.debugger --lang es --example 06_train_classification
```

[Ver código](ejemplos/06_train_classification.py)

#### 07_attention

Una fila de atención: una consulta se convierte en un vector de contexto.

```bash
python -m learn.debugger --lang es --example 07_attention
```

[Ver código](ejemplos/07_attention.py)

#### p01_ternary_weights

Pesos ternarios (BitNet b1.58): el forward usa W restringido a {−1, 0, +1}·γ.

```bash
python -m learn.debugger --lang es --example p01_ternary_weights
```

[Ver código](ejemplos/p01_ternary_weights.py)

#### p02_distillation

Destilación (Hinton et al.): un alumno aprende de las probabilidades suavizadas de un profesor.

```bash
python -m learn.debugger --lang es --example p02_distillation
```

[Ver código](ejemplos/p02_distillation.py)

#### p03_data_pruning

Poda de datos con EL2N (Paul et al.): ¿qué tan difícil es un ejemplo, al inicio del entrenamiento?

```bash
python -m learn.debugger --lang es --example p03_data_pruning
```

[Ver código](ejemplos/p03_data_pruning.py)

#### p04_orthogonality

Regularización de ortogonalidad (He et al.): mantener independientes las columnas de una tabla.

```bash
python -m learn.debugger --lang es --example p04_orthogonality
```

[Ver código](ejemplos/p04_orthogonality.py)

#### p05_isotropy

Isotropía (Mickus et al.): ¿los vectores se dispersan igual en todas las direcciones?

```bash
python -m learn.debugger --lang es --example p05_isotropy
```

[Ver código](ejemplos/p05_isotropy.py)

#### p06_dimension_regularization

Entrenar sin negativos (Liu et al.): un regularizador de dimensión en lugar del muestreo negativo.

```bash
python -m learn.debugger --lang es --example p06_dimension_regularization
```

[Ver código](ejemplos/p06_dimension_regularization.py)

#### p07_shift_conv

Desplazamientos (Wu et al.; ShiftwiseConv, Li et al.): una convolución como suma de copias desplazadas.

```bash
python -m learn.debugger --lang es --example p07_shift_conv
```

[Ver código](ejemplos/p07_shift_conv.py)

#### p08_noise_pooling

Ruido a través del pooling (Kim et al.): qué le hace un pooling de 4 píxeles al ruido gaussiano.

```bash
python -m learn.debugger --lang es --example p08_noise_pooling
```

[Ver código](ejemplos/p08_noise_pooling.py)

#### p09_self_supervised_denoising

Eliminación de ruido autosupervisada (Noise2Noise; Positive2Negative, Li et al.): sin imagen limpia.

```bash
python -m learn.debugger --lang es --example p09_self_supervised_denoising
```

[Ver código](ejemplos/p09_self_supervised_denoising.py)

## 🔬 Proyectos de investigación

Cada 📄 paper de arriba es un proyecto de investigación: elige uno y respóndelo de forma
experimental en dos a cinco días. Cada uno pregunta si una idea de artículos recientes compra
calidad a cambio de su costo de cómputo. El protocolo, la plantilla del informe y la
evaluación están en [preguntas de investigación](investigacion/01_research_questions.ipynb), que también trae dos preguntas sin script en el depurador:

| Pregunta | Datos | |
|---|---|---|
| ¿El blanqueamiento ponderado por la frecuencia de las palabras supera al blanqueamiento uniforme? | *Flatland* | [Abrir notebook](investigacion/01_research_questions.ipynb#q7) |
| ¿El género es una dirección lineal en los vectores de *Flatland*, y qué palabras quedan a lo largo de ella? | *Flatland* | [Abrir notebook](investigacion/01_research_questions.ipynb#q8) |

El instrumento de medición que comparten todas las respuestas: [Ver código](../learn/benchmark.py).
