"""Poda de datos con EL2N (Paul et al.): ¿qué tan difícil es un ejemplo, al inicio del entrenamiento?

EL2N = ‖softmax(z) − y‖₂, la distancia entre las probabilidades predichas y la etiqueta
one-hot. Los ejemplos fáciles quedan cerca de 0, los difíciles o mal etiquetados llegan a
√2. La poda de datos conserva una fracción del conjunto de entrenamiento elegida por este
puntaje. Calcularlo solo requiere el forward: nada aquí llama a .backward().
"""

from dlcb import engine as cpu

W = cpu.Tensor([[0.5, -0.5], [1.0, -1.0], [-0.5, 0.5]], requires_grad=False)   # un modelo tras unas pocas épocas: fila del sesgo + 2 features -> 2 clases
X = cpu.Tensor([[1.0, 1.0], [2.0, -0.5], [-1.0, 0.5]], requires_grad=False)    # dato: dos ejemplos, uno por columna (x_0 = 1)
Y = cpu.Tensor([[1.0, 1.0], [0.0, 0.0]], requires_grad=False)                  # etiquetas one-hot: ambos son de la clase 0

P = (W.T @ X).softmax(axis=0)
el2n = ((P - Y) ** 2).sum(axis=0) ** 0.5

print("P(class 0) =", P.data[0].round(3))
print("EL2N =", el2n.data.round(3))
