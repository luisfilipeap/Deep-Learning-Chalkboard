"""The debugger's languages: English, Portuguese and Spanish.

Every sentence the debugger writes goes through :func:`T`, keyed by its
English text (as gettext does), with ``{placeholders}`` filled in afterwards::

    T("{n} is an input (a leaf of the graph)", n="x")

The examples of each language live in that language's folder of the project
(``DLCB-pt/exemplos/``...); a script opened from there speaks its language.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
LANGS = ("en", "pt", "es")
FOLDERS = {"en": "DLCB-en/examples", "pt": "DLCB-pt/exemplos", "es": "DLCB-es/ejemplos"}

_current = "en"


def set_language(lang: str) -> None:
    global _current
    if lang not in LANGS:
        raise ValueError(f"unknown language {lang!r}: choose one of {', '.join(LANGS)}")
    _current = lang


def language() -> str:
    return _current


def examples_dir(lang: Optional[str] = None) -> Path:
    """The folder of example scripts in ``lang`` (the current one by default)."""
    return ROOT / FOLDERS[lang or _current]


def language_of(path) -> Optional[str]:
    """The language of the folder ``path`` sits in (``DLCB-pt/...`` → ``"pt"``)."""
    parts = Path(path).resolve().parts
    for lang in LANGS:
        if f"DLCB-{lang}" in parts:
            return lang
    return None


def T(text: str, **fields) -> str:
    """``text`` in the current language, with its ``{fields}`` filled in."""
    text = CATALOG.get(_current, {}).get(text, text)
    return text.format(**fields) if fields else text


# English → (Portuguese, Spanish). A sentence missing here is shown in English;
# test/test_i18n.py checks that every T("...") in learn/ has both.
_PAIRS: Dict[str, tuple] = {
    # ---- the chalkboard: forward ----
    "{n} is an input (a leaf of the graph)": (
        "{n} é uma entrada (uma folha do grafo)",
        "{n} es una entrada (una hoja del grafo)"),
    " along axis {axis}": (" ao longo do eixo {axis}", " a lo largo del eje {axis}"),
    # ---- the chalkboard: the chain rule of each op ----
    "{n} = {a} @ {b}: {d} is {b}, applied on the right as @ {bt}": (
        "{n} = {a} @ {b}: {d} é {b}, aplicada à direita como @ {bt}",
        "{n} = {a} @ {b}: {d} es {b}, aplicada a la derecha como @ {bt}"),
    "{n} = {a} @ {b}: {d} is {a}, applied on the left as {at} @": (
        "{n} = {a} @ {b}: {d} é {a}, aplicada à esquerda como {at} @",
        "{n} = {a} @ {b}: {d} es {a}, aplicada a la izquierda como {at} @"),
    "{d} = 1 where {a} > 0, else 0": (
        "{d} = 1 onde {a} > 0, senão 0",
        "{d} = 1 donde {a} > 0, si no 0"),
    "{d} is softmax's Jacobian, diag({n}) − {n}{n}ᵀ, applied to {up}": (
        "{d} é o jacobiano do softmax, diag({n}) − {n}{n}ᵀ, aplicado a {up}",
        "{d} es el jacobiano del softmax, diag({n}) − {n}{n}ᵀ, aplicado a {up}"),
    "{up}, copied to every element": (
        "{up}, copiado para cada elemento",
        "{up}, copiado a cada elemento"),
    "{d}ᵢ = 1 for every element": (
        "{d}ᵢ = 1 para cada elemento",
        "{d}ᵢ = 1 para cada elemento"),
    "{up} / {count}, copied to every element": (
        "{up} / {count}, copiado para cada elemento",
        "{up} / {count}, copiado a cada elemento"),
    "{n} = (1/{count}) Σᵢ {a}ᵢ, so {d}ᵢ = 1/{count}: each of the {count} terms counts 1/{count}": (
        "{n} = (1/{count}) Σᵢ {a}ᵢ, logo {d}ᵢ = 1/{count}: cada um dos {count} termos conta 1/{count}",
        "{n} = (1/{count}) Σᵢ {a}ᵢ, así que {d}ᵢ = 1/{count}: cada uno de los {count} términos cuenta 1/{count}"),
    "{n} = transpose({a}): the gradient is transposed back": (
        "{n} = transpose({a}): o gradiente volta transposto",
        "{n} = transpose({a}): el gradiente vuelve transpuesto"),
    "{up}, reshaped back to {shape}": (
        "{up}, de volta ao formato {shape}",
        "{up}, de vuelta a la forma {shape}"),
    "reshape only moves values: each gets its own back": (
        "reshape só muda os valores de lugar: cada um recebe o seu de volta",
        "reshape solo cambia los valores de lugar: cada uno recibe el suyo de vuelta"),
    "piece {i} of {up}, cut along axis {axis}": (
        "pedaço {i} de {up}, cortado ao longo do eixo {axis}",
        "trozo {i} de {up}, cortado a lo largo del eje {axis}"),
    "{a} is piece {i} of {n}: it gets that piece of the gradient back": (
        "{a} é o pedaço {i} de {n}: recebe esse pedaço do gradiente de volta",
        "{a} es el trozo {i} de {n}: recibe ese trozo del gradiente de vuelta"),
    "piece {i}": ("pedaço {i}", "trozo {i}"),
    "no gradient flows: {names} is a constant": (
        "nenhum gradiente flui: {names} é uma constante",
        "no fluye ningún gradiente: {names} es una constante"),
    "no gradient flows: {names} are constants": (
        "nenhum gradiente flui: {names} são constantes",
        "no fluye ningún gradiente: {names} son constantes"),
    "⚠ the engine added ": ("⚠ a engine somou ", "⚠ el motor sumó "),
    " to {target}, not ": (" a {target}, e não ", " a {target}, no "),
    "result: ": ("resultado: ", "resultado: "),
    "so far: ": ("até agora: ", "hasta ahora: "),
    "accumulated: ": ("acumulado: ", "acumulado: "),
    # ---- the chalkboard: optimizer, seed, paths, end ----
    "[gradient descent: step against {d}, learning rate {lr}]": (
        "[descida do gradiente: passo contra {d}, taxa de aprendizado {lr}]",
        "[descenso de gradiente: paso contra {d}, tasa de aprendizaje {lr}]"),
    "Δ{n} = new − old: the optimizer's own rule (momentum, Adam, ...)": (
        "Δ{n} = novo − antigo: a regra do próprio otimizador (momentum, Adam, ...)",
        "Δ{n} = nuevo − anterior: la regla del propio optimizador (momentum, Adam, ...)"),
    "[the seed: {r} changes one-for-one with itself]": (
        "[a semente: {r} varia um para um consigo mesma]",
        "[la semilla: {r} varía uno a uno consigo misma]"),
    "path {k} of {n} into {name}: ": (
        "caminho {k} de {n} até {name}: ",
        "camino {k} de {n} hacia {name}: "),
    "all paths arrived, {d} is complete": (
        "todos os caminhos chegaram, {d} está completo",
        "llegaron todos los caminos, {d} está completo"),
    "{m} more to come, so +=, not =": (
        "faltam {m}, por isso +=, e não =",
        "faltan {m}, por eso +=, no ="),
    "the script stopped: {error}": ("o script parou: {error}", "el script se detuvo: {error}"),
    "the script ran to the end": ("o script rodou até o fim", "el script llegó hasta el final"),
    "it printed:": ("ele imprimiu:", "imprimió:"),
    "it printed nothing": ("ele não imprimiu nada", "no imprimió nada"),
    # ---- step titles ----
    "line {line}: ": ("linha {line}: ", "línea {line}: "),
    "FORWARD · line {line} — compute {name} ({what})": (
        "FORWARD · linha {line} — calcula {name} ({what})",
        "FORWARD · línea {line} — calcula {name} ({what})"),
    "input": ("entrada", "entrada"),
    "op '{op}'": ("op '{op}'", "op '{op}'"),
    "BACKWARD · line {line} — {r}.backward(): seed {seed} = 1": (
        "BACKWARD · linha {line} — {r}.backward(): semente {seed} = 1",
        "BACKWARD · línea {line} — {r}.backward(): semilla {seed} = 1"),
    "BACKWARD · line {line} — through {v}: no gradient flows": (
        "BACKWARD · linha {line} — por {v}: nenhum gradiente flui",
        "BACKWARD · línea {line} — por {v}: no fluye ningún gradiente"),
    "BACKWARD · line {line} — through {v} into {name}   (path {k} of {n})": (
        "BACKWARD · linha {line} — por {v} até {name}   (caminho {k} de {n})",
        "BACKWARD · línea {line} — por {v} hacia {name}   (camino {k} de {n})"),
    "UPDATE · line {line} — {n} ← {n} + Δ{n}": (
        "ATUALIZAÇÃO · linha {line} — {n} ← {n} + Δ{n}",
        "ACTUALIZACIÓN · línea {line} — {n} ← {n} + Δ{n}"),
    "STOPPED · {error}": ("PAROU · {error}", "SE DETUVO · {error}"),
    "STOPPED · line {line} — {error}": (
        "PAROU · linha {line} — {error}",
        "SE DETUVO · línea {line} — {error}"),
    "END · line {line} — the script ran to the end": (
        "FIM · linha {line} — o script rodou até o fim",
        "FIN · línea {line} — el script llegó hasta el final"),
    # ---- the screen ----
    "DL ChalkBoard · math debugger": (
        "DL ChalkBoard · debugger matemático",
        "DL ChalkBoard · depurador matemático"),
    "Next": ("Próximo", "Siguiente"),
    "Previous": ("Anterior", "Anterior"),
    "Play/Pause": ("Tocar/Pausar", "Reproducir/Pausar"),
    "Reset": ("Reiniciar", "Reiniciar"),
    "Quit": ("Sair", "Salir"),
    "Choose an example ({n}) ▾": ("Escolha um exemplo ({n}) ▾", "Elige un ejemplo ({n}) ▾"),
    "Choose another example script": ("Escolha outro script de exemplo", "Elige otro script de ejemplo"),
    "↺ Reset": ("↺ Reiniciar", "↺ Reiniciar"),
    "◀ Prev": ("◀ Anterior", "◀ Anterior"),
    "▶ Play": ("▶ Tocar", "▶ Reproducir"),
    "⏸ Pause": ("⏸ Pausar", "⏸ Pausar"),
    "Next ▶": ("Próximo ▶", "Siguiente ▶"),
    "Back to the first step (alt+r)": ("Voltar ao primeiro passo (alt+r)", "Volver al primer paso (alt+r)"),
    "Previous step (alt+←)": ("Passo anterior (alt+←)", "Paso anterior (alt+←)"),
    "Play / pause (alt+p)": ("Tocar / pausar (alt+p)", "Reproducir / pausar (alt+p)"),
    "Next step (alt+→)": ("Próximo passo (alt+→)", "Paso siguiente (alt+→)"),
    "Computational graph": ("Grafo computacional", "Grafo computacional"),
    " · {k} of {n}": (" · {k} de {n}", " · {k} de {n}"),
    "Chalkboard": ("Lousa", "Pizarrón"),
    "parameter": ("parâmetro", "parámetro"),
    "constant": ("constante", "constante"),
    "operation": ("operação", "operación"),
    "power": ("potência", "potencia"),
    "paths": ("caminhos", "caminos"),
    "This script creates no tensors.": (
        "Este script não cria nenhum tensor.",
        "Este script no crea ningún tensor."),
    "▶ playing": ("▶ tocando", "▶ reproduciendo"),
    "(showing the last run that worked)": (
        "(mostrando a última execução que funcionou)",
        "(mostrando la última ejecución que funcionó)"),
    "  · edited (not saved)": ("  · editado (não salvo)", "  · editado (sin guardar)"),
    "{name} has not been computed yet": (
        "{name} ainda não foi calculado",
        "{name} todavía no se ha calculado"),
    'no colours: pip install "textual[syntax]"': (
        'sem cores: pip install "textual[syntax]"',
        'sin colores: pip install "textual[syntax]"'),
    'For colours in the editor: pip install "textual[syntax]"': (
        'Para ter cores no editor: pip install "textual[syntax]"',
        'Para tener colores en el editor: pip install "textual[syntax]"'),
}

CATALOG: Dict[str, Dict[str, str]] = {
    "pt": {en: pair[0] for en, pair in _PAIRS.items()},
    "es": {en: pair[1] for en, pair in _PAIRS.items()},
}
