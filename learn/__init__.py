"""Didactic tools for DL ChalkBoard: a math debugger for the terminal, and the
measuring device of the research projects (``benchmark.py``).

Each language folder holds short example scripts (``DLCB-en/examples/``,
``DLCB-pt/exemplos/``, ``DLCB-es/ejemplos/``); the debugger runs one, records
what the engine does, and lets you step through it — code, graph and
chalkboard side by side, in that language (needs ``textual``)::

    python -m learn.debugger                          # pick an example in the menu
    python -m learn.debugger --example 02_square      # open one directly
    python -m learn.debugger --lang es                # in Spanish
    python -m learn.debugger my_script.py             # any script of yours

How it is built, each layer using only the ones above it:

- ``nodes.py``      — reading a graph node: name, kind, operands, value;
- ``rules.py``      — the chain rule of each op, as equations (a registry:
                      one function per op; ops without one get a generic line);
- ``chalkboard.py`` — lays an equation out as text, matrices in their shape;
- ``trace.py``      — runs a script and records what the engine does;
- ``debugger.py``   — the Textual screen that draws the recording;
- ``i18n.py``       — every sentence on screen, in English, Portuguese and Spanish.

Everything but ``debugger.py`` is plain Python, tested in ``test/test_trace.py``.
"""
