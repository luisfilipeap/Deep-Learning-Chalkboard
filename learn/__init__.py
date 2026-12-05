"""Didactic tools for DL ChalkBoard: a math debugger for the terminal.

``learn/examples/`` holds short scripts that use the engine; the debugger runs
one, records what the engine does, and lets you step through it — code, graph
and chalkboard side by side (needs ``textual``)::

    python -m learn.debugger                          # pick an example in the menu
    python -m learn.debugger --example 02_square      # open one directly
    python -m learn.debugger my_script.py             # any script of yours

How it is built, each layer using only the ones above it:

- ``nodes.py``      — reading a graph node: name, kind, operands, value;
- ``rules.py``      — the chain rule of each op, as equations (a registry:
                      one function per op; ops without one get a generic line);
- ``chalkboard.py`` — lays an equation out as text, matrices in their shape;
- ``trace.py``      — runs a script and records what the engine does;
- ``debugger.py``   — the Textual screen that draws the recording.

Everything but ``debugger.py`` is plain Python, tested in ``test/test_trace.py``.
"""
