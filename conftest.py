"""Ensures the project root is on ``sys.path`` so ``import dlcb`` works.

Pytest inserts the directory containing the first ``conftest.py`` it finds
(the rootdir) onto ``sys.path``; placing this file at the project root makes the
``dlcb`` package importable from the tests without installing it.
"""

import pytest


@pytest.fixture(autouse=True)
def _english():
    """Every test starts in English (the debugger's language is module state)."""
    from learn.i18n import set_language
    set_language("en")
    yield
    set_language("en")
