"""Smoke tests for the initial package scaffold."""

import rag_eval_guard


def test_package_imports_with_version() -> None:
    assert isinstance(rag_eval_guard.__version__, str)
    assert rag_eval_guard.__version__ == "0.1.0"
