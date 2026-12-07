"""Testes automatizados da interface Streamlit (interface/app.py)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent / "app.py"


def test_streamlit_app_renders_without_exception() -> None:
    """Garante que o app Streamlit inicializa sem exceções mesmo com a API offline."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.title) >= 1
    assert "Predição de Inadimplência" in at.title[0].value
    assert len(at.tabs) == 3
