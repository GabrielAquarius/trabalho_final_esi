"""Testes automatizados do loop factory do Windows (filtro de ConnectionResetError)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from servicos.loop_factory import _install_exception_handler, quiet_loop_factory


class _FakeLoop:
    """Loop mínimo que registra o handler instalado e os repasses ao handler padrão."""

    def __init__(self) -> None:
        self.handler = None
        self.forwarded: list[dict] = []

    def set_exception_handler(self, handler) -> None:
        self.handler = handler

    def default_exception_handler(self, context: dict) -> None:
        self.forwarded.append(context)


def _benign_context() -> dict:
    return {
        "message": "Exception in callback _ProactorBasePipeTransport._call_connection_lost()",
        "exception": ConnectionResetError(10054, "Foi forçado o cancelamento de uma conexão existente pelo host remoto"),
    }


def test_handler_ignora_rst_durante_connection_lost() -> None:
    loop = _FakeLoop()
    _install_exception_handler(loop)
    assert loop.handler is not None

    loop.handler(loop, _benign_context())

    assert loop.forwarded == []


def test_handler_repassa_erro_com_origem_diferente() -> None:
    loop = _FakeLoop()
    _install_exception_handler(loop)
    assert loop.handler is not None

    context = dict(_benign_context(), message="Exception in callback outro_callback()")
    loop.handler(loop, context)

    assert loop.forwarded == [context]


def test_handler_repassa_excecao_de_outro_tipo() -> None:
    loop = _FakeLoop()
    _install_exception_handler(loop)
    assert loop.handler is not None

    context = {"message": _benign_context()["message"], "exception": ValueError("erro real")}
    loop.handler(loop, context)

    assert loop.forwarded == [context]


def test_factory_cria_loop_com_handler_instalado() -> None:
    loop = quiet_loop_factory()
    try:
        assert loop.get_exception_handler() is not None
    finally:
        loop.close()
