"""Event loop factory para o Uvicorn no Windows.

Motivação: ao recarregar a página (F5), o navegador aborta a conexão HTTP em
andamento. No Windows o ``ProactorEventLoop`` tenta encerrar o socket já
fechado pelo cliente e o handler padrão do asyncio imprime um traceback
ruidoso de ``ConnectionResetError`` (WinError 10054), originado em
``_ProactorBasePipeTransport._call_connection_lost``. A falha é inofensiva —
as requisições seguintes são atendidas normalmente — mas polui o terminal.

Este módulo instala um exception handler no loop que ignora **apenas** esse
caso específico (``ConnectionResetError`` durante o callback
``_call_connection_lost``) e delega todo o resto ao handler padrão, para não
mascarar erros reais.

Uso::

    python -m uvicorn servicos.app:app \\
        --loop servicos.loop_factory:quiet_loop_factory \\
        --host 127.0.0.1 --port 8000

Observação: para valores de ``--loop`` que não sejam os embutidos
(``auto``, ``asyncio``, ``uvloop``...), o Uvicorn usa a função importada
diretamente como ``loop_factory`` do ``asyncio.Runner``, por isso ela deve
ser uma factory de zero argumentos que devolve um loop pronto.
"""

from __future__ import annotations

import asyncio
import sys

_BENIGN_CALLBACK_TAG = "_call_connection_lost"


def _install_exception_handler(loop: asyncio.AbstractEventLoop) -> None:
    """Filtra o ruído de RST no fechamento de conexão do Proactor."""

    def handler(loop: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
        exc = context.get("exception")
        message = str(context.get("message", ""))
        if isinstance(exc, ConnectionResetError) and _BENIGN_CALLBACK_TAG in message:
            return
        loop.default_exception_handler(context)

    loop.set_exception_handler(handler)


def quiet_loop_factory() -> asyncio.AbstractEventLoop:
    """Cria o loop padrão da plataforma com o filtro de ConnectionResetError."""
    if sys.platform == "win32":
        loop = asyncio.ProactorEventLoop()
    else:
        loop = asyncio.SelectorEventLoop()

    _install_exception_handler(loop)
    return loop
