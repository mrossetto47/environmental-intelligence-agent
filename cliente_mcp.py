"""Descoberta e execução das ferramentas do servidor MCP local."""

import asyncio
import json
import sys
from pathlib import Path

from anyio import BrokenResourceError, ClosedResourceError, EndOfStream
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.shared.exceptions import McpError
from mcp.types import CallToolResult, TextContent

SERVIDOR = Path(__file__).resolve().with_name("servidor_mcp.py")
TIMEOUT_MCP = 20.0


class MCPIndisponivelError(RuntimeError):
    """Não foi possível carregar as ferramentas MCP exigidas."""


def _falha_comunicacao(exc: Exception) -> bool:
    # AnyIO pode agrupar falhas de subprocesso/sessão em ExceptionGroup.
    if isinstance(exc, ExceptionGroup):
        return all(_falha_comunicacao(e) for e in exc.exceptions)
    return isinstance(exc, (
        OSError, McpError, BrokenResourceError, ClosedResourceError, EndOfStream,
    ))


async def _executar_com_limite(requisicao, executar):
    """Intercepta somente a chamada MCP; não altera os argumentos nem calcula."""
    try:
        async with asyncio.timeout(TIMEOUT_MCP):
            return await executar(requisicao)
    except TimeoutError:
        codigo = "mcp_timeout"
        mensagem = "A comunicação com o servidor MCP excedeu o tempo limite."
    except Exception as exc:
        if not _falha_comunicacao(exc):
            raise  # Não esconder erros inesperados de programação.
        codigo = "mcp_connection_error"
        mensagem = "Não foi possível comunicar com o servidor MCP."

    # Erro produzido pelo CLIENTE e identificado como tal; não é resultado
    # estatístico do servidor. O adaptador o converte em ToolMessage de erro.
    erro = {
        "ok": False,
        "fonte": "cliente MCP local",
        "erro": {"codigo": codigo, "mensagem": mensagem},
    }
    return CallToolResult(
        isError=True, content=[TextContent(type="text", text=json.dumps(erro))]
    )


async def carregar_ferramentas_mcp(servidor: Path = SERVIDOR):
    """Descobre as tools via MCP stdio e devolve as ferramentas adaptadas."""
    caminho = Path(servidor).resolve()
    if not caminho.is_file():
        raise MCPIndisponivelError("O script do servidor MCP não foi encontrado.")

    cliente = MultiServerMCPClient(
        {
            "estatisticas": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(caminho)],
            }
        },
        tool_interceptors=[_executar_com_limite],
        handle_tool_errors=True,
    )
    try:
        async with asyncio.timeout(TIMEOUT_MCP):
            ferramentas = await cliente.get_tools()
    except TimeoutError as exc:
        raise MCPIndisponivelError("Tempo limite na descoberta MCP.") from exc
    except Exception as exc:
        if not _falha_comunicacao(exc):
            raise
        raise MCPIndisponivelError("Falha de comunicação na descoberta MCP.") from exc

    if [f.name for f in ferramentas] != ["resumir_serie"]:
        raise MCPIndisponivelError("O servidor não disponibilizou a ferramenta esperada.")
    return ferramentas


def ler_envelope_mcp(mensagem):
    """Lê a representação estruturada ou o bloco textual JSON do MCP."""
    if isinstance(mensagem.artifact, dict):
        estruturado = mensagem.artifact.get("structured_content")
        if isinstance(estruturado, dict):
            return estruturado
    conteudo = mensagem.content
    if isinstance(conteudo, list) and len(conteudo) == 1:
        conteudo = conteudo[0].get("text") if isinstance(conteudo[0], dict) else None
    if isinstance(conteudo, str):
        try:
            valor = json.loads(conteudo)
            if isinstance(valor, dict):
                return valor
        except ValueError:
            pass
    return None


