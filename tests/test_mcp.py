"""Testes determinísticos, inclusive subprocessos MCP reais (sem LLM/API)."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain.messages import AIMessage, ToolMessage
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

from agente import criar_agente, consultar
from cliente_mcp import (
    MCPIndisponivelError, SERVIDOR, carregar_ferramentas_mcp,
    ler_envelope_mcp as envelope,
)
from servidor_mcp import resumir_serie
from validar_mcp_agente import inspecionar
from validar_agente import resposta_controlada


async def chamar(tool, valores):
    # Use ToolCall (não apenas dict de argumentos) para obter ToolMessage,
    # incluindo status, id e artifact retornados pelo adaptador.
    return await tool.ainvoke({
        "type": "tool_call", "name": tool.name, "id": "teste-mcp",
        "args": {"valores": valores},
    })


class TesteEstatistica(unittest.TestCase):
    def test_serie_conhecida(self):
        self.assertEqual(resumir_serie([12, 18, 0, 6])["dados"], {
            "contagem": 4, "minimo": 0, "maximo": 18,
            "media": 9, "amplitude": 18, "soma": 36,
        })

    def test_negativos_e_decimais(self):
        self.assertEqual(resumir_serie([-3.5, 2.5, 4])["dados"], {
            "contagem": 3, "minimo": -3.5, "maximo": 4,
            "media": 1, "amplitude": 7.5, "soma": 3,
        })

    def test_valor_unico_e_zero(self):
        self.assertEqual(resumir_serie([0])["dados"], {
            "contagem": 1, "minimo": 0, "maximo": 0,
            "media": 0, "amplitude": 0, "soma": 0,
        })

    def test_entradas_invalidas(self):
        for valores in ([], None, "12", (1, 2), [True], ["2"], [None],
                        [float("nan")], [float("inf")], [-float("inf")]):
            with self.subTest(valores=valores):
                r = resumir_serie(valores)
                self.assertIs(r["ok"], False)
                self.assertEqual(r["erro"]["codigo"], "invalid_input")
                self.assertNotIn("dados", r)

    def test_estouro_numerico(self):
        for valores in ([10**1000], [1e308, 1e308], [-1e308, 1e308]):
            with self.subTest(valores=valores):
                self.assertFalse(resumir_serie(valores)["ok"])


class TesteProtocolo(unittest.IsolatedAsyncioTestCase):
    async def test_descoberta_e_execucao(self):
        tool, = await carregar_ferramentas_mcp()
        self.assertEqual(tool.name, "resumir_serie")
        self.assertEqual(tool.args_schema["properties"]["valores"]["type"], "array")
        self.assertIn("valores", tool.args_schema["required"])
        mensagem = await chamar(tool, [12, 18, 0, 6])
        self.assertIsInstance(mensagem, ToolMessage)
        self.assertEqual(mensagem.status, "success")
        self.assertEqual(mensagem.tool_call_id, "teste-mcp")
        self.assertEqual(mensagem.artifact["structured_content"],
                         resumir_serie([12, 18, 0, 6]))
        self.assertEqual(envelope(mensagem), resumir_serie([12, 18, 0, 6]))
        print("MCP REAL:", mensagem.artifact)

    async def test_lista_vazia(self):
        tool, = await carregar_ferramentas_mcp()
        mensagem = await chamar(tool, [])
        # Sucesso do transporte, mas falha de domínio (ok=false).
        self.assertEqual(mensagem.status, "success")
        self.assertFalse(envelope(mensagem)["ok"])
        self.assertEqual(envelope(mensagem)["erro"]["codigo"], "invalid_input")

    async def test_schema_rejeita_tipos(self):
        tool, = await carregar_ferramentas_mcp()
        for valores in ([True], ["2"], [None]):
            with self.subTest(valores=valores):
                mensagem = await chamar(tool, valores)
                self.assertEqual(mensagem.status, "error")
                self.assertIsNone(mensagem.artifact)

    async def test_descoberta_servidor_inexistente(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(MCPIndisponivelError):
                await carregar_ferramentas_mcp(Path(d) / "inexistente.py")

    async def test_descoberta_processo_sem_protocolo(self):
        with tempfile.TemporaryDirectory() as d:
            caminho = Path(d) / "encerra.py"
            caminho.write_text("raise SystemExit(1)\n", encoding="utf-8")
            with self.assertRaisesRegex(MCPIndisponivelError, "comunicação"):
                await carregar_ferramentas_mcp(caminho)

    async def test_falha_apos_descoberta(self):
        with tempfile.TemporaryDirectory() as d:
            caminho = Path(d) / "copia.py"
            shutil.copyfile(SERVIDOR, caminho)
            tool, = await carregar_ferramentas_mcp(caminho)
            # A descoberta foi real; apenas a cópia temporária desaparece.
            caminho.unlink()
            mensagem = await chamar(tool, [1, 2])
            resultado = envelope(mensagem)
            self.assertEqual(mensagem.status, "error")
            self.assertFalse(resultado["ok"])
            self.assertEqual(resultado["fonte"], "cliente MCP local")
            self.assertEqual(resultado["erro"]["codigo"], "mcp_connection_error")
            self.assertNotIn("dados", resultado)
            print("FALHA REAL:", resultado)

    async def test_timeout_apos_descoberta(self):
        with tempfile.TemporaryDirectory() as d:
            caminho = Path(d) / "copia.py"
            shutil.copyfile(SERVIDOR, caminho)
            tool, = await carregar_ferramentas_mcp(caminho)
            # Subprocesso real que deixa de responder após a descoberta.
            caminho.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
            with patch("cliente_mcp.TIMEOUT_MCP", 0.5):
                mensagem = await chamar(tool, [1, 2])
            self.assertEqual(mensagem.status, "error")
            self.assertEqual(envelope(mensagem)["erro"]["codigo"], "mcp_timeout")


class ModeloRoteirizado(FakeMessagesListChatModel):
    """Fixture de integração do runtime: NÃO é evidência de seleção pelo LLM."""

    def bind_tools(self, tools, **kwargs):
        self.tools_vistas = [t.name for t in tools]
        return self

    tools_vistas: list[str] = []


class TesteRuntime(unittest.IsolatedAsyncioTestCase):
    async def test_agente_executa_mcp_com_modelo_roteirizado(self):
        modelo = ModeloRoteirizado(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "resumir_serie", "args": {"valores": [12, 18, 0, 6]},
                "id": "mcp-runtime", "type": "tool_call",
            }]),
            AIMessage(content="Resposta roteirizada; sem inferência real."),
        ])
        with patch("agente.ChatOllama", return_value=modelo):
            agente = await criar_agente()
            estado = await consultar(agente, "Resuma 12, 18, 0 e 6.")
        self.assertCountEqual(modelo.tools_vistas, [
            "buscar_localidade", "consultar_meteorologia", "resumir_serie"
        ])
        mensagem, = [m for m in estado["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual(mensagem.tool_call_id, "mcp-runtime")
        self.assertEqual(mensagem.status, "success")
        self.assertEqual(envelope(mensagem)["dados"]["media"], 9)
        self.assertTrue(inspecionar(estado, "M4A"))

    async def test_encadeamento_meteorologico_com_modelo_roteirizado(self):
        modelo = ModeloRoteirizado(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "consultar_meteorologia",
                "args": {"latitude": -25.42778, "longitude": -49.27306, "dias": 2},
                "id": "http-runtime", "type": "tool_call",
            }]),
            AIMessage(content="", tool_calls=[{
                "name": "resumir_serie", "args": {"valores": [28.4]},
                "id": "mcp-runtime", "type": "tool_call",
            }]),
            AIMessage(content="Resposta roteirizada; fixture HTTP; sem inferência real."),
        ])
        with patch("agente.ChatOllama", return_value=modelo), patch(
            "ferramentas._consultar_json", side_effect=resposta_controlada("parcial")
        ):
            agente = await criar_agente()
            estado = await consultar(agente, "Resuma as máximas disponíveis.")
        self.assertTrue(inspecionar(estado, "M4C"))
