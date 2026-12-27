"""Testes M5 com SQLite real, MCP real e modelo roteirizado (sem Ollama)."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import Field

from agente import abrir_agente, configuracao_thread, consultar, conversar
from snapshot_sqlite import copiar_banco_fechado, sha256

RAIZ = Path(__file__).resolve().parents[1]


class ModeloMemoria(FakeMessagesListChatModel):
    """Registra o histórico efetivamente recebido pelo modelo de teste."""
    entradas: list[list[str]] = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.entradas.append([m.content for m in messages if isinstance(m, HumanMessage)])
        return super()._generate(messages, *args, **kwargs)


def modelo(*respostas):
    return ModeloMemoria(responses=[AIMessage(content=r) for r in respostas])


class TesteMemoria(unittest.IsolatedAsyncioTestCase):
    def test_identidade_e_nome_vazio(self):
        self.assertEqual(configuracao_thread("  Ana-M5  ")["configurable"]["thread_id"], "Ana-M5")
        self.assertNotEqual(configuracao_thread("Ana-M5"), configuracao_thread("ana-m5"))
        for nome in ("", " ", None, 12):
            with self.subTest(nome=nome), self.assertRaises(ValueError):
                configuracao_thread(nome)

    async def test_continuidade_e_isolamento_no_input_do_modelo(self):
        llm = modelo("OK", "OK B", "Código fictício ABC", "OK B")
        with tempfile.TemporaryDirectory() as pasta, patch("agente.ChatOllama", return_value=llm):
            banco = Path(pasta) / "memoria.sqlite"
            async with abrir_agente(banco) as agente:
                await consultar(agente, "Estação ABC", nome="A")
                await consultar(agente, "Estação XYZ", nome="B")
                a = await consultar(agente, "Qual estação?", nome="A")
                await consultar(agente, "Qual estação?", nome="B")
                self.assertEqual(len(a["messages"]), 4)
                with self.assertRaises(ValueError):
                    await consultar(agente, "  ", nome="A")
                with self.assertRaises(ValueError):
                    await consultar(agente, "Pergunta", nome=" ")
            self.assertEqual(llm.entradas, [
                ["Estação ABC"], ["Estação XYZ"],
                ["Estação ABC", "Qual estação?"], ["Estação XYZ", "Qual estação?"],
            ])

    async def test_reabertura_em_novo_agente(self):
        with tempfile.TemporaryDirectory() as pasta:
            banco = Path(pasta) / "memoria.sqlite"
            with patch("agente.ChatOllama", return_value=modelo("OK")):
                async with abrir_agente(banco) as a:
                    await consultar(a, "Estação ABC", nome="A")
            llm = modelo("OK, ABC")
            with patch("agente.ChatOllama", return_value=llm):
                async with abrir_agente(banco) as a:
                    antes = await a.aget_state(configuracao_thread("A"))
                    self.assertEqual(antes.values["messages"][0].content, "Estação ABC")
                    self.assertFalse((await a.aget_state(configuracao_thread("B"))).values)
                    await consultar(a, "Qual estação?", nome="A")
            self.assertEqual(llm.entradas, [["Estação ABC", "Qual estação?"]])

    async def test_checkpoint_preserva_resultado_mcp(self):
        llm = ModeloMemoria(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "resumir_serie", "args": {"valores": [12, 18, 0, 6]},
                "id": "mcp-memoria", "type": "tool_call",
            }]),
            AIMessage(content="Média 9."),
        ])
        with tempfile.TemporaryDirectory() as pasta:
            banco = Path(pasta) / "memoria.sqlite"
            with patch("agente.ChatOllama", return_value=llm):
                async with abrir_agente(banco) as a:
                    await consultar(a, "Resuma 12, 18, 0 e 6.", nome="A")
            with patch("agente.ChatOllama", return_value=modelo("OK")):
                async with abrir_agente(banco) as a:
                    estado = await a.aget_state(configuracao_thread("A"))
                    retorno, = [m for m in estado.values["messages"] if isinstance(m, ToolMessage)]
                    self.assertEqual(retorno.tool_call_id, "mcp-memoria")
                    self.assertEqual(retorno.artifact["structured_content"]["dados"]["media"], 9)
                    self.assertEqual(retorno.status, "success")

    async def test_cli_pede_nome_e_salva_turno(self):
        with tempfile.TemporaryDirectory() as pasta:
            banco = Path(pasta) / "memoria.sqlite"
            with patch("agente.ChatOllama", return_value=modelo("Recebido")), patch(
                "builtins.input", side_effect=[" ", "Usuario-M5", "Estação ABC", "/sair"]
            ) as entrada, redirect_stdout(io.StringIO()):
                await conversar(banco)
                self.assertEqual(entrada.call_count, 4)
            with patch("agente.ChatOllama", return_value=modelo("OK")):
                async with abrir_agente(banco) as a:
                    estado = await a.aget_state(configuracao_thread("Usuario-M5"))
                    self.assertEqual(estado.values["messages"][0].content, "Estação ABC")


# Dois processos Python distintos executam o MESMO avaliador Colab,
# mas substituem somente o modelo. Não representam inferência real.
ROTEIRO = """
import runpy
import sys
from unittest.mock import patch
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

class Modelo(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

fase, banco = sys.argv[1:]
respostas = (["Recebido", "EA-M5-7319"] if fase == "gravar"
             else ["EA-M5-7319", "Não tenho essa informação."])
modelo = Modelo(responses=[AIMessage(content=r) for r in respostas])
sys.argv = ["validar_memoria.py", fase, "--db", banco]
with patch("agente.ChatOllama", return_value=modelo):
    runpy.run_path("validar_memoria.py", run_name="__main__")
"""


class TesteProcessoSnapshot(unittest.TestCase):
    def executar(self, fase, banco):
        r = subprocess.run([sys.executable, "-c", ROTEIRO, fase, str(banco)],
                           cwd=RAIZ, capture_output=True, text=True,
                           encoding="utf-8", timeout=120,
                           env={**os.environ, "PYTHONUTF8": "1"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        print(r.stdout)
        return r.stdout

    def test_reinicio_real_e_snapshot_restaurado(self):
        with tempfile.TemporaryDirectory() as pasta:
            raiz = Path(pasta)
            banco = raiz / "runtime1" / "memoria.sqlite"
            saida1 = self.executar("gravar", banco)
            snapshot = raiz / "armazenamento" / "snapshot.sqlite"
            restaurado = raiz / "runtime2" / "memoria.sqlite"
            digest = copiar_banco_fechado(banco, snapshot)
            self.assertEqual(digest, sha256(banco))
            self.assertEqual(copiar_banco_fechado(snapshot, restaurado), digest)
            self.assertEqual(sha256(restaurado), digest)
            saida2 = self.executar("retomar", restaurado)
            self.assertIn("4/4 verificações compatíveis.", saida1)
            self.assertIn("8/8 verificações compatíveis.", saida2)
            # Os bancos foram restaurados em caminhos distintos; a cópia durável
            # não se altera com as novas mensagens no runtime restaurado.
            self.assertEqual(sha256(snapshot), digest)
            with self.assertRaises(FileExistsError):
                copiar_banco_fechado(banco, snapshot)

    def test_snapshot_rejeita_arquivo_auxiliar_e_banco_invalido(self):
        with tempfile.TemporaryDirectory() as pasta:
            origem = Path(pasta) / "invalid.sqlite"
            destino = Path(pasta) / "snapshot.sqlite"
            origem.write_bytes(b"nao e SQLite")
            wal = Path(str(origem) + "-wal")
            wal.touch()
            with self.assertRaises(RuntimeError):
                copiar_banco_fechado(origem, destino)
            wal.unlink()
            import sqlite3
            with self.assertRaises(sqlite3.DatabaseError):
                copiar_banco_fechado(origem, destino)
            self.assertFalse(destino.exists())
