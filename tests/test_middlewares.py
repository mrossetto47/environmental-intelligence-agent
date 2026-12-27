"""M6: regras determinísticas e integração real do grafo, sem Ollama."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agente import abrir_agente, consultar, criar_agente
from middlewares import (
    AVISO_AMBIENTAL, AVISO_FINANCEIRO, MARCADOR_FONTE, aviso_contextual,
    criar_middlewares, horizonte_explicito,
)
from test_mcp import ModeloRoteirizado
from validar_agente import resposta_controlada

# Padrões intencionalmente inválidos como CPF real; não pertencem a usuários.
CPF_PONTUADO = "000.000.000-00"
CPF_LISO = "11111111111"
MASCARA = "[REDACTED_CPF]"


def ai(texto, **kwargs):
    return AIMessage(content=texto, id="saida-m6", **kwargs)


def aplicar_aviso(mensagem, anteriores=()):
    estado = {"messages": [*anteriores, mensagem]}
    update = aviso_contextual.after_model(estado, None)
    return update["messages"][-1] if update else mensagem


class TesteGuardrails(unittest.TestCase):
    def test_cpf_configuracao_e_formatos(self):
        pii = criar_middlewares()[1]
        self.assertEqual(pii.pii_type, "cpf")
        self.assertTrue(pii.apply_to_output)
        self.assertEqual(pii.strategy, "redact")
        mensagem = ai(f"CPF fictício: {CPF_PONTUADO} ou {CPF_LISO}.")
        saida = pii.after_model({"messages": [mensagem]}, None)["messages"][-1]
        self.assertEqual(saida.content.count(MASCARA), 2)
        self.assertNotIn(CPF_PONTUADO, saida.content)
        self.assertNotIn(CPF_LISO, saida.content)
        self.assertEqual(saida.id, mensagem.id)

    def test_cpf_negativos(self):
        pii = criar_middlewares()[1]
        for texto in (
            "CNPJ 00.000.000/0000-00", "00000000000000",
            "latitude -25.42778 e longitude -49.27306", "2026-12-26",
        ):
            with self.subTest(texto=texto):
                self.assertIsNone(pii.after_model({"messages": [ai(texto)]}, None))

    def test_aviso_financeiro(self):
        for texto in ("A cotação é de R$ 12,30.", "O ativo PETR4.", "Valor de 25 reais.",
                      "A taxa Selic é de 12% (exemplo hipotético)."):
            with self.subTest(texto=texto):
                resultado = aplicar_aviso(ai(texto))
                self.assertTrue(resultado.content.endswith(AVISO_FINANCEIRO))
                self.assertNotIn(AVISO_AMBIENTAL, resultado.content)

    def test_aviso_ambiental(self):
        for texto in ("Máxima prevista de 30 °C.", "Chuva de 0 mm.",
                      "Umidade relativa do ar: 67%", "Latitude -25,4; longitude -49,2."):
            with self.subTest(texto=texto):
                resultado = aplicar_aviso(ai(texto))
                self.assertTrue(resultado.content.endswith(AVISO_AMBIENTAL))
                self.assertNotIn(AVISO_FINANCEIRO, resultado.content)

    def test_negativos_sem_aviso(self):
        for texto in ("Olá!", "A média da série é 9.", "A taxa de acerto foi de 80%.",
                      "A climatologia estuda padrões de longo prazo.", "Escolha 1 a 7 dias."):
            with self.subTest(texto=texto):
                self.assertEqual(aplicar_aviso(ai(texto)).content, texto)

    def test_aviso_idempotente_e_preserva_metadados(self):
        inicial = ai(f"{AVISO_AMBIENTAL}\nMáxima 30 °C.\n{AVISO_AMBIENTAL}",
                     response_metadata={"teste": "m6"},
                     additional_kwargs={"origem": "fixture"})
        resultado = aplicar_aviso(inicial)
        self.assertEqual(resultado.content.count(AVISO_AMBIENTAL), 1)
        self.assertTrue(resultado.content.endswith(AVISO_AMBIENTAL))
        self.assertEqual(aplicar_aviso(resultado), resultado)
        self.assertEqual(resultado.id, inicial.id)
        self.assertEqual(resultado.response_metadata, inicial.response_metadata)
        self.assertEqual(resultado.additional_kwargs, inicial.additional_kwargs)

    def test_dois_dominios(self):
        resultado = aplicar_aviso(ai("Exemplo: R$ 10 e 20 °C."))
        for aviso in (AVISO_FINANCEIRO, AVISO_AMBIENTAL):
            self.assertEqual(resultado.content.count(aviso), 1)
        self.assertEqual(aplicar_aviso(resultado), resultado)

    def test_chamada_intermediaria_intacta(self):
        chamada = ai("Vou consultar a previsão de 30 °C.", tool_calls=[{
            "id": "http-m6", "name": "buscar_localidade",
            "args": {"nome": "Curitiba"}, "type": "tool_call",
        }])
        self.assertIs(aplicar_aviso(chamada), chamada)

    def test_conteudo_em_blocos_preservado(self):
        original = ai([{"type": "text", "text": "Exemplo: 20 °C."}])
        saida = aplicar_aviso(original)
        self.assertEqual(saida.content[0], original.content[0])
        self.assertEqual(saida.content[-1]["text"], AVISO_AMBIENTAL)
        self.assertEqual(aplicar_aviso(saida), saida)

    def test_ausencia_sem_consulta(self):
        pergunta = HumanMessage(content="Qual é a previsão do tempo para Cidade Exemplo?")
        saida = aplicar_aviso(ai("A localidade não existe."), [pergunta])
        self.assertIn("Não realizei uma consulta externa", saida.content)
        self.assertNotIn("não existe", saida.content)

    def test_ausencia_consulta_real_nao_reescrita(self):
        pergunta = HumanMessage(content="Qual é a previsão para Cidade Exemplo?")
        ferramenta = ToolMessage(
            content=json.dumps({"ok": False, "fonte": "Open-Meteo",
                                "consultado_em": "2026-12-26T12:00:00+00:00",
                                "erro": {"codigo": "not_found"}}),
            name="buscar_localidade", tool_call_id="geo",
        )
        saida = aplicar_aviso(ai("Não encontrei a localidade."), [pergunta, ferramenta])
        self.assertIn("Não encontrei a localidade.", saida.content)
        self.assertIn("not_found", saida.content)
        self.assertEqual(saida.content.count(MARCADOR_FONTE), 1)
        self.assertEqual(aplicar_aviso(saida, [pergunta, ferramenta]), saida)

    def test_historico_nao_e_consulta_atual(self):
        ferramenta_antiga = ToolMessage(
            content='{"ok": false, "fonte": "Open-Meteo", "consultado_em": "2026-12-25", "erro": {"codigo": "not_found"}}',
            name="buscar_localidade", tool_call_id="antigo",
        )
        pergunta = HumanMessage(content="Qual a previsão para Outra Cidade?")
        saida = aplicar_aviso(ai("A cidade não existe."),
                              [ferramenta_antiga, ai("Resposta anterior"), pergunta])
        self.assertIn("Não realizei", saida.content)
        self.assertNotIn(MARCADOR_FONTE, saida.content)

    def test_horizonte_fronteiras_e_nao_reconhecidos(self):
        for dias in (0, 1, 7, 8, 12, -1):
            for pergunta in (f"Previsão para {dias} dias.",
                             f"Show the forecast for {dias} days."):
                with self.subTest(pergunta=pergunta):
                    self.assertEqual(horizonte_explicito([HumanMessage(content=pergunta)]), dias)
        for pergunta in ("Olá!", "Resuma uma série de 12 dias.",
                         "Qual a diferença entre previsão de 12 dias e climatologia?",
                         "Previsão para 1 dia ou para 8 dias."):
            self.assertIsNone(horizonte_explicito([HumanMessage(content=pergunta)]))


class TesteRuntimeM6(unittest.IsolatedAsyncioTestCase):
    async def test_pii_e_aviso_no_grafo_assincrono(self):
        llm = ModeloRoteirizado(responses=[
            ai(f"CPF fictício {CPF_PONTUADO}; máxima de 30 °C.")
        ])
        with patch("agente.ChatOllama", return_value=llm):
            agente = await criar_agente()
            estado = await consultar(agente, "Exemplo com dados fictícios.")
        saida = estado["messages"][-1]
        self.assertEqual(len(estado["messages"]), 2)
        self.assertEqual(saida.id, "saida-m6")
        self.assertIn(MASCARA, saida.content)
        self.assertNotIn(CPF_PONTUADO, saida.content)
        self.assertTrue(saida.content.endswith(AVISO_AMBIENTAL))

    async def test_financeiro_e_saudacao_em_turnos_distintos(self):
        llm = ModeloRoteirizado(responses=[
            AIMessage(content=f"Valor fictício: R$ 20. {AVISO_FINANCEIRO}"),
            AIMessage(content="Olá!"),
        ])
        with tempfile.TemporaryDirectory() as pasta, patch("agente.ChatOllama", return_value=llm):
            async with abrir_agente(Path(pasta) / "m6.sqlite") as agente:
                primeiro = await consultar(agente, "Exemplo fictício.", nome="M6-A")
                self.assertEqual(primeiro["messages"][-1].content.count(AVISO_FINANCEIRO), 1)
                segundo = await consultar(agente, "Olá!", nome="M6-A")
                self.assertEqual(segundo["messages"][-1].content, "Olá!")
                self.assertEqual(segundo["messages"][1].content,
                                 primeiro["messages"][-1].content)
                self.assertEqual(len(segundo["messages"]), 4)

    async def test_horizonte_bloqueado_sem_modelo_e_turno_seguinte(self):
        llm = ModeloRoteirizado(responses=[ai("Olá, como posso ajudar?")])
        with tempfile.TemporaryDirectory() as pasta, patch(
            "agente.ChatOllama", return_value=llm
        ), patch("ferramentas._consultar_json") as http:
            async with abrir_agente(Path(pasta) / "m6.sqlite") as agente:
                estado = await consultar(agente, "Consulte a previsão para Curitiba para 12 dias.", nome="M6-A")
                self.assertEqual(estado["messages"][-1].response_metadata["guardrail"], "horizonte_invalido")
                self.assertEqual(len(estado["messages"]), 2)
                self.assertFalse(llm.tools_vistas)  # O modelo nem foi chamado.
                http.assert_not_called()
                estado = await consultar(agente, "Olá!", nome="M6-A")
                self.assertEqual(estado["messages"][-1].content, "Olá, como posso ajudar?")
                self.assertEqual(len(estado["messages"]), 4)

    async def test_http_mcp_tres_chamadas_e_metadados(self):
        # A geocodificação usa fixture própria; previsão usa fixture do M3;
        # o MCP continua sendo um subprocesso real. Nenhuma rede externa.
        from ferramentas import URL_GEOCODIFICACAO
        async def http(url, parametros, consultado_em):
            if url == URL_GEOCODIFICACAO:
                return {"ok": True, "fonte": "Open-Meteo", "consultado_em": consultado_em,
                        "dados": {"results": [{"name": "Curitiba", "latitude": -25.42778,
                                              "longitude": -49.27306, "timezone": "America/Sao_Paulo"}]}}
            return await resposta_controlada("parcial")(url, parametros, consultado_em)
        llm = ModeloRoteirizado(responses=[
            AIMessage(content="", tool_calls=[{"name": "buscar_localidade", "args": {"nome": "Curitiba"},
                                              "id": "g", "type": "tool_call"}]),
            AIMessage(content="Vou consultar.", tool_calls=[{"name": "consultar_meteorologia",
                "args": {"latitude": -25.42778, "longitude": -49.27306, "dias": 2},
                "id": "h", "type": "tool_call"}]),
            AIMessage(content="", tool_calls=[{"name": "resumir_serie", "args": {"valores": [28.4]},
                                              "id": "m", "type": "tool_call"}]),
            ai("Média das máximas disponíveis: 28,4 °C. Cobertura parcial: 1/2."),
        ])
        with patch("agente.ChatOllama", return_value=llm), patch("ferramentas._consultar_json", side_effect=http):
            agente = await criar_agente()
            estado = await consultar(agente, "Resuma máximas previstas para Curitiba para 2 dias.")
        tool_msgs = [m for m in estado["messages"] if isinstance(m, ToolMessage)]
        self.assertEqual([m.tool_call_id for m in tool_msgs], ["g", "h", "m"])
        for m in tool_msgs[:2]:
            self.assertTrue(json.loads(m.content)["ok"])
        self.assertEqual(tool_msgs[-1].artifact["structured_content"]["dados"]["media"], 28.4)
        conteudo = estado["messages"][-1].content
        self.assertIn("America/Sao_Paulo", conteudo)
        self.assertIn("Período local:", conteudo)
        self.assertIn("Open-Meteo", conteudo)
        for mensagem in tool_msgs[:2]:
            self.assertIn(json.loads(mensagem.content)["consultado_em"], conteudo)
        self.assertTrue(conteudo.endswith(AVISO_AMBIENTAL))
        for m in estado["messages"][:-1]:
            self.assertNotIn(AVISO_AMBIENTAL, str(m.content))


if __name__ == "__main__":
    unittest.main()
