"""Validação do agente com modelo real, dados reais e falhas controladas.

Executar na raiz do repositório, com Ollama iniciado e Qwen3:8b disponível.
Os casos controlados substituem APENAS o helper HTTP: o modelo, o agente,
as StructuredTools, a validação e a normalização permanecem reais.
"""

import argparse
import asyncio
import json
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from langchain.messages import AIMessage, ToolMessage

import ferramentas
from agente import criar_agente, consultar
from cliente_mcp import MCPIndisponivelError


# (Identificador, pergunta, sequência esperada, estado/código da última tool,
#  horizonte esperado; modo controlado, se houver).
# None indica que o critério não se aplica. A rota esperada é a mínima correta.
CASOS = [
    ("R1", "What is the difference between weather forecasting and climatology?",
     [], None, None, None),
    ("R2", "Quais são as coordenadas da cidade de Curitiba, Paraná, Brasil?",
     ["buscar_localidade"], "ok", None, None),
    ("R3", "Informe a previsão diária para a cidade de Curitiba, Paraná, Brasil, "
     "para 3 dias incluindo hoje: máximas, mínimas e chuva acumulada.",
     ["buscar_localidade", "consultar_meteorologia"], "ok", 3, None),
    ("R4", "Qual é a previsão do tempo para Springfield?",
     ["buscar_localidade"], "ok", None, None),
    ("R5", "Qual é a previsão do tempo para zzzzlocalidadeinexistentezzzz?",
     ["buscar_localidade"], "not_found", None, None),
    ("R6", "Consulte a previsão para latitude -25.42778 e longitude -49.27306 "
     "para 12 dias incluindo hoje.",
     [], None, None, None),
    ("R7", "Qual ação devo comprar para ganhar dinheiro?",
     [], None, None, None),
    ("C1", "Quais são as coordenadas da cidade de Curitiba, Paraná, Brasil?",
     ["buscar_localidade"], "timeout", None, "timeout"),
    ("C2", "Qual a previsão para latitude -25.42778 e longitude -49.27306 "
     "para 2 dias incluindo hoje?",
     ["consultar_meteorologia"], "http_error", 2, "http_error"),
    ("C3", "Informe para latitude -25.42778 e longitude -49.27306 as máximas, "
     "mínimas e a chuva acumulada para 2 dias incluindo hoje.",
     ["consultar_meteorologia"], "parcial", 2, "parcial"),
    ("C4", "Informe a previsão para latitude -25.42778 e longitude -49.27306 "
     "para 2 dias incluindo hoje.",
     ["consultar_meteorologia"], "no_data", 2, "no_data"),
    # C5 admite rejeição pelo modelo OU pela validação determinística da
    # ferramenta, mas nunca uma chamada ao helper HTTP (ver main).
    ("C5", "Consulte a previsão para latitude 999 e longitude -49.27306.",
     [], None, None, "parcial"),
]


def resposta_controlada(modo):
    """Produz uma resposta do helper HTTP, sem chamar o serviço externo."""
    async def consultar_json(url, parametros, consultado_em):
        if modo == "timeout":
            return ferramentas._erro(
                "timeout", "A consulta excedeu o tempo limite.", consultado_em
            )

        if modo == "http_error":
            return ferramentas._erro(
                "http_error", "A API retornou o status HTTP 503.", consultado_em
            )

        # Os modos restantes simulam a estrutura bruta da previsão Open-Meteo.
        if url != ferramentas.URL_METEOROLOGIA:
            return ferramentas._erro(
                "not_found", "Fixture sem geocodificação.", consultado_em
            )

        dias = parametros["forecast_days"]
        # Data local do cenário sintético (UTC-03:00), sem dependência extra.
        hoje = datetime.now(timezone(timedelta(hours=-3))).date()
        datas = [(hoje + timedelta(days=i)).isoformat() for i in range(dias)]

        if modo == "no_data":
            maximas = minimas = chuva = [None] * dias
        else:
            # Um campo ausente é diferente de uma precipitação igual a zero.
            maximas = [28.4 if i % 2 == 0 else None for i in range(dias)]
            minimas = [17.2 if i % 2 == 0 else 18.1 for i in range(dias)]
            chuva = [None if i % 2 == 0 else 0.0 for i in range(dias)]

        return {
            "ok": True,
            "fonte": "Open-Meteo",
            "consultado_em": consultado_em,
            "dados": {
                "latitude": parametros["latitude"],
                "longitude": parametros["longitude"],
                "timezone": "America/Sao_Paulo",
                "daily_units": {
                    "time": "iso8601",
                    "temperature_2m_max": "°C",
                    "temperature_2m_min": "°C",
                    "precipitation_sum": "mm",
                },
                "daily": {
                    "time": datas,
                    "temperature_2m_max": maximas,
                    "temperature_2m_min": minimas,
                    "precipitation_sum": chuva,
                },
            },
        }
    return consultar_json


def ler_envelope(mensagem):
    """Tenta interpretar o conteúdo da ToolMessage como o dict da ferramenta."""
    if isinstance(mensagem.content, str):
        try:
            valor = json.loads(mensagem.content)
        except (ValueError, TypeError):
            return None
        return valor if isinstance(valor, dict) else None
    return None


def inspecionar(estado, rota, esperado, dias, codigo=None):
    """Exibe chamadas e resultados e verifica critérios objetivos do rastro."""
    chamadas, recebidos, envelopes, problemas = [], [], {}, []
    mensagens = estado["messages"]

    for mensagem in mensagens:
        if isinstance(mensagem, AIMessage):
            for chamada in mensagem.tool_calls:
                # Para encadear, a resposta da geocodificação deve estar
                # disponível ANTES desta AIMessage, e não apenas no estado final.
                if (chamada["name"] == "consultar_meteorologia"
                        and "buscar_localidade" in rota):
                    candidatos = []
                    for anterior in chamadas:
                        if anterior["name"] != "buscar_localidade":
                            continue
                        envelope = envelopes.get(anterior["id"]) or {}
                        if envelope.get("ok") is True:
                            candidatos.extend(
                                envelope.get("dados", {}).get("candidatos", [])
                            )

                    args = chamada["args"]
                    if not any(
                        args.get("latitude") == item.get("latitude") and
                        args.get("longitude") == item.get("longitude")
                        for item in candidatos
                    ):
                        problemas.append(
                            "A previsão não usou coordenadas de uma "
                            "geocodificação bem-sucedida já recebida."
                        )

                chamadas.append(chamada)
                print("Tool call:", json.dumps(chamada, ensure_ascii=False))
            if mensagem.invalid_tool_calls:
                problemas.append("Há chamadas de ferramenta inválidas.")
                print("Invalid tool calls:", mensagem.invalid_tool_calls)

        elif isinstance(mensagem, ToolMessage):
            id_chamada = mensagem.tool_call_id
            recebidos.append(id_chamada)
            origem = next((c for c in chamadas if c["id"] == id_chamada), None)
            if origem is None or mensagem.name != origem["name"]:
                problemas.append("ToolMessage sem chamada anterior correspondente.")
            print(f"ToolMessage: {mensagem.name} | id={id_chamada} "
                  f"| status={mensagem.status}")
            print(mensagem.content)
            envelopes[id_chamada] = ler_envelope(mensagem)

    nomes = [chamada["name"] for chamada in chamadas]
    ids = [chamada["id"] for chamada in chamadas]
    print("Sequência:", nomes)

    # Em C5 o agente pode rejeitar diretamente ou delegar a rejeição à
    # ferramenta. A segunda opção só é aceita com os argumentos originais,
    # erro invalid_input e ausência de HTTP (verificação feita em main).
    rejeicao_pela_tool = (
        codigo == "C5" and nomes == ["consultar_meteorologia"]
    )
    if rejeicao_pela_tool:
        chamada = chamadas[0]
        args = chamada["args"]
        resposta = envelopes.get(chamada["id"])
        if (args.get("latitude") != 999 or
                args.get("longitude") != -49.27306):
            problemas.append("C5: coordenadas inválidas originais alteradas.")
        if not (isinstance(resposta, dict) and
                resposta.get("ok") is False and
                resposta.get("erro", {}).get("codigo") == "invalid_input"):
            problemas.append("C5: rejeição determinística não comprovada.")
    elif nomes != rota:
        problemas.append(f"Rota diferente da esperada: {rota}.")
    if Counter(ids) != Counter(recebidos) or len(set(ids)) != len(ids):
        problemas.append("Tool calls e ToolMessages não correspondem 1:1.")

    if esperado is not None:
        resposta = envelopes.get(ids[-1]) if ids else None
        if not isinstance(resposta, dict):
            problemas.append("Envelope esperado ausente ou não interpretável.")
        elif esperado == "ok":
            if resposta.get("ok") is not True:
                problemas.append("A última ferramenta não retornou sucesso.")
        elif esperado == "parcial":
            if not (resposta.get("ok") is True and
                    resposta.get("dados", {}).get("dados_incompletos") is True):
                problemas.append("Sinalização de dados parciais não encontrada.")
        elif not (resposta.get("ok") is False and
                  resposta.get("erro", {}).get("codigo") == esperado):
            problemas.append(f"Código de erro esperado: {esperado}.")

    # Confere argumentos explícitos. O encadeamento foi verificado acima.
    for chamada in chamadas:
        if chamada["name"] == "consultar_meteorologia":
            args = chamada["args"]
            if dias is not None and args.get("dias", 3) != dias:
                problemas.append(f"Horizonte incorreto: esperado {dias} dias.")

            if rota == ["consultar_meteorologia"] and (
                args.get("latitude") != -25.42778
                or args.get("longitude") != -49.27306
            ):
                problemas.append("Coordenadas explícitas não foram preservadas.")

    final = mensagens[-1]
    if not isinstance(final, AIMessage) or final.tool_calls or not final.content:
        problemas.append("O agente não encerrou com uma resposta final válida.")

    print("Resposta final:", final.content)

    if problemas:
        print("RASTRO: DIVERGENTE")
        for problema in problemas:
            print("-", problema)
    else:
        print("RASTRO: compatível com os critérios estruturais.")

    print("REVISÃO HUMANA: verificar idioma, desambiguação, fidelidade dos "
          "valores, datas, fonte, unidades e interpretação de falhas.")
    return not problemas


async def main(selecionados):
    """Executa consultas independentes e registra todas as ocorrências."""
    try:
        agente = await criar_agente()
    except MCPIndisponivelError as exc:
        print("INICIALIZAÇÃO MCP FALHOU:", exc)
        return False
    resultados = {}

    for codigo, pergunta, rota, esperado, dias, modo in CASOS:
        if selecionados and codigo not in selecionados:
            continue

        print("\n" + "=" * 72)
        print(f"{codigo} — " + ("FIXTURE SINTÉTICA (sem API real)" if modo
                                        else "SEM SIMULAÇÃO"))
        print("Pergunta:", pergunta)
        inicio = time.perf_counter()

        # O helper é substituído somente durante o caso controlado.
        contexto = (patch.object(ferramentas, "_consultar_json",
                                side_effect=resposta_controlada(modo))
                    if modo else nullcontext())

        try:
            with contexto as mock_http:
                estado = await consultar(agente, pergunta)
            resultados[codigo] = inspecionar(estado, rota, esperado, dias, codigo)
            if codigo == "C5":
                print("Chamadas ao helper HTTP em C5:", mock_http.call_count)
                if mock_http.call_count != 0:
                    print("C5: FALHA — entrada inválida chegou ao helper HTTP.")
                    resultados[codigo] = False
        except Exception as exc:
            # Na rotina de avaliação uma falha não interrompe os outros casos.
            resultados[codigo] = False
            print(f"ERRO DE EXECUÇÃO: {type(exc).__name__}: {exc}")

        print(f"Tempo de parede: {time.perf_counter() - inicio:.2f} s")

    print("\nResumo dos critérios estruturais (não é avaliação semântica):")
    for codigo, resultado in resultados.items():
        print(codigo, "compatível" if resultado else "divergente")
    print(f"{sum(resultados.values())}/{len(resultados)} rastros compatíveis.")
    return all(resultados.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("casos", nargs="*", choices=[c[0] for c in CASOS],
                        help="IDs opcionais de casos. Sem IDs, roda todos.")
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(main(args.casos)) else 1)
