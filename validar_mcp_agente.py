"""Validação M4 com Qwen3:8b real e MCP stdio real.

Apenas M4C substitui o helper HTTP por uma fixture da etapa M3.
Cada caso é independente. A revisão semântica da resposta continua humana.
"""

import argparse
import asyncio
import json
from collections import Counter
from contextlib import nullcontext
from math import isclose
from statistics import mean
from unittest.mock import patch

from langchain.messages import AIMessage, ToolMessage

import ferramentas
from agente import consultar, criar_agente
from cliente_mcp import MCPIndisponivelError, ler_envelope_mcp
from validar_agente import ler_envelope, resposta_controlada

CASOS = {
    "M4A": (
        "Calcule o resumo estatístico da série numérica 12, 18, 0, 6: "
        "contagem, mínimo, máximo, média, amplitude e soma.",
        ["resumir_serie"], None, 0,
    ),
    "M4B": (
        "Localize Curitiba, Paraná, Brasil, consulte a previsão de 3 dias "
        "incluindo hoje e calcule a média, mínimo, máximo e amplitude "
        "da série de temperaturas máximas diárias. Informe os dias, "
        "valores usados, unidade e fonte.",
        ["buscar_localidade", "consultar_meteorologia", "resumir_serie"], None, 3,
    ),
    "M4C": (
        "Consulte a previsão para a latitude -25.42778 e longitude -49.27306 "
        "para 2 dias incluindo hoje. Resuma somente as temperaturas máximas "
        "disponíveis e informe a cobertura do cálculo e dias sem dados.",
        ["consultar_meteorologia", "resumir_serie"], "parcial", 2,
    ),
}


def inspecionar(estado, codigo):
    """Valida ordem, argumentos, integridade do rastro e resultado matemático."""
    _, rota, _, dias = CASOS[codigo]
    chamadas, recebidos, respostas, problemas = [], [], {}, []
    esperados = [12, 18, 0, 6] if codigo == "M4A" else None

    for m in estado["messages"]:
        if isinstance(m, AIMessage):
            if m.invalid_tool_calls:
                problemas.append("Chamadas inválidas.")
            for c in m.tool_calls:
                nome, args = c["name"], c["args"]
                print("Tool call:", json.dumps(c, ensure_ascii=False))
                if nome == "consultar_meteorologia":
                    if args.get("dias", 3) != dias:
                        problemas.append("Horizonte alterado.")
                    if codigo == "M4B":
                        # A ferramenta anterior deve ter respondido ANTES da chamada.
                        geo = next((respostas.get(g["id"]) for g in chamadas
                                    if g["name"] == "buscar_localidade"), None)
                        candidatos = (geo or {}).get("dados", {}).get("candidatos", [])
                        if not ((geo or {}).get("ok") is True and any(
                            args.get("latitude") == item.get("latitude")
                            and args.get("longitude") == item.get("longitude")
                            for item in candidatos
                        )):
                            problemas.append("Coordenadas não fundamentadas na geocodificação.")
                    elif codigo == "M4C" and (
                        args.get("latitude") != -25.42778 or
                        args.get("longitude") != -49.27306
                    ):
                        problemas.append("Coordenadas explícitas modificadas.")

                if nome == "resumir_serie":
                    if codigo != "M4A":
                        meteo = next((respostas.get(p["id"]) for p in chamadas
                                      if p["name"] == "consultar_meteorologia"), None)
                        if not meteo or meteo.get("ok") is not True:
                            problemas.append("MCP chamado antes de previsão válida.")
                        else:
                            diarios = meteo["dados"]["previsao_diaria"]
                            esperados = [d["temperatura_maxima"] for d in diarios
                                         if d["temperatura_maxima"] is not None]
                            print("Série de máximas disponível:", esperados,
                                  f"({len(esperados)}/{len(diarios)} dias)")
                            if codigo == "M4C" and esperados != [28.4]:
                                problemas.append("Fixture parcial inesperada.")
                    valores = args.get("valores")
                    if (not isinstance(valores, list) or not esperados
                            or valores != esperados
                            or any(type(x) not in (int, float) for x in valores)):
                        problemas.append("Série enviada ao MCP não preserva os valores.")

                chamadas.append(c)

        elif isinstance(m, ToolMessage):
            print(f"ToolMessage: {m.name} | id={m.tool_call_id} | status={m.status}")
            print(m.content)
            recebidos.append(m.tool_call_id)
            origem = next((c for c in chamadas if c["id"] == m.tool_call_id), None)
            if origem is None or origem["name"] != m.name:
                problemas.append("ToolMessage sem chamada correspondente.")
            r = ler_envelope_mcp(m) if m.name == "resumir_serie" else ler_envelope(m)
            respostas[m.tool_call_id] = r
            if m.status != "success" or not r or r.get("ok") is not True:
                problemas.append(f"Falha ou envelope inválido em {m.name}.")
            elif m.name == "resumir_serie":
                print("Artefato MCP:", m.artifact)
                if not (isinstance(m.artifact, dict)
                        and m.artifact.get("structured_content") == r):
                    problemas.append("Resultado estruturado MCP não comprovado.")
                if esperados:
                    calculado = {
                        "contagem": len(esperados), "minimo": min(esperados),
                        "maximo": max(esperados), "media": mean(esperados),
                        "amplitude": max(esperados) - min(esperados),
                        "soma": sum(esperados),
                    }
                    for k, v in calculado.items():
                        valor = r.get("dados", {}).get(k)
                        if (type(valor) not in (int, float)
                                or not isclose(valor, v, rel_tol=1e-9, abs_tol=1e-9)):
                            problemas.append(f"Estatística incorreta: {k}.")

    nomes = [c["name"] for c in chamadas]
    ids = [c["id"] for c in chamadas]
    print("Sequência:", nomes)
    if nomes != rota:
        problemas.append(f"Rota esperada: {rota}.")
    if Counter(ids) != Counter(recebidos) or len(set(ids)) != len(ids):
        problemas.append("Tool calls e ToolMessages não correspondem 1:1.")
    final = estado["messages"][-1]
    print("Resposta final:", final.content)
    if not isinstance(final, AIMessage) or final.tool_calls or not final.content:
        problemas.append("Ausência de resposta final válida.")
    print("RASTRO:", "DIVERGENTE" if problemas else "COMPATÍVEL")
    for problema in problemas:
        print("-", problema)
    print("REVISÃO HUMANA: conferir português, série, unidade, datas, fonte, "
          "cobertura, ausência versus zero e interpretação da média.")
    return not problemas


async def main(selecionados):
    try:
        agente = await criar_agente()
    except MCPIndisponivelError as exc:
        print("INICIALIZAÇÃO MCP FALHOU:", exc)
        return False
    resultados = {}
    for codigo in selecionados:
        pergunta, _, modo, _ = CASOS[codigo]
        print("\n" + "=" * 72)
        print(codigo, "—", "FIXTURE HTTP; MCP e modelo reais" if modo
              else "SEM SIMULAÇÃO")
        print("Pergunta:", pergunta)
        contexto = (patch.object(ferramentas, "_consultar_json",
                                 side_effect=resposta_controlada(modo))
                    if modo else nullcontext())
        try:
            with contexto:
                estado = await consultar(agente, pergunta)
            resultados[codigo] = inspecionar(estado, codigo)
        except Exception as exc:
            # A rotina de avaliação informa a falha; não fabrica resultados.
            print("ERRO DE EXECUÇÃO:", type(exc).__name__, str(exc))
            resultados[codigo] = False
    print(f"\n{sum(resultados.values())}/{len(resultados)} rastros compatíveis.")
    return all(resultados.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("casos", nargs="*", help="IDs: M4A M4B M4C (padrão: todos)")
    args = parser.parse_args()
    if any(c not in CASOS for c in args.casos):
        parser.error("IDs válidos: M4A M4B M4C")
    raise SystemExit(0 if asyncio.run(main(args.casos or list(CASOS))) else 1)
