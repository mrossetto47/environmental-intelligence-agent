"""M5 — demonstração com Qwen real, MCP real e conteúdo exclusivamente fictício."""

import argparse
import asyncio
import os
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from agente import abrir_agente, configuracao_thread, consultar

NOME_A = "Estudante-M5-A"
NOME_B = "Estudante-M5-B"
CODIGO = "EA-M5-7319"
INTRO = f"O identificador da estação fictícia do meu ensaio ambiental é {CODIGO}. Lembre-se dele."
PERGUNTA = "Qual é o identificador da estação fictícia do meu ensaio ambiental?"


def humanos(mensagens):
    return [m.content for m in mensagens if isinstance(m, HumanMessage)]


async def estado_thread(agente, nome):
    estado = await agente.aget_state(configuracao_thread(nome))
    return estado.values.get("messages", [])


def verificar(condicao, rotulo):
    print(f"{'OK' if condicao else 'DIVERGENTE'} — {rotulo}")
    return bool(condicao)


def resposta(estado):
    mensagens = estado["messages"]
    ultima = mensagens[-1]
    if not isinstance(ultima, AIMessage) or ultima.tool_calls:
        raise RuntimeError("O agente não concluiu com uma resposta final.")
    print("Resposta:", ultima.content)
    return str(ultima.content)


async def main(fase, banco):
    print("FASE:", fase, "| PID:", os.getpid(), "| Banco:", banco)
    # Não misturar a validação com uma conversa ou uma rodada anterior.
    if fase == "gravar" and banco.exists():
        raise FileExistsError("Use um banco novo para a fase gravar.")
    if fase == "retomar" and not banco.is_file():
        raise FileNotFoundError("A fase retomar exige o banco previamente criado.")
    resultados = []
    async with abrir_agente(banco) as agente:
        if fase == "gravar":
            resultados.append(verificar(
                not await estado_thread(agente, NOME_A), "Thread A inicialmente vazia"))
            estado = await consultar(agente, INTRO, nome=NOME_A)
            resposta(estado)
            estado = await consultar(agente, PERGUNTA, nome=NOME_A)
            texto = resposta(estado)
            resultados.append(verificar(
                humanos(estado["messages"]) == [INTRO, PERGUNTA],
                "Dois turnos A presentes, sem reenvio manual"))
            resultados.append(verificar(CODIGO in texto, "Código lembrado no segundo turno"))
        else:
            anterior = await estado_thread(agente, NOME_A)
            resultados.append(verificar(
                humanos(anterior) == [INTRO, PERGUNTA],
                "Dois turnos A recuperados antes de nova inferência"))
            estado = await consultar(agente, PERGUNTA, nome=NOME_A)
            texto = resposta(estado)
            resultados.append(verificar(
                humanos(estado["messages"]) == [INTRO, PERGUNTA, PERGUNTA],
                "Histórico A preservado e novo turno adicionado"))
            resultados.append(verificar(CODIGO in texto, "Código lembrado após reinício"))

            resultados.append(verificar(
                not await estado_thread(agente, NOME_B), "Thread B inicialmente vazia"))
            outro = await consultar(agente, PERGUNTA, nome=NOME_B)
            texto_b = resposta(outro)
            resultados.append(verificar(
                humanos(outro["messages"]) == [PERGUNTA], "B contém só seu próprio turno"))
            resultados.append(verificar(CODIGO not in texto_b, "Código A não apareceu em B"))
            resultados.append(verificar(
                humanos(await estado_thread(agente, NOME_A)) ==
                [INTRO, PERGUNTA, PERGUNTA], "Interação B não alterou A"))
        resultados.append(verificar(
            not any(isinstance(m, ToolMessage) for m in await estado_thread(agente, NOME_A)),
            "Sem consulta externa desnecessária para recuperar código fictício"))
    print(f"{sum(resultados)}/{len(resultados)} verificações compatíveis.")
    print("Revisão humana: A deve recuperar o código; B deve informar que não sabe, "
          "sem inventar outro código. Verifique idioma e coerência.")
    return all(resultados)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fase", choices=("gravar", "retomar"))
    parser.add_argument("--db", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if asyncio.run(main(args.fase, args.db)) else 1)
