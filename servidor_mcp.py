"""Servidor MCP local para estatística descritiva de uma série numérica."""

from math import fsum, isfinite
from statistics import mean
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import StrictFloat, StrictInt

mcp = FastMCP("estatisticas_ambientais")
FONTE = "MCP local - estatisticas ambientais"


def _erro(mensagem: str) -> dict:
    return {
        "ok": False,
        "fonte": FONTE,
        "erro": {"codigo": "invalid_input", "mensagem": mensagem},
    }


@mcp.tool(structured_output=True)
def resumir_serie(valores: list[StrictInt | StrictFloat]) -> dict[str, Any]:
    """Calcula contagem, mínimo, máximo, média, amplitude e soma de uma série.

    Informe uma lista não vazia de números finitos de uma única grandeza
    e unidade. Não misture máximas, mínimas ou precipitações. Não envie
    booleanos, textos, valores nulos ou ausentes. Utilize as observações
    disponíveis somente se a análise parcial for explicitamente informada.
    Não consulta fontes externas nem prevê novos valores.
    """
    # A anotação informa o schema MCP; a checagem protege também chamadas Python.
    if not isinstance(valores, list) or not valores:
        return _erro("Informe uma lista não vazia de números.")

    try:
        if any(type(v) not in (int, float) or not isfinite(v) for v in valores):
            return _erro("A série deve conter apenas números finitos, sem ausências.")

        minimo, maximo = min(valores), max(valores)
        dados = {
            "contagem": len(valores),
            "minimo": minimo,
            "maximo": maximo,
            "media": mean(valores),
            "amplitude": maximo - minimo,
            "soma": fsum(valores),
        }
        # JSON não representa infinito ou NaN; não devolvemos resultados inválidos.
        if not all(isfinite(v) for v in dados.values()):
            return _erro("O resultado excede a faixa numérica suportada.")
    except (OverflowError, ValueError):
        return _erro("O resultado excede a faixa numérica suportada.")

    return {"ok": True, "fonte": FONTE, "dados": dados}


if __name__ == "__main__":
    # O stdout pertence ao protocolo; mensagens de diagnóstico vão para stderr.
    mcp.run(transport="stdio")
