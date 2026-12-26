
"""Ferramentas de consulta a APIs ambientais públicas."""

from datetime import datetime, timezone

from langchain.tools import tool

import httpx


URL_GEOCODIFICACAO = "https://geocoding-api.open-meteo.com/v1/search"
TIMEOUT_HTTP = 10.0


def _erro(codigo: str, mensagem: str, consultado_em: str) -> dict:
    """Constrói um retorno de erro padronizado."""
    return {
        "ok": False,
        "fonte": "Open-Meteo",
        "consultado_em": consultado_em,
        "erro": {
            "codigo": codigo,
            "mensagem": mensagem
        }
    }


async def buscar_localidade(nome: str) -> dict:
    """Busca localidades por nome e retorna candidatos com coordenadas.

    Não seleciona automaticamente uma localidade quando existem
    múltiplas correspondências.
    """
    consultado_em = datetime.now(timezone.utc).isoformat()

    # 1. Validar a entrada antes de consultar a API.
    if not isinstance(nome, str) or len(nome.strip()) < 2:
        return _erro(
            "invalid_input",
            "Informe um nome de localidade com pelo menos dois caracteres.",
            consultado_em
        )

    parametros = {
        "name": nome.strip(),
        "count": 5,
        "language": "pt",
        "format": "json"
    }

    # 2. Consultar a API e tratar falhas de comunicação.
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_HTTP) as cliente:
            resposta = await cliente.get(
                URL_GEOCODIFICACAO,
                params=parametros
            )

    except httpx.TimeoutException:
        return _erro(
            "timeout",
            "A consulta excedeu o tempo limite.",
            consultado_em
        )

    except httpx.RequestError:
        return _erro(
            "connection_error",
            "Não foi possível comunicar com a API.",
            consultado_em
        )

    # 3. Verificar o status HTTP.
    if resposta.status_code != 200:
        return _erro(
            "http_error",
            f"A API retornou o status HTTP {resposta.status_code}.",
            consultado_em
        )

    # 4. Interpretar a resposta JSON.
    try:
        dados = resposta.json()

    except ValueError:
        return _erro(
            "invalid_json",
            "A resposta da API não contém um JSON válido.",
            consultado_em
        )

    # 5. Verificar a estrutura da resposta.
    if not isinstance(dados, dict) or dados.get("error"):
        return _erro(
            "invalid_response",
            "A API retornou uma estrutura inesperada.",
            consultado_em
        )

    # A API pode omitir o campo results quando não há resultados.
    if "results" not in dados and "generationtime_ms" in dados:
        resultados = []
    else:
        resultados = dados.get("results")

    if not isinstance(resultados, list):
        return _erro(
            "invalid_response",
            "A lista de localidades retornada é inválida.",
            consultado_em
        )

    if not resultados:
        return _erro(
            "not_found",
            "Nenhuma localidade foi encontrada.",
            consultado_em
        )

    # 6. Validar e normalizar os candidatos retornados.
    candidatos = []

    for local in resultados:
        if not isinstance(local, dict):
            return _erro(
                "invalid_response",
                "O resultado contém uma localidade inválida.",
                consultado_em
            )

        nome_local = local.get("name")
        latitude = local.get("latitude")
        longitude = local.get("longitude")

        if (
            not isinstance(nome_local, str)
            or not nome_local.strip()
            or not isinstance(latitude, (int, float))
            or isinstance(latitude, bool)
            or not -90 <= latitude <= 90
            or not isinstance(longitude, (int, float))
            or isinstance(longitude, bool)
            or not -180 <= longitude <= 180
        ):
            return _erro(
                "invalid_response",
                "A localidade possui nome ou coordenadas inválidas.",
                consultado_em
            )

        candidatos.append({
            "nome": nome_local,
            "regiao": local.get("admin1"),
            "subregiao": local.get("admin2"),
            "pais": local.get("country"),
            "latitude": latitude,
            "longitude": longitude,
            "fuso_horario": local.get("timezone")
        })

    # 7. Retornar os resultados no contrato do nosso projeto.
    return {
        "ok": True,
        "fonte": "Open-Meteo",
        "consultado_em": consultado_em,
        "dados": {
            "candidatos": candidatos
        }
    }

# Disponibiliza a função de geocodificação como uma tool do LangChain.
buscar_localidade_tool = tool(buscar_localidade)
