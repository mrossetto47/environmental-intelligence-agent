
"""Ferramentas de consulta a APIs ambientais públicas."""

from datetime import date, datetime, timedelta, timezone

from langchain.tools import tool

import httpx


URL_GEOCODIFICACAO = "https://geocoding-api.open-meteo.com/v1/search"
URL_METEOROLOGIA = "https://api.open-meteo.com/v1/forecast"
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


async def _consultar_json(
    url: str,
    parametros: dict,
    consultado_em: str
) -> dict:
    """Consulta uma API HTTP e retorna o JSON ou um erro padronizado."""

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_HTTP) as cliente:
            resposta = await cliente.get(url, params=parametros)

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

    if resposta.status_code != 200:
        return _erro(
            "http_error",
            f"A API retornou o status HTTP {resposta.status_code}.",
            consultado_em
        )

    try:
        dados = resposta.json()

    except ValueError:
        return _erro(
            "invalid_json",
            "A resposta da API não contém um JSON válido.",
            consultado_em
        )

    if not isinstance(dados, dict) or dados.get("error"):
        return _erro(
            "invalid_response",
            "A API retornou uma estrutura inesperada.",
            consultado_em
        )

    return {
        "ok": True,
        "fonte": "Open-Meteo",
        "consultado_em": consultado_em,
        "dados": dados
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

    # 2. Consultar a API utilizando a função auxiliar.
    resultado = await _consultar_json(
        URL_GEOCODIFICACAO,
        parametros,
        consultado_em
    )

    if not resultado["ok"]:
        return resultado

    dados = resultado["dados"]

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


def _numero_finito(valor) -> bool:
    """Verifica se um valor é numérico, finito e não booleano."""
    return (
        isinstance(valor, (int, float))
        and not isinstance(valor, bool)
        and -float("inf") < valor < float("inf")
    )


def _coordenadas_validas(latitude, longitude) -> bool:
    """Verifica os tipos e limites geográficos das coordenadas."""
    return (
        _numero_finito(latitude)
        and _numero_finito(longitude)
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
    )


async def consultar_meteorologia(
    latitude: float,
    longitude: float,
    dias: int = 3
) -> dict:
    """Consulta a previsão meteorológica diária para uma localização.

    Recebe latitude, longitude e horizonte de 1 a 7 dias,
    incluindo o dia corrente. Retorna temperaturas máximas
    e mínimas em graus Celsius e precipitação acumulada em mm.

    Valores indisponíveis são preservados como None.
    """
    consultado_em = datetime.now(timezone.utc).isoformat()

    # 1. Validar os argumentos recebidos.
    if not _coordenadas_validas(latitude, longitude):
        return _erro(
            "invalid_input",
            "Informe latitude e longitude válidas.",
            consultado_em
        )

    if type(dias) is not int or not 1 <= dias <= 7:
        return _erro(
            "invalid_input",
            "O horizonte de previsão deve ser de 1 a 7 dias inteiros.",
            consultado_em
        )

    parametros = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": (
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_sum"
        ),
        "forecast_days": dias,
        "timezone": "auto",
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
        "timeformat": "iso8601"
    }

    # 2. Consultar a API com a infraestrutura HTTP compartilhada.
    resultado = await _consultar_json(
        URL_METEOROLOGIA,
        parametros,
        consultado_em
    )

    if not resultado["ok"]:
        return resultado

    dados = resultado["dados"]

    # 3. Validar coordenadas e fuso horário retornados.
    latitude_retornada = dados.get("latitude")
    longitude_retornada = dados.get("longitude")
    fuso_horario = dados.get("timezone")

    if (
        not _coordenadas_validas(
            latitude_retornada,
            longitude_retornada
        )
        or not isinstance(fuso_horario, str)
        or not fuso_horario.strip()
    ):
        return _erro(
            "invalid_response",
            "A resposta contém coordenadas ou fuso horário inválidos.",
            consultado_em
        )

    # 4. Verificar as unidades físicas das séries.
    unidades = dados.get("daily_units")

    if (
        not isinstance(unidades, dict)
        or unidades.get("time") != "iso8601"
        or unidades.get("temperature_2m_max") != "°C"
        or unidades.get("temperature_2m_min") != "°C"
        or unidades.get("precipitation_sum") != "mm"
    ):
        return _erro(
            "invalid_response",
            "As unidades retornadas são incompatíveis.",
            consultado_em
        )

    # 5. Verificar a estrutura e o comprimento das séries.
    diario = dados.get("daily")

    if not isinstance(diario, dict):
        return _erro(
            "invalid_response",
            "A resposta não contém os dados diários esperados.",
            consultado_em
        )

    campos = [
        "time",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum"
    ]

    for campo in campos:
        serie = diario.get(campo)

        if not isinstance(serie, list) or len(serie) != dias:
            return _erro(
                "invalid_response",
                f"A série {campo} possui estrutura ou tamanho inválido.",
                consultado_em
            )

    # 6. Validar e reorganizar as séries em registros diários.
    previsao = []
    dados_incompletos = False
    quantidade_valores_validos = 0
    data_anterior = None

    for data_texto, maxima, minima, precipitacao in zip(
        diario["time"],
        diario["temperature_2m_max"],
        diario["temperature_2m_min"],
        diario["precipitation_sum"]
    ):
        # Verificar o formato da data.
        try:
            data_atual = date.fromisoformat(data_texto)

            if data_atual.isoformat() != data_texto:
                raise ValueError("Formato de data incompatível")

        except (ValueError, TypeError):
            return _erro(
                "invalid_response",
                "A previsão contém uma data inválida.",
                consultado_em
            )

        # Verificar se os dias são consecutivos.
        if (
            data_anterior is not None
            and data_atual - data_anterior != timedelta(days=1)
        ):
            return _erro(
                "invalid_response",
                "As datas da previsão não são consecutivas.",
                consultado_em
            )

        data_anterior = data_atual

        # Preservar dados ausentes e rejeitar valores inválidos.
        for valor in [maxima, minima, precipitacao]:
            if valor is None:
                dados_incompletos = True

            elif not _numero_finito(valor):
                return _erro(
                    "invalid_response",
                    "A previsão contém um valor numérico inválido.",
                    consultado_em
                )

            else:
                quantidade_valores_validos += 1

        # Verificar a consistência física dos valores.
        if maxima is not None and minima is not None and maxima < minima:
            return _erro(
                "invalid_response",
                "A temperatura máxima é inferior à mínima.",
                consultado_em
            )

        if precipitacao is not None and precipitacao < 0:
            return _erro(
                "invalid_response",
                "A previsão contém precipitação acumulada negativa.",
                consultado_em
            )

        previsao.append({
            "data": data_texto,
            "temperatura_maxima": maxima,
            "temperatura_minima": minima,
            "precipitacao_acumulada": precipitacao
        })

    # 7. Diferenciar ausência completa de dados e dados parciais.
    if quantidade_valores_validos == 0:
        return _erro(
            "no_data",
            "Não há valores meteorológicos disponíveis.",
            consultado_em
        )

    # 8. Retornar os dados normalizados.
    return {
        "ok": True,
        "fonte": "Open-Meteo",
        "consultado_em": consultado_em,
        "dados": {
            "coordenadas_solicitadas": {
                "latitude": latitude,
                "longitude": longitude
            },
            "coordenadas_retornadas": {
                "latitude": latitude_retornada,
                "longitude": longitude_retornada
            },
            "fuso_horario": fuso_horario,
            "unidades": {
                "temperatura": "°C",
                "precipitacao": "mm"
            },
            "dados_incompletos": dados_incompletos,
            "previsao_diaria": previsao
        }
    }


# Disponibiliza a função de geocodificação como uma tool do LangChain.
buscar_localidade_tool = tool(buscar_localidade)

consultar_meteorologia_tool = tool(consultar_meteorologia)