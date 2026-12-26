
"""Testes automatizados da ferramenta de previsão meteorológica."""

import unittest
from datetime import date, timedelta
from unittest.mock import patch

import httpx

from ferramentas import consultar_meteorologia


LATITUDE = -25.42778
LONGITUDE = -49.27306


def _resposta_previsao(dias=3):
    """Cria dados meteorológicos controlados para os testes."""

    inicio = date(2026, 12, 26)

    return {
        "latitude": -25.413006,
        "longitude": -49.241608,
        "timezone": "America/Sao_Paulo",
        "daily_units": {
            "time": "iso8601",
            "temperature_2m_max": "°C",
            "temperature_2m_min": "°C",
            "precipitation_sum": "mm"
        },
        "daily": {
            "time": [
                (inicio + timedelta(days=i)).isoformat()
                for i in range(dias)
            ],
            "temperature_2m_max": [
                33.6, 29.9, 24.1, 25.0, 26.0, 27.0, 28.0
            ][:dias],
            "temperature_2m_min": [
                22.5, 20.3, 18.3, 19.0, 20.0, 21.0, 22.0
            ][:dias],
            "precipitation_sum": [
                1.6, 7.4, 3.9, 0.0, 2.0, 1.0, 0.0
            ][:dias]
        }
    }


class TestMeteorologia(unittest.IsolatedAsyncioTestCase):

    async def _consultar_com_mock(self, manipulador, **argumentos):
        """Executa uma consulta HTTP simulada."""

        transporte = httpx.MockTransport(manipulador)
        cliente = httpx.AsyncClient(transport=transporte)

        with patch("ferramentas.httpx.AsyncClient", return_value=cliente):
            return await consultar_meteorologia(
                LATITUDE,
                LONGITUDE,
                **argumentos
            )

    async def _consultar_resposta(self, dados, dias=3):
        """Simula uma resposta JSON com status HTTP 200."""

        def manipulador(request):
            return httpx.Response(200, json=dados)

        return await self._consultar_com_mock(
            manipulador,
            dias=dias
        )

    def _verificar_erro(self, resultado, codigo):
        """Verifica o contrato padronizado de erros."""

        self.assertFalse(resultado["ok"])
        self.assertEqual(resultado["erro"]["codigo"], codigo)
        self.assertEqual(resultado["fonte"], "Open-Meteo")
        self.assertIn("consultado_em", resultado)
        self.assertNotIn("dados", resultado)

    async def test_sucesso_padrao(self):
        """Verifica a previsão padrão de três dias."""

        def manipulador(request):
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.url.path, "/v1/forecast")

            parametros = request.url.params

            self.assertEqual(parametros["latitude"], str(LATITUDE))
            self.assertEqual(parametros["longitude"], str(LONGITUDE))
            self.assertEqual(parametros["forecast_days"], "3")
            self.assertEqual(parametros["timezone"], "auto")
            self.assertEqual(parametros["temperature_unit"], "celsius")
            self.assertEqual(parametros["precipitation_unit"], "mm")
            self.assertEqual(parametros["timeformat"], "iso8601")

            self.assertEqual(
                parametros["daily"],
                "temperature_2m_max,"
                "temperature_2m_min,"
                "precipitation_sum"
            )

            return httpx.Response(
                200,
                json=_resposta_previsao()
            )

        resultado = await self._consultar_com_mock(manipulador)

        self.assertTrue(resultado["ok"])
        self.assertEqual(resultado["fonte"], "Open-Meteo")
        self.assertIn("consultado_em", resultado)
        self.assertNotIn("erro", resultado)

        dados = resultado["dados"]

        self.assertFalse(dados["dados_incompletos"])
        self.assertEqual(len(dados["previsao_diaria"]), 3)

        self.assertEqual(
            dados["coordenadas_solicitadas"]["latitude"],
            LATITUDE
        )
        self.assertEqual(
            dados["coordenadas_retornadas"]["latitude"],
            -25.413006
        )
        self.assertEqual(
            dados["fuso_horario"],
            "America/Sao_Paulo"
        )
        self.assertEqual(dados["unidades"]["temperatura"], "°C")
        self.assertEqual(dados["unidades"]["precipitacao"], "mm")

        self.assertEqual(
            dados["previsao_diaria"][0],
            {
                "data": "2026-12-26",
                "temperatura_maxima": 33.6,
                "temperatura_minima": 22.5,
                "precipitacao_acumulada": 1.6
            }
        )

    async def test_limites_horizonte(self):
        """Verifica os horizontes mínimo e máximo permitidos."""

        for dias in [1, 7]:
            with self.subTest(dias=dias):
                resultado = await self._consultar_resposta(
                    _resposta_previsao(dias),
                    dias=dias
                )

                self.assertTrue(resultado["ok"])
                self.assertEqual(
                    len(resultado["dados"]["previsao_diaria"]),
                    dias
                )

    async def test_entradas_invalidas(self):
        """Verifica entradas inválidas sem realizar requisições."""

        casos = [
            (91, LONGITUDE, 3),
            (-91, LONGITUDE, 3),
            (LATITUDE, 181, 3),
            (LATITUDE, -181, 3),
            (True, LONGITUDE, 3),
            (LATITUDE, "-49.27", 3),
            (float("nan"), LONGITUDE, 3),
            (LATITUDE, float("inf"), 3),
            (LATITUDE, LONGITUDE, 0),
            (LATITUDE, LONGITUDE, 8),
            (LATITUDE, LONGITUDE, True),
            (LATITUDE, LONGITUDE, 3.5)
        ]

        with patch("ferramentas.httpx.AsyncClient") as cliente:
            for latitude, longitude, dias in casos:
                with self.subTest(
                    latitude=latitude,
                    longitude=longitude,
                    dias=dias
                ):
                    resultado = await consultar_meteorologia(
                        latitude, longitude, dias
                    )

                    self._verificar_erro(
                        resultado, "invalid_input"
                    )

            cliente.assert_not_called()

    async def test_erro_http(self):
        """Simula diferentes respostas HTTP de erro."""

        for status in [201, 204, 400, 429, 500]:
            with self.subTest(status=status):

                def manipulador(request):
                    return httpx.Response(status)

                resultado = await self._consultar_com_mock(
                    manipulador
                )

                self._verificar_erro(resultado, "http_error")

    async def test_timeout(self):
        """Simula timeout durante a consulta."""

        def manipulador(request):
            raise httpx.ReadTimeout(
                "Timeout simulado", request=request
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "timeout")

    async def test_falha_conexao(self):
        """Simula uma falha de comunicação."""

        def manipulador(request):
            raise httpx.ConnectError(
                "Falha simulada", request=request
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "connection_error")

    async def test_json_invalido(self):
        """Simula uma resposta que não contém JSON válido."""

        def manipulador(request):
            return httpx.Response(200, text="Resposta invalida")

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "invalid_json")

    async def test_metadados_invalidos(self):
        """Verifica coordenadas e fuso horário retornados."""

        casos = [
            ("latitude", 100),
            ("longitude", None),
            ("timezone", "")
        ]

        for campo, valor in casos:
            with self.subTest(campo=campo):
                dados = _resposta_previsao()
                dados[campo] = valor

                resultado = await self._consultar_resposta(dados)

                self._verificar_erro(
                    resultado, "invalid_response"
                )

    async def test_unidades_incompativeis(self):
        """Verifica a rejeição de unidades diferentes das esperadas."""

        casos = [
            ("temperature_2m_max", "°F"),
            ("precipitation_sum", "inch")
        ]

        for campo, unidade in casos:
            with self.subTest(campo=campo):
                dados = _resposta_previsao()
                dados["daily_units"][campo] = unidade

                resultado = await self._consultar_resposta(dados)

                self._verificar_erro(
                    resultado, "invalid_response"
                )

    async def test_serie_invalida(self):
        """Verifica séries ausentes, nulas ou incompletas."""

        for caso in ["ausente", "nula", "curta"]:
            with self.subTest(caso=caso):
                dados = _resposta_previsao()

                if caso == "ausente":
                    del dados["daily"]["temperature_2m_max"]

                elif caso == "nula":
                    dados["daily"]["temperature_2m_max"] = None

                else:
                    dados["daily"]["temperature_2m_max"] = [33.6]

                resultado = await self._consultar_resposta(dados)

                self._verificar_erro(
                    resultado, "invalid_response"
                )

    async def test_datas_invalidas(self):
        """Verifica datas inexistentes, repetidas ou não consecutivas."""

        casos = [
            ["2026-12-26", "2026-12-32", "2026-12-28"],
            ["2026-12-26", "2026-12-28", "2026-12-29"],
            ["2026-12-26", "2026-12-26", "2026-12-27"]
        ]

        for datas in casos:
            with self.subTest(datas=datas):
                dados = _resposta_previsao()
                dados["daily"]["time"] = datas

                resultado = await self._consultar_resposta(dados)

                self._verificar_erro(
                    resultado, "invalid_response"
                )

    async def test_valores_invalidos(self):
        """Verifica tipos e inconsistências físicas."""

        casos = [
            ("temperature_2m_max", True),
            ("temperature_2m_max", "33.6"),
            ("temperature_2m_max", 10.0),
            ("precipitation_sum", -1.0)
        ]

        for campo, valor in casos:
            with self.subTest(campo=campo, valor=valor):
                dados = _resposta_previsao()
                dados["daily"][campo][0] = valor

                resultado = await self._consultar_resposta(dados)

                self._verificar_erro(
                    resultado, "invalid_response"
                )

    async def test_dados_parciais(self):
        """Verifica que dados nulos e valores zero são distintos."""

        dados = _resposta_previsao()
        dados["daily"]["temperature_2m_max"][0] = None
        dados["daily"]["precipitation_sum"][1] = 0.0

        resultado = await self._consultar_resposta(dados)

        self.assertTrue(resultado["ok"])
        self.assertTrue(resultado["dados"]["dados_incompletos"])

        previsao = resultado["dados"]["previsao_diaria"]

        self.assertIsNone(previsao[0]["temperatura_maxima"])
        self.assertEqual(previsao[1]["precipitacao_acumulada"], 0.0)

    async def test_sem_dados(self):
        """Verifica a ausência completa de valores meteorológicos."""

        dados = _resposta_previsao()

        for campo in [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum"
        ]:
            dados["daily"][campo] = [None, None, None]

        resultado = await self._consultar_resposta(dados)

        self._verificar_erro(resultado, "no_data")


if __name__ == "__main__":
    unittest.main()
