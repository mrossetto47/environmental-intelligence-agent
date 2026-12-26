
"""Testes automatizados da ferramenta de geocodificação."""

import unittest
from unittest.mock import patch

import httpx

from ferramentas import buscar_localidade


# Dados controlados para utilização nos testes.
CURITIBA = {
    "name": "Curitiba",
    "admin1": "Paraná",
    "admin2": "Curitiba",
    "country": "Brasil",
    "latitude": -25.42778,
    "longitude": -49.27306,
    "timezone": "America/Sao_Paulo"
}


class TestGeocodificacao(unittest.IsolatedAsyncioTestCase):

    async def _consultar_com_mock(self, manipulador, nome="Curitiba"):
        """Executa a função utilizando um transporte HTTP simulado."""

        transporte = httpx.MockTransport(manipulador)
        cliente = httpx.AsyncClient(transport=transporte)

        # Substitui temporariamente a criação do cliente HTTP.
        with patch("ferramentas.httpx.AsyncClient", return_value=cliente):
            return await buscar_localidade(nome)

    def _verificar_erro(self, resultado, codigo):
        """Verifica se o retorno segue nosso contrato de erro."""
        self.assertFalse(resultado["ok"])
        self.assertEqual(resultado["erro"]["codigo"], codigo)
        self.assertEqual(resultado["fonte"], "Open-Meteo")
        self.assertIn("consultado_em", resultado)
        self.assertNotIn("dados", resultado)

    async def test_sucesso(self):
        """Verifica uma consulta bem-sucedida."""

        def manipulador(request):
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.url.params["name"], "Curitiba")
            self.assertEqual(request.url.params["count"], "5")
            self.assertEqual(request.url.params["language"], "pt")
            self.assertEqual(request.url.params["format"], "json")

            return httpx.Response(
                200,
                json={"results": [CURITIBA]}
            )

        resultado = await self._consultar_com_mock(manipulador)

        self.assertTrue(resultado["ok"])
        self.assertEqual(resultado["fonte"], "Open-Meteo")
        self.assertIn("consultado_em", resultado)
        self.assertNotIn("erro", resultado)

        candidato = resultado["dados"]["candidatos"][0]

        self.assertEqual(candidato["nome"], "Curitiba")
        self.assertEqual(candidato["latitude"], -25.42778)
        self.assertEqual(candidato["longitude"], -49.27306)
        self.assertEqual(candidato["regiao"], "Paraná")

    async def test_ambiguidade(self):
        """Verifica que múltiplos candidatos são preservados."""

        outro = {
            **CURITIBA,
            "admin1": "Rio de Janeiro",
            "admin2": "Cambuci",
            "latitude": -21.51839,
            "longitude": -42.01225
        }

        def manipulador(request):
            return httpx.Response(
                200,
                json={"results": [CURITIBA, outro]}
            )

        resultado = await self._consultar_com_mock(manipulador)

        self.assertTrue(resultado["ok"])
        self.assertEqual(
            len(resultado["dados"]["candidatos"]), 2
        )

    async def test_localidade_inexistente(self):
        """Verifica o comportamento observado na API real."""

        def manipulador(request):
            return httpx.Response(
                200,
                json={"generationtime_ms": 0.08}
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "not_found")

    async def test_lista_vazia(self):
        """Verifica uma lista explícita sem candidatos."""

        def manipulador(request):
            return httpx.Response(
                200,
                json={"results": []}
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "not_found")

    async def test_entrada_invalida(self):
        """Verifica entradas inválidas sem realizar requisições."""

        with patch("ferramentas.httpx.AsyncClient") as cliente:
            for nome in ["", "   ", "A", None, 123]:
                with self.subTest(nome=nome):
                    resultado = await buscar_localidade(nome)
                    self._verificar_erro(resultado, "invalid_input")

            cliente.assert_not_called()

    async def test_erro_http(self):
        """Verifica diferentes respostas HTTP que não sejam 200."""

        for status in [201, 204, 400, 429, 500]:
            with self.subTest(status=status):

                def manipulador(request):
                    return httpx.Response(status)

                resultado = await self._consultar_com_mock(manipulador)

                self._verificar_erro(resultado, "http_error")

    async def test_timeout(self):
        """Simula um timeout durante a leitura da resposta."""

        def manipulador(request):
            raise httpx.ReadTimeout(
                "Timeout simulado",
                request=request
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "timeout")

    async def test_falha_conexao(self):
        """Simula uma falha de conexão."""

        def manipulador(request):
            raise httpx.ConnectError(
                "Falha simulada",
                request=request
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "connection_error")

    async def test_json_invalido(self):
        """Simula uma resposta que não contém JSON válido."""

        def manipulador(request):
            return httpx.Response(
                200,
                text="Resposta inválida"
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "invalid_json")

    async def test_estrutura_invalida(self):
        """Simula uma resposta JSON com estrutura incompatível."""

        def manipulador(request):
            return httpx.Response(
                200,
                json={"results": None}
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "invalid_response")

    async def test_coordenada_invalida(self):
        """Verifica a rejeição de coordenadas fora dos limites."""

        local_invalido = {
            **CURITIBA,
            "latitude": 100
        }

        def manipulador(request):
            return httpx.Response(
                200,
                json={"results": [local_invalido]}
            )

        resultado = await self._consultar_com_mock(manipulador)

        self._verificar_erro(resultado, "invalid_response")

    async def test_campos_opcionais_ausentes(self):
        """Verifica a preservação de informações indisponíveis."""

        local = {
            "name": "Localidade de teste",
            "latitude": -25.0,
            "longitude": -49.0
        }

        def manipulador(request):
            return httpx.Response(
                200,
                json={"results": [local]}
            )

        resultado = await self._consultar_com_mock(manipulador)

        self.assertTrue(resultado["ok"])

        candidato = resultado["dados"]["candidatos"][0]

        self.assertIsNone(candidato["regiao"])
        self.assertIsNone(candidato["subregiao"])
        self.assertIsNone(candidato["pais"])
        self.assertIsNone(candidato["fuso_horario"])


if __name__ == "__main__":
    unittest.main()
