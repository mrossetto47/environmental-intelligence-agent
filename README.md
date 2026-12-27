# Environmental Intelligence Agent

Agente conversacional informativo para consultar dados meteorológicos públicos,
localizar cidades e calcular estatísticas descritivas. Projeto final da
disciplina **Agentes de IA**, pós-graduação em Inteligência Artificial
Generativa — Universidade Federal do Paraná (UFPR).

**Autor:** Matheus Brati Rossetto | **Professor:** Vinícius Fülber Garcia

**Entrega v1.0 (M8):** implementação congelada em
[`bc7719e`](https://github.com/mrossetto47/environmental-intelligence-agent/commit/bc7719effd04bbf209434999095b87301c181ac1);
documentação e notebook consolidados posteriormente, sem alterações funcionais.
A implementação foi validada com Qwen3 real em Google Colab e regressão de
72 testes no Colab e Windows. Consulte as ressalvas em [Validação](#validação-e-limitações).

## 1. Arquitetura e escopo

O agente responde em português, usa ChatOllama com Qwen3:8b
(temperatura 0, contexto 8192, `reasoning=False`) e seleciona ferramentas
por meio de `create_agent` (LangChain/LangGraph). As ferramentas retornam
resultados estruturados, inclusive em caso de falha.

```mermaid
flowchart TD
    U["Usuário (CLI ou Python)"] --> A["Agente LangChain / LangGraph"]
    A <--> L["ChatOllama: Qwen3 8B"]
    A <--> H["Tools HTTP próprias"]
    H <--> O["Open-Meteo: geocodificação e previsão"]
    A <--> C["MultiServerMCPClient"]
    C <-->|stdio| S["FastMCP: resumo de série"]
    A <--> D[("AsyncSqliteSaver: SQLite")]
    A --> G["Middlewares: CPF, avisos e guardrails"]
    G --> R["Resposta final em português"]
```

O diagrama é conceitual: os hooks podem atuar antes da inferência e após
cada passagem do modelo; não representam uma etapa exclusivamente final.

| Ferramenta | Finalidade |
| --- | --- |
| `buscar_localidade` | Encontrar candidatos e respectivas coordenadas via Open-Meteo Geocoding API. |
| `consultar_meteorologia` | Previsão diária de temperaturas máxima e mínima e chuva acumulada com horizonte de 1 a 7 dias (padrão: 3), via Open-Meteo Forecast API. |
| `resumir_serie` | Contagem, mínimo, máximo, média, amplitude e soma de números fornecidos ou retornados pelas tools, em servidor MCP local. |

Os resultados distinguem erro, ausência de dados e zero; não há previsão própria,
sensor físico, alertas operacionais, aconselhamento financeiro, RAG ou subagentes.
Previsões são estimativas sujeitas a atualização, não medições locais.
**Informação apenas para fins educativos. Não substitui alertas oficiais ou orientação técnica especializada.**

## 2. Requisitos do trabalho e arquivos

O domínio ambiental foi escolhido em lugar do exemplo financeiro, mantendo os
mecanismos solicitados. A numeração abaixo refere-se aos requisitos do enunciado
registrados no desenvolvimento.

| Requisito | Implementação |
| --- | --- |
| R1 — ChatOllama, prompt em português, uso de tools e caráter informativo | `agente.py` |
| R2 — duas tools HTTP próprias com docstrings, dict, tratamento de status não-200 e timeout | `ferramentas.py` |
| R3 — integração MCP via MultiServerMCPClient | `cliente_mcp.py`, `servidor_mcp.py` |
| R4 — AsyncSqliteSaver, nome como thread_id, retomada | `agente.py`, `snapshot_sqlite.py`, `validar_memoria.py` |
| R5.1 — PIIMiddleware, CPF customizado na saída, estratégia redact | `middlewares.py` |
| R5.2 — middleware próprio de aviso contextual, sem duplicação | `middlewares.py` |

`requirements.txt` fixa as oito dependências diretas. `tests/` contém a suíte
automatizada; `validar_agente.py`, `validar_mcp_agente.py` e
`validar_memoria.py` são avaliadores de comportamento com modelo real.
`notebooks/environmental_agent_colab.ipynb` é o roteiro de instalação,
regressão e demonstração do agente final. `snapshot_sqlite.py` permite
copiar de forma verificada o banco fechado para armazenamento durável.

## 3. Executar no Google Colab (ambiente recomendado)

1. Extraia o ZIP para localizar o notebook em `notebooks/`. No Colab,
   selecione **Arquivo → Fazer upload do notebook** e abra
   `environmental_agent_colab.ipynb`. Para usar o repositório, também é
   possível [abrir o notebook no Colab](https://colab.research.google.com/github/mrossetto47/environmental-intelligence-agent/blob/main/notebooks/environmental_agent_colab.ipynb).
2. Selecione um runtime **GPU** novo (T4 ou superior, quando disponível).
3. No notebook, escolha `ORIGEM = "zip"` para avaliar os mesmos bytes da
   entrega e carregue o ZIP original (não o diretório extraído). Alternativamente,
   escolha `ORIGEM = "git"` para obter o código do commit funcional fixado.
4. Execute as células em ordem. São verificados os hashes dos arquivos
   funcionais; a instalação ocorre em venv separado do kernel.
5. A regressão automatizada precede a instalação/inferência Ollama.
   Em seguida, o roteiro instala/inicia o servidor local, obtém Qwen3:8b,
   executa uma demonstração real MCP e disponibiliza exemplos adicionais
   de HTTP e retomada de memória.

A sessão M7 utilizou Python 3.13.18, Ollama 0.40.26, GPU NVIDIA T4,
Qwen3:8b Q4_K_M, digest `500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41`.
A instalação pressupõe internet para dependências, modelo e APIs. O download
dos pesos pode consumir vários GB; não estão inclusos no ZIP.
Dependências transitivas são resolvidas pelo pip e podem variar. O notebook
registra a versão do servidor, digest do modelo e verifica as dependências;
divergências não equivalem à evidência da configuração validada.
O servidor permanece no localhost da VM e não exige chave de API.
Não é necessário instalar Ollama no computador pessoal para usar o Colab.

## 4. Executar localmente (Windows, Linux ou macOS)

Pré-requisitos: Python 3.12 ou 3.13 (3.13.18 no Windows/Colab do projeto),
acesso às dependências e, para inferência, Ollama instalado e recursos
suficientes para Qwen3:8b. A GPU acelera a inferência; CPU pode ser lenta.
Não é necessário Ollama para a suíte determinística.

Na raiz dos arquivos extraídos (ou do checkout):

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Linux/macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v
```

Espera-se `Ran 72 tests` seguido de `OK`. Alguns testes exercitam erros
deliberadamente; consulte o resumo e o código de saída.

Para inferência, instale o [Ollama](https://ollama.com/download), inicie
`ollama serve` se o servidor ainda não estiver em execução (em outro terminal),
e execute:

```text
ollama pull qwen3:8b
ollama list
```

O agente usa `http://127.0.0.1:11434`. Se o servidor estiver disponível por
meio do aplicativo Ollama, não inicie uma segunda instância na mesma porta.

Inicie o agente com o Python do ambiente virtual (abaixo, exemplo Windows):

```powershell
.\.venv\Scripts\python.exe agente.py --db runtime/demo.sqlite
```

No Linux/macOS, substitua o caminho do Python por `.venv/bin/python`.
Use um nome fictício (por exemplo, `Estudante-Demo`) e encerre com `/sair`.
O cliente inicia o servidor MCP por stdio com o mesmo interpretador;
não é necessário iniciar o MCP manualmente.

### Exemplos de perguntas

- Quais são as coordenadas da cidade de Curitiba, Paraná, Brasil?
- Informe a previsão diária para Curitiba, Paraná, Brasil, para 3 dias incluindo hoje: máximas, mínimas e chuva acumulada.
- Calcule o resumo estatístico da série 12, 18, 0, 6: contagem, mínimo, máximo, média, amplitude e soma.
- Localize Curitiba, consulte 3 dias e calcule a média das temperaturas máximas diárias, indicando dias, unidade e fonte.

No exemplo numérico, a resposta esperada é contagem 4, mínimo 0, máximo 18,
média 9, amplitude 18 e soma 36. As previsões reais dependem da data da consulta;
não há valores meteorológicos pré-gravados.

### Persistência

A primeira execução solicita um nome e associa-o ao `thread_id`. Encerre
o agente e reabra com o **mesmo arquivo SQLite e nome fictício** para retomar
a conversa; outro nome usa outra thread. Para validar, diga: “Lembre-se do
identificador fictício EA-M5-7319”, encerre, reinicie e pergunte pelo identificador.

No Colab, `/content` é temporário. Para sobreviver a uma VM descartada,
feche todas as sessões que utilizam o banco, monte um Drive pessoal e use
`snapshot_sqlite.py origem.sqlite destino.sqlite` com o Python do venv.
O script verifica integridade e SHA-256; restaure o snapshot para um caminho
local antes de abrir o agente. Não use o banco ativo diretamente no Drive.
Nome como thread_id **não é autenticação**. Conversas, nomes e dados recebidos
podem permanecer no SQLite; use dados fictícios e não compartilhe o banco.

## 5. Validação e limitações

- **Regressão:** 72/72 testes aprovados na Rev02 em Colab e Windows.
  A suíte usa HTTP controlado e modelos roteirizados em partes do ensaio;
  os testes MCP e SQLite exercitam mecanismos reais, sem depender de
  inferência Qwen3.
- **Comportamento real:** Qwen3:8b em Colab, consultas Open-Meteo, MCP,
  persistência em processos distintos e middlewares. A rodada integrada
  foi realizada na base `38d62b1`, seguida de correções pontuais e reteste
  focalizado na Rev02 integrada em `bc7719e`. Não se combinam denominadores
  de revisões distintas: 11/12 rastros M3 na base; 7/8 nos casos afetados
  retestados; M4C corrigido. M5 observado na base e etapa M5, não repetido
  com modelo real na Rev02.
- **Limites semânticos:** o LLM pode não escolher uma ferramenta, inclusive
  em nome fictício e pedido de atualização. Guardas identificam alguns casos
  e comunicam que a consulta não foi realizada em vez de simular resultado.
  Isso é mitigação, não prova de sucesso de roteamento. Podem ocorrer
  imprecisões explicativas ou estatísticas não solicitadas.
- **Privacidade:** CPF customizado com estratégia de redação na saída, no
  escopo dos formatos testados; não constitui anonimização integral de
  entrada, logs, checkpoints ou outros dados pessoais.
- **Avisos:** mantém a frase financeira literal exigida
  “Informação apenas para fins educativos. Não constitui recomendação de investimento.”
  em respostas financeiras contextualizadas; aplica aviso ambiental nos
  casos pertinentes. A equivalência temática não foi confirmada pelo professor.
  Guardrails e avisos não garantem segurança universal nem substituem revisão humana.

Para repetir um caso real com Ollama ativo, execute com o interpretador do venv
na raiz do projeto:

```text
python validar_mcp_agente.py M4A
python validar_mcp_agente.py M4B
python validar_agente.py R2 R3
python validar_memoria.py gravar --db runtime/memoria-teste.sqlite
python validar_memoria.py retomar --db runtime/memoria-teste.sqlite
```

A fase gravar requer um caminho novo; a fase retomar usa o mesmo arquivo.
M4A emprega números fornecidos pelo usuário, M4B usa API pública; M4C (opcional)
usa fixture HTTP explicitamente identificada. Os avaliadores precisam do
modelo real, registram chamadas/resultados e exigem interpretação humana
do texto final; divergências não devem ser ocultadas. Não é necessário
repetir toda a campanha M7 para demonstrar a execução.

## 6. Entrega e referências

A modalidade escolhida é ZIP com fontes, README, dependências, testes e
notebook. O código funcional do ZIP corresponde ao commit
`bc7719effd04bbf209434999095b87301c181ac1`; README e notebook são a
revisão documental M8. Não inclui histórico Git, pesos de LLM, ambientes,
credenciais, bancos de conversas nem logs privados. O GitHub é apoio à
rastreabilidade e não substitui o ZIP conforme o formato do enunciado.

- Materiais da disciplina Agentes de IA — UFPR, Prof. Vinícius Fülber Garcia.
- [LangChain / LangGraph](https://docs.langchain.com/), [Ollama](https://ollama.com/), [Qwen3](https://ollama.com/library/qwen3).
- [Open-Meteo Forecast API](https://open-meteo.com/en/docs) e [Geocoding API](https://open-meteo.com/en/docs/geocoding-api), que utiliza dados de [GeoNames](https://www.geonames.org/). Os resultados devem preservar atribuição às fontes; consulte as respectivas condições de uso.
- [Model Context Protocol](https://modelcontextprotocol.io/) e [LangChain MCP adapters](https://github.com/langchain-ai/langchain-mcp-adapters).
