
# Environmental Intelligence Agent

An AI agent for environmental data retrieval and statistical
analysis, integrating public APIs, MCP tools, persistent memory,
and response guardrails.

## Sobre o projeto

Projeto desenvolvido no contexto da disciplina Agentes de IA,
da pós-graduação em Inteligência Artificial Generativa da
Universidade Federal do Paraná (UFPR).

O objetivo é construir um agente conversacional capaz de consultar
dados meteorológicos públicos, interpretar resultados e realizar
análises estatísticas descritivas.

## Estado do desenvolvimento

Projeto em desenvolvimento. A viabilidade preliminar das tecnologias
selecionadas foi investigada, mas a implementação e a validação
integrada do agente ainda não foram concluídas.

## Tecnologias

- Python
- LangChain e LangGraph
- Ollama e Qwen3 8B
- Open-Meteo API
- Model Context Protocol (MCP)
- SQLite
- Google Colab

## Arquitetura prevista

O agente será composto por um modelo de linguagem, duas ferramentas
próprias de consulta HTTP, um servidor MCP para análise estatística,
um mecanismo de persistência e middlewares de controle das respostas.

## Escopo

- Identificação de localidades geográficas.
- Consulta de previsões meteorológicas.
- Análise estatística descritiva.
- Persistência do contexto conversacional.
- Proteção de dados pessoais na saída e avisos contextuais.
- Tratamento de falhas de comunicação.

O agente possui finalidade informativa e educacional.
Não substitui alertas meteorológicos oficiais ou orientação
técnica especializada.

## Desenvolvimento e execução

O desenvolvimento será realizado no VS Code, com versionamento
no GitHub. O Google Colab será utilizado como ambiente de inferência
e validação integrada com GPU.

As instruções completas de instalação e execução serão adicionadas
após a validação do ambiente.

## Referências

- Materiais da disciplina Agentes de IA — UFPR.
- [LangChain](https://docs.langchain.com/)
- [Ollama](https://ollama.com/)
- [Open-Meteo](https://open-meteo.com/)
- [Model Context Protocol](https://modelcontextprotocol.io/)

## Autor

Matheus Brati Rossetto
