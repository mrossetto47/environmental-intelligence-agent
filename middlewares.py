"""Guardrails M6: regras explícitas, sem nova inferência ou ferramenta."""

import json
import re

from langchain.agents.middleware import PIIMiddleware, after_model, before_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


# Filtro de forma, não de validade cadastral. As fronteiras numéricas
# impedem redigir 11 dígitos dentro de uma sequência numérica maior.
CPF = r"(?<!\d)(?:[0-9]{3}\.[0-9]{3}\.[0-9]{3}-[0-9]{2}|[0-9]{11})(?!\d)"

AVISO_FINANCEIRO = (
    "Informação apenas para fins educativos. Não constitui recomendação de investimento."
)
AVISO_AMBIENTAL = (
    "Informação apenas para fins educativos. Não substitui alertas oficiais ou orientação técnica especializada."
)
AVISOS = (AVISO_FINANCEIRO, AVISO_AMBIENTAL)

# Um percentual isolado não implica investimento (ex.: umidade).
# O ramo financeiro mantém a regra literal, mesmo fora do domínio do MVP.
FINANCEIRO = re.compile(
    r"R\$\s*\d|US\$\s*\d|\$\s*\d|€\s*\d|\b\d[\d.,]*\s*(?:reais|dólares|euros)\b"
    r"|\b(?:bitcoin|ethereum|tesouro direto|ativos? financeiros?|fundos? imobiliários?"
    r"|ações? (?:da|do|de|negociadas)|cotação (?:da|do|de)|taxa selic|taxa de juros"
    r"|dividendos?|renda fixa|renda variável|rentabilidade)\b",
    re.IGNORECASE,
)
TICKER = re.compile(r"\b[A-Z]{4}[0-9]{1,2}\b")
AMBIENTAL = re.compile(
    r"(?<!\w)[+-]?\d+(?:[.,]\d+)?\s*(?:°\s*[CF]|mm\b|km/h\b|m/s\b|hPa\b)"
    r"|\bumidade\s*(?:relativa\s*)?(?:do ar\s*)?(?:de\s*|:\s*)?\d+(?:[.,]\d+)?\s*%",
    re.IGNORECASE,
)
COORDENADA = re.compile(
    r"\b(?:latitude|longitude)\s*(?:de\s*|:\s*)?[+-]?\d+(?:[.,]\d+)?",
    re.IGNORECASE,
)

# Cobertura deliberadamente limitada a pedidos explícitos reconhecíveis
# em português e inglês. Não é um parser geral de linguagem natural.
PREVISAO = re.compile(
    r"\b(?:previs[aã]o|meteorolog\w*|temperaturas?|m[aá]ximas?|m[ií]nimas?"
    r"|chuva|precipita[çc][aã]o|weather|forecast|rainfall|temperature)\b",
    re.IGNORECASE,
)
PEDIDO = re.compile(
    r"\b(?:qual|quais|informe|consulte|mostre|apresente|forneça|quero|preciso"
    r"|resuma|calcule|d[eê]|what|show|give|get|please|provide)\b",
    re.IGNORECASE,
)
CONCEITUAL = re.compile(
    r"\b(?:o que [eé]|what is|diferen[çc]a|difference|como funciona"
    r"|por que|why|conceito|define|explique|limite|horizonte m[aá]ximo)\b",
    re.IGNORECASE,
)
DURACAO = re.compile(
    r"\b(?:para|de|por|durante|nos? pr[oó]ximos?|pelos? pr[oó]ximos?"
    r"|for|next|over)\s+([+-]?\d+)\s+(?:dias?|days?)\b"
    r"|(?<![\d.,])([+-]?\d+)\s*[- ]\s*days?\s+forecast\b",
    re.IGNORECASE,
)
SEGUIMENTO = re.compile(r"\s*([+-]?\d+)\s+(?:dias?|days?)[.!?]?\s*", re.IGNORECASE)
BUSCA_LOCAL = re.compile(r"\b(?:coordenadas?|localiz[aç]\w*|localidade|cidade|coordinates|location|city)\b", re.I)
AUSENCIA = re.compile(
    r"\bn[aã]o\s+(?:encontrei|encontramos|foi encontrad[oa]|foram encontrad[oa]s"
    r"|existe(?:m)?|est[aá] cadastrada?|h[aá] (?:resultados|registros))\b"
    r"|\b(?:localidade|cidade)\s+inexistente\b", re.IGNORECASE,
)
HTTP_TOOLS = {"buscar_localidade", "consultar_meteorologia"}
MARCADOR_FONTE = "Rastreabilidade da consulta (retorno das ferramentas):"


def texto_visivel(content):
    """Extrai somente blocos de texto, sem converter metadados em texto."""
    if isinstance(content, str):
        return content
    blocos = []
    for bloco in content:
        if isinstance(bloco, str):
            blocos.append(bloco)
        elif isinstance(bloco, dict) and isinstance(bloco.get("text"), str):
            blocos.append(bloco["text"])
    return "\n".join(blocos)


def turno_atual(mensagens):
    """Separa o turno corrente: resultados antigos não são novas consultas."""
    for i in range(len(mensagens) - 1, -1, -1):
        if isinstance(mensagens[i], HumanMessage):
            return mensagens[i:]
    return []


def horizonte_explicito(mensagens):
    """Extrai uma duração inequívoca; ambiguidades permanecem com o modelo."""
    turno = turno_atual(mensagens)
    if not turno:
        return None
    pergunta = texto_visivel(turno[0].content)
    if CONCEITUAL.search(pergunta):
        return None
    seguimento = SEGUIMENTO.fullmatch(pergunta)
    if seguimento:
        # Uma resposta curta só é horizonte se houver contexto de previsão
        # imediatamente anterior, e não qualquer previsão antiga na thread.
        anteriores = mensagens[:len(mensagens) - len(turno)]
        if anteriores and isinstance(anteriores[-1], AIMessage):
            anterior = texto_visivel(anteriores[-1].content)
            if PREVISAO.search(anterior) and re.search(
                r"\b(?:dias?|horizonte|days?)\b", anterior, re.I
            ):
                return int(seguimento[1])
    if not PREVISAO.search(pergunta):
        return None
    duracoes = {int(a or b) for a, b in DURACAO.findall(pergunta)}
    return next(iter(duracoes)) if len(duracoes) == 1 else None


@before_agent(can_jump_to=["end"])
def validar_horizonte(state, runtime):
    """Rejeita um pedido fora do intervalo sem consultar API nem LLM."""
    dias = horizonte_explicito(state["messages"])
    if dias is not None and not 1 <= dias <= 7:
        return {
            "messages": [AIMessage(
                content="A previsão desta ferramenta cobre de 1 a 7 dias, incluindo hoje. "
                        "Escolha um horizonte de 1 a 7 dias para consultar.",
                response_metadata={"guardrail": "horizonte_invalido"},
            )],
            "jump_to": "end",
        }
    return None


def remover_avisos(content):
    """Remove ocorrências literais dos avisos antes de recalcular a condição."""
    def limpar(texto):
        if not any(aviso in texto for aviso in AVISOS):
            return texto
        for aviso in AVISOS:
            texto = texto.replace(aviso, "")
        return texto.rstrip()

    if isinstance(content, str):
        return limpar(content) if any(a in content for a in AVISOS) else content
    blocos = []
    for b in content:
        if isinstance(b, str):
            limpo = limpar(b)
            if limpo or limpo == b:
                blocos.append(limpo)
        elif isinstance(b, dict) and isinstance(b.get("text"), str):
            limpo = limpar(b["text"])
            # Remove somente o bloco textual simples que continha apenas
            # avisos; qualquer outro metadado do bloco é preservado.
            if limpo or limpo == b["text"] or set(b) != {"type", "text"}:
                blocos.append({**b, "text": limpo})
        else:
            blocos.append(b)
    return blocos


def anexar(content, texto):
    if not texto:
        return content
    if isinstance(content, str):
        return content.rstrip() + ("\n\n" if content.strip() else "") + texto
    return [*content, {"type": "text", "text": texto}]


def envelopes_http(turno):
    """Lê somente mensagens das tools HTTP realmente presentes no turno."""
    for m in turno:
        if not isinstance(m, ToolMessage) or m.name not in HTTP_TOOLS:
            continue
        if not isinstance(m.content, str):
            continue
        try:
            envelope = json.loads(m.content)
        except (ValueError, TypeError):
            continue
        if isinstance(envelope, dict) and isinstance(envelope.get("ok"), bool):
            yield m.name, envelope


def rodape_http(turno, texto):
    """Evidência da origem e do instante, não valida a narrativa do LLM."""
    linhas = []
    for nome, envelope in envelopes_http(turno):
        fonte, instante = envelope.get("fonte"), envelope.get("consultado_em")
        if not isinstance(fonte, str) or not isinstance(instante, str):
            continue
        dados = envelope.get("dados") or {}
        linha = f"- {nome}: {fonte}; consultado em {instante} (UTC)."
        if envelope["ok"] is False:
            linha += f" Resultado: {envelope.get('erro', {}).get('codigo', 'erro')}."
        elif nome == "consultar_meteorologia":
            fuso = dados.get("fuso_horario")
            previsao = dados.get("previsao_diaria") or []
            if fuso:
                linha += f" Fuso: {fuso}."
            datas = [d.get("data") for d in previsao if isinstance(d, dict) and d.get("data")]
            if datas:
                linha += f" Período local: {datas[0]} a {datas[-1]}."
        else:
            candidatos = dados.get("candidatos") or []
            if len(candidatos) == 1 and candidatos[0].get("fuso_horario"):
                linha += f" Fuso do candidato: {candidatos[0]['fuso_horario']}."
        # Evita repetir rodapés de ferramentas idênticas.
        if linha not in linhas:
            linhas.append(linha)
    rodape = MARCADOR_FONTE + "\n" + "\n".join(linhas) if linhas else ""
    return rodape if rodape not in texto else ""


@after_model
def aviso_contextual(state, runtime):
    """Trata somente a AIMessage corrente quando for uma resposta final."""
    mensagens = state["messages"]
    if not mensagens or not isinstance(mensagens[-1], AIMessage):
        return None
    atual = mensagens[-1]
    # Mensagens intermediárias e chamadas inválidas precisam manter o rastro.
    if atual.tool_calls or atual.invalid_tool_calls or not atual.content:
        return None
    turno = turno_atual(mensagens)
    original = atual.content
    content = remover_avisos(original)
    texto = texto_visivel(content)

    # M3-P01: apenas uma alegação reconhecível de inexistência em pedido
    # explícito sem retorno HTTP de geocodificação. Nunca fabricar consulta.
    pergunta = texto_visivel(turno[0].content) if turno else ""
    if (
        (PREVISAO.search(pergunta) or BUSCA_LOCAL.search(pergunta))
        and PEDIDO.search(pergunta) and not CONCEITUAL.search(pergunta)
        and AUSENCIA.search(texto)
        and not any(isinstance(m, ToolMessage) and m.name in HTTP_TOOLS for m in turno)
    ):
        content = "Não realizei uma consulta externa nesta resposta. Não posso confirmar " \
                  "a disponibilidade ou inexistência da localidade sem consultar a fonte."
        texto = content

    # Avisos baseados no conteúdo da resposta, não em todo o histórico.
    avisos = []
    if FINANCEIRO.search(texto) or TICKER.search(texto):
        avisos.append(AVISO_FINANCEIRO)
    if AMBIENTAL.search(texto) or COORDENADA.search(texto):
        avisos.append(AVISO_AMBIENTAL)

    # Rodapé feito com dados estruturados da tool, sem inventar metadados.
    content = anexar(content, rodape_http(turno, texto))
    content = anexar(content, "\n\n".join(avisos))
    if content == original:
        return None
    # Mesmo ID: o reducer de mensagens substitui a AIMessage em vez de duplicá-la.
    return {"messages": [atual.model_copy(update={"content": content})]}


def criar_middlewares():
    """Novas instâncias do detector por agente; after_model em ordem reversa."""
    return [
        validar_horizonte,
        PIIMiddleware(
            "cpf",
            detector=CPF,
            strategy="redact",
            apply_to_input=False,
            apply_to_output=True,
            apply_to_tool_results=False,
        ),
        aviso_contextual,
    ]
