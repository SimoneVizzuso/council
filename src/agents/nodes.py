import re
import time
from typing import Any, Protocol

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from src.config import settings
from src.state import AgentState
from src.tools.search import SearchError, web_search


class LLMClient(Protocol):
    def invoke(self, prompt: str) -> Any: ...


def build_llm(
    base_url: str,
    model: str,
    timeout: float,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=SecretStr("ollama"),
        timeout=timeout,
        max_completion_tokens=max_tokens,
    )


def build_judge_llm(
    base_url: str,
    model: str,
    timeout: float,
    max_tokens: int | None = None,
    num_ctx: int | None = None,
) -> ChatOllama:
    """Build the judge's LLM client against Ollama's native API.

    Unlike the OpenAI-compatible `/v1/chat/completions` endpoint (used for the
    other three nodes via `build_llm`), Ollama's native `/api/chat` reliably
    honors `num_ctx` and cleanly separates reasoning from the final answer via
    `reasoning=False`. On this Ollama version, `num_ctx` sent through the
    OpenAI-compatible endpoint is silently ignored and the context window
    stays hard-capped at ~4096 tokens, which truncates the judge mid-thought
    and produces an empty response — verified directly against the live
    endpoint (`total_tokens` stuck at 4096 regardless of the requested value).
    """
    return ChatOllama(
        model=model,
        base_url=base_url.removesuffix("/v1"),
        reasoning=False,
        num_predict=max_tokens,
        num_ctx=num_ctx,
        sync_client_kwargs={"timeout": timeout},
    )


_SECTION_RE = re.compile(
    r"<<<\s*([A-Z_]+)\s*>>>\s*\n?(.*?)(?=<<<\s*[A-Z_]+\s*>>>|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def extract_sections(
    text: str, required: tuple[str, ...], source: str
) -> dict[str, str]:
    """Extract labelled ``<<<NAME>>>`` sections from a free-text LLM response.

    Deliberately avoids JSON: models reliably emit unescaped quotes,
    backslashes and emoji inside long markdown fields, which breaks JSON
    parsing. Plain delimited sections sidestep escaping entirely.
    """
    if not text.strip():
        raise ValueError(
            f"{source} ha restituito una risposta vuota: probabilmente il budget di "
            "token (max_tokens/num_predict) e' stato esaurito durante il thinking del "
            "modello, prima che potesse scrivere la risposta finale. Aumenta max_tokens "
            "per questo endpoint."
        )

    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"```(?:\w+)?", "", cleaned).strip()

    sections = {
        name.upper(): value.strip() for name, value in _SECTION_RE.findall(cleaned)
    }

    missing = [name for name in required if name not in sections]
    if missing:
        sections.update(_fuzzy_section_split(cleaned, missing))
        missing = [name for name in required if name not in sections]

    if missing:
        raise ValueError(
            f"{source} non ha restituito le sezioni attese {missing} nel formato "
            f"'<<<NOME>>>'. Risposta ricevuta: {text!r}"
        )
    return sections


def _fuzzy_section_split(text: str, candidates: list[str]) -> dict[str, str]:
    """Fallback for markers a small model garbled (e.g. ``<! SCORE>>``).

    Scans line by line for a line that *starts* with a few punctuation/bracket
    characters followed by a candidate name (content may continue on the same
    line, as small models sometimes do). Anchoring to the line start and
    capping leading noise to a handful of characters keeps this safe against
    false positives in large free-text markdown bodies.
    """
    name_pattern = "|".join(re.escape(name) for name in candidates)
    marker_re = re.compile(
        rf"^[^A-Za-z0-9]{{0,4}}({name_pattern})[^A-Za-z0-9]{{0,4}}", re.IGNORECASE
    )

    lines = text.split("\n")
    markers: list[tuple[int, str, str]] = []
    for i, line in enumerate(lines):
        match = marker_re.match(line.strip())
        if match:
            markers.append(
                (i, match.group(1).upper(), line.strip()[match.end() :].strip())
            )

    sections: dict[str, str] = {}
    for idx, (line_no, name, inline_rest) in enumerate(markers):
        start = line_no + 1
        end = markers[idx + 1][0] if idx + 1 < len(markers) else len(lines)
        body = "\n".join(lines[start:end]).strip()
        sections[name] = f"{inline_rest}\n{body}".strip() if inline_rest else body
    return sections


def _node_metric(
    node_name: str,
    state: AgentState,
    duration_seconds: float,
    output_text: str = "",
    usage: Any = None,
) -> dict[str, Any]:
    """Build one row of run metrics (timing/tokens/output size) for a node.

    Collected so a full run can later be plotted/tabulated: how long each
    agent took per iteration, how token usage and output size grew as
    proposals were revised, etc. Persisted by `save_session` and included in
    the JSON/Markdown exports.
    """
    return {
        "node": node_name,
        "iteration": state["iterations"] + 1,
        "duration_seconds": round(duration_seconds, 2),
        "output_chars": len(output_text),
        "tokens_in": usage.get("input_tokens") if usage else None,
        "tokens_out": usage.get("output_tokens") if usage else None,
    }


def _invoke_and_extract(
    client: LLMClient, prompt: str, required: tuple[str, ...], source: str
) -> tuple[dict[str, str], Any]:
    response = client.invoke(prompt)
    try:
        return extract_sections(str(response.content), required, source), response
    except ValueError as exc:
        metadata = getattr(response, "response_metadata", None) or {}
        finish_reason = metadata.get("finish_reason") or metadata.get(
            "done_reason", "sconosciuto"
        )
        usage = getattr(response, "usage_metadata", None) or "sconosciuto"
        raise ValueError(
            f"{exc} [diagnostica: finish_reason={finish_reason!r}, usage={usage!r}]"
        ) from exc


def search_node(state: AgentState) -> dict[str, Any]:
    topic = state["topic"]
    queries = [
        f"{topic} trend di mercato",
        f"{topic} competitor e player principali",
    ]
    start = time.monotonic()
    results: list[str] = []
    for query in queries:
        try:
            results.append(web_search(query))
        except SearchError as exc:
            results.append(f"[Ricerca fallita per '{query}': {exc}]")
    search_data = "\n\n".join(results)
    metric = _node_metric("search", state, time.monotonic() - start, search_data)
    return {"search_data": search_data, "node_metrics": [metric]}


def _revision_context(state: AgentState) -> str:
    """Build the prior-iteration context block for strategist prompts.

    Without this, each loop back to the strategists only carried the judge's
    terse feedback string, not the proposal it referred to: strategists ended
    up inventing an unrelated business concept every iteration instead of
    revising a single evolving one, so scores oscillated instead of trending
    up. Including the previous unified proposal and critique anchors revision
    to a concrete, evolving document.
    """
    if not state.get("feedback"):
        return ""
    return (
        "\n\n--- REVISIONE DI UN CICLO PRECEDENTE ---\n"
        "Questa non e' la prima proposta: stai rivedendo il lavoro gia' fatto, non "
        "reinventando il prodotto da zero. Mantieni lo stesso concept, nome e "
        "posizionamento salvo che il feedback richieda esplicitamente di cambiarli. "
        "Modifica solo gli aspetti indicati nel feedback e nella critica.\n\n"
        f"Proposta unificata precedente:\n{state['unified_proposal']}\n\n"
        f"Critica ricevuta (Advocatus Diaboli):\n{state['critique']}\n\n"
        f"Feedback del giudice da affrontare punto per punto:\n{state['feedback']}"
    )


def strategist_a_node(
    state: AgentState, llm: LLMClient | None = None
) -> dict[str, Any]:
    client = llm or build_llm(
        settings.ollama_remote_url, settings.model_agent_a, settings.request_timeout
    )
    revision_context = _revision_context(state)
    instruction = (
        "Rivedi la proposta precedente affrontando punto per punto il feedback del "
        "giudice e la critica, mantenendo coerenza con quanto gia' proposto."
        if revision_context
        else "Genera una proposta di business analitica e strutturata (mercato, numeri, "
        "modello di business)."
    )
    prompt = (
        "Sei Strategist A, un analista di business rigoroso e orientato ai dati.\n"
        f"Topic: {state['topic']}\n\n"
        f"Dati di ricerca:\n{state['search_data']}{revision_context}\n\n{instruction}"
    )
    start = time.monotonic()
    response = client.invoke(prompt)
    content = str(response.content)
    metric = _node_metric(
        "strategist_a",
        state,
        time.monotonic() - start,
        content,
        getattr(response, "usage_metadata", None),
    )
    return {"proposal_a": content, "node_metrics": [metric]}


def strategist_b_node(
    state: AgentState, llm: LLMClient | None = None
) -> dict[str, Any]:
    client = llm or build_llm(
        settings.ollama_remote_url, settings.model_agent_b, settings.request_timeout
    )
    revision_context = _revision_context(state)
    instruction = (
        "Rivedi la proposta precedente affrontando punto per punto il feedback del "
        "giudice e la critica, mantenendo coerenza con quanto gia' proposto."
        if revision_context
        else "Genera una proposta di business creativa, indipendente da quella analitica."
    )
    prompt = (
        "Sei Strategist B, un pensatore creativo focalizzato su posizionamento e angoli "
        "di mercato non ovvi.\n"
        f"Topic: {state['topic']}\n\n"
        f"Dati di ricerca:\n{state['search_data']}{revision_context}\n\n{instruction}"
    )
    start = time.monotonic()
    response = client.invoke(prompt)
    content = str(response.content)
    metric = _node_metric(
        "strategist_b",
        state,
        time.monotonic() - start,
        content,
        getattr(response, "usage_metadata", None),
    )
    return {"proposal_b": content, "node_metrics": [metric]}


def synthesizer_skeptic_node(
    state: AgentState, llm: LLMClient | None = None
) -> dict[str, Any]:
    client: Any = llm or build_llm(
        settings.ollama_remote_url, settings.model_agent_b, settings.request_timeout
    )
    prompt = (
        "Ricopri due ruoli in un solo passaggio.\n\n"
        f"Proposta A (analitica):\n{state['proposal_a']}\n\n"
        f"Proposta B (creativa):\n{state['proposal_b']}\n\n"
        "1) Fondi il meglio delle due proposte in una proposta unificata coerente.\n"
        "2) Agisci da Advocatus Diaboli e attacca la proposta unificata individuandone "
        "rischi, barriere d'ingresso e falle in una critica.\n\n"
        "Rispondi ESCLUSIVAMENTE in questo formato esatto, senza JSON e senza code "
        "fence (i marcatori <<<...>>> sono obbligatori e non vanno usati altrove nel "
        "testo):\n\n"
        "<<<UNIFIED_PROPOSAL>>>\n"
        "<qui il testo della proposta unificata, anche su piu' righe>\n\n"
        "<<<CRITIQUE>>>\n"
        "<qui il testo della critica, anche su piu' righe>"
    )
    start = time.monotonic()
    sections, response = _invoke_and_extract(
        client, prompt, ("UNIFIED_PROPOSAL", "CRITIQUE"), "Il synthesizer/skeptic"
    )
    output_text = sections["UNIFIED_PROPOSAL"] + sections["CRITIQUE"]
    metric = _node_metric(
        "synthesizer_skeptic",
        state,
        time.monotonic() - start,
        output_text,
        getattr(response, "usage_metadata", None),
    )
    return {
        "unified_proposal": sections["UNIFIED_PROPOSAL"],
        "critique": sections["CRITIQUE"],
        "node_metrics": [metric],
    }


def slm_judge_node(state: AgentState, llm: LLMClient | None = None) -> dict[str, Any]:
    client: Any = llm or build_judge_llm(
        settings.ollama_local_url,
        settings.model_slm,
        settings.request_timeout,
        max_tokens=settings.judge_max_tokens,
        num_ctx=settings.judge_num_ctx,
    )
    prompt = (
        "Sei un giudice esperto di business strategy. Valuta la proposta unificata e la "
        "critica seguenti.\n\n"
        f"Proposta unificata:\n{state['unified_proposal']}\n\n"
        f"Critica:\n{state['critique']}\n\n"
        "Valuta qualita e completezza dell'idea su una scala da 1 a 10 e fornisci un "
        "feedback azionabile per il prossimo ciclo se il punteggio non e massimo.\n"
        "Rispondi TASSATIVAMENTE in questo formato esatto, senza JSON e senza code "
        "fence (i marcatori <<<...>>> sono obbligatori e non vanno usati altrove nel "
        "testo):\n\n"
        "<<<SCORE>>>\n"
        "<un numero intero da 1 a 10>\n\n"
        "<<<FEEDBACK>>>\n"
        "<feedback azionabile, oppure 'nessuno' se il punteggio e massimo>"
    )
    start = time.monotonic()
    sections, response = _invoke_and_extract(
        client, prompt, ("SCORE", "FEEDBACK"), "Il giudice SLM"
    )
    duration = time.monotonic() - start
    score_match = re.search(r"-?\d+", sections["SCORE"])
    if score_match is None:
        raise ValueError(
            f"Il giudice SLM non ha restituito un punteggio numerico valido: "
            f"{sections['SCORE']!r}"
        )
    score = int(score_match.group())
    feedback = sections["FEEDBACK"]
    iteration_number = state["iterations"] + 1
    metric = _node_metric(
        "slm_judge",
        state,
        duration,
        feedback,
        getattr(response, "usage_metadata", None),
    )

    history_entry = {
        "iteration": iteration_number,
        "proposal_a": state["proposal_a"],
        "proposal_b": state["proposal_b"],
        "unified_proposal": state["unified_proposal"],
        "critique": state["critique"],
        "score": score,
        "feedback": feedback,
    }
    return {
        "score": score,
        "feedback": feedback,
        "iterations": iteration_number,
        "history": [history_entry],
        "node_metrics": [metric],
    }
