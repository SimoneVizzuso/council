from typing import Any

import pytest

from src.agents.nodes import (
    build_judge_llm,
    build_llm,
    extract_sections,
    search_node,
    slm_judge_node,
    strategist_a_node,
    strategist_b_node,
    synthesizer_skeptic_node,
)
from src.state import AgentState
from src.tools.search import SearchError


class _FakeResponse:
    def __init__(
        self,
        content: str,
        response_metadata: dict[str, Any] | None = None,
        usage_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.content = content
        self.response_metadata = response_metadata or {}
        self.usage_metadata = usage_metadata


class _FakeLLM:
    def __init__(
        self,
        content: str,
        response_metadata: dict[str, Any] | None = None,
        usage_metadata: dict[str, Any] | None = None,
    ) -> None:
        self._content = content
        self._response_metadata = response_metadata
        self._usage_metadata = usage_metadata
        self.last_prompt: str | None = None

    def invoke(self, prompt: str) -> _FakeResponse:
        self.last_prompt = prompt
        return _FakeResponse(
            self._content, self._response_metadata, self._usage_metadata
        )


def _base_state(**overrides: Any) -> AgentState:
    state: AgentState = {
        "topic": "AI note-taking apps",
        "search_data": "",
        "proposal_a": "",
        "proposal_b": "",
        "unified_proposal": "",
        "critique": "",
        "score": 0,
        "iterations": 0,
        "feedback": "",
        "history": [],
        "node_metrics": [],
    }
    state.update(overrides)  # type: ignore[typeddict-item]
    return state


# --- build_llm -----------------------------------------------------------


def test_build_llm_configures_base_url_model_and_timeout() -> None:
    llm = build_llm(
        base_url="http://localhost:11434/v1", model="qwen3.6:35b", timeout=90
    )

    assert llm.model_name == "qwen3.6:35b"
    assert llm.openai_api_base == "http://localhost:11434/v1"
    assert llm.request_timeout == 90


def test_build_llm_sets_max_tokens() -> None:
    llm = build_llm(
        base_url="http://localhost:11435/v1",
        model="qwen3.5:9b",
        timeout=60,
        max_tokens=4096,
    )

    assert llm.max_tokens == 4096


# --- build_judge_llm ---------------------------------------------------------


def test_build_judge_llm_strips_v1_suffix_from_base_url() -> None:
    llm = build_judge_llm(
        base_url="http://localhost:11435/v1", model="qwen3.5:9b", timeout=60
    )

    assert llm.base_url == "http://localhost:11435"


def test_build_judge_llm_disables_reasoning() -> None:
    llm = build_judge_llm(
        base_url="http://localhost:11435/v1", model="qwen3.5:9b", timeout=60
    )

    assert llm.reasoning is False


def test_build_judge_llm_sets_num_ctx_and_num_predict() -> None:
    llm = build_judge_llm(
        base_url="http://localhost:11435/v1",
        model="qwen3.5:9b",
        timeout=60,
        max_tokens=4096,
        num_ctx=16384,
    )

    assert llm.num_ctx == 16384
    assert llm.num_predict == 4096


def test_build_judge_llm_sets_client_timeout() -> None:
    llm = build_judge_llm(
        base_url="http://localhost:11435/v1", model="qwen3.5:9b", timeout=90
    )

    assert llm.sync_client_kwargs == {"timeout": 90}


# --- extract_sections -------------------------------------------------------


def test_extract_sections_plain() -> None:
    text = "<<<SCORE>>>\n7\n\n<<<FEEDBACK>>>\nok"
    assert extract_sections(text, ("SCORE", "FEEDBACK"), "test") == {
        "SCORE": "7",
        "FEEDBACK": "ok",
    }


def test_extract_sections_with_markdown_fence() -> None:
    text = "```\n<<<SCORE>>>\n8\n\n<<<FEEDBACK>>>\nbuono\n```"
    assert extract_sections(text, ("SCORE", "FEEDBACK"), "test") == {
        "SCORE": "8",
        "FEEDBACK": "buono",
    }


def test_extract_sections_with_leading_thinking_block() -> None:
    text = (
        "<think>Ragiono sulla proposta passo dopo passo...\n"
        "considero rischi e opportunita</think>\n"
        "<<<SCORE>>>\n6\n\n<<<FEEDBACK>>>\nmanca un piano di pricing"
    )
    assert extract_sections(text, ("SCORE", "FEEDBACK"), "test") == {
        "SCORE": "6",
        "FEEDBACK": "manca un piano di pricing",
    }


def test_extract_sections_tolerates_quotes_and_multiline_markdown() -> None:
    text = (
        '<<<UNIFIED_PROPOSAL>>>\n# 🚀 STRATEGY: "The Lore Engine"\n\n'
        '## Sezione con virgolette "interne" e backslash \\rightarrow\n\n'
        "<<<CRITIQUE>>>\nRischio principale: costi di inferenza."
    )
    sections = extract_sections(text, ("UNIFIED_PROPOSAL", "CRITIQUE"), "test")
    assert '"The Lore Engine"' in sections["UNIFIED_PROPOSAL"]
    assert sections["CRITIQUE"] == "Rischio principale: costi di inferenza."


def test_extract_sections_tolerates_garbled_markers_from_small_model() -> None:
    # Verbatim shape produced by qwen3.5:9b in a live run: markers close but not
    # exactly "<<<NAME>>>" (e.g. "<< SCORE>>", "<! FEEDBACK>>").
    text = "<< SCORE>>\n2.5\n\n<! FEEDBACK>>La proposta è incompleta."
    assert extract_sections(text, ("SCORE", "FEEDBACK"), "test") == {
        "SCORE": "2.5",
        "FEEDBACK": "La proposta è incompleta.",
    }


def test_extract_sections_fuzzy_fallback_ignores_similar_prose_lines() -> None:
    text = (
        "<! UNIFIED_PROPOSAL>>\n"
        "Il punteggio (score) del mercato e' alto.\n\n"
        "<! CRITIQUE>>\nRischio principale."
    )
    sections = extract_sections(text, ("UNIFIED_PROPOSAL", "CRITIQUE"), "test")
    assert sections["UNIFIED_PROPOSAL"] == "Il punteggio (score) del mercato e' alto."
    assert sections["CRITIQUE"] == "Rischio principale."


def test_extract_sections_raises_when_section_missing() -> None:
    with pytest.raises(ValueError, match="test"):
        extract_sections("<<<SCORE>>>\n7", ("SCORE", "FEEDBACK"), "test")


def test_extract_sections_raises_on_empty_text() -> None:
    with pytest.raises(ValueError, match="test"):
        extract_sections("", ("SCORE", "FEEDBACK"), "test")


# --- search_node -------------------------------------------------------


def test_search_node_populates_search_data(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.agents.nodes.web_search", lambda query: f"risultati per: {query}"
    )

    result = search_node(_base_state())

    assert "risultati per" in result["search_data"]
    assert "AI note-taking apps" in result["search_data"]


def test_search_node_records_node_metric(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.agents.nodes.web_search", lambda query: f"risultati per: {query}"
    )

    result = search_node(_base_state())

    assert len(result["node_metrics"]) == 1
    metric = result["node_metrics"][0]
    assert metric["node"] == "search"
    assert metric["iteration"] == 1
    assert metric["duration_seconds"] >= 0
    assert metric["output_chars"] > 0
    assert metric["tokens_in"] is None
    assert metric["tokens_out"] is None


def test_search_node_falls_back_on_search_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise(query: str) -> str:
        raise SearchError("timeout")

    monkeypatch.setattr("src.agents.nodes.web_search", _raise)

    result = search_node(_base_state())

    assert "Ricerca fallita" in result["search_data"]


# --- strategist nodes ----------------------------------------------------


def test_strategist_a_node_generates_proposal() -> None:
    fake_llm = _FakeLLM("Proposta analitica strutturata")
    state = _base_state(search_data="dati di mercato")

    result = strategist_a_node(state, llm=fake_llm)

    assert result["proposal_a"] == "Proposta analitica strutturata"
    assert "dati di mercato" in (fake_llm.last_prompt or "")
    assert "REVISIONE" not in (fake_llm.last_prompt or "")


def test_strategist_a_node_records_node_metric_with_token_usage() -> None:
    fake_llm = _FakeLLM(
        "Proposta analitica strutturata",
        usage_metadata={"input_tokens": 120, "output_tokens": 80},
    )
    state = _base_state(search_data="dati di mercato")

    result = strategist_a_node(state, llm=fake_llm)

    assert len(result["node_metrics"]) == 1
    metric = result["node_metrics"][0]
    assert metric["node"] == "strategist_a"
    assert metric["iteration"] == 1
    assert metric["output_chars"] == len("Proposta analitica strutturata")
    assert metric["tokens_in"] == 120
    assert metric["tokens_out"] == 80


def test_strategist_a_node_includes_previous_proposal_when_revising() -> None:
    fake_llm = _FakeLLM("Proposta analitica rivista")
    state = _base_state(
        search_data="dati di mercato",
        unified_proposal="idea fusa del ciclo precedente",
        critique="rischio principale individuato",
        feedback="migliora il pricing",
    )

    strategist_a_node(state, llm=fake_llm)
    prompt = fake_llm.last_prompt or ""

    assert "REVISIONE" in prompt
    assert "idea fusa del ciclo precedente" in prompt
    assert "rischio principale individuato" in prompt
    assert "migliora il pricing" in prompt


def test_strategist_b_node_generates_proposal() -> None:
    fake_llm = _FakeLLM("Proposta creativa di posizionamento")
    state = _base_state(search_data="dati di mercato")

    result = strategist_b_node(state, llm=fake_llm)

    assert result["proposal_b"] == "Proposta creativa di posizionamento"
    assert "REVISIONE" not in (fake_llm.last_prompt or "")


def test_strategist_b_node_records_node_metric() -> None:
    fake_llm = _FakeLLM("Proposta creativa di posizionamento")
    state = _base_state(search_data="dati di mercato")

    result = strategist_b_node(state, llm=fake_llm)

    assert len(result["node_metrics"]) == 1
    assert result["node_metrics"][0]["node"] == "strategist_b"


def test_strategist_b_node_includes_previous_proposal_when_revising() -> None:
    fake_llm = _FakeLLM("Proposta creativa rivista")
    state = _base_state(
        search_data="dati di mercato",
        unified_proposal="idea fusa del ciclo precedente",
        critique="rischio principale individuato",
        feedback="cambia il target",
    )

    strategist_b_node(state, llm=fake_llm)
    prompt = fake_llm.last_prompt or ""

    assert "REVISIONE" in prompt
    assert "idea fusa del ciclo precedente" in prompt
    assert "rischio principale individuato" in prompt
    assert "cambia il target" in prompt


# --- synthesizer_skeptic_node ---------------------------------------------


def test_synthesizer_skeptic_node_parses_unified_and_critique() -> None:
    fake_llm = _FakeLLM(
        "<<<UNIFIED_PROPOSAL>>>\nidea fusa\n\n<<<CRITIQUE>>>\nrischio principale"
    )
    state = _base_state(proposal_a="proposta A", proposal_b="proposta B")

    result = synthesizer_skeptic_node(state, llm=fake_llm)

    assert result["unified_proposal"] == "idea fusa"
    assert result["critique"] == "rischio principale"


def test_synthesizer_skeptic_node_records_node_metric() -> None:
    fake_llm = _FakeLLM(
        "<<<UNIFIED_PROPOSAL>>>\nidea fusa\n\n<<<CRITIQUE>>>\nrischio principale",
        usage_metadata={"input_tokens": 300, "output_tokens": 90},
    )
    state = _base_state(proposal_a="proposta A", proposal_b="proposta B")

    result = synthesizer_skeptic_node(state, llm=fake_llm)

    assert len(result["node_metrics"]) == 1
    metric = result["node_metrics"][0]
    assert metric["node"] == "synthesizer_skeptic"
    assert metric["tokens_in"] == 300
    assert metric["tokens_out"] == 90
    assert metric["output_chars"] == len("idea fusarischio principale")


def test_synthesizer_skeptic_node_tolerates_unescaped_quotes_in_content() -> None:
    fake_llm = _FakeLLM(
        '<<<UNIFIED_PROPOSAL>>>\n# STRATEGY: "The Lore Engine" - AI SaaS\n\n'
        '## Dettagli con "virgolette" interne\n\n'
        "<<<CRITIQUE>>>\nRischio: costi di inferenza troppo alti."
    )
    state = _base_state(proposal_a="proposta A", proposal_b="proposta B")

    result = synthesizer_skeptic_node(state, llm=fake_llm)

    assert '"The Lore Engine"' in result["unified_proposal"]
    assert result["critique"] == "Rischio: costi di inferenza troppo alti."


# --- slm_judge_node --------------------------------------------------------


def test_slm_judge_node_updates_score_feedback_and_history() -> None:
    fake_llm = _FakeLLM(
        "<<<SCORE>>>\n7\n\n<<<FEEDBACK>>>\nbuona base, manca il go-to-market"
    )
    state = _base_state(
        unified_proposal="idea fusa",
        critique="rischio principale",
        proposal_a="proposta A",
        proposal_b="proposta B",
        iterations=0,
    )

    result = slm_judge_node(state, llm=fake_llm)

    assert result["score"] == 7
    assert result["feedback"] == "buona base, manca il go-to-market"
    assert result["iterations"] == 1
    assert len(result["history"]) == 1
    assert result["history"][0]["score"] == 7
    assert result["history"][0]["iteration"] == 1


def test_slm_judge_node_records_node_metric() -> None:
    fake_llm = _FakeLLM(
        "<<<SCORE>>>\n7\n\n<<<FEEDBACK>>>\nbuona base",
        usage_metadata={"input_tokens": 800, "output_tokens": 20},
    )
    state = _base_state(unified_proposal="idea fusa", critique="rischio")

    result = slm_judge_node(state, llm=fake_llm)

    assert len(result["node_metrics"]) == 1
    metric = result["node_metrics"][0]
    assert metric["node"] == "slm_judge"
    assert metric["iteration"] == 1
    assert metric["tokens_in"] == 800
    assert metric["tokens_out"] == 20


def test_slm_judge_node_handles_thinking_block_output() -> None:
    fake_llm = _FakeLLM(
        "<think>valuto rischi e completezza</think>\n"
        "<<<SCORE>>>\n9\n\n<<<FEEDBACK>>>\nnessuno"
    )
    state = _base_state(unified_proposal="idea fusa", critique="rischio", iterations=2)

    result = slm_judge_node(state, llm=fake_llm)

    assert result["score"] == 9
    assert result["iterations"] == 3


def test_slm_judge_node_raises_clear_error_on_empty_content() -> None:
    fake_llm = _FakeLLM("")
    state = _base_state(unified_proposal="idea fusa", critique="rischio")

    with pytest.raises(ValueError, match="giudice SLM"):
        slm_judge_node(state, llm=fake_llm)


def test_slm_judge_node_error_includes_finish_reason_diagnostics() -> None:
    fake_llm = _FakeLLM(
        "",
        response_metadata={
            "finish_reason": "length",
            "token_usage": {"completion_tokens": 16384},
        },
    )
    state = _base_state(unified_proposal="idea fusa", critique="rischio")

    with pytest.raises(ValueError, match=r"finish_reason='length'"):
        slm_judge_node(state, llm=fake_llm)


def test_synthesizer_skeptic_node_raises_clear_error_on_empty_content() -> None:
    fake_llm = _FakeLLM("")
    state = _base_state(proposal_a="proposta A", proposal_b="proposta B")

    with pytest.raises(ValueError, match="synthesizer/skeptic"):
        synthesizer_skeptic_node(state, llm=fake_llm)
