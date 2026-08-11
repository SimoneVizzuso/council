import json
from pathlib import Path

from src.state import AgentState
from src.storage.exporter import _slugify, export_report


def _sample_state() -> AgentState:
    return {
        "topic": "AI Note-Taking Apps!",
        "search_data": "raw search results",
        "proposal_a": "structured proposal",
        "proposal_b": "creative proposal",
        "unified_proposal": "merged proposal",
        "critique": "risks and gaps",
        "score": 9,
        "iterations": 1,
        "feedback": "",
        "history": [
            {
                "iteration": 1,
                "proposal_a": "structured proposal",
                "proposal_b": "creative proposal",
                "unified_proposal": "merged proposal",
                "critique": "risks and gaps",
                "score": 9,
                "feedback": "",
            }
        ],
        "node_metrics": [
            {
                "node": "strategist_a",
                "iteration": 1,
                "duration_seconds": 12.5,
                "output_chars": 200,
                "tokens_in": 100,
                "tokens_out": 50,
            }
        ],
    }


def test_export_report_writes_json_and_markdown(tmp_path: Path) -> None:
    state = _sample_state()

    json_path, md_path = export_report(state, output_dir=tmp_path)

    assert json_path.exists()
    assert md_path.exists()
    assert json_path.suffix == ".json"
    assert md_path.suffix == ".md"
    assert "ai-note-taking-apps" in json_path.stem.lower()


def test_export_report_json_content_matches_state(tmp_path: Path) -> None:
    state = _sample_state()

    json_path, _ = export_report(state, output_dir=tmp_path)

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["topic"] == state["topic"]
    assert saved["unified_proposal"] == state["unified_proposal"]
    assert saved["history"] == state["history"]


def test_export_report_markdown_content(tmp_path: Path) -> None:
    state = _sample_state()

    _, md_path = export_report(state, output_dir=tmp_path)

    content = md_path.read_text(encoding="utf-8")
    assert state["topic"] in content
    assert state["unified_proposal"] in content
    assert state["critique"] in content
    assert "9" in content


def test_export_report_markdown_includes_node_metrics_table(tmp_path: Path) -> None:
    state = _sample_state()

    _, md_path = export_report(state, output_dir=tmp_path)

    content = md_path.read_text(encoding="utf-8")
    assert "Metriche per nodo" in content
    assert "strategist_a" in content
    assert "12.5" in content
    assert "100" in content
    assert "50" in content


def test_export_report_truncates_very_long_topic(tmp_path: Path) -> None:
    state = _sample_state()
    state["topic"] = (
        "SaaS creator assistant: l'utente registra il video, la sua unicita', "
        "il sistema fa tutto il resto. Ideation topic research basata sul canale, "
        "script auto-generato da uno spunto, montaggio automatico con transizioni, "
        "aggiunta effetti, grafica, ottimizzazione SEO, pubblicazione multi-piattaforma "
        "YouTube TikTok Instagram. Target: creator indie, gaming, dev, education. "
        "Mercato, competitor Opus Clip Descript, pricing differenziale tecnico."
    )

    json_path, md_path = export_report(state, output_dir=tmp_path)

    assert json_path.exists()
    assert md_path.exists()
    assert len(json_path.name.encode("utf-8")) <= 255
    assert len(md_path.name.encode("utf-8")) <= 255


def test_slugify_truncates_long_text() -> None:
    slug = _slugify("parola " * 100)

    assert len(slug) <= 80
    assert not slug.endswith("-")


def test_slugify_keeps_short_text_unchanged() -> None:
    assert _slugify("AI Note-Taking Apps!") == "ai-note-taking-apps"
