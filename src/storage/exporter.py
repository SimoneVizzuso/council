import json
import re
from datetime import UTC, datetime
from pathlib import Path

from src.state import AgentState

OUTPUT_DIR = Path("outputs")


_SLUG_MAX_LENGTH = 80


def _slugify(text: str, max_length: int = _SLUG_MAX_LENGTH) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    slug = slug[:max_length].rstrip("-")
    return slug or "report"


def _render_markdown(state: AgentState) -> str:
    lines = [
        f"# Report: {state['topic']}",
        "",
        f"**Punteggio finale**: {state['score']}",
        f"**Iterazioni**: {state['iterations']}",
        "",
        "## Proposta unificata",
        state["unified_proposal"],
        "",
        "## Critica (Advocatus Diaboli)",
        state["critique"],
        "",
        "## Storico iterazioni",
    ]
    for entry in state["history"]:
        lines.append(
            f"- Iterazione {entry.get('iteration')}: score {entry.get('score')} — "
            f"feedback: {entry.get('feedback') or 'n/a'}"
        )

    node_metrics = state.get("node_metrics") or []
    if node_metrics:
        lines += [
            "",
            "## Metriche per nodo",
            "",
            "| Iterazione | Nodo | Durata (s) | Output (char) | Token in | Token out |",
            "|---|---|---|---|---|---|",
        ]
        for m in node_metrics:
            lines.append(
                f"| {m.get('iteration')} | {m.get('node')} | "
                f"{m.get('duration_seconds')} | {m.get('output_chars')} | "
                f"{m.get('tokens_in') if m.get('tokens_in') is not None else '-'} | "
                f"{m.get('tokens_out') if m.get('tokens_out') is not None else '-'} |"
            )

    return "\n".join(lines) + "\n"


def export_report(
    state: AgentState, output_dir: Path = OUTPUT_DIR
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    base_name = f"{timestamp}-{_slugify(state['topic'])}"

    json_path = output_dir / f"{base_name}.json"
    md_path = output_dir / f"{base_name}.md"

    json_path.write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path.write_text(_render_markdown(state), encoding="utf-8")

    return json_path, md_path
