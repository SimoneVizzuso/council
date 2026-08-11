import queue
import sys
import threading
import time
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.spinner import Spinner

from src.graph import build_graph, route_after_judge
from src.state import AgentState

console = Console()

_SENTINEL = object()

_NODE_STYLES: dict[str, tuple[str, str]] = {
    "search": ("Ricerca Web", "cyan"),
    "strategist_a": ("Strategist A · Analitico (qwen3.6:35b)", "blue"),
    "strategist_b": ("Strategist B · Creativo (gemma4:31b)", "magenta"),
    "synthesizer_skeptic": ("Sintesi & Advocatus Diaboli", "yellow"),
    "slm_judge": ("Giudice SLM (qwen3.5:9b)", "green"),
    "finalize": ("Finalizzazione", "white"),
}

_NODE_CONTENT_KEYS: dict[str, tuple[str, ...]] = {
    "search": ("search_data",),
    "strategist_a": ("proposal_a",),
    "strategist_b": ("proposal_b",),
    "synthesizer_skeptic": ("unified_proposal", "critique"),
    "slm_judge": ("score", "feedback"),
    "finalize": (),
}

_NODE_SEQUENCE: dict[str, str] = {
    "search": "strategist_a",
    "strategist_a": "strategist_b",
    "strategist_b": "synthesizer_skeptic",
    "synthesizer_skeptic": "slm_judge",
}


def build_initial_state(topic: str) -> AgentState:
    return {
        "topic": topic,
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


def _format_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}m {secs:02d}s"


def _waiting_text(node_name: str, elapsed: float) -> str:
    title, _ = _NODE_STYLES.get(node_name, (node_name, "white"))
    return f"{title} in corso... {_format_elapsed(elapsed)}"


def _next_node_label(
    node_name: str, final_state: AgentState, update: dict[str, Any]
) -> str | None:
    if node_name == "slm_judge":
        merged: AgentState = {**final_state, **update}  # type: ignore[typeddict-item]
        return "strategist_a" if route_after_judge(merged) == "continue" else "finalize"
    return _NODE_SEQUENCE.get(node_name)


def _render_node_update(
    node_name: str, update: dict[str, Any], out: Console, elapsed: float
) -> None:
    title, color = _NODE_STYLES.get(node_name, (node_name, "white"))
    title = f"{title} · {_format_elapsed(elapsed)}"
    keys = _NODE_CONTENT_KEYS.get(node_name, tuple(update.keys()))
    body = "\n\n".join(
        f"[bold]{key}[/bold]: {update[key]}" for key in keys if key in update
    )
    out.print(Panel(body or "Nessun aggiornamento.", title=title, border_style=color))


def run_council(
    topic: str,
    graph: Any = None,
    console: Console = console,
) -> AgentState:
    compiled_graph: Any = graph or build_graph()
    initial_state = build_initial_state(topic)
    final_state: AgentState = initial_state

    console.print(
        Panel(
            f"Topic: {topic}", title="Concilio di Strategi", border_style="bold white"
        )
    )

    events: queue.Queue[Any] = queue.Queue()

    def _produce() -> None:
        try:
            for item in compiled_graph.stream(
                initial_state, stream_mode=["updates", "values"]
            ):
                events.put(item)
        except Exception as exc:  # noqa: BLE001 - forwarded to main thread, not swallowed
            events.put(exc)
        finally:
            events.put(_SENTINEL)

    thread = threading.Thread(target=_produce, daemon=True)
    thread.start()

    current_node = "search"
    start_time = time.monotonic()
    spinner = Spinner("dots", text=_waiting_text(current_node, 0.0))

    with Live(spinner, console=console, refresh_per_second=10, transient=True):
        while True:
            spinner.update(
                text=_waiting_text(current_node, time.monotonic() - start_time)
            )
            try:
                item = events.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is _SENTINEL:
                break
            if isinstance(item, Exception):
                raise item

            mode, chunk = item
            if mode == "values":
                final_state = chunk
            elif mode == "updates":
                for node_name, update in chunk.items():
                    elapsed = time.monotonic() - start_time
                    _render_node_update(node_name, update or {}, console, elapsed)
                    next_node = _next_node_label(node_name, final_state, update or {})
                    if next_node:
                        current_node = next_node
                        start_time = time.monotonic()

    thread.join()
    return final_state


def main() -> None:
    topic = Prompt.ask("Inserisci il topic di business da esplorare")
    final_state = run_council(topic)

    console.print(
        Panel(
            final_state["unified_proposal"],
            title="Proposta Finale",
            border_style="bold green",
        )
    )
    console.print(
        f"Punteggio finale: {final_state['score']} in {final_state['iterations']} iterazioni"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[bold red]Interrotto dall'utente (Ctrl+C).[/bold red]")
        sys.exit(130)
