"""Script manuale di verifica connettivita verso i tre endpoint Ollama.

Non e una suite pytest: esegui dalla root del progetto con
`uv run python -m scripts.check_connection` (necessario come modulo, non come
file diretto, perche' `src` deve essere risolvibile da sys.path).
"""

from src.agents.nodes import build_judge_llm, build_llm
from src.config import settings


def main() -> None:
    llm_a = build_llm(
        settings.ollama_remote_url, settings.model_agent_a, settings.request_timeout
    )
    llm_b = build_llm(
        settings.ollama_remote_url, settings.model_agent_b, settings.request_timeout
    )
    llm_judge = build_judge_llm(
        settings.ollama_local_url,
        settings.model_slm,
        settings.request_timeout,
        num_ctx=settings.judge_num_ctx,
    )

    for name, llm in (
        ("Strategist A", llm_a),
        ("Strategist B", llm_b),
        ("Judge SLM", llm_judge),
    ):
        result = llm.invoke("Ciao, chi sei?")
        print(f"[{name}] {result.content}")

    print("Ollama funzionante!")


if __name__ == "__main__":
    main()
