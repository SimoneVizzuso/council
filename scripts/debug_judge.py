"""Script diagnostico: interroga l'endpoint SLM locale bypassando langchain,
per ispezionare la risposta JSON grezza di Ollama (content, campi di
reasoning/thinking, finish_reason, ecc).

Esegui dalla root del progetto con:
`uv run python -m scripts.debug_judge`
"""

import json
import urllib.error
import urllib.request

from src.config import settings

PROMPT = (
    "Sei un giudice esperto di business strategy. Valuta la proposta seguente.\n\n"
    "Proposta unificata: app di note AI per studenti.\n"
    "Critica: mercato affollato, difficile differenziarsi.\n\n"
    "Rispondi TASSATIVAMENTE con un oggetto JSON valido nella forma: "
    '{"score": <int>, "feedback": "<str>"}'
)


def _call(label: str, payload: dict[str, object]) -> None:
    url = f"{settings.ollama_local_url}/chat/completions"
    print(f"\n=== {label} -> POST {url} ===")
    print("payload:", json.dumps(payload, ensure_ascii=False, indent=2))

    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=settings.request_timeout) as resp:
            raw = resp.read().decode("utf-8")
            status = resp.status
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}")
        return
    except urllib.error.URLError as exc:
        print(f"ERRORE richiesta: {exc}")
        return

    print(f"status: {status}")
    try:
        data = json.loads(raw)
    except ValueError:
        print("risposta non JSON:", raw[:2000])
        return
    print("risposta grezza completa:")
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main() -> None:
    base_payload: dict[str, object] = {
        "model": settings.model_slm,
        "messages": [{"role": "user", "content": PROMPT}],
    }

    _call("senza parametri di thinking", dict(base_payload))
    _call(
        "con extra_body think=False (top-level)",
        {**base_payload, "think": False},
    )
    _call(
        "con prompt + /no_think",
        {
            **base_payload,
            "messages": [{"role": "user", "content": PROMPT + "\n\n/no_think"}],
        },
    )


if __name__ == "__main__":
    main()
