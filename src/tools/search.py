from ddgs import DDGS


class SearchError(Exception):
    """Raised when the web search backend fails to return results."""


def web_search(query: str, max_results: int = 5) -> str:
    try:
        results = DDGS().text(query, max_results=max_results)
    except Exception as exc:
        raise SearchError(f"Ricerca web fallita per la query '{query}': {exc}") from exc

    if not results:
        return f"Nessun risultato trovato per la query: '{query}'"

    return "\n".join(
        f"- {result.get('title', '')}: {result.get('body', '')} ({result.get('href', '')})"
        for result in results
    )
