from typing import Any

import pytest

from src.tools.search import SearchError, web_search


class _FakeDDGS:
    def __init__(
        self,
        results: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._results = results or []
        self._error = error

    def text(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        if self._error is not None:
            raise self._error
        return self._results


def test_web_search_formats_results(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_results = [
        {
            "title": "Trend AI 2026",
            "body": "Il mercato cresce",
            "href": "https://example.com/a",
        },
        {
            "title": "Nicchie SaaS",
            "body": "Opportunita emergenti",
            "href": "https://example.com/b",
        },
    ]
    monkeypatch.setattr(
        "src.tools.search.DDGS",
        lambda: _FakeDDGS(results=fake_results),
    )

    output = web_search("AI note-taking apps")

    assert "Trend AI 2026" in output
    assert "https://example.com/a" in output
    assert "Nicchie SaaS" in output


def test_web_search_handles_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.tools.search.DDGS", lambda: _FakeDDGS(results=[]))

    output = web_search("query senza risultati")

    assert "Nessun risultato" in output


def test_web_search_raises_explicit_error_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.tools.search.DDGS",
        lambda: _FakeDDGS(error=RuntimeError("timeout di rete")),
    )

    with pytest.raises(SearchError, match="timeout di rete"):
        web_search("query che fallisce")
