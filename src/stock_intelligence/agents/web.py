"""``web_search``: the research agent's tool, on Tavily (a search API made for LLM agents).

Every page the agent sees gets an id (W1, W2, ...); claims cite it and quote its text, and code
checks the quote. Pages carry their date: the agent is told to prefer the last twelve months.
"""

from __future__ import annotations

import os

MAX_RESULTS = 5
MAX_CHARS = 1500  # of each page shown to the LLM: Tavily already returns the relevant part


class WebSearch:
    name = "web_search"
    description = (
        "Search recent news and articles on the web. Returns pages, each with an id like W2 to cite, its date "
        "and the relevant text. One specific question per search, e.g. 'Microsoft antitrust investigation 2026'."
    )

    def __init__(self, client=None, max_results: int = MAX_RESULTS) -> None:
        if client is None:
            from tavily import TavilyClient  # imported here: tests pass a fake client

            key = os.getenv("TAVILY_API_KEY")
            if not key:
                raise RuntimeError("Set TAVILY_API_KEY in .env")
            client = TavilyClient(key)
        self.client = client
        self.max_results = max_results
        self.cited: dict[str, dict] = {}  # id -> page (title, url, published, content)
        self._ids: dict[str, str] = {}  # url -> id
        self.searches = 0

    def __call__(self, query: str) -> str:
        self.searches += 1
        try:
            response = self.client.search(query, topic="news", time_range="year", max_results=self.max_results,
                                          search_depth="basic")
        except Exception as e:  # the agent can try another query
            return f"Search failed: {e}"
        blocks = []
        for result in response.get("results", []):
            url = result.get("url", "")
            if url not in self._ids:
                self._ids[url] = f"W{len(self._ids) + 1}"
                self.cited[self._ids[url]] = {"title": result.get("title", ""), "url": url,
                                              "published": result.get("published_date") or "date unknown",
                                              "content": (result.get("content") or "")[:MAX_CHARS]}
            page = self.cited[self._ids[url]]
            blocks.append(f"[{self._ids[url]}] {page['title']} ({page['published']})\n{page['content']}")
        return "\n\n".join(blocks) if blocks else "No result."
