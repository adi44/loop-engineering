import os
import httpx
from agent.tool import Tool

_SERPER_URL = "https://google.serper.dev/search"


def _search(query: str, num_results: int = 5) -> str:
    api_key = os.environ.get("SERPER_API_KEY", "")
    if not api_key:
        return "SERPER_API_KEY not set — web search unavailable."

    r = httpx.post(
        _SERPER_URL,
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "num": num_results},
        timeout=15.0,
    )
    r.raise_for_status()
    data = r.json()

    results = []
    for item in data.get("organic", [])[:num_results]:
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        link = item.get("link", "")
        results.append(f"- {title}\n  {snippet}\n  {link}")

    return "\n\n".join(results) if results else "No results found."


web_search = Tool(
    name="web_search",
    description="Search the web for current information. Returns titles, snippets, and URLs.",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query",
            },
            "num_results": {
                "type": "integer",
                "description": "Number of results to return (default 5, max 10)",
                "default": 5,
            },
        },
        "required": ["query"],
    },
    fn=_search,
)
