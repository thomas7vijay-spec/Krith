
import os
from pathlib import Path

from dotenv import load_dotenv
from tavily import TavilyClient

from cache import get_cache, set_cache


load_dotenv(Path(__file__).resolve().parent / ".env")

API_KEY = os.getenv("TAVILY_API_KEY", "").strip()


def search_web(
    query: str,
    max_results: int = 5,
) -> list[dict]:
    """Search the web using Tavily and cache the results."""

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not 1 <= max_results <= 10:
        raise ValueError("max_results must be between 1 and 10.")

    if not API_KEY:
        raise RuntimeError(
            "TAVILY_API_KEY is missing. Check your .env file."
        )

    normalized_query = " ".join(query.lower().split())
    cache_key = f"tavily:advanced:{max_results}:{normalized_query}"

    cached_results = get_cache(cache_key)

    if cached_results is not None:
        print("Web search cache hit.")
        return cached_results

    print("Searching the web using Tavily...")

    try:
        client = TavilyClient(api_key=API_KEY)

        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
        )

    except Exception as exc:
        # Avoid printing credentials or sensitive request details.
        raise RuntimeError(
            "Tavily search failed. Check your API key, "
            "account limits, and internet connection."
        ) from exc

    results = []

    for item in response.get("results", []):
        url = item.get("url", "").strip()
        title = item.get("title", "").strip()
        content = item.get("content", "").strip()

        if not url or not content:
            continue

        results.append(
            {
                "title": title or url,
                "url": url,
                "content": content,
                "score": item.get("score"),
                "source": "web",
            }
        )

    set_cache(cache_key, results, ttl_seconds=3600)

    return results