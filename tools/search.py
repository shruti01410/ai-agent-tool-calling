"""
Wikipedia information lookup tool.
Queries the Wikipedia Search and Summary REST API for factual, encyclopedic summaries.
Requires no API keys, free to use, and includes graceful error handling.
"""

from typing import Any, Dict
import requests
import urllib.parse

WIKI_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary"
REQUEST_TIMEOUT = 10
CUSTOM_HEADERS = {
    "User-Agent": "Task2AgentBot/1.0 (educational-search-tool; contact: student@example.com)"
}


def search_wikipedia(query: str) -> Dict[str, Any]:
    """
    Searches Wikipedia for an entity or concept and returns an encyclopedic summary.

    Args:
        query: Search query, person, concept, place, or term (e.g. 'Sundar Pichai', 'Quantum Computing').

    Returns:
        Dict with status, title, summary, url or error details.
    """
    if not query or not query.strip():
        return {
            "status": "error",
            "query": query,
            "error": "Search query cannot be empty.",
        }

    clean_query = query.strip()

    try:
        # Step 1: Search Wikipedia to find the exact matching page title
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": clean_query,
            "format": "json",
            "utf8": 1,
            "srlimit": 1,
        }
        search_resp = requests.get(
            WIKI_SEARCH_URL,
            params=search_params,
            headers=CUSTOM_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        search_resp.raise_for_status()
        search_data = search_resp.json()

        search_results = search_data.get("query", {}).get("search", [])
        if not search_results:
            return {
                "status": "error",
                "query": clean_query,
                "error": f"No Wikipedia articles found matching '{clean_query}'.",
            }

        matched_title = search_results[0].get("title")

        # Step 2: Fetch article summary using Wikipedia's REST API
        encoded_title = urllib.parse.quote(matched_title.replace(" ", "_"))
        summary_endpoint = f"{WIKI_SUMMARY_URL}/{encoded_title}"

        summary_resp = requests.get(
            summary_endpoint,
            headers=CUSTOM_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )

        if summary_resp.status_code == 404:
            return {
                "status": "error",
                "query": clean_query,
                "error": f"Summary page for '{matched_title}' was not found.",
            }

        summary_resp.raise_for_status()
        summary_data = summary_resp.json()

        title = summary_data.get("title", matched_title)
        extract = summary_data.get("extract", "")
        description = summary_data.get("description", "")
        page_url = (
            summary_data.get("content_urls", {}).get("desktop", {}).get("page", "")
        )

        if not extract:
            return {
                "status": "error",
                "query": clean_query,
                "error": f"Wikipedia article '{title}' contains no text summary.",
            }

        # Truncate summary if excessively long to keep agent prompt concise
        if len(extract) > 1200:
            extract = extract[:1200] + "... [read more on Wikipedia]"

        return {
            "status": "success",
            "query": clean_query,
            "title": title,
            "description": description,
            "summary": extract,
            "url": page_url,
        }

    except requests.Timeout:
        return {
            "status": "error",
            "query": clean_query,
            "error": "Wikipedia request timed out. Please try again.",
        }
    except requests.RequestException as e:
        return {
            "status": "error",
            "query": clean_query,
            "error": f"Network error connecting to Wikipedia: {str(e)}",
        }
    except Exception as e:
        return {
            "status": "error",
            "query": clean_query,
            "error": f"Unexpected error during Wikipedia search: {str(e)}",
        }
