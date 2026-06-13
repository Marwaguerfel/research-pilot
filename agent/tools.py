import os
import urllib.request
import urllib.error
import re
from html.parser import HTMLParser

import anthropic
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()


# ── HTML stripper ────────────────────────────────────────────────────────────

class _HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self._chunks: list[str] = []

    def handle_data(self, data: str) -> None:
        self._chunks.append(data)

    def get_text(self) -> str:
        return " ".join(self._chunks)


def _strip_html(raw: str) -> str:
    stripper = _HTMLStripper()
    stripper.feed(raw)
    text = stripper.get_text()
    return re.sub(r"\s+", " ", text).strip()


# ── Tool implementations ─────────────────────────────────────────────────────

def web_search(query: str) -> str:
    """Search the web and return top 3 results as a formatted string."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Error: TAVILY_API_KEY not set."
    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=3)
        results = response.get("results", [])
        if not results:
            return "No results found."
        lines: list[str] = []
        for r in results:
            lines.append(f"Title: {r.get('title', 'N/A')}")
            lines.append(f"Snippet: {r.get('content', 'N/A')}")
            lines.append(f"URL: {r.get('url', 'N/A')}")
            lines.append("---")
        return "\n".join(lines)
    except Exception as e:
        return f"Search error: {e}"


def fetch_page(url: str) -> str:
    """Fetch a URL and return the first 2000 characters of plain text."""
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (ResearchPilot/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw_html = resp.read().decode("utf-8", errors="ignore")
        text = _strip_html(raw_html)
        return text[:2000] if text else "Page appears empty."
    except urllib.error.HTTPError as e:
        return f"HTTP error {e.code}: {e.reason}"
    except urllib.error.URLError as e:
        return f"URL error: {e.reason}"
    except Exception as e:
        return f"Fetch error: {e}"


def retrieve_memory(query: str) -> str:
    """Search ChromaDB for past research relevant to the query."""
    try:
        from memory.store import ResearchMemory
        memory = ResearchMemory()
        results = memory.retrieve_relevant(query, n_results=3)
        if not results:
            return "No relevant memory. Proceed with web search."
        lines = ["MEMORY HIT — Found relevant past research:"]
        for i, r in enumerate(results, 1):
            lines.append(
                f"[{i}] Previously researched: '{r['question']}'\n"
                f"    Key finding: {r['text'][:300]}\n"
                f"    Source: {r['source_url']}"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"Memory retrieval error: {e}"


def save_research_to_memory(question: str, summary: str, url: str) -> str:
    """Save a research finding to ChromaDB long-term memory."""
    try:
        from memory.store import ResearchMemory
        memory = ResearchMemory()
        memory.save_research(question=question, summary=summary, source_url=url)
        return f"Saved to memory. Total documents: {memory.get_stats()['total_documents']}"
    except Exception as e:
        return f"Memory save error: {e}"


def summarize_text(text: str, question: str) -> str:
    """Summarize text keeping only content relevant to the question."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return "Error: ANTHROPIC_API_KEY not set."
    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=300,
            system=(
                "You are a research assistant. "
                "Extract only the information relevant to the question. Be concise."
            ),
            messages=[
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nText to summarize:\n{text}",
                }
            ],
        )
        return message.content[0].text
    except Exception as e:
        return f"Summarization error: {e}"


# ── Anthropic tool-use definitions ───────────────────────────────────────────

TOOLS: list[dict] = [
    {
        "name": "web_search",
        "description": (
            "Search the web for information on a given query. "
            "Returns the top 3 results with title, snippet, and URL."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to look up.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_page",
        "description": (
            "Fetch the text content of a web page by URL. "
            "Returns up to 2000 characters of plain text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The full URL of the page to fetch.",
                }
            },
            "required": ["url"],
        },
    },
    {
        "name": "retrieve_memory",
        "description": (
            "Search past research sessions stored in memory. "
            "Call this before web_search to avoid redundant lookups."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The topic or question to search memory for.",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "save_research_to_memory",
        "description": "Save a research finding to long-term memory for future sessions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "The research question."},
                "summary":  {"type": "string", "description": "The summarized finding."},
                "url":      {"type": "string", "description": "The source URL."},
            },
            "required": ["question", "summary", "url"],
        },
    },
]

# Maps tool name → callable for use in tool_node
TOOL_REGISTRY: dict[str, callable] = {
    "web_search": web_search,
    "fetch_page": fetch_page,
    "retrieve_memory": retrieve_memory,
    "save_research_to_memory": save_research_to_memory,
}
