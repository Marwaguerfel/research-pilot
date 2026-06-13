import sys
import os

# Ensure project root is on the path when run directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import FastMCP
from memory.store import ResearchMemory

mcp = FastMCP("research-memory-server")


@mcp.tool()
def search_memory(query: str) -> str:
    """Search past research sessions for relevant information."""
    memory = ResearchMemory()
    results = memory.retrieve_relevant(query)
    if not results:
        return "No relevant memory found."

    lines = [f"Found {len(results)} relevant past research(es):"]
    for i, r in enumerate(results, 1):
        excerpt = r["text"][:200].replace("\n", " ")
        lines.append(f"[{i}] Topic: {r['question']} | Source: {r['source_url']} | Excerpt: {excerpt}")
    return "\n".join(lines)


@mcp.tool()
def save_to_memory(question: str, summary: str, source_url: str) -> str:
    """Save a research finding to long-term memory."""
    memory = ResearchMemory()
    memory.save_research(question=question, summary=summary, source_url=source_url)
    stats = memory.get_stats()
    return f"Saved successfully. Memory now has {stats['total_documents']} documents."


@mcp.tool()
def memory_stats() -> str:
    """Get statistics about the research memory."""
    memory = ResearchMemory()
    stats = memory.get_stats()
    return f"Collection: {stats['collection_name']} | Total documents: {stats['total_documents']}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
