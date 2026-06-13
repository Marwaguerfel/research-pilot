import os
from typing import Literal

import anthropic
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

from agent.state import ResearchState
from agent.tools import TOOLS, TOOL_REGISTRY, retrieve_memory, save_research_to_memory, summarize_text

load_dotenv()

MAX_ITERATIONS = 4
MODEL = "claude-sonnet-4-6"


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# ── Nodes ─────────────────────────────────────────────────────────────────────

def memory_check_node(state: ResearchState) -> ResearchState:
    """Check ChromaDB for relevant past research before hitting the web."""
    memory_result = retrieve_memory(state["question"])
    hit = not memory_result.startswith("No relevant memory")

    system_note = (
        f"CONTEXT FROM MEMORY: {memory_result}\n"
        "Use this to avoid redundant searches, but verify with web if needed."
        if hit
        else "No prior memory. Starting fresh research."
    )

    return {
        **state,
        "used_memory": hit,
        "memory_context": memory_result,
        "messages": [{"role": "user", "content": system_note}],
    }


def decide_node(state: ResearchState) -> ResearchState:
    """Ask Claude what to do next — call a tool or write the report."""
    messages = list(state["messages"])

    # Inject the research question if this is the very first decide call
    if not any(
        isinstance(m.get("content"), str) and state["question"] in m["content"]
        for m in messages
        if m.get("role") == "user"
    ):
        messages.append({
            "role": "user",
            "content": f"Research question: {state['question']}",
        })

    response = _client().messages.create(
        model=MODEL,
        max_tokens=1024,
        system=(
            "You are a research agent. Given the question and what you know so far, "
            "decide: call a tool (web_search, fetch_page, retrieve_memory, or "
            "save_research_to_memory) to gather or store information, "
            "or write the final report if you have enough information. "
            f"After {MAX_ITERATIONS} iterations, always write the final report as plain text."
        ),
        tools=TOOLS,
        tool_choice={"type": "auto"},
        messages=messages,
    )

    messages.append({"role": "assistant", "content": response.content})
    return {**state, "messages": messages}


def tool_node(state: ResearchState) -> ResearchState:
    """Execute every tool_use block in the last assistant message."""
    messages = list(state["messages"])
    last_content = messages[-1]["content"]

    tool_results = []
    summaries = list(state["summaries"])
    search_results = list(state["search_results"])

    for block in last_content:
        if block.type != "tool_use":
            continue

        tool_name = block.name
        tool_input = block.input
        tool_fn = TOOL_REGISTRY.get(tool_name)

        result_text = tool_fn(**tool_input) if tool_fn else f"Unknown tool: {tool_name}"

        # Auto-save web results to memory
        if tool_name in ("web_search", "fetch_page") and not result_text.startswith("Error"):
            search_results.append(result_text)
            summary = summarize_text(result_text, state["question"])
            summaries.append(summary)
            url = tool_input.get("url", tool_input.get("query", "unknown"))
            save_research_to_memory(state["question"], summary, url)

        tool_results.append({
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": result_text,
        })

    if tool_results:
        messages.append({"role": "user", "content": tool_results})

    return {
        **state,
        "messages": messages,
        "search_results": search_results,
        "summaries": summaries,
        "iteration": state["iteration"] + 1,
    }


def report_node(state: ResearchState) -> ResearchState:
    """Write the final structured Markdown report."""
    memory_note = (
        f"\n\nNote: Prior memory context was available:\n{state['memory_context']}"
        if state["used_memory"]
        else ""
    )

    summaries_block = "\n\n".join(
        f"Source {i + 1}:\n{s}" for i, s in enumerate(state["summaries"])
    ) or "No sources gathered."

    response = _client().messages.create(
        model=MODEL,
        max_tokens=2048,
        system=(
            "You are a research writer. Write a clear, structured research report in Markdown. "
            "Include these sections: ## Summary, ## Key Findings (bullet points), ## Sources. "
            "Base the report only on the provided source summaries."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    f"Research question: {state['question']}\n\n"
                    f"Source summaries:\n{summaries_block}"
                    f"{memory_note}"
                ),
            }
        ],
    )

    return {**state, "final_report": response.content[0].text}


# ── Routing ───────────────────────────────────────────────────────────────────

def _route(state: ResearchState) -> Literal["tool_node", "report_node"]:
    if state["iteration"] >= MAX_ITERATIONS:
        return "report_node"
    last_content = state["messages"][-1]["content"]
    for block in last_content:
        if block.type == "tool_use":
            return "tool_node"
    return "report_node"


# ── Graph ─────────────────────────────────────────────────────────────────────

_graph = StateGraph(ResearchState)

_graph.add_node("memory_check_node", memory_check_node)
_graph.add_node("decide_node", decide_node)
_graph.add_node("tool_node", tool_node)
_graph.add_node("report_node", report_node)

_graph.add_edge(START, "memory_check_node")
_graph.add_edge("memory_check_node", "decide_node")
_graph.add_conditional_edges("decide_node", _route)
_graph.add_edge("tool_node", "decide_node")
_graph.add_edge("report_node", END)

app = _graph.compile()
