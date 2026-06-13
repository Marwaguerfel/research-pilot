from typing import TypedDict


class ResearchState(TypedDict):
    question: str
    search_results: list[str]
    summaries: list[str]
    final_report: str
    messages: list[dict]
    iteration: int
    used_memory: bool
    memory_context: str


def initial_state(question: str) -> ResearchState:
    return ResearchState(
        question=question,
        search_results=[],
        summaries=[],
        final_report="",
        messages=[],
        iteration=0,
        used_memory=False,
        memory_context="",
    )
