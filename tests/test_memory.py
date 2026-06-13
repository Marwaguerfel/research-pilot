import pytest
import tempfile
import gc


@pytest.fixture()
def tmp_memory():
    from memory.store import ResearchMemory
    tmpdir = tempfile.mkdtemp()
    memory = ResearchMemory(persist_dir=tmpdir)
    yield memory
    # Explicitly release ChromaDB file handles before cleanup (Windows file-lock issue)
    del memory
    gc.collect()
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)


def test_save_and_retrieve(tmp_memory):
    tmp_memory.save_research(
        question="What is RAG?",
        summary="RAG combines retrieval with generation for grounded LLM outputs.",
        source_url="https://example.com/rag",
    )
    results = tmp_memory.retrieve_relevant("retrieval augmented generation")
    assert len(results) == 1
    assert results[0]["distance"] < 0.8


def test_no_relevant_memory(tmp_memory):
    tmp_memory.save_research(
        question="What is quantum computing?",
        summary="Quantum computing uses qubits and superposition to solve complex problems.",
        source_url="https://example.com/quantum",
    )
    results = tmp_memory.retrieve_relevant("French cuisine recipes")
    assert len(results) == 0


def test_memory_stats(tmp_memory):
    for i in range(3):
        tmp_memory.save_research(
            question=f"Question {i}",
            summary=f"Summary about topic number {i} with enough detail to embed well.",
            source_url=f"https://example.com/{i}",
        )
    stats = tmp_memory.get_stats()
    assert stats["total_documents"] == 3
    assert stats["collection_name"] == "research_sessions"


def test_state_has_memory_fields():
    from agent.state import initial_state
    state = initial_state("test question")
    assert "used_memory" in state
    assert "memory_context" in state
    assert state["used_memory"] is False
    assert state["memory_context"] == ""
