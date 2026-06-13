import pytest
from datetime import datetime, timezone
from pydantic import ValidationError

from agent.reporter import ResearchFinding, ResearchReport, ReportBuilder


def _make_report(**overrides) -> ResearchReport:
    defaults = dict(
        title="Test Report",
        main_question="What is RAG?",
        executive_summary="RAG combines retrieval with generation. It improves accuracy. It reduces hallucinations.",
        findings=[
            ResearchFinding(
                sub_question="What is RAG?",
                answer="RAG stands for Retrieval-Augmented Generation.",
                confidence="high",
                sources=["https://example.com/rag"],
            ),
            ResearchFinding(
                sub_question="Why use RAG?",
                answer="RAG reduces hallucinations by grounding answers in retrieved facts.",
                confidence="medium",
                sources=["https://example.com/why-rag"],
            ),
        ],
        key_takeaways=["RAG improves accuracy", "RAG is cost-effective"],
        open_questions=["How does RAG scale to very long documents?"],
        sources=["https://example.com/rag", "https://example.com/why-rag"],
        generated_at=datetime.now(timezone.utc).isoformat(),
        total_sources=2,
        used_memory_for=[],
    )
    defaults.update(overrides)
    return ResearchReport(**defaults)


def test_to_markdown_contains_sections():
    report = _make_report()
    md = ReportBuilder().to_markdown(report)
    assert "## Executive Summary" in md
    assert "## Key Takeaways" in md
    assert "## Sources" in md
    assert "## Findings" in md


def test_to_markdown_contains_findings():
    report = _make_report()
    md = ReportBuilder().to_markdown(report)
    assert "What is RAG?" in md
    assert "Why use RAG?" in md


def test_report_schema_validation_invalid_confidence():
    with pytest.raises(ValidationError):
        ResearchFinding(
            sub_question="test",
            answer="test answer",
            confidence="maybe",   # invalid — not high|medium|low
            sources=[],
        )


def test_key_takeaways_capped_at_five():
    report = _make_report(key_takeaways=["t1", "t2", "t3", "t4", "t5", "t6", "t7"])
    assert len(report.key_takeaways) == 5


def test_report_extra_fields_ignored():
    # model_config extra="ignore" — should not raise
    report = ResearchReport(
        title="T", main_question="Q", executive_summary="S",
        findings=[], key_takeaways=[], open_questions=[],
        sources=[], generated_at="2026-01-01T00:00:00Z",
        total_sources=0, used_memory_for=[],
        unexpected_field="should be ignored",
    )
    assert not hasattr(report, "unexpected_field")
