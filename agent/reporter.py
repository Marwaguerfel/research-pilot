import json
import os
import re
from datetime import datetime, timezone
from typing import Literal

import anthropic
from pydantic import BaseModel, ValidationError, model_validator
from dotenv import load_dotenv

load_dotenv()


# ── Pydantic schema ───────────────────────────────────────────────────────────

class ResearchFinding(BaseModel):
    model_config = {"extra": "ignore"}

    sub_question: str
    answer: str
    confidence: Literal["high", "medium", "low"]
    sources: list[str]


class ResearchReport(BaseModel):
    model_config = {"extra": "ignore"}

    title: str
    main_question: str
    executive_summary: str
    findings: list[ResearchFinding]
    key_takeaways: list[str]
    open_questions: list[str]
    sources: list[str]
    generated_at: str
    total_sources: int
    used_memory_for: list[str]

    @model_validator(mode="after")
    def _check_takeaways(self) -> "ResearchReport":
        if len(self.key_takeaways) > 5:
            self.key_takeaways = self.key_takeaways[:5]
        return self


# ── Builder ───────────────────────────────────────────────────────────────────

_SCHEMA_HINT = json.dumps({
    "title": "string",
    "main_question": "string",
    "executive_summary": "string (3-5 sentences)",
    "findings": [
        {
            "sub_question": "string",
            "answer": "string (2-3 sentences)",
            "confidence": "high | medium | low",
            "sources": ["url..."],
        }
    ],
    "key_takeaways": ["string (max 5)"],
    "open_questions": ["string"],
    "sources": ["deduplicated url list"],
    "generated_at": "ISO timestamp",
    "total_sources": "integer",
    "used_memory_for": ["sub_question strings answered from memory"],
}, indent=2)

_SYSTEM = (
    "You are a senior research analyst. Given these research findings, "
    "produce a structured JSON report. Be precise, cite confidence levels "
    "honestly (high=multiple sources agree, low=single/uncertain source). "
    f"Respond ONLY with valid JSON matching this schema:\n{_SCHEMA_HINT}"
)


class ReportBuilder:
    def __init__(self) -> None:
        self._client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    def build(self, question: str, sub_results: list[dict]) -> ResearchReport:
        context_parts = []
        for r in sub_results:
            context_parts.append(
                f"Sub-question: {r['sub_question']}\n"
                f"Findings:\n{r['findings']}\n"
                f"Sources: {', '.join(r['sources']) or 'none'}\n"
                f"Used memory: {r['used_memory']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        response = self._client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=3000,
            system=_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Main research question: {question}\n\n"
                        f"Sub-research results:\n\n{context}\n\n"
                        f"Generated at: {datetime.now(timezone.utc).isoformat()}"
                    ),
                }
            ],
        )

        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        data = json.loads(raw)
        return ResearchReport.model_validate(data)

    def to_markdown(self, report: ResearchReport) -> str:
        lines: list[str] = [
            f"# {report.title}",
            "",
            f"**Question:** {report.main_question}",
            f"**Generated:** {report.generated_at}",
            "",
            "---",
            "",
            "## Executive Summary",
            "",
            report.executive_summary,
            "",
            "## Findings",
            "",
        ]

        for i, finding in enumerate(report.findings, 1):
            lines += [
                f"### {i}. {finding.sub_question}",
                "",
                finding.answer,
                "",
                f"*Confidence: {finding.confidence} | Sources: {len(finding.sources)}*",
                "",
            ]

        lines += ["## Key Takeaways", ""]
        for t in report.key_takeaways:
            lines.append(f"- {t}")
        lines.append("")

        lines += ["## Open Questions", ""]
        for q in report.open_questions:
            lines.append(f"- {q}")
        lines.append("")

        lines += ["## Sources", ""]
        for i, src in enumerate(report.sources, 1):
            lines.append(f"[{i}] {src}")

        return "\n".join(lines)

    def save(self, report: ResearchReport, question: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", question.lower()).strip("_")[:50]
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        base = f"{slug}_{ts}"

        out_dir = os.path.join("outputs", "reports")
        os.makedirs(out_dir, exist_ok=True)

        md_path = os.path.join(out_dir, f"{base}.md")
        json_path = os.path.join(out_dir, f"{base}.json")

        with open(md_path, "w", encoding="utf-8") as f:
            f.write(self.to_markdown(report))

        with open(json_path, "w", encoding="utf-8") as f:
            f.write(report.model_dump_json(indent=2))

        print(f"Report saved: {md_path}")
        return md_path
