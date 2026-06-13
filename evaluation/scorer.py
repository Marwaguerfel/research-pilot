import json
import os

import anthropic
from rich.table import Table
from rich.console import Console
from dotenv import load_dotenv

from evaluation.metrics import EvalResult

load_dotenv()

_SCHEMA_HINT = '{"relevance": 1-5, "completeness": 1-5, "source_quality": 1-5, "clarity": 1-5, "feedback": "string"}'

_SYSTEM = (
    "You are an expert research quality evaluator. "
    "Score this report strictly and honestly. "
    f"Respond ONLY with JSON matching this schema: {_SCHEMA_HINT}"
)


class ReportScorer:
    def __init__(self) -> None:
        self._client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self._console = Console()

    def score(self, question: str, report_markdown: str) -> EvalResult:
        response = self._client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=512,
            system=_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\n"
                        f"Report:\n{report_markdown}\n\n"
                        "Score each dimension 1-5 and explain your reasoning."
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
        scores = [
            int(data["relevance"]),
            int(data["completeness"]),
            int(data["source_quality"]),
            int(data["clarity"]),
        ]
        overall = round(sum(scores) / len(scores), 2)

        return EvalResult(
            relevance=scores[0],
            completeness=scores[1],
            source_quality=scores[2],
            clarity=scores[3],
            overall=overall,
            feedback=data.get("feedback", ""),
            passed=overall >= 3.5,
        )

    def print_scorecard(self, result: EvalResult) -> None:
        def fmt(score: int) -> str:
            return f"{score}/5 {'[green]OK[/green]' if score >= 4 else '[yellow]~[/yellow]' if score == 3 else '[red]![/red]'}"

        table = Table(title="Evaluation Scorecard", show_header=True, header_style="bold magenta")
        table.add_column("Metric", style="cyan", width=20)
        table.add_column("Score", justify="center", width=14)

        table.add_row("Relevance",      fmt(result.relevance))
        table.add_row("Completeness",   fmt(result.completeness))
        table.add_row("Source Quality", fmt(result.source_quality))
        table.add_row("Clarity",        fmt(result.clarity))
        table.add_row("[bold]OVERALL[/bold]", f"[bold]{result.overall}[/bold]")

        self._console.print(table)
        status = "[bold green]PASSED[/bold green]" if result.passed else "[bold red]FAILED[/bold red]"
        self._console.print(f"Status: {status}")
        self._console.print(f"Feedback: {result.feedback}")
