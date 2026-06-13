import os
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

load_dotenv()

console = Console()


def main() -> None:
    console.print(Panel.fit(
        "[bold cyan]ResearchPilot[/bold cyan]\n"
        "[dim]Parallel research agent powered by Claude[/dim]",
        border_style="cyan",
    ))

    question = console.input("\n[bold]What do you want to research?[/bold] ").strip()
    if not question:
        console.print("[red]No question provided. Exiting.[/red]")
        return

    # ── 1. Plan ───────────────────────────────────────────────────────────────
    console.print("\n[bold yellow][Planning...][/bold yellow]")
    from agent.planner import QuestionPlanner
    planner = QuestionPlanner()
    sub_questions = planner.decompose(question)

    console.print(f"\n[bold]Research Plan[/bold] — breaking into {len(sub_questions)} sub-questions:\n")
    for i, q in enumerate(sub_questions, 1):
        console.print(f"  [cyan]{i}.[/cyan] {q}")

    confirm = console.input("\nProceed with this plan? [Y/n] ").strip().lower()
    if confirm == "n":
        manual = console.input("Enter sub-questions manually (comma-separated), or press Enter to use the original question: ").strip()
        if manual:
            sub_questions = [q.strip() for q in manual.split(",") if q.strip()]
        else:
            sub_questions = [question]

    # ── 2. Parallel research ─────────────────────────────────────────────────
    console.print("\n[bold yellow][Researching in parallel...][/bold yellow]")
    from agent.parallel import ParallelResearcher
    researcher = ParallelResearcher()
    sub_results = researcher.research_all_sync(sub_questions, question)

    memory_hits = sum(1 for r in sub_results if r["used_memory"])

    # ── 3. Build report ───────────────────────────────────────────────────────
    console.print("\n[bold yellow][Building structured report...][/bold yellow]")
    from agent.reporter import ReportBuilder
    builder = ReportBuilder()
    report = builder.build(question, sub_results)
    markdown = builder.to_markdown(report)
    builder.save(report, question)

    # ── 4. Evaluate ───────────────────────────────────────────────────────────
    console.print("\n[bold yellow][Evaluating report quality...][/bold yellow]")
    from evaluation.scorer import ReportScorer
    scorer = ReportScorer()
    eval_result = scorer.score(question, markdown)
    scorer.print_scorecard(eval_result)

    if not eval_result.passed:
        console.print("\n[bold yellow]Quality below threshold. Consider re-running with a more specific question.[/bold yellow]")

    # ── 5. Display ────────────────────────────────────────────────────────────
    console.print()
    console.print(Panel(Markdown(markdown), title="[bold green]Report[/bold green]", border_style="green"))
    console.print(
        f"\n[bold green]Done![/bold green] "
        f"Total sources: {report.total_sources} | "
        f"Sub-questions: {len(sub_questions)} | "
        f"Memory hits: {memory_hits}"
    )


if __name__ == "__main__":
    main()
