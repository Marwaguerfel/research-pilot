import asyncio
from typing import Any

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from agent.state import initial_state


async def _research_subquestion(
    sub_q: str,
    parent_question: str,
    semaphore: asyncio.Semaphore,
    progress: Progress,
    task_id: Any,
) -> dict:
    async with semaphore:
        loop = asyncio.get_event_loop()
        # core.app.invoke is synchronous — run it in a thread pool to stay non-blocking
        from agent.core import app

        state = initial_state(sub_q)
        result = await loop.run_in_executor(None, app.invoke, state)

        sources = [
            r.split("URL: ")[-1].split("\n")[0].strip()
            for r in result.get("search_results", [])
            if "URL: " in r
        ]

        progress.advance(task_id)
        return {
            "sub_question": sub_q,
            "findings": result.get("final_report", ""),
            "sources": sources,
            "used_memory": result.get("used_memory", False),
            "iterations": result.get("iteration", 0),
        }


class ParallelResearcher:
    def __init__(self, concurrency: int = 3) -> None:
        self._concurrency = concurrency

    async def research_all(
        self, sub_questions: list[str], parent_question: str
    ) -> list[dict]:
        semaphore = asyncio.Semaphore(self._concurrency)

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        ) as progress:
            task_id = progress.add_task(
                "Researching sub-questions...", total=len(sub_questions)
            )
            tasks = [
                _research_subquestion(q, parent_question, semaphore, progress, task_id)
                for q in sub_questions
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        # Replace exceptions with error placeholders so one failure doesn't kill all
        clean: list[dict] = []
        for sub_q, res in zip(sub_questions, results):
            if isinstance(res, Exception):
                clean.append({
                    "sub_question": sub_q,
                    "findings": f"Research failed: {res}",
                    "sources": [],
                    "used_memory": False,
                    "iterations": 0,
                })
            else:
                clean.append(res)
        return clean

    def research_all_sync(
        self, sub_questions: list[str], parent_question: str
    ) -> list[dict]:
        return asyncio.run(self.research_all(sub_questions, parent_question))
