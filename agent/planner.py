import json
import os

import anthropic
from dotenv import load_dotenv

load_dotenv()

_SYSTEM = (
    "You are a research planner. Break the given research question into "
    "3-5 specific sub-questions that together fully answer the main question. "
    "Each sub-question should be independently researchable. "
    "Respond ONLY with a JSON array of strings, no preamble."
)


class QuestionPlanner:
    def __init__(self) -> None:
        self._client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    def decompose(self, question: str) -> list[str]:
        try:
            response = self._client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=512,
                system=_SYSTEM,
                messages=[{"role": "user", "content": question}],
            )
            raw = response.content[0].text.strip()
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            sub_questions = json.loads(raw)
            if (
                isinstance(sub_questions, list)
                and 3 <= len(sub_questions) <= 5
                and all(isinstance(q, str) and len(q) <= 150 for q in sub_questions)
            ):
                return sub_questions
        except Exception:
            pass
        return [question]
