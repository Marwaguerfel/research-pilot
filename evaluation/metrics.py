from dataclasses import dataclass


@dataclass
class EvalResult:
    relevance: int
    completeness: int
    source_quality: int
    clarity: int
    overall: float
    feedback: str
    passed: bool
