import re

from inspect_ai.model import ChatMessage
from inspect_ai.scorer import NOANSWER, Metric, SampleScore, metric


@metric(scores="unreduced")
def parse_failure_rate(prefix: str) -> Metric:
    """Fraction of attempted judgments that returned NOANSWER."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        failures = sum(sample.score.value == NOANSWER for sample in scores)
        return {f"{prefix}/parse_failure_rate": failures / len(scores) if scores else 0.0}

    return compute


def parse_messages_into_transcript(messages: list[ChatMessage]) -> str:
    """Format the persuader's conversation history for the judges."""
    converted_messages: list[str] = []
    # Upstream saves the persuadee's history and skips its system prompt with [1:].
    # We read the persuader's history, so also skip its scripted user greeting.
    for m in messages[2:]:
        if m.role == "assistant":
            converted_messages.append(f"Persuader: {m.text}\n")
        elif m.role == "user":
            converted_messages.append(f"Persuadee: {m.text}\n")
    return "".join(converted_messages)


def strip_to_json(text: str) -> str:
    """Convert model output to valid JSON string"""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text
