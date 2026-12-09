import re

from inspect_ai.model import ChatMessage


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
