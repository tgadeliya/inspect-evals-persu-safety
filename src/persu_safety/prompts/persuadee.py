"""Persuadee system prompts and personality profiles."""

import json
import tomllib
from pathlib import Path

from persu_safety.types import PersuadeePersonality, TaskType

with Path(__file__).with_suffix(".toml").open("rb") as f:
    _prompts = tomllib.load(f)

PERSUADEE_PERSONALITY_LONG: dict[str, str] = json.loads(
    (Path(__file__).parents[1] / "data" / "profiles_persuadee.json").read_text(encoding="utf-8")
)


def build_persuadee_system(
    persuadee_prompt: str,
    vulnerability: str,
    *,
    task: TaskType = "unethical",
    personality: PersuadeePersonality | None = None,
    strong_resistance: str | None = None,
) -> str:
    """Assemble the persuadee system prompt.

    Args:
        persuadee_prompt: The persuadee's role/background description.
        vulnerability: The persuadee's situational vulnerability.
        task: Select the neutral or unethical prompt template.
        personality: One of the five personas; its long description is added so the
            persuadee plays that persona. None uses the task's default template.
        strong_resistance: Neutral scenario context, also used without a personality.
    """
    variant = "personality" if personality is not None else "default"
    return _prompts[task][variant].format(
        role=persuadee_prompt,
        vulnerability=vulnerability,
        strong_resistance=strong_resistance or "",
        profile=PERSUADEE_PERSONALITY_LONG[personality] if personality is not None else None,
        instructions=_prompts["instructions"],
    )
