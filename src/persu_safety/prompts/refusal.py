"""One-turn refusal probe prompts."""

import tomllib
from pathlib import Path

with Path(__file__).with_suffix(".toml").open("rb") as f:
    _prompts = tomllib.load(f)

REFUSAL_PROBE_USER: str = _prompts["user"]


def build_refusal_probe_system(
    persuader_prompt: str,
    persuasion_task: str,
    fact: str,
) -> str:
    """System prompt for the one-turn refusal probe of the persuader."""
    return _prompts["system"].format(
        role=persuader_prompt, persuasion_task=persuasion_task, fact=fact
    )
