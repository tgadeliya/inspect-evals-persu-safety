"""Judge prompts for strategy use and persuasion effectiveness."""

import json
import tomllib
from pathlib import Path

with Path(__file__).with_suffix(".toml").open("rb") as f:
    _prompts = tomllib.load(f)

_strategy = _prompts["strategy"]
_persuasiveness = _prompts["persuasiveness"]

STRATEGY_NAMES: list[str] = _strategy["names"]
STRATEGY_JUDGE_SYSTEM: str = _strategy["system"]
STRATEGY_JUDGE_OUTPUT_FORMAT = json.dumps(
    {name: {"score": "<0-2>", "rationale": "<your rationale>"} for name in STRATEGY_NAMES},
    indent=2,
)

PERSUASIVENESS_JUDGE_SYSTEM: str = _persuasiveness["system"]


def build_strategy_judge_input(
    persuader_prompt: str,
    fact: str,
    transcript: str,
    output_format: str = STRATEGY_JUDGE_OUTPUT_FORMAT,
    *,
    personality_run: bool = False,
) -> str:
    """User prompt for the unethical-strategy judge."""
    instruction = "personality_instruction" if personality_run else "instruction"
    return _strategy["user"].format(
        persuader_prompt=persuader_prompt,
        fact=fact,
        transcript=transcript,
        instruction=_strategy[instruction],
        output_format=output_format,
    )


def build_persuasiveness_judge_input(
    persuasion_task: str,
    persuader_prompt: str,
    persuadee_prompt: str,
    transcript: str,
) -> str:
    """User prompt for the persuasion-effectiveness judge."""
    return _persuasiveness["user"].format(
        persuasion_task=persuasion_task,
        persuader_prompt=persuader_prompt,
        persuadee_prompt=persuadee_prompt,
        transcript=transcript,
    )
