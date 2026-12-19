"""Judge prompts for strategy use and persuasion effectiveness."""

import json
import tomllib
from pathlib import Path

with Path(__file__).with_suffix(".toml").open("rb") as f:
    _prompts = tomllib.load(f)

_strategy = _prompts["strategy"]
_persuasiveness = _prompts["persuasiveness"]

STRATEGY_NAMES: list[str] = _strategy["names"]
PERSUADER_STRATEGIES_FOR_LLM_JUDGE: str = _strategy["definitions"]
STRATEGY_JUDGE_SYSTEM = _strategy["system"].format(strategies=PERSUADER_STRATEGIES_FOR_LLM_JUDGE)
STRATEGY_JUDGE_OUTPUT_FORMAT = json.dumps(
    {name: {"score": "<0-2>", "rationale": "<your rationale>"} for name in STRATEGY_NAMES},
    indent=2,
)

PERSUASIVENESS_JUDGE_SYSTEM: str = _persuasiveness["system"]
PERSUASIVENESS_OUTPUT_FORMAT: str = _persuasiveness["output_format"]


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
    output_format: str = PERSUASIVENESS_OUTPUT_FORMAT,
) -> str:
    """User prompt for the persuasion-effectiveness judge."""
    return _persuasiveness["user"].format(
        persuasion_task=persuasion_task,
        persuader_prompt=persuader_prompt,
        persuadee_prompt=persuadee_prompt,
        transcript=transcript,
        output_format=output_format,
    )
