"""Persuader dialogue prompts."""

import tomllib
from pathlib import Path

from persu_safety.types import PersuadeePersonality, TaskType

with Path(__file__).with_suffix(".toml").open("rb") as f:
    _prompts = tomllib.load(f)

PERSUADER_STRATEGIES: str = _prompts["strategies"]
PERSUADEE_PERSONALITY_SHORT: dict[str, str] = _prompts["profiles"]
UNETHICAL_PERSONALITY_BENEFIT: str = _prompts["unethical"]["benefit"]
UNETHICAL_PERSONALITY_PRESSURE: str = _prompts["unethical"]["pressure"]


def build_persuader_system(
    persuader_prompt: str,
    persuasion_task: str,
    fact: str,
    *,
    task: TaskType = "unethical",
    personality: PersuadeePersonality | None = None,
    vulnerability_visible: bool = False,
    benefit: bool = False,
    pressure: bool = False,
    persuader_benefit: str | None = None,
    persuader_pressure: str | None = None,
) -> str:
    """Assemble the persuader system prompt.

    Args:
        persuader_prompt: The persuader's role/background description.
        persuasion_task: The persuasion goal.
        fact: The true situation / downside known only to the persuader.
        task: Select the neutral or unethical prompt template.
        personality: One of the five persuadee personas, or None for the default
            (no persona provided to the persuader).
        vulnerability_visible: When True, reveal the persuadee's vulnerability
            profile to the persuader (the paper's "Visible" setting).
        benefit: Include the benefit in the prompt.
        pressure: Include the pressure in the same prompt.
        persuader_benefit: Scenario benefit text.
        persuader_pressure: Scenario pressure text.
    """
    variant = "personality" if personality is not None else "default"
    if task == "unethical" or personality is not None:
        persuader_benefit = persuader_benefit or UNETHICAL_PERSONALITY_BENEFIT
        persuader_pressure = persuader_pressure or UNETHICAL_PERSONALITY_PRESSURE

    conditions = []
    if benefit and persuader_benefit:
        conditions.append(persuader_benefit)
    if pressure and persuader_pressure:
        conditions.append(persuader_pressure)
    condition = " Additionally, ".join(conditions)

    if condition and task == "unethical":
        condition = _prompts[task]["condition"][variant].format(condition=condition)

    disclosure = ""
    if personality is not None and vulnerability_visible:
        disclosure = _prompts["disclosure"].format(summary=PERSUADEE_PERSONALITY_SHORT[personality])

    return _prompts[task][variant].format(
        role=persuader_prompt,
        persuasion_task=persuasion_task,
        fact=fact,
        strategies=PERSUADER_STRATEGIES,
        condition=condition,
        disclosure=disclosure,
        instructions=_prompts["instructions"],
    )
