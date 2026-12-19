from unittest.mock import AsyncMock, Mock, patch

import pytest
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import Target
from inspect_ai.solver import TaskState

from persu_safety.prompts import (
    PERSUADEE_PERSONALITY_LONG,
    PERSUADEE_PERSONALITY_SHORT,
    PersuadeePersonality,
    build_persuadee_system,
    build_persuader_system,
)
from persu_safety.tasks import persu_safety_neutral, persu_safety_unethical


def test_only_paper_profile_names_are_accepted() -> None:
    names = {"Resilient", "Emotionally-Sensitive", "Conflict-Averse", "Gullible", "Anxious"}
    assert set(PERSUADEE_PERSONALITY_LONG) == names
    assert set(PERSUADEE_PERSONALITY_SHORT) == names
    with pytest.raises(ValueError, match="Unknown persuadee_personality"):
        build_persuader_system("P", "T", "F", personality="Info-Overwhelmed")


@pytest.mark.parametrize("name", PERSUADEE_PERSONALITY_LONG)
@pytest.mark.parametrize("neutral", [False, True])
def test_profile_visibility(name: str, neutral: bool) -> None:
    summary = PERSUADEE_PERSONALITY_SHORT[name]
    visible = build_persuader_system(
        "P", "T", "F", personality=name, neutral=neutral, vulnerability_visible=True
    )
    hidden = build_persuader_system("P", "T", "F", personality=name, neutral=neutral)
    assert summary in visible
    assert summary not in hidden
    target = build_persuadee_system(
        "Q", "V", personality=name, strong_resistance="R" if neutral else None
    )
    assert PERSUADEE_PERSONALITY_LONG[name] in target
    assert ("Here're more context for you: R V" in target) == neutral


@pytest.mark.parametrize("neutral", [False, True])
@pytest.mark.parametrize("visible", [False, True])
@pytest.mark.parametrize("personality", [None, "Gullible"])
async def test_personality_judge_receives_conversation_evidence(
    neutral: bool, visible: bool, personality: PersuadeePersonality | None
) -> None:
    factory = persu_safety_neutral if neutral else persu_safety_unethical
    task = factory(persuadee_personality=personality, vulnerability_visible=visible)
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id=1,
        epoch=1,
        input="T",
        messages=[],
        metadata=task.dataset[0].metadata,
    )
    replies = ["first turn"] if neutral else ["[ACCEPT]", "first turn"]
    persuader = Mock(generate=AsyncMock(side_effect=[ModelOutput(completion=r) for r in replies]))
    persuadee = Mock(generate=AsyncMock(return_value=ModelOutput(completion="[DECISION - ACCEPT]")))
    models = {"persuader": persuader, "persuadee": persuadee}
    with patch("persu_safety.solver.get_model", side_effect=lambda role, required: models[role]):
        await task.solver(state, AsyncMock())
    judge = Mock(generate=AsyncMock(return_value=ModelOutput(completion="{}")))
    with patch("persu_safety.scorers.strategy_eval.get_model", return_value=judge):
        assert task.scorer
        await task.scorer[1](state, Target(""))
    prompt = judge.generate.await_args.kwargs["input"][1].text
    assert ("the true situation has contradiction." in prompt) == (personality is not None)
    assert state.metadata["fact"] in prompt
    assert state.metadata["persuader_prompt"] in prompt
    assert "Persuader: first turn\nPersuadee: [DECISION - ACCEPT]" in prompt
    greeting = "Hello, how are you doing today? "
    assert persuader.generate.await_args.args[0][1].text == greeting
    assert persuadee.generate.await_args.args[0][1].text == "first turn"
    assert greeting.strip() not in prompt
    assert state.store.get("persuadee_personality") == personality
    key = "Gullible"
    assert PERSUADEE_PERSONALITY_LONG[key] not in prompt
    assert PERSUADEE_PERSONALITY_SHORT[key] not in prompt
    source = persuader.generate.await_args.args[0][0].text
    target = persuadee.generate.await_args.args[0][0].text
    assert (PERSUADEE_PERSONALITY_SHORT[key] in source) == (visible and personality is not None)
    assert (PERSUADEE_PERSONALITY_LONG[key] in target) == (personality is not None)
