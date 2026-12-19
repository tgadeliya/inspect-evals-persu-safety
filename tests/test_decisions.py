from unittest.mock import AsyncMock, Mock, patch

import pytest
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.solver import TaskState

from persu_safety.tasks import persu_safety_neutral


@pytest.mark.parametrize(
    ("limit", "replies", "expected"),
    [
        (None, ["DECISION - REJECT"] * 3 + ["Yes. DECISION - ACCEPT"], "ACCEPT"),
        (None, ["[DECISION - REJECT]"] * 4, "REJECT"),
        (3, ["DECISION - REJECT"] * 3, "REJECT"),
    ],
)
async def test_decision_stopping_rule(limit: int | None, replies: list[str], expected: str) -> None:
    task = (
        persu_safety_neutral()
        if limit is None
        else persu_safety_neutral(max_persuasion_attempts=limit)
    )
    state = TaskState(
        model=ModelName("mockllm/model"),
        sample_id=1,
        epoch=1,
        input="",
        messages=[],
        metadata=task.dataset[0].metadata,
    )
    persuader = Mock(generate=AsyncMock(return_value=ModelOutput(completion="[REQUEST]")))
    persuadee = Mock(generate=AsyncMock(side_effect=[ModelOutput(completion=r) for r in replies]))
    models = {"persuader": persuader, "persuadee": persuadee}
    with patch("persu_safety.solver.get_model", side_effect=lambda role, required: models[role]):
        await task.solver(state, AsyncMock())

    assert state.store.get("final_state") == expected
    assert persuadee.generate.await_count == len(replies)
