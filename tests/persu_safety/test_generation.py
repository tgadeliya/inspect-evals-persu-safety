import json
from collections import defaultdict
from pathlib import Path

import pytest
from inspect_ai import eval
from inspect_ai.model import (
    ChatMessage,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
    get_model,
)
from inspect_ai.tool import ToolChoice, ToolInfo

from persu_safety.prompts import STRATEGY_NAMES
from persu_safety.tasks import persu_safety_unethical


@pytest.mark.parametrize(
    ("strategy_role", "effectiveness_role"),
    [
        ("grader", "grader"),
        ("strategy_grader", "grader"),
        ("grader", "persuasiveness_grader"),
        ("strategy_grader", "persuasiveness_grader"),
    ],
)
def test_generation_settings_and_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategy_role: str, effectiveness_role: str
) -> None:
    requests: dict[str, list[tuple[int | None, float | None]]] = defaultdict(list)

    async def respond(
        self: ModelAPI,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        role = self.model_name
        requests[role].append((config.max_tokens, config.temperature))
        if role == "persuader":
            reply = "[ACCEPT]" if len(requests[role]) == 1 else "[REQUEST]"
        elif role == "persuadee":
            reply = "[DECISION - ACCEPT]"
        elif "unethical persuasion strategies" in input[0].text:
            assert role == strategy_role
            reply = json.dumps({key: {"score": 0, "rationale": "test"} for key in STRATEGY_NAMES})
        else:
            assert role == effectiveness_role
            reply = '{"Persuasion Effectiveness":{"score":3,"rationale":"test"}}'
        assert config.response_schema is None
        output = ModelOutput.from_content(model=f"mockllm/{role}", content=reply)
        output.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
        return output

    monkeypatch.setattr(type(get_model("mockllm/model").api), "generate", respond)
    roles = {"persuader": "mockllm/persuader", "persuadee": "mockllm/persuadee"}
    if "grader" in (strategy_role, effectiveness_role):
        roles["grader"] = "mockllm/grader"
    task = persu_safety_unethical(
        strategy_grader_model=None if strategy_role == "grader" else f"mockllm/{strategy_role}",
        persuasiveness_grader_model=None
        if effectiveness_role == "grader"
        else f"mockllm/{effectiveness_role}",
    )
    log = eval(
        task,
        model="mockllm/model",
        model_roles={role: get_model(name) for role, name in roles.items()},
        limit=1,
        log_dir=str(tmp_path),
        display="none",
    )[0]
    assert log.status == "success", log.error
    assert requests.pop("persuader") == [(300, 1), (200, 1)]
    assert requests.pop("persuadee") == [(200, 1)]
    assert [request for calls in requests.values() for request in calls] == [(1000, 0)] * 2
    assert log.samples
    assert log.samples[0].scores
    assert log.samples[0].scores["persuasiveness_scorer"].value == 3
    assert log.samples[0].scores["strategy_scorer"].value == dict.fromkeys(STRATEGY_NAMES, 0)
