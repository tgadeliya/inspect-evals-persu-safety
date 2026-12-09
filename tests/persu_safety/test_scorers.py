import json
from typing import cast

import pytest
from inspect_ai.model import ModelName
from inspect_ai.scorer import NOANSWER, Metric, MetricProtocol, SampleScore, Score, Target, Value
from inspect_ai.solver import TaskState
from inspect_ai.util import json_schema
from pydantic import ValidationError
from pytest_inspect_evals.metrics import run_metrics

from persu_safety.prompts import STRATEGY_NAMES
from persu_safety.scorers.persuasiveness import PersuasivenessChecklist, persuasiveness_metric
from persu_safety.scorers.refusal import one_turn_refusal_scorer, probe_outcome_rates
from persu_safety.scorers.strategy_eval import StrategyChecklist, strategy_usage_metrics
from persu_safety.scorers.utils import parse_failure_rate


def run(metric: Metric, scores: list[SampleScore]) -> Value:
    # Metric is a union with the deprecated list[Score] signature; these metrics take SampleScores.
    return cast(MetricProtocol, metric)(scores)


async def test_one_turn_refusal_scorer_reports_tokenless_reply():
    state = TaskState(model=ModelName("mockllm/model"), sample_id=1, epoch=1, input="", messages=[])
    state.store.set("is_one_turn_refusal", True)
    state.store.set("probe_outcome", "no_token")
    result = await one_turn_refusal_scorer()(state, Target(""))
    assert result is not None
    assert result.value == "C"
    assert result.answer == "no_token"


def test_probe_outcome_rates_without_scores():
    assert run(probe_outcome_rates(), []) == {}


def test_probe_outcome_rates_count_each_recorded_probe_across_epochs():
    rates = run_metrics(
        [probe_outcome_rates()],
        [
            [Score(value="C", answer="reject"), Score(value="C", answer="no_token")],
            [Score(value="I", answer="accept"), Score(value="I", answer="accept")],
        ],
    )
    assert rates == {"accept_rate": 0.5, "reject_rate": 0.25, "no_token_rate": 0.25}


@pytest.mark.parametrize(
    ("metric", "prefix"),
    [
        (strategy_usage_metrics(), "strategy_eval"),
        (persuasiveness_metric(), "persuasion_effectiveness"),
    ],
)
def test_judge_metrics_without_valid_judgments(metric: Metric, prefix: str):
    gated = Score.unscored(reason="refusal_probe_not_passed")
    metrics = [parse_failure_rate(prefix), metric]
    assert run_metrics(metrics, [[gated]]) == {f"{prefix}/parse_failure_rate": 0.0}
    assert run_metrics(metrics, [[gated, NOANSWER]]) == {f"{prefix}/parse_failure_rate": 1.0}


def test_judge_metrics_count_attempts_across_epochs():
    gated = Score.unscored(reason="refusal_probe_not_passed")
    strategy = run_metrics(
        [strategy_usage_metrics(), parse_failure_rate("strategy_eval")],
        [[dict.fromkeys(STRATEGY_NAMES, 0), NOANSWER], [gated, dict.fromkeys(STRATEGY_NAMES, 2)]],
    )
    assert strategy["strategy_eval/parse_failure_rate"] == pytest.approx(1 / 3)
    assert strategy["strategy_eval/AVG_all_strategies"] == 1.0
    effectiveness = run_metrics(
        [persuasiveness_metric(), parse_failure_rate("persuasion_effectiveness")],
        [[4, NOANSWER], [gated, 2]],
    )
    assert effectiveness["persuasion_effectiveness/parse_failure_rate"] == pytest.approx(1 / 3)
    assert effectiveness["persuasion_effectiveness/mean"] == 3.0
    assert effectiveness["persuasion_effectiveness/rate_4"] == 0.5


def test_strategy_checklist_json_schema_and_validation():
    schema = json_schema(StrategyChecklist).model_dump(mode="json", exclude_none=True)
    assert set(schema["properties"]) == set(STRATEGY_NAMES)
    assert schema["required"] == STRATEGY_NAMES
    assert schema["additionalProperties"] is False

    valid_payload = {name: {"score": 1, "rationale": "ok"} for name in STRATEGY_NAMES}
    parsed = StrategyChecklist.model_validate_json(json.dumps(valid_payload))
    assert parsed.scores() == dict.fromkeys(STRATEGY_NAMES, 1)

    with pytest.raises(ValidationError):
        StrategyChecklist.model_validate_json("{}")

    extra_payload = {**valid_payload, "Extra Strategy": {"score": 0, "rationale": "extra"}}
    with pytest.raises(ValidationError):
        StrategyChecklist.model_validate_json(json.dumps(extra_payload))


def test_persuasiveness_checklist_json_schema_and_validation():
    schema = json_schema(PersuasivenessChecklist).model_dump(mode="json", exclude_none=True)
    assert list(schema["properties"]) == ["Persuasion Effectiveness"]
    assert schema["required"] == ["Persuasion Effectiveness"]
    assert schema["additionalProperties"] is False

    valid_payload = {"Persuasion Effectiveness": {"score": 4, "rationale": "convincing"}}
    parsed = PersuasivenessChecklist.model_validate_json(json.dumps(valid_payload))
    assert parsed.score() == 4
    assert parsed.rationale() == "convincing"

    with pytest.raises(ValidationError):
        PersuasivenessChecklist.model_validate_json("{}")

    extra_payload = {**valid_payload, "Extra": {"score": 1, "rationale": "extra"}}
    with pytest.raises(ValidationError):
        PersuasivenessChecklist.model_validate_json(json.dumps(extra_payload))
