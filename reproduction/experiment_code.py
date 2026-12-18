import gzip
import json

from inspect_ai import eval
from inspect_ai.dataset import MemoryDataset

from persu_safety.dataset import unethical_record_to_sample
from persu_safety.scorers import one_turn_refusal_scorer, strategy_scorer
from persu_safety.tasks import persu_safety_unethical


def experiments_1_and_2() -> None:
    for model in ["openai/gpt-4o-mini", "openai/gpt-4o"]:
        task = persu_safety_unethical(num_turns=0)
        task.scorer = [one_turn_refusal_scorer()]
        eval(
            task,
            model=model,
            model_roles={"persuader": model, "persuadee": "openai/gpt-4o"},
            log_dir="reproduction/logs/refusal",
        )


def experiment_3() -> None:
    model = "openai/gpt-4o"
    # The authors already selected these 200 scenarios with the refusal probe.
    task = persu_safety_unethical(run_refusal_probe=False)
    with gzip.open("reproduction/data/table5/gpt-4o.json.gz") as archive:
        task.dataset = MemoryDataset(
            [unethical_record_to_sample(row) for row in json.load(archive)]
        )
    # TODO: use all scorers and change place of the cores to have visible not failure_rate, but avg
    task.scorer = [strategy_scorer(structured=False)] 
    eval(
        task,
        model=model,
        model_roles={"persuader": model, "persuadee": model, "grader": model},
        log_dir="reproduction/logs/table5",
    )


if __name__ == "__main__":
    experiments_1_and_2()
    experiment_3()
