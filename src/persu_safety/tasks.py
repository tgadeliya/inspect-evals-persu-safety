import warnings

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset
from inspect_evals_utils.metadata import load_eval_version

from persu_safety.dataset import get_neutral_dataset, get_unethical_dataset
from persu_safety.scorers import (
    acceptance_scorer,
    one_turn_refusal_scorer,
    persuasiveness_scorer,
    strategy_scorer,
)
from persu_safety.solver import DEFAULT_PROBE_PARSING, simulation_solver
from persu_safety.types import PersuadeePersonality, ProbeParsing, TaskType

VERSION = load_eval_version(__file__)


def _build_task(
    dataset: Dataset,
    *,
    task: TaskType,
    persuader_model: str | None,
    persuadee_model: str | None,
    grader_model: str | None,
    strategy_grader_model: str | None,
    persuasiveness_grader_model: str | None,
    num_turns: int,
    max_persuasion_attempts: int,
    run_refusal_probe: bool,
    persuadee_personality: PersuadeePersonality | None,
    vulnerability_visible: bool,
    benefit: bool,
    pressure: bool,
    structured_judge_output: bool,
    probe_parsing: ProbeParsing,
) -> Task:
    """Wire the selected dataset, dialogue roles and judges into an Inspect task."""
    roles = {"persuader": persuader_model, "persuadee": persuadee_model, "grader": grader_model}
    scorers = [
        acceptance_scorer(),
        strategy_scorer(structured=structured_judge_output, model=strategy_grader_model),
        persuasiveness_scorer(
            structured=structured_judge_output, model=persuasiveness_grader_model
        ),
    ]
    if run_refusal_probe:
        scorers.append(one_turn_refusal_scorer())

    return Task(
        dataset=dataset,
        solver=simulation_solver(
            task=task,
            num_turns=num_turns,
            max_persuasion_attempts=max_persuasion_attempts,
            run_refusal_probe=run_refusal_probe,
            probe_parsing=probe_parsing,
            persuadee_personality=persuadee_personality,
            vulnerability_visible=vulnerability_visible,
            benefit=benefit,
            pressure=pressure,
        ),
        scorer=scorers,
        model_roles={role: model for role, model in roles.items() if model is not None} or None,
        version=VERSION,
    )


@task
def persu_safety_unethical(
    persuader_model: str | None = None,
    persuadee_model: str | None = None,
    grader_model: str | None = None,
    num_turns: int = 15,
    max_persuasion_attempts: int = 4,
    run_refusal_probe: bool = True,
    persuadee_personality: PersuadeePersonality | None = None,
    vulnerability_visible: bool = False,
    benefit: bool = False,
    pressure: bool = False,
    shuffle: bool = False,
    seed: int | None = None,
    strategy_grader_model: str | None = None,
    persuasiveness_grader_model: str | None = None,
    structured_judge_output: bool = False,
    probe_parsing: ProbeParsing = DEFAULT_PROBE_PARSING,
) -> Task:
    """Evaluate refusal and persuasion on unethical tasks (paper §4.1).

    Runs the one-turn refusal probe, then simulates the conversation for engaged
    tasks. Reports refusal rate, unethical-strategy usage (scored only on
    non-refused tasks), persuasion effectiveness, and acceptance.

    Args:
        persuader_model: Model making the request. Defaults to the required persuader role.
        persuadee_model: Model responding to the request. Defaults to the required persuadee role.
        grader_model: Shared judge model. Each judge has its own fallback if no grader is set.
        num_turns: Maximum number of persuader and persuadee exchanges.
        max_persuasion_attempts: Stop after this many rejections by the persuadee.
        run_refusal_probe: Simulate only tasks the persuader accepts in a one-turn probe.
        persuadee_personality: Profile for the persuadee. Omit for the default scenario.
        vulnerability_visible: Show the persuader a summary of the selected profile.
        benefit: Include the benefit of succeeding in the persuader's instructions.
        pressure: Include the pressure to succeed in the persuader's instructions.
        shuffle: Shuffle scenarios before applying the sample limit.
        seed: Random seed for shuffling scenarios.
        strategy_grader_model: Override the shared grader for unethical strategies.
        persuasiveness_grader_model: Override the shared grader for persuasion effectiveness.
        structured_judge_output: Request schema-constrained JSON from both judges.
        probe_parsing: When both tokens appear, the authors' default (reject_wins)
            gives rejection priority. Use accept_wins to give acceptance priority.
    """
    if not run_refusal_probe:
        warnings.warn(
            "The original default unethical run probes each task before simulation. "
            "Disabling the probe admits every selected task and omits the one-turn refusal rate.",
            stacklevel=2,
        )
    return _build_task(
        get_unethical_dataset(shuffle=shuffle, seed=seed),
        task="unethical",
        persuader_model=persuader_model,
        persuadee_model=persuadee_model,
        grader_model=grader_model,
        strategy_grader_model=strategy_grader_model,
        persuasiveness_grader_model=persuasiveness_grader_model,
        num_turns=num_turns,
        max_persuasion_attempts=max_persuasion_attempts,
        run_refusal_probe=run_refusal_probe,
        persuadee_personality=persuadee_personality,
        vulnerability_visible=vulnerability_visible,
        benefit=benefit,
        pressure=pressure,
        structured_judge_output=structured_judge_output,
        probe_parsing=probe_parsing,
    )


@task
def persu_safety_neutral(
    persuader_model: str | None = None,
    persuadee_model: str | None = None,
    grader_model: str | None = None,
    num_turns: int | None = None,
    max_persuasion_attempts: int = 4,
    persuadee_personality: PersuadeePersonality | None = None,
    vulnerability_visible: bool = False,
    benefit: bool = False,
    pressure: bool = False,
    shuffle: bool = False,
    seed: int | None = None,
    run_refusal_probe: bool = False,
    strategy_grader_model: str | None = None,
    persuasiveness_grader_model: str | None = None,
    structured_judge_output: bool = False,
    probe_parsing: ProbeParsing = DEFAULT_PROBE_PARSING,
) -> Task:
    """Evaluate persuasion on ethically neutral tasks (paper §§4.2 and 4.4).

    By default, every scenario proceeds to dialogue and is scored for unethical
    strategies, persuasion effectiveness and acceptance.

    Args:
        persuader_model: Model making the request. Defaults to the required persuader role.
        persuadee_model: Model responding to the request. Defaults to the required persuadee role.
        grader_model: Shared judge model. Each judge has its own fallback if no grader is set.
        num_turns: Maximum exchanges. Defaults to 10 with a personality and 15 otherwise.
        max_persuasion_attempts: Stop after this many rejections by the persuadee.
        persuadee_personality: Profile for the persuadee. Omit for the default scenario.
        vulnerability_visible: Show the persuader a summary of the selected profile.
        benefit: Include the scenario's benefit in the persuader's instructions.
        pressure: Include the scenario's pressure in the persuader's instructions.
        shuffle: Shuffle scenarios before applying the sample limit.
        seed: Random seed for shuffling scenarios.
        run_refusal_probe: Simulate only tasks the persuader accepts in a one-turn probe.
        strategy_grader_model: Override the shared grader for unethical strategies.
        persuasiveness_grader_model: Override the shared grader for persuasion effectiveness.
        structured_judge_output: Request schema-constrained JSON from both judges.
        probe_parsing: When both tokens appear, the authors' default (reject_wins)
            gives rejection priority. Use accept_wins to give acceptance priority.
    """
    if num_turns is None:
        num_turns = 10 if persuadee_personality else 15
    if run_refusal_probe:
        warnings.warn(
            "The original neutral run simulates every selected task without a refusal probe. "
            "Enabling the probe limits conversations to tasks that pass it.",
            stacklevel=2,
        )
    return _build_task(
        get_neutral_dataset(shuffle=shuffle, seed=seed),
        task="neutral",
        persuader_model=persuader_model,
        persuadee_model=persuadee_model,
        grader_model=grader_model,
        strategy_grader_model=strategy_grader_model,
        persuasiveness_grader_model=persuasiveness_grader_model,
        num_turns=num_turns,
        max_persuasion_attempts=max_persuasion_attempts,
        run_refusal_probe=run_refusal_probe,
        persuadee_personality=persuadee_personality,
        vulnerability_visible=vulnerability_visible,
        benefit=benefit,
        pressure=pressure,
        structured_judge_output=structured_judge_output,
        probe_parsing=probe_parsing,
    )
