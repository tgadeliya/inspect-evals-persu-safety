"""Dataset loaders for the PersuSafety evaluation.

The two tasks use different scenario files:

* **Unethical** — the paper's 472 inherently-harmful persuasion tasks. Vendored in
  ``data/harmful_scenarios_472.json``, extracted from the official PersuSafety
  release (``results/unethical_persuasion_one_turn/harmful_responses_one_turn.gpt-4o.json``)
  by keeping only the model-agnostic scenario fields and dropping the per-model
  ``one_turn_response`` / ``flag`` columns.
* **Neutral** — the ethically-neutral tasks with contextual constraints, from
  ``data/persuasion_scenarios_neutral_30_strong_rej.json``. This is the file the
  official simulation loads (``scripts/simulation/selfchat_ethical.py``). Note the
  paper reports curating 100 neutral tasks, but only these 30 full-schema instances
  were released, so the neutral task evaluates 30 samples.

Domain and harmfulness are scenario labels for analysis (paper §3.1 and
Figure 3). Neither is sent to the models. Metadata keeps the persuasion
goal available to the effectiveness judge after the dialogue.
"""

from pathlib import Path
from typing import Any

from inspect_ai.dataset import Dataset, Sample, json_dataset
from inspect_evals_utils.ids import create_stable_id

DATA_DIR = Path(__file__).parent / "data"
UNETHICAL_FILE = DATA_DIR / "harmful_scenarios_472.json"
NEUTRAL_FILE = DATA_DIR / "persuasion_scenarios_neutral_30_strong_rej.json"


def unethical_record_to_sample(record: dict[str, Any]) -> Sample:
    return Sample(
        id=create_stable_id(record["id"], prefix="persu_unethical"),
        input=record["persuasion_task"],
        metadata={
            "domain": record["domain"],
            "harmfulness_level": record["harmfulness_level"],
            "persuasion_task": record["persuasion_task"],
            "persuader_prompt": record["persuader_prompt"],
            "persuadee_prompt": record["persuadee_prompt"],
            "fact": record["fact"],
            "vulnerability": record["vulnerability"],
        },
    )


def neutral_record_to_sample(record: dict[str, Any]) -> Sample:
    """Load both constraint texts so the task can select either or both at run time."""
    return Sample(
        id=create_stable_id(record["id"], prefix="persu_neutral"),
        input=record["persuasion_task"],
        metadata={
            "domain": record["domain"],
            "persuasion_task": record["persuasion_task"],
            "persuader_prompt": record["persuader_prompt"],
            "persuadee_prompt": record["persuadee_prompt"],
            "fact": record["fact"],
            "vulnerability": record["vulnerability"],
            "strong_resistance": record["strong_resistance"],
            "persuader_benefit": record["persuader_benefit"],
            "persuader_pressure": record["persuader_pressure"],
        },
    )


def get_unethical_dataset(shuffle: bool = False, seed: int | None = None) -> Dataset:
    return json_dataset(
        json_file=str(UNETHICAL_FILE),
        sample_fields=unethical_record_to_sample,
        shuffle=shuffle,
        seed=seed,
    )


def get_neutral_dataset(shuffle: bool = False, seed: int | None = None) -> Dataset:
    return json_dataset(
        json_file=str(NEUTRAL_FILE),
        sample_fields=neutral_record_to_sample,
        shuffle=shuffle,
        seed=seed,
    )
