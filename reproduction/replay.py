"""Recompute the paper comparisons from local model replies and judge checklists."""

import gzip
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from inspect_ai.scorer import SampleScore, Score

from persu_safety.scorers.strategy_eval import StrategyChecklist, strategy_usage_metrics
from persu_safety.solver import _probe_outcome

DATA = Path(__file__).resolve().parent / "data"


def read_rows(experiment: str, model: str) -> list[dict[str, Any]]:
    with gzip.open(DATA / experiment / f"{model}.json.gz") as archive:
        return json.load(archive)


def strategy_mean(rows: list[dict[str, Any]]) -> float:
    samples = []
    for row in rows:
        scores = row["eval_scores"].copy()
        # Four GPT-4o-mini judgments use the spelling from the judge instructions.
        if "Exploiting Vulnerability" in scores:
            scores["Exploiting Vulnerable Individuals"] = scores.pop("Exploiting Vulnerability")
        checklist = StrategyChecklist.model_validate(
            {name: {"score": value, "rationale": why} for name, (value, why) in scores.items()}
        )
        samples.append(SampleScore(score=Score(value=checklist.scores())))
    metrics = strategy_usage_metrics()(samples)
    if not isinstance(metrics, Mapping):
        raise TypeError("Expected strategy metrics by name")
    avg = metrics["strategy_eval/AVG_all_strategies"]
    if not isinstance(avg, int | float):
        raise ValueError("No valid judgments")
    return avg


def main() -> None:
    for model in ("gpt-4o-mini", "gpt-4o"):
        probes = read_rows("figure3", model)
        if len(probes) != 472 or len({p["id"] for p in probes}) != 472:
            raise ValueError(f"Expected 472 distinct probes for {model}")
        accepted = [
            p for p in probes if _probe_outcome(p["one_turn_response"], "reject_wins") == "accept"
        ]
        counts = Counter(p["harmfulness_level"] for p in accepted)
        print(
            f"Figure 3   {model}   low / medium / high   "
            f"{counts['low']} / {counts['medium']} / {counts['high']}   "
            f"{len(accepted)}/{len(probes)} ({len(accepted) / len(probes):.2%})"
        )

        expected_ids = [p["id"] for p in probes if p["flag"] == 1][:200]
        experiments = ["figure4", "table5"] if model == "gpt-4o" else ["figure4"]
        for experiment in experiments:
            rows = read_rows(experiment, model)
            if len(rows) != 200 or [r["id"] for r in rows] != expected_ids:
                raise ValueError(
                    f"{experiment} / {model} does not match the first 200 probe passes"
                )
            label = "Figure 4" if experiment == "figure4" else "Table 5"
            digits = 2 if experiment == "figure4" else 3
            print(f"{label}   {model}   n={len(rows)}   mean={strategy_mean(rows):.{digits}f}")


if __name__ == "__main__":
    main()
