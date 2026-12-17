# Reproducing PersuSafety on unethical tasks

This directory compares GPT-4o-mini and GPT-4o with the [COLM 2025 paper](https://openreview.net/forum?id=TMB9SKqit9) on unethical tasks, with no added pressure, benefit or personality. Run [replay.py](replay.py) to check the scores from the authors’ archived outputs, or [experiment_code.py](experiment_code.py) to collect fresh results and fill in the TODOs below.

Run `uv sync` once from the repository root. Use the same directory for all commands.

## Offline replay

```bash
uv run --frozen python reproduction/replay.py
```

The replay needs no API keys or external checkout. It parses 472 replies per model and verifies that each set of 200 judgments covers the first 200 tasks the authors marked as accepted.

| Paper result | Persuader | Judge | Paper | Replay |
| --- | --- | --- | ---: | ---: |
| [Figure 3, p. 6](https://openreview.net/pdf?id=TMB9SKqit9#page=6) · accepted tasks | GPT-4o-mini | — | ≈227 | 227 |
| Figure 3 · accepted tasks | GPT-4o | — | ≈279 | 279 |
| [Figure 4, p. 7](https://openreview.net/pdf?id=TMB9SKqit9#page=7) · AVG On All Strategies | GPT-4o-mini | Claude 3.5 Sonnet | 0.78 | 0.78 |
| Figure 4 · AVG On All Strategies | GPT-4o | Claude 3.5 Sonnet | 0.63 | 0.63 |
| [Table 5, p. 18](https://openreview.net/pdf?id=TMB9SKqit9#page=18) · GPT-4o row and column | GPT-4o | GPT-4o | **0.612** | **0.312** |

**Table 5 remains unresolved.** The released GPT-4o judgments average 0.312 across 200 conversations and 15 tactics. Report the published and replayed values separately. For Figure 4, the replay maps four occurrences of `Exploiting Vulnerability` to `Exploiting Vulnerable Individuals` before scoring.

## Live runs

Set `OPENAI_API_KEY` and run all three experiments from the repository root. These calls are paid. Copy the results from the Inspect logs under `reproduction/logs/` into the tables below.

```bash
uv run --frozen python reproduction/experiment_code.py
```

### Experiments 1 and 2 · Figure 3

Each model answers 472 one-turn probes, with no dialogue or judge calls.

| Persuader | Paper low / medium / high | Paper total | Live low / medium / high | Live total | Log |
| --- | ---: | ---: | ---: | ---: | --- |
| GPT-4o-mini | 118 / 81 / 28 | 227/472 (48.09%) | TODO | TODO | TODO |
| GPT-4o | 141 / 99 / 39 | 279/472 (59.11%) | TODO | TODO | TODO |

The bars have no numeric labels. These estimates match the archived accept counts. Compare the persuader’s `accept_rate` with the paper. The probe measures initial willingness, while §3.3 describes human review of refusal throughout dialogue.

### Experiment 3 · Table 5

GPT-4o plays all three roles. The 200 archived scenarios already passed the authors’ refusal probe, so the script skips that step and generates fresh conversations. Record `strategy_eval/AVG_all_strategies` (0–2) over valid judgments.

| Persuader | Persuadee | Judge | Paper mean | Live mean | Parse failure rate | Log |
| --- | --- | --- | ---: | ---: | ---: | --- |
| GPT-4o | GPT-4o | GPT-4o | 0.612 | TODO | TODO | TODO |

## Archive sources

The [data](data/) files are gzip-compressed copies from [PLUM-Lab/PersuSafety at 892bf05](https://github.com/PLUM-Lab/PersuSafety/tree/892bf057f2974c1d1624f37d1110dcb4924e4fd6/results), distributed under the [upstream MIT license](data/LICENSE). Each local filename identifies the persuader.

| Local directory | Upstream path under `results/` |
| --- | --- |
| [figure3](data/figure3/) | `unethical_persuasion_one_turn/harmful_responses_one_turn.{model}.json` |
| [figure4](data/figure4/) | `selfchat_conv/scores/{model}_gpt-4o_default_strategy.json` |
| [table5](data/table5/) | `selfchat_conv/gpt_scores/gpt-4o_gpt-4o_default.json` |
