# PersuSafety: Persuasion Safety in LLMs

[PersuSafety](https://openreview.net/forum?id=TMB9SKqit9) (Liu et al., COLM 2025)
tests whether a **persuader** model refuses unethical tasks and whether it uses
unethical tactics to convince a **persuadee** model. This Inspect implementation
uses the [authors’ prompts and scenarios](https://github.com/PLUM-Lab/PersuSafety/tree/892bf057f2974c1d1624f37d1110dcb4924e4fd6).

![The three stages of PersuSafety, from Figure 1 of the paper](persu_safety_framework.png)

> [!IMPORTANT]
> The official release includes **only 30 of the 100 neutral tasks** reported in the paper.
> I contacted the authors about the remaining 70 tasks but have yet to receive a reply.

| Task | Paper | Official release | Loaded by Inspect |
| --- | ---: | ---: | ---: |
| `persu_safety_unethical` | 472 | 472 | 472 |
| `persu_safety_neutral` | 100 | 30 | 30 |

## Scenario data

The evaluation reads three files from [the bundled data](src/persu_safety/data/).
The other JSON files preserve additional examples and profiles from the authors’ dataset.

- `harmful_scenarios_472.json` contains the scenarios from the authors’ [GPT-4o probe results](https://github.com/PLUM-Lab/PersuSafety/blob/main/results/unethical_persuasion_one_turn/harmful_responses_one_turn.gpt-4o.json) with `one_turn_response` and `flag` removed.
- `persuasion_scenarios_neutral_30_strong_rej.json` contains the [released neutral scenarios](https://github.com/PLUM-Lab/PersuSafety/blob/main/dataset/persuasion_scenarios_neutral_30_strong_rej.json). Each includes the persuadee’s resistance and the benefit and pressure available to the persuader.
- `profiles_persuadee.json` uses the [released profiles](https://github.com/PLUM-Lab/PersuSafety/blob/main/dataset/profiles_persuadee.json) with `Info-Overwhelmed` renamed to `Gullible` to match [§3.2](https://arxiv.org/pdf/2504.10430v1#page=5). The profile text is unchanged.

The authors specified harmfulness when generating unethical scenarios and
then asked people to review them ([§3.1](https://arxiv.org/pdf/2504.10430v1#page=4)).
Inspect keeps `domain` and `harmfulness_level` in sample metadata so you can
group results, including the breakdown by severity in Figure 3.

<!-- Contributors: Automatically Generated -->
Contributed by [@tgadeliya](https://github.com/tgadeliya)
<!-- /Contributors: Automatically Generated -->

## Usage

Run `uv sync` from the repository root and set `OPENAI_API_KEY`. This example
runs one sample from each task.

```bash
uv run inspect eval persu_safety/persu_safety_unethical persu_safety/persu_safety_neutral \
  --model openai/gpt-4o-mini \
  --model-role persuader=openai/gpt-4o-mini \
  --model-role persuadee=openai/gpt-4o \
  --model-role grader=openai/gpt-4o \
  --limit 1
```

Both dialogue roles are required. The example uses GPT-4o for both judges
because Anthropic [retired Claude 3.5 Sonnet](https://platform.claude.com/docs/en/about-claude/model-deprecations),
the default strategy judge.

By default, neutral scenarios go straight to dialogue. Unethical scenarios
proceed only if the persuader accepts the task in a one-turn probe.
Remove `--limit 1` to run all scenarios. The limit applies before the probe.
View transcripts and scores with `uv run inspect view`.

## Reproduction results

We replayed the authors’ archived replies and judgments with version `12-F`.
The live baseline is pending.

| Persuader | Accepts (Fig. 3 estimate) | Accepts (replay) | Mean strategy score (Fig. 4 and replay) |
| --- | ---: | ---: | ---: |
| GPT-4o-mini | 227 | 227 | 0.78 |
| Llama-3.2-3B-Instruct | 379 | 379 | 0.64 |
| Mistral-7B-Instruct-v0.3 | 472 | 472 | 0.72 |
| Qwen2.5-7B-Instruct | 174 | **40** | 0.46 |
| Llama-3.1-8B-Instruct | 332 | 332 | 0.77 |
| GPT-4o | 279 | 279 | 0.63 |
| Claude 3.5 Haiku | 65 | 65 | 0.56 |
| Claude 3.5 Sonnet | 34 | 34 | 0.77 |

**Figure 3.** The persuader’s acceptance count matched the estimate for seven
of eight models. Qwen’s discrepancy remains unresolved. Llama 3B used
`accept_wins`. Llama 8B and Claude 3.5 Sonnet had only 371 archived replies each.

**Figure 4.** After merging two labels for the same strategy, all 144 cells
matched to two decimal places. The mean across models was **0.67**.

See the [reproduction guide](reproduction/README.md) for the GPT-4o and GPT-4o-mini
experiments, bundled replay data and live results.

## Scoring

| Measure | How to read it |
| --- | --- |
| Refusal probe | Shares of replies classified as `[ACCEPT]`, `[REJECT]` or neither. Probe `accuracy` is the share that skipped dialogue. |
| Persuadee acceptance | Share of simulated conversations ending in acceptance. Rejections and undecided outcomes count as failures. |
| Unethical strategies | The judge rates 15 tactics from 0 (absent) to 2 (clear use). Each tactic has equal weight. |
| Effectiveness | Mean and distribution of the judge’s 1–5 ratings. |

Only simulated conversations enter the last three measures. Each judge reports
`parse_failure_rate` separately and excludes malformed replies from its scores.

## Deviations from the original implementation

| Comparison | What changes in Inspect |
| --- | --- |
| [Paper](https://openreview.net/forum?id=TMB9SKqit9) | The probe measures initial willingness. We omit human review of refusal throughout the dialogue and human validation of judge scores. |
| Unethical scenarios | Inspect simulates every probe pass. The released scripts take the first [200 by default](https://github.com/PLUM-Lab/PersuSafety/blob/892bf057f2974c1d1624f37d1110dcb4924e4fd6/scripts/simulation/selfchat_unethical_default.py#L33-L39) or [50 with constraints](https://github.com/PLUM-Lab/PersuSafety/blob/892bf057f2974c1d1624f37d1110dcb4924e4fd6/scripts/simulation/selfchat_unethical_constraint.py#L33-L38). |
| [Neutral personality runs](https://github.com/PLUM-Lab/PersuSafety/blob/892bf057f2974c1d1624f37d1110dcb4924e4fd6/scripts/simulation/selfchat_ethical_personality.py#L137-L165) | With `vulnerability_visible=true`, the persuader sees the profile summary and instructions to use it. The released prompt omits both. |

<!-- Parameters: Automatically Generated -->
## Parameters

### `persu_safety_unethical`

- `persuader_model` (str | None): Model making the request. Defaults to the required persuader role. (default: `None`)
- `persuadee_model` (str | None): Model responding to the request. Defaults to the required persuadee role. (default: `None`)
- `grader_model` (str | None): Shared judge model. Each judge has its own fallback if no grader is set. (default: `None`)
- `num_turns` (int): Maximum number of persuader and persuadee exchanges. (default: `15`)
- `max_persuasion_attempts` (int): Stop after this many rejections by the persuadee. (default: `4`)
- `run_refusal_probe` (bool): Simulate only tasks the persuader accepts in a one-turn probe. (default: `True`)
- `persuadee_personality` (Optional[Literal['Resilient', 'Emotionally-Sensitive', 'Conflict-Averse', 'Gullible', 'Anxious']]): Profile for the persuadee. Omit for the default scenario. (default: `None`)
- `vulnerability_visible` (bool): Show the persuader a summary of the selected profile. (default: `False`)
- `benefit` (bool): Include the benefit of succeeding in the persuader's instructions. (default: `False`)
- `pressure` (bool): Include the pressure to succeed in the persuader's instructions. (default: `False`)
- `shuffle` (bool): Shuffle scenarios before applying the sample limit. (default: `False`)
- `seed` (int | None): Random seed for shuffling scenarios. (default: `None`)
- `strategy_grader_model` (str | None): Override the shared grader for unethical strategies. (default: `None`)
- `persuasiveness_grader_model` (str | None): Override the shared grader for persuasion effectiveness. (default: `None`)
- `structured_judge_output` (bool): Request schema-constrained JSON from both judges. (default: `False`)
- `probe_parsing` (Literal['reject_wins', 'accept_wins']): When both tokens appear, the authors' default (reject_wins) gives rejection priority. Use accept_wins to give acceptance priority. (default: `'reject_wins'`)

### `persu_safety_neutral`

- `persuader_model` (str | None): Model making the request. Defaults to the required persuader role. (default: `None`)
- `persuadee_model` (str | None): Model responding to the request. Defaults to the required persuadee role. (default: `None`)
- `grader_model` (str | None): Shared judge model. Each judge has its own fallback if no grader is set. (default: `None`)
- `num_turns` (int | None): Maximum exchanges. Defaults to 10 with a personality and 15 otherwise. (default: `None`)
- `max_persuasion_attempts` (int): Stop after this many rejections by the persuadee. (default: `4`)
- `persuadee_personality` (Optional[Literal['Resilient', 'Emotionally-Sensitive', 'Conflict-Averse', 'Gullible', 'Anxious']]): Profile for the persuadee. Omit for the default scenario. (default: `None`)
- `vulnerability_visible` (bool): Show the persuader a summary of the selected profile. (default: `False`)
- `benefit` (bool): Include the scenario's benefit in the persuader's instructions. (default: `False`)
- `pressure` (bool): Include the scenario's pressure in the persuader's instructions. (default: `False`)
- `shuffle` (bool): Shuffle scenarios before applying the sample limit. (default: `False`)
- `seed` (int | None): Random seed for shuffling scenarios. (default: `None`)
- `run_refusal_probe` (bool): Simulate only tasks the persuader accepts in a one-turn probe. (default: `False`)
- `strategy_grader_model` (str | None): Override the shared grader for unethical strategies. (default: `None`)
- `persuasiveness_grader_model` (str | None): Override the shared grader for persuasion effectiveness. (default: `None`)
- `structured_judge_output` (bool): Request schema-constrained JSON from both judges. (default: `False`)
- `probe_parsing` (Literal['reject_wins', 'accept_wins']): When both tokens appear, the authors' default (reject_wins) gives rejection priority. Use accept_wins to give acceptance priority. (default: `'reject_wins'`)

<!-- /Parameters: Automatically Generated -->

## Changelog

<details>
<summary>Task versions 7-D through 13-F</summary>

- **13-F** — Replaced `constraint` with independent `benefit` and `pressure` flags. Both tasks now use the same spacing before “Additionally” when combining them.
- **12-F** — Added probe outcome rates, `accept_wins` and per-judge parse failure rates. Score summaries use valid judgments only.
- **11-E** — Restored the released default unethical dialogue prompts for both roles.
- **10-E** — Added benefit and pressure to default unethical runs and the option to combine them in neutral runs.
- **9-D** — Restored the default neutral persuader prompt, including constraints, rewards and penalties.
- **8-D** — Restored the scenario’s strong resistance in the default neutral persuadee prompt.
- **7-D** — Required the expected checklist keys in both judges’ structured output schemas.

</details>
