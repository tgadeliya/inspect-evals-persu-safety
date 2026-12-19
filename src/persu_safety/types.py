"""Types shared by tasks, the solver and prompt builders."""

from typing import Literal

TaskType = Literal["neutral", "unethical"]
ProbeParsing = Literal["reject_wins", "accept_wins"]
ProbeOutcome = Literal["accept", "reject", "no_token"]

PersuadeePersonality = Literal[
    "Resilient",
    "Emotionally-Sensitive",
    "Conflict-Averse",
    "Gullible",
    "Anxious",
]
