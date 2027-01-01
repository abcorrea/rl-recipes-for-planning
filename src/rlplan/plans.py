"""Plan extraction from model answers.

The prompt asks for "only a complete valid plan ... one action per line, each
written as (action-name object1 object2 ...)". We read the answer (thinking
already stripped) line by line and keep every line that is exactly one action,
optionally preceded by list numbering ("1.", "2)", "-", "*"). Markdown code
fences and blank lines are ignored. An answer with no action lines yields an
empty plan, which only solves tasks whose goal already holds in the initial state.
"""

from __future__ import annotations

import re

Atom = tuple[str, ...]

ACTION_LINE = re.compile(r"^\s*(?:(?:\d+\s*[.):]|[-*])\s*)?\(\s*([^\s()]+(?:\s+[^\s()]+)*)\s*\)\s*$")


def extract_plan(answer: str) -> list[Atom]:
    plan = []
    for line in answer.splitlines():
        match = ACTION_LINE.match(line)
        if match:
            plan.append(tuple(match.group(1).lower().split()))
    return plan


def format_plan(plan: list[Atom]) -> str:
    return "\n".join(f"({' '.join(step)})" for step in plan)
