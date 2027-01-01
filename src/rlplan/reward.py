"""Plan-validity reward for TRL trainers, plus per-completion JSONL logging."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .plans import extract_plan, format_plan
from .val import ValResult, check


def score(answer: str, domain_pddl: str, task_pddl: str) -> tuple[ValResult, list]:
    plan = extract_plan(answer)
    return check(plan, domain_pddl, task_pddl), plan


def split_message(completion) -> tuple[str, str]:
    """(thinking, answer) from a TRL completion. TRL parses the response into a message with the thinking in
    "thinking" (Gemma 4) or "reasoning_content" (Ministral 3) and the answer in "content"; a completion truncated
    inside its thinking has no "content", so it scores as an empty plan."""
    if isinstance(completion, list):
        message = completion[-1]
        return message.get("thinking") or message.get("reasoning_content") or "", message.get("content") or ""
    return "", completion


class PlanReward:
    """Binary reward: 1.0 iff VAL accepts the plan extracted from the answer (thinking is ignored)."""

    __name__ = "plan_valid"

    def __init__(self, log_dir: str | Path | None = None):
        self.log_path = None
        if log_dir is not None:
            self.log_path = Path(log_dir) / f"completions-rank{int(os.environ.get('RANK', 0))}.jsonl"
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, prompts, completions, completion_ids, task, domain, domain_pddl, task_pddl,
                 trainer_state=None, log_metric=None, **_):
        rewards, records = [], []
        for completion, ids, name, dname, dom, prob in zip(completions, completion_ids, task, domain, domain_pddl,
                                                           task_pddl):
            thinking, answer = split_message(completion)
            result, plan = score(answer, dom, prob)
            rewards.append(float(result.solved))
            records.append({
                "step": trainer_state.global_step if trainer_state else None,
                "domain": dname, "task": name, "reward": rewards[-1], "solved": result.solved,
                "reason": result.reason, "plan_len": len(plan), "completion_tokens": len(ids),
                "answered": bool(answer.strip()), "plan": format_plan(plan), "answer": answer, "thinking": thinking,
            })
        if log_metric is not None:
            n = len(records)
            log_metric("plan/answered", sum(r["answered"] for r in records) / n)
            log_metric("plan/inapplicable", sum(r["reason"] == "inapplicable" for r in records) / n)
            log_metric("plan/goal_not_reached", sum(r["reason"] == "goal_not_reached" for r in records) / n)
        if self.log_path is not None:
            with self.log_path.open("a") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
        return rewards
