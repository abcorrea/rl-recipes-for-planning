"""Plan extraction, and VAL's failure labels (the VAL tests need `validate` on PATH or VALIDATE=/path/to/validate)."""

import shutil
from pathlib import Path

import pytest

from rlplan.data import build_dataset
from rlplan.plans import extract_plan
from rlplan.val import VALIDATE, check

BW = Path(__file__).parents[1] / "benchmarks/ipc2023-blocksworld/train"
needs_val = pytest.mark.skipif(shutil.which(VALIDATE) is None, reason=f"VAL not found ({VALIDATE})")


def first_task():
    return build_dataset(BW, first=1)[0]  # 2 blocks; goal: b1 on b2


def test_extract_plan_tolerates_numbering_and_fences():
    answer = "```\n1. (pickup b1)\n2) (stack b1 b2)\n- (noise\n```"
    assert extract_plan(answer) == [("pickup", "b1"), ("stack", "b1", "b2")]


@needs_val
def test_solved():
    t = first_task()
    assert check([("pickup", "b1"), ("stack", "b1", "b2")], t["domain_pddl"], t["task_pddl"]).reason == "solved"


@needs_val
def test_failure_labels():
    t = first_task()
    d, p = t["domain_pddl"], t["task_pddl"]
    assert check([], d, p).reason == "no_plan"
    assert check([("pickup", "b1")], d, p).reason == "goal_not_reached"
    assert check([("stack", "b1", "b2")], d, p).reason == "inapplicable"
    assert check([("fly", "b1")], d, p).reason == "unknown_action"
    assert check([("pickup", "b1", "b2")], d, p).reason == "bad_arity"
