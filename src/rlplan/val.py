"""Plan checking with VAL (`validate`, from KCL-Planning/VAL; must be on PATH).

A plan is solved iff `validate -v` prints "Successful plans:" (printed only when the
plan executes AND reaches the goal). Failures are labelled from VAL's output.

VAL segfaults on an action with the wrong number of arguments, so arity is checked
here first (from the domain's :parameters lists) and such plans never reach VAL.
"""

from __future__ import annotations

import hashlib
import os
import re
import resource
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

VALIDATE = os.environ.get("VALIDATE", "validate")  # path to VAL's validate binary
TIMEOUT = 60  # seconds per plan


@dataclass
class ValResult:
    solved: bool
    reason: str  # "solved" | "no_plan" | "goal_not_reached" | "inapplicable" | "unknown_action"
                 # | "bad_arity" | "bad_object" | "val_error" | "val_timeout"


_ACTION = re.compile(r"\(:action\s+(\S+)\s+:parameters\s*\(([^)]*)\)", re.I)


@lru_cache(maxsize=None)
def arities(domain_pddl: str) -> dict[str, int]:
    text = re.sub(r";[^\n]*", "", domain_pddl)
    return {name.lower(): params.count("?") for name, params in _ACTION.findall(text)}


@lru_cache(maxsize=None)
def _file(text: str) -> str:
    """Write a domain/task once per process; VAL needs paths."""
    d = Path(tempfile.gettempdir()) / f"rlplan-val-{os.getuid()}"
    d.mkdir(exist_ok=True)
    path = d / (hashlib.sha1(text.encode()).hexdigest() + ".pddl")
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(text)
        tmp.replace(path)
    return str(path)


def _no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def check(plan: list[tuple[str, ...]], domain_pddl: str, task_pddl: str) -> ValResult:
    known = arities(domain_pddl)
    for step in plan:
        if step[0] not in known:
            return ValResult(False, "unknown_action")
        if len(step) - 1 != known[step[0]]:
            return ValResult(False, "bad_arity")
    with tempfile.NamedTemporaryFile("w", suffix=".plan", delete=False) as f:
        f.write("".join(f"({' '.join(step)})\n" for step in plan))
    try:
        out = subprocess.run([VALIDATE, "-v", _file(domain_pddl), _file(task_pddl), f.name],
                             capture_output=True, text=True, timeout=TIMEOUT, preexec_fn=_no_core).stdout
    except subprocess.TimeoutExpired:
        return ValResult(False, "val_timeout")
    finally:
        os.unlink(f.name)
    if "Successful plans:" in out:
        return ValResult(True, "solved")
    if not plan:
        return ValResult(False, "no_plan")
    if "unsatisfied precondition" in out:
        return ValResult(False, "inapplicable")
    if "Goal not satisfied" in out:
        return ValResult(False, "goal_not_reached")
    if "Bad plan description" in out or "type-checking" in out or "unknown type" in out:
        return ValResult(False, "bad_object")
    return ValResult(False, "val_error")
