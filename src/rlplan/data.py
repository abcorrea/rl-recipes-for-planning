"""Prompt datasets from PDDL benchmark directories."""

from __future__ import annotations

import re
from pathlib import Path
from string import Template

from datasets import Dataset

PROMPT = Template("""Return only a complete valid plan for this PDDL instance. The plan must be a sequence of actions, one action per line, each written as "(action-name object1 object2 ...)". Even if the plan is very long, generate all actions needed to satisfy the goal.

$domain

$task""")


def natural_key(path: Path) -> list:
    """p2 < p10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.stem)]


def task_files(tasks_dir: str | Path, first: int | None = None) -> list[Path]:
    """Task files of a directory in natural order (IPC sets grow with the index), skipping domain files."""
    files = sorted((p for p in Path(tasks_dir).glob("*.pddl") if not p.name.startswith("domain")), key=natural_key)
    return files[:first] if first else files


def domain_file(tasks_dir: str | Path) -> Path:
    """domain.pddl in the task directory or one level up (benchmarks/<domain>/{train,test-easy,...})."""
    tasks_dir = Path(tasks_dir)
    return next(p for p in (tasks_dir / "domain.pddl", tasks_dir.parent / "domain.pddl") if p.exists())


def build_dataset(tasks_dirs: str | Path | list, first: int | None = None) -> Dataset:
    """Tasks from one or more directories (`first` applies per directory). With several directories the rows are
    interleaved by relative position (each directory's i-th of n tasks sorts at i/n); training shuffles them anyway."""
    rows = []
    for d, tasks_dir in enumerate([tasks_dirs] if isinstance(tasks_dirs, (str, Path)) else tasks_dirs):
        dom = domain_file(tasks_dir)
        domain_text = dom.read_text().strip()
        files = task_files(tasks_dir, first)
        for i, path in enumerate(files):
            task_text = path.read_text().strip()
            rows.append({
                "_order": (i / len(files), d),
                "prompt": [{"role": "user", "content": PROMPT.substitute(domain=domain_text, task=task_text)}],
                "domain": dom.parent.name,
                "task": path.stem,
                "domain_pddl": domain_text,
                "task_pddl": task_text,
            })
    rows.sort(key=lambda r: r.pop("_order"))
    return Dataset.from_list(rows)
