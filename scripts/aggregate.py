"""Tables of tasks solved from eval runs, per domain, with mean ± sample stdev over training seeds when there are several.

Name eval runs <model>__<split>__<domain>, where <split> is easy (in-distribution) or medium (out-of-distribution),
e.g. generalist__medium__blocksworld. For several training seeds, give the model a -seed<N> suffix
(generalist-seed1__medium__blocksworld): runs of the same model are pooled, one column per seed. Numbers are avg@k x
tasks (mean solve rate over the k samples, summed over tasks) and pass@k (tasks solved by at least one sample).

    python scripts/aggregate.py eval
    python scripts/aggregate.py eval --model generalist
"""

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path


def samples(run: Path):
    for f in sorted(run.glob("samples-rank*.jsonl")):
        for line in f.open():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass  # partial last line of a killed process


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("eval_dir", nargs="?", default="eval")
    p.add_argument("--model", default=None, help="only this model")
    args = p.parse_args()

    # solved[model][split][domain][seed][task] = {sample: solved}; seed "" = no -seed suffix
    solved = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))))
    for run in sorted(Path(args.eval_dir).iterdir()):
        parts = run.name.split("__")
        if len(parts) < 2:
            continue
        m = re.fullmatch(r"(.+?)(?:-seed(\d+))?", parts[0])
        model, seed, split = m.group(1), m.group(2) or "", parts[1]
        if args.model and model != args.model:
            continue
        for r in samples(run):
            solved[model][split][r["domain"]][seed][r["task"]][r["sample"]] = r["solved"]

    def score(tasks: dict) -> tuple[float, int]:
        return (sum(sum(s.values()) / len(s) for s in tasks.values()), sum(any(s.values()) for s in tasks.values()))

    def fmt(vals: list[float]) -> str:
        return f"{vals[0]:.2f}" if len(vals) == 1 else f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}"

    for model in sorted(solved):
        for split in sorted(solved[model]):
            domains = solved[model][split]
            seeds = sorted({s for d in domains.values() for s in d}, key=lambda x: int(x or 0))
            print(f"\n## {model}, {split}\n")
            multi = len(seeds) > 1
            print("| domain | tasks | " + " | ".join(f"{model + ('-seed' + s if s else '') + ' ' if multi else ''}avg / pass" for s in seeds)
                  + (" | avg mean ± sd |" if multi else " |"))
            print("|---" * (len(seeds) + 2 + multi) + "|")
            total = {s: [0.0, 0, 0] for s in seeds}
            for dom in sorted(domains):
                cells, avgs = [], []
                for s in seeds:
                    tasks = domains[dom].get(s, {})
                    if not tasks:
                        cells.append("missing")
                        continue
                    a, ps = score(tasks)
                    cells.append(f"{a:.2f} / {ps}")
                    avgs.append(a)
                    total[s][0] += a; total[s][1] += ps; total[s][2] += len(tasks)
                ntasks = max(len(domains[dom].get(s, {})) for s in seeds)
                print(f"| {dom} | {ntasks} | " + " | ".join(cells) + (f" | {fmt(avgs) if avgs else ''} |" if multi else " |"))
            print(f"| **total** | {max(t[2] for t in total.values())} | "
                  + " | ".join(f"{total[s][0]:.2f} / {total[s][1]}" for s in seeds)
                  + (f" | {fmt([total[s][0] for s in seeds])} |" if multi else " |"))


if __name__ == "__main__":
    main()
