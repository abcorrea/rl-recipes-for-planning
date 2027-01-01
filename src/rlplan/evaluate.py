"""Sample k plans per task with vLLM and score them with VAL: avg@k and pass@k.

One process per GPU. For a LoRA adapter, merge it first (rlplan.merge) and pass the merged dir as --model. To use
several GPUs, start one process per GPU on the same --output-dir with --shard i --num-shards n; shard 0 writes
summary.json once all shards are done:

    for i in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$i python -m rlplan.evaluate --run-name generalist__easy__blocksworld --model merged/generalist \\
          --tasks-dir benchmarks/ipc2023-blocksworld/test-easy --first 30 --samples 3 \\
          --max-completion-length 16384 --max-prompt-length 4096 --shard $i --num-shards 4 &
    done; wait

Writes <out>/samples-rank*.jsonl (one line per sample) and <out>/summary.json. A re-run on the same dir skips the
samples already written.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # as in all runs: vLLM's own sampler

import yaml
from transformers import AutoTokenizer, GenerationConfig

from .data import build_dataset
from .reward import score

MODELS_YAML = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"


def model_config(name: str) -> dict:
    """Entry of configs/models.yaml whose key or hf_id is `name`; {} if none."""
    configs = yaml.safe_load(MODELS_YAML.read_text())
    if name in configs:
        return configs[name]
    return next((c for c in configs.values() if c.get("hf_id") == name), {})


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", default="google/gemma-4-E4B-it", help="HF id, key of configs/models.yaml, or local dir")
    p.add_argument("--model-config", default=None,
                   help="key in configs/models.yaml to take sampling defaults from (for a local --model dir)")
    p.add_argument("--tasks-dir", nargs="+", required=True,
                   help="one or more task dirs; domain.pddl is read from the dir or its parent")
    p.add_argument("--first", type=int, default=None, help="first N tasks of each dir (default: all)")
    p.add_argument("--samples", type=int, default=3, help="samples per task (k in avg@k / pass@k)")
    p.add_argument("--batch", type=int, default=75, help="samples per vLLM generate() call")
    p.add_argument("--max-completion-length", type=int, default=16384)
    p.add_argument("--max-prompt-length", type=int, default=4096, help="prompt budget of the vLLM context")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None, help="0 = off")
    p.add_argument("--shard", type=int, default=0, help="this process's shard (0-based)")
    p.add_argument("--num-shards", type=int, default=1, help="independent processes (one per GPU) sharing the run")
    p.add_argument("--seed", type=int, default=0, help="vLLM sampling seed is seed*1000 + shard")
    p.add_argument("--output-dir", default=None, help="default: eval/<run-name>")
    args = p.parse_args(argv)
    cfg = model_config(args.model_config or args.model)
    args.model = cfg.get("hf_id", args.model) if not args.model_config else args.model
    for k in ("temperature", "top_p", "top_k"):
        if getattr(args, k) is None:
            setattr(args, k, cfg.get(k, {"temperature": 1.0, "top_p": 1.0, "top_k": 0}[k]))
    return args


def split_thinking(tokenizer, ids: list[int], prompt_ids: list[int]) -> tuple[str, str]:
    """(thinking, answer): the same response parser TRL uses for training completions. The thinking field is
    "thinking" for Gemma 4 and "reasoning_content" for Ministral 3; a completion truncated inside its thinking has
    an empty answer."""
    message = tokenizer.parse_response(ids, prefix=prompt_ids)
    return message.get("thinking") or message.get("reasoning_content") or "", message.get("content") or ""


def read_samples(out: Path):
    """All complete sample records of a run dir (a killed process leaves a partial line)."""
    for f in sorted(out.glob("samples-rank*.jsonl")):
        for line in f.open():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def main(argv=None) -> None:
    args = parse_args(argv)
    rank, world = args.shard, args.num_shards
    out = Path(args.output_dir or Path("eval") / args.run_name)
    out.mkdir(parents=True, exist_ok=True)
    # Register this shard before loading vLLM so shard 0 waits for it even on short runs.
    rows = list(build_dataset(args.tasks_dir, first=args.first))
    done = {(r["domain"], r["task"], r["sample"]) for r in read_samples(out)}
    jobs = [(r, s) for r in rows for s in range(args.samples) if (r["domain"], r["task"], s) not in done]
    (out / f"rank{rank}.done").unlink(missing_ok=True)  # if you re-run with fewer shards, delete stale rank*.done
    sink = (out / f"samples-rank{rank}.jsonl").open("a")
    try:
        if sink.tell():
            sink.write("\n")  # end a partial last line from a killed run; blank lines are skipped

        from vllm import LLM, SamplingParams
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        try:
            eos = GenerationConfig.from_pretrained(args.model).eos_token_id
        except OSError:
            eos = None
        eos = sorted({*(eos if isinstance(eos, list) else [eos] if eos is not None else []), tokenizer.eos_token_id})
        llm = LLM(model=args.model, gpu_memory_utilization=0.85,
                  max_model_len=args.max_completion_length + args.max_prompt_length,
                  seed=args.seed * 1000 + rank)
        params = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k or -1,
                                max_tokens=args.max_completion_length, stop_token_ids=eos)

        # Strided, not contiguous: tasks are sorted by size, so contiguous shards would give the last shard all the
        # long generations.
        mine = jobs[rank::world]
        for i in range(0, len(mine), args.batch):
            chunk = mine[i:i + args.batch]
            t0 = time.time()
            all_prompt_ids = [tokenizer.apply_chat_template(r["prompt"], add_generation_prompt=True,
                                                            enable_thinking=True, tokenize=True, return_dict=False)
                              for r, _ in chunk]
            outs = llm.generate([{"prompt_token_ids": p} for p in all_prompt_ids], params, use_tqdm=False)
            seconds = time.time() - t0
            for (row, sample), o, prompt_ids in zip(chunk, outs, all_prompt_ids):
                ids = list(o.outputs[0].token_ids)
                thinking, answer = split_thinking(tokenizer, ids, prompt_ids)
                result, plan = score(answer, row["domain_pddl"], row["task_pddl"])
                sink.write(json.dumps({
                    "domain": row["domain"], "task": row["task"], "sample": sample, "solved": result.solved,
                    "reason": result.reason, "plan_len": len(plan), "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(ids), "truncated": len(ids) >= args.max_completion_length,
                    "chunk_seconds": round(seconds, 1), "answer": answer, "thinking": thinking,
                }) + "\n")
            sink.flush()
            print(f"[shard {rank}] {i + len(chunk)}/{len(mine)}", flush=True)
    finally:
        sink.close()
    (out / f"rank{rank}.done").touch()
    if rank == 0:
        # Wait only for shards running in this dir (each opens its samples file before loading vLLM), so a shard
        # re-run on its own to finish missing samples does not wait forever for the others.
        while not all((out / f"rank{i}.done").exists() for i in range(world)
                      if (out / f"samples-rank{i}.jsonl").exists()):
            time.sleep(30)
        per_task = defaultdict(dict)
        for r in read_samples(out):  # keyed by sample index: a sample written twice counts once
            per_task[r["domain"], r["task"]][r["sample"]] = r["solved"]
        per_task = {k: list(v.values()) for k, v in per_task.items()}
        n = len(per_task)
        summary = {
            "tasks": n, "samples": args.samples, "model": args.model,
            # avg@k = mean solve rate over the k samples; pass@k = fraction of tasks solved by at least one
            f"avg@{args.samples}": (sum(sum(v) / len(v) for v in per_task.values()) / n) if n else 0.0,
            f"pass@{args.samples}": (sum(any(v) for v in per_task.values()) / n) if n else 0.0,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
