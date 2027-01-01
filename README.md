# Experts, Generalists, or Distillation? RL Post-Training Recipes for Planning

Code to reproduce the paper *Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for
Planning* (Corrêa, Melo, Pereira, Lelis; [arXiv:2612.36734](https://arxiv.org/abs/2612.36734)).

The paper asks how popular RL post-training recipes affect the planning performance of LLMs. It compares three
recipes on the 8 domains of the IPC 2023 Learning Track:

- **Experts (Exp)**: one model per domain, post-trained with GRPO on that domain's training tasks.
- **Generalist (Gen)**: a single model post-trained with GRPO on the union of all domains at once.
- **Distilled generalist (Dist)**: a single model obtained by multi-teacher on-policy distillation (MOPD) of the
  experts: the student samples its own completions and is trained to match, token by token, the expert of each
  prompt's domain.

Two budget controls are also included: experts continued to 30 epochs (**Exp+**, about the generalist's training
FLOPs) and experts with one prompt per update (**ExpUpd**, about the generalist's number of updates).

Models: Gemma 4 E4B (`google/gemma-4-E4B-it`) and Ministral 3 3B Reasoning (`mistralai/Ministral-3-3B-Reasoning-2512`),
with thinking enabled. Following the paper, the budget controls and the distilled generalist use Gemma only. The
results are in [RESULTS.md](RESULTS.md). Trained LoRA adapters:
[Gemma 4 E4B](https://huggingface.co/abcorrea/rl-recipes-for-planning-gemma-4-e4b),
[Ministral 3 3B](https://huggingface.co/abcorrea/rl-recipes-for-planning-ministral-3-3b).

The transfer experiments on unseen domains (Section 5.4 of the paper) are not part of this repository.

## Task and reward

The prompt is the domain and task PDDL with this instruction (`src/rlplan/data.py`):

> Return only a complete valid plan for this PDDL instance. The plan must be a sequence of actions, one action per
> line, each written as "(action-name object1 object2 ...)". Even if the plan is very long, generate all actions
> needed to satisfy the goal.

The answer (the text after the model's thinking) is read line by line; every line that is exactly one action,
optionally numbered, is a plan step (`plans.py`). The reward is binary, with no partial credit: 1 if the plan
validator [VAL](https://github.com/KCL-Planning/VAL) accepts the plan (it executes and reaches the goal), 0 otherwise
(`val.py`, `reward.py`). A completion cut off inside its thinking has no answer and gets 0.

## Benchmarks

`benchmarks/ipc2023-<domain>/` holds the 8 domains of the
[IPC 2023 Learning Track](https://github.com/ipc2023-learning/benchmarks): blocksworld, childsnack, ferry, floortile,
miconic, satellite, spanner, transport. Each domain has its 89–99 training tasks (`train/`) and 30 easy
(`test-easy/`, in-distribution) and 30 medium (`test-medium/`, out-of-distribution) test tasks; as in the paper, the
hard test tasks are left out. Source and commit: [benchmarks/README.md](benchmarks/README.md).

## Requirements

- Linux x86_64 with NVIDIA GPUs of 80 GB and a driver for CUDA 12.9 (the vLLM wheel is x86_64 only). We trained on
  H100 and H200 (4 or 8 per run) and evaluated on A100 80 GB, H100 and H200 (1 GPU per evaluation process).
- The GPU count of a training run must divide its samples per update (prompts per update x 8 for GRPO, 88 for MOPD):
  1, 2, 4 or 8 GPUs work for every run.
- Disk: each merged model for evaluation is about 15 GB (Gemma) or 8 GB (Ministral); delete it after its evaluation.
  Trainer checkpoints (adapter + optimizer state) are a few hundred MB each.
- CPU RAM for merging: enough to hold the model in bf16 (about 20 GB for Gemma 4 E4B).

Compute we used (training loop only, one run of each recipe):

| run | GPUs | wall time | GPU-hours |
|---|---|---|---|
| Gemma generalist, 20 epochs | 8 H100 | 166 h | 1,329 |
| Gemma 8 experts, 20 epochs | 8 H100 each (transport 4) | 76 h summed | 534 |
| Gemma 8 experts, epochs 21–30 (Exp+) | 8 H100 each (transport 4) | 49 h summed | 343 |
| Gemma 8 experts, one prompt per update (ExpUpd) | 8 H100 or H200 each | 223 h summed | 1,780 |
| Gemma distilled generalist, 10 epochs | 8 H200 | 26 h | 208 |
| Ministral generalist, 20 epochs | 8 H200 | 73 h | 587 |
| Ministral 8 experts, 20 epochs | 4 H100 each | 162 h summed | 649 |

## Setup

```bash
uv sync                      # torch 2.13 (CUDA 12.9), vLLM 0.31, transformers 5.17, TRL 1.15, PEFT 0.21
```

**VAL.** Plans are checked by VAL's `validate` binary, which must be on `PATH` (or set `VALIDATE=/path/to/validate`).
`val.py` reads VAL's output text ("Successful plans:", "unsatisfied precondition", ...), so use this build:

```bash
sudo apt install g++ make flex bison
git clone https://github.com/KCL-Planning/VAL.git && cd VAL
git checkout a5565396007eee73ac36527fbf904142b3077c74
make clean && sed -i 's/-Werror //g' Makefile && make     # produces ./validate
```

Then check that VAL and the failure labels work (the VAL tests are reported as skipped if VAL is not found):

```bash
uv run pytest -rs
```

**Models.** Gemma 4 requires accepting its licence on its Hugging Face page and logging in (`uv run hf auth login`).
Download the revisions we used and point `MODEL` at them:

```bash
# Gemma 4 E4B. Revisions ee0ef602 and 4ecc2ba6 have the same weights, config and chat template; their tokenizer.json
# differs only in the BPE merge list and gives identical tokens on all our prompts. Some of our runs used ee0ef602.
MODEL=$(uv run hf download google/gemma-4-E4B-it --revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c --quiet)

# Ministral 3: an HF-format-only view. The repo also ships Mistral-native weights, which vLLM would otherwise load
# instead of the HF ones that TRL updates during training.
uv run python scripts/hf_only_copy.py mistralai/Ministral-3-3B-Reasoning-2512 models/Ministral-3-3B-Reasoning-2512-hf \
    e050096d628a3d9f2bd6ee4123ffe09c252edfab
MODEL=models/Ministral-3-3B-Reasoning-2512-hf
```

Transformers warns that the Ministral tokenizer has an "incorrect regex pattern" (`fix_mistral_regex`); our runs used
the tokenizer as shipped, without that flag.

## Post-training with GRPO

All GRPO runs: LoRA rank 16, alpha 32, dropout 0, on the language model's q, k, v, o, gate, up and down projections;
lr 2e-5, constant after 2 warm-up steps; token-level DAPO loss, no KL penalty; group size 8; one gradient step per
batch; temperature 1.0, top-p 1.0, no top-k; 16,384-token completion limit; vLLM colocated on the training GPUs (40%
of each GPU); bf16 and gradient checkpointing. Each optimizer update is on prompts-per-update x 8 samples whatever the
GPU count (gradient accumulation fills the rest). An epoch is one pass over the shuffled training tasks; the last
incomplete batch of an epoch is dropped. The trainer's default seed was used for the results; pass `--seed N` for
other seeds (and add `-seed<N>` to the run names, see "Evaluation").

```bash
NGPU=8
COMMON="--model $MODEL --epochs 20 --num-generations 8 --micro-batch 1 --max-completion-length 16384 \
  --temperature 1.0 --lr 2e-5 --loss-type dapo --lora-r 16 --lora-alpha 32 --vllm-gpu-memory 0.4 \
  --vllm-is-mode token_truncate --num-iterations 1"
# add --main_process_port <free port> to run two jobs on one machine
LAUNCH=".venv/bin/accelerate launch --config_file configs/ddp.yaml --num_processes $NGPU"
D=benchmarks/ipc2023
```

On machines whose NVSwitch fabric rejects NCCL NVLS ("system or configuration error in the Fabric Manager"), set
`NCCL_NVLS_ENABLE=0`.

### Generalist (Gen)

All 779 training tasks, 11 prompts per update: 70 updates per epoch, 1,400 in all. The prompt budget is 8,192 tokens.
A checkpoint is saved every 35 updates (half an epoch).

```bash
$LAUNCH -m rlplan.train --run-name generalist $COMMON \
  --tasks-dir $D-blocksworld/train $D-childsnack/train $D-ferry/train $D-floortile/train \
              $D-miconic/train $D-satellite/train $D-spanner/train $D-transport/train \
  --first 99 --prompts-per-step 11 --max-prompt-length 8192 --save-steps 35
```

### Experts (Exp)

Each expert uses all training tasks of its domain, 20 epochs (140–180 updates), and saves a checkpoint once per
epoch. The prompt budget is 4,096 tokens; the longest floortile training prompt is 4,109 tokens with Gemma's chat
template, so that task had at most 13 fewer completion tokens available (vLLM's context is completion limit + prompt
budget).

```bash
#         domain       tasks  prompts/update  updates/epoch
SPECS="blocksworld    99     11              9
       childsnack     98     14              7
       ferry          99     11              9
       floortile      97     12              8
       miconic        99     11              9
       satellite      99     11              9
       spanner        89     11              8
       transport      99     11              9"
while read -r d n pps upe; do
  $LAUNCH -m rlplan.train --run-name expert-$d $COMMON \
    --tasks-dir $D-$d/train --first $n --prompts-per-step $pps --max-prompt-length 4096 --save-steps $upe
done <<< "$SPECS"
```

The adapter is written to `runs/<run-name>/final/`, with trainer checkpoints in `runs/<run-name>/checkpoint-*`
(re-running the same command resumes from the last one). Every sample is logged to
`runs/<run-name>/completions/completions-rank*.jsonl` (update, domain, task, reward, plan, answer, thinking).

### Experts continued to 30 epochs (Exp+, Gemma)

After 20 epochs the generalist has used 50% more training FLOPs than the eight experts together. Continuing every
expert for 10 more epochs, from its 20-epoch adapter with a fresh optimizer, brings the eight experts to about the
generalist's FLOPs (+6.5%). These 30-epoch experts are also the teachers of the distilled generalist.

```bash
while read -r d n pps upe; do
  $LAUNCH -m rlplan.train --run-name expert-$d-30ep $COMMON --epochs 10 --init-adapter runs/expert-$d/final \
    --tasks-dir $D-$d/train --first $n --prompts-per-step $pps --max-prompt-length 4096 --save-steps $upe
done <<< "$SPECS"
```

Two details of our runs: the continuation used the same seed as the first 20 epochs, so epochs 21–30 saw the tasks
in the same shuffled order as epochs 1–10; and our blocksworld expert reached epoch 25 first by resuming its trainer
checkpoint (optimizer state kept), then ran epochs 26–30 with `--init-adapter` from the 25-epoch adapter.

### Experts with one prompt per update (ExpUpd, Gemma)

One prompt (8 samples) per update, so each expert makes about as many updates as the generalist: 14 epochs
(spanner 16), 1,358–1,424 updates per expert. We used 8 GPUs per run.

```bash
while read -r d n pps upe; do
  ep=14; [[ $d == spanner ]] && ep=16
  $LAUNCH -m rlplan.train --run-name expert-$d-upd $COMMON --epochs $ep \
    --tasks-dir $D-$d/train --first $n --prompts-per-step 1 --max-prompt-length 4096 --save-steps $n
done <<< "$SPECS"
```

## Distilled generalist (Dist, Gemma)

MOPD from the seven 30-epoch experts other than floortile (its expert solves no test task). The student is a new
LoRA adapter on the base model; the teachers are loaded as frozen extra adapters of the same model. Each update the
student samples 88 completions with vLLM (on-policy, temperature 1.0, 16k limit; all 682 training tasks of the seven
domains, 4 samples per task per epoch, so 31 updates per epoch) and is trained on the reverse KL, over the full
vocabulary, to the teacher of each prompt's domain, which sees the same prompt and completion. The plan-validity
reward of the student's samples is logged but is not part of the loss. 10 epochs, 310 updates, same lr as GRPO.
`distill.py` loads the model with `AutoModelForCausalLM`, which works for Gemma; Ministral would need
`train.load_model`.

```bash
R=runs
$LAUNCH -m rlplan.distill --run-name distilled --model $MODEL --epochs 10 \
  --teacher $D-blocksworld/train=$R/expert-blocksworld-30ep/final $D-childsnack/train=$R/expert-childsnack-30ep/final \
            $D-ferry/train=$R/expert-ferry-30ep/final $D-miconic/train=$R/expert-miconic-30ep/final \
            $D-satellite/train=$R/expert-satellite-30ep/final $D-spanner/train=$R/expert-spanner-30ep/final \
            $D-transport/train=$R/expert-transport-30ep/final \
  --samples-per-prompt 4 --rollouts-per-step 88 --max-completion-length 16384 --max-prompt-length 8192 \
  --lr 2e-5 --beta 1.0 --save-steps 31
```

We ran the first 3 epochs and then resumed from that checkpoint with `--epochs 10`, which is the same run with a
constant lr.

## Evaluation

Each model is merged (CPU), then sampled 3 times per task with vLLM (temperature 1.0, top-p 1.0, no top-k) and
checked with VAL. avg@3 = mean fraction of valid plans over the three samples; pass@3 = solved in at least one sample.

| test set | tasks | completion limit | prompt budget |
|---|---|---|---|
| easy (in-distribution), `test-easy/` | 30 per domain | 16,384 | 4,096 |
| medium (out-of-distribution), `test-medium/` | 30 per domain | 32,768 | blocksworld, childsnack, ferry 4,096; satellite, spanner 8,192; transport 16,384; floortile, miconic 32,768 |

vLLM's context is completion limit + prompt budget. These are the budgets we used. With them, some medium prompts
are longer than the 4,096-token budget (Gemma: blocksworld p27–p30 and childsnack p21–p30, up to 4,897 tokens;
Ministral: blocksworld p28–p30 and childsnack p21–p30), so those tasks had up to ~800 fewer completion tokens than
32,768. To reproduce our numbers keep these budgets; a budget of 8,192 for those two domains would give every task
the full 32,768.

Experts (Exp, Exp+, ExpUpd) are tested on their own domain; the base model, the generalist and the distilled
generalist on all 8 domains.

Helper functions (one process per GPU; each process takes every n-th sample, and the first writes `summary.json`):

```bash
NGPU=4
MCFG=""                      # Ministral: MCFG="--model-config ministral-3-3b"
declare -A MED=([blocksworld]=4096 [childsnack]=4096 [ferry]=4096 [floortile]=32768 [miconic]=32768
                [satellite]=8192 [spanner]=8192 [transport]=16384)
evalrun() {  # evalrun <run-name> <model dir> <completion limit> <prompt budget> <tasks dir>
  local name=$1 model=$2 cap=$3 pb=$4 dir=$5 i
  for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES=$i .venv/bin/python -m rlplan.evaluate --run-name $name --model $model $MCFG \
      --tasks-dir $dir --first 30 --samples 3 --batch 75 --max-completion-length $cap --max-prompt-length $pb \
      --shard $i --num-shards $NGPU &
  done; wait
}
evaluate_model() {  # evaluate_model <name> <model dir> <domains...>
  local name=$1 model=$2 d; shift 2
  for d in "$@"; do
    evalrun ${name}__easy__$d $model 16384 4096 benchmarks/ipc2023-$d/test-easy
    evalrun ${name}__medium__$d $model 32768 ${MED[$d]} benchmarks/ipc2023-$d/test-medium
  done
}
merge() { CUDA_VISIBLE_DEVICES= .venv/bin/python -m rlplan.merge --adapter $1 --out $2; }
ALL="blocksworld childsnack ferry floortile miconic satellite spanner transport"
```

Run from the repository root (a locally trained Ministral adapter records the relative path of the HF-only view as its
base model; when merging a Ministral adapter downloaded from Hugging Face, pass `--model $MODEL` pointing at the
HF-only view so its tokenizer files are copied as-is):

```bash
evaluate_model base $MODEL $ALL                              # base model, no merge

merge runs/generalist/final merged/generalist
evaluate_model generalist merged/generalist $ALL && rm -rf merged/generalist

for d in $ALL; do
  merge runs/expert-$d/final merged/expert-$d
  evaluate_model expert-$d merged/expert-$d $d && rm -rf merged/expert-$d
done
```

Exp+ and ExpUpd experts: the same loop with `expert-$d-30ep` or `expert-$d-upd`. Distilled generalist: merge
`runs/distilled/final` and evaluate on `$ALL`. The evaluation sampling seed is the same for every model.

Then print the tables (tasks solved per domain; for repeated training runs named `<model>-seed<N>`, one column per
seed and the mean ± sample standard deviation):

```bash
uv run python scripts/aggregate.py eval
```

Notes on exact reproduction:
- Each process's vLLM seed is `seed x 1000 + shard`, and samples are dealt to shards round-robin, so the exact samples
  depend on the number of shards. Most of our evaluations used 4; some used 1 to 3.
- A re-run on the same run directory skips the samples already written. If you re-run with fewer shards, delete the
  stale `eval/<run>/rank*.done` files first.

## Layout

```
src/rlplan/
  data.py       prompt template, datasets from task directories
  plans.py      plan extraction from the answer
  val.py        plan check with VAL, failure labels
  reward.py     binary plan-validity reward, logs every sample
  train.py      GRPO + LoRA with colocated vLLM (experts and generalist)
  distill.py    distilled generalist (MOPD)
  merge.py      merge a LoRA adapter into the base model
  evaluate.py   sample k plans per task with vLLM, avg@k / pass@k
configs/models.yaml      sampling defaults per model (both: temperature 1, top-p 1, no top-k)
configs/ddp.yaml         accelerate config: single-node DDP, bf16
scripts/hf_only_copy.py  HF-only view of the Ministral repo
scripts/aggregate.py     tables of tasks solved from evaluation runs
benchmarks/              IPC 2023 Learning Track, 8 domains
```

## Citation

```bibtex
@misc{correa-et-al-arxiv2026,
  title         = {Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for Planning},
  author        = {Augusto B. Corr{\^e}a and Luckeciano C. Melo and Andr{\'e} G. Pereira and Levi H. S. Lelis},
  year          = {2026},
  eprint        = {2612.36734},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
}
```

## Licence

Code: MIT ([LICENSE](LICENSE)). Benchmarks: see [benchmarks/README.md](benchmarks/README.md). Models: the terms of
their base models.
