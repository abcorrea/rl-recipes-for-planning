"""Distilled generalist: multi-teacher on-policy distillation (MOPD) of the experts into one student LoRA.

The student samples a completion for each training prompt (vLLM, on-policy) and is trained to match, token by token,
the full next-token distribution of the teacher for that prompt's domain (reverse KL, TRL DistillationTrainer with
beta=1.0). Student and teachers are LoRA adapters on the same base model: the teachers are loaded as extra, frozen
adapters of the student's PeftModel, and the teacher forward pass switches the active adapter per sample. The
plan-validity reward of every student rollout is computed and logged (completions JSONL, reward metric) but does not
enter the loss.

    accelerate launch --num_processes 8 -m rlplan.distill --run-name mopd \\
        --teacher benchmarks/ipc2023-blocksworld/train=runs/expert-blocksworld-30ep/final ...
"""

from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # as in all runs: vLLM's own sampler

import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DistillationConfig, DistillationTrainer
from trl.chat_template_utils import parse_response
from trl.trainer.distillation_trainer import _chunked_divergence_loss

from .data import build_dataset, domain_file
from .reward import PlanReward
from .train import LORA_TARGETS


class MultiTeacherDistillationTrainer(DistillationTrainer):
    def __init__(self, *args, teacher_names: dict[str, str], reward: PlanReward, **kwargs):
        """teacher_names: dataset "domain" value -> adapter name of that domain's teacher in the student PeftModel."""
        super().__init__(*args, teacher_model=None, **kwargs)
        self.domains = sorted(teacher_names)
        self.teacher_names = [teacher_names[d] for d in self.domains]
        self.reward = reward
        self._lora_layers = [m for m in self.accelerator.unwrap_model(self.model).modules() if isinstance(m, BaseTunerLayer)]
        cfg = self.accelerator.unwrap_model(self.model).config.get_text_config()
        for attr in ("logit_scale", "output_multiplier", "lm_head_multiplier", "logits_scaling"):
            assert getattr(cfg, attr, None) is None, f"{attr} is set; _compute_loss assumes unscaled logits"
        self._softcap = getattr(cfg, "final_logit_softcapping", None)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        """Trainer's resume path sees the teacher subfolders of the checkpoint and loads only those, never the student
        adapter at the checkpoint root; a resumed run would restart from a fresh LoRA. Load the student explicitly."""
        super()._load_from_checkpoint(resume_from_checkpoint, model)
        m = self.accelerator.unwrap_model(model or self.model)
        m.load_adapter(resume_from_checkpoint, "default", is_trainable=True)
        m.set_adapter("default")
        trainable = {n.split(".")[-2] for n, p in m.named_parameters() if p.requires_grad}
        assert trainable == {"default"}, trainable
        b = sum(p.detach().float().norm().item() for n, p in m.named_parameters() if "lora_B.default" in n)
        assert b > 0, "student lora_B is all zeros after resume: the student adapter was not loaded"
        print(f"resumed student adapter from {resume_from_checkpoint} (sum of lora_B norms {b:.3f})", flush=True)

    @contextmanager
    def _active(self, name: str):
        """Activate one adapter for the forward pass only. Unlike PeftModel.set_adapter this leaves requires_grad
        alone, so the student adapter stays the only trainable one."""
        prev = [layer._active_adapter for layer in self._lora_layers]
        for layer in self._lora_layers:
            layer._active_adapter = [name]
        try:
            yield
        finally:
            for layer, p in zip(self._lora_layers, prev):
                layer._active_adapter = p

    def _generate(self, prompts):
        out = super()._generate(prompts)
        self._last_ids = out[0], out[1]  # prompt_ids_list, completion_ids_list
        return out

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        prompt_ids, completion_ids = self._last_ids
        if self.model.training:  # score the student's rollouts for logging; not part of the loss
            completions = [[parse_response(self._tokenizer, ids, prefix=p)] for p, ids in zip(prompt_ids, completion_ids)]
            rewards = self.reward(prompts=[x["prompt"] for x in inputs], completions=completions,
                                  completion_ids=completion_ids, task=[x["task"] for x in inputs],
                                  domain=[x["domain"] for x in inputs], domain_pddl=[x["domain_pddl"] for x in inputs],
                                  task_pddl=[x["task_pddl"] for x in inputs], trainer_state=self.state)
            r = self.accelerator.gather(torch.tensor(rewards, device=self.accelerator.device))
            n = self.accelerator.gather(torch.tensor([float(len(ids)) for ids in completion_ids], device=self.accelerator.device))
            self._metrics["train"]["reward"].append(r.mean().item())
            self._metrics["train"]["completions/mean_length"].append(n.mean().item())
            self._metrics["train"]["completions/clipped_ratio"].append((n >= self.max_completion_length).float().mean().item())
        output["teacher_idx"] = torch.tensor([self.domains.index(x["domain"]) for x in inputs], device=self.accelerator.device)
        return output

    def _compute_loss(self, unwrapped_student, inputs, num_items_in_batch):
        input_ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        attention_mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
        logits_to_keep = inputs["completion_ids"].size(1)
        # Teacher first, under no_grad, so the student adapter is active again before the student's forward (and
        # before gradient checkpointing recomputes it in the backward pass).
        with torch.no_grad():
            teacher_hidden = []
            for b, t in enumerate(inputs["teacher_idx"].tolist()):
                with self._active(self.teacher_names[t]):
                    teacher_hidden.append(self._get_last_hidden_state(
                        unwrapped_student, input_ids[b:b + 1], attention_mask[b:b + 1], logits_to_keep))
            teacher_hidden = torch.cat(teacher_hidden)
        student_hidden = self._get_last_hidden_state(unwrapped_student, input_ids, attention_mask, logits_to_keep)
        head = unwrapped_student.get_output_embeddings()
        loss, entropy_sum, n_valid = _chunked_divergence_loss(
            student_hidden, teacher_hidden, head.weight, head.weight, inputs["completion_mask"], self.beta,
            num_items_in_batch=num_items_in_batch, student_lm_head_bias=head.bias, teacher_lm_head_bias=head.bias,
            student_logit_scale=1.0, teacher_logit_scale=1.0,
            student_final_logit_softcapping=self._softcap, teacher_final_logit_softcapping=self._softcap,
            temperature=self.temperature)
        return loss, entropy_sum.detach(), n_valid


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", default="google/gemma-4-E4B-it")
    p.add_argument("--teacher", nargs="+", required=True, metavar="TASKS_DIR=ADAPTER",
                   help="one per domain: training task dir and the teacher adapter for that domain")
    p.add_argument("--first", type=int, default=None, help="first N tasks of each dir (default: all)")
    p.add_argument("--samples-per-prompt", type=int, default=4, help="rollouts per prompt per epoch (dataset repeats)")
    p.add_argument("--output-dir", default=None, help="default: runs/<run-name>")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--rollouts-per-step", type=int, default=88)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--max-completion-length", type=int, default=16384)
    p.add_argument("--max-prompt-length", type=int, default=8192, help="prompt budget of the vLLM context")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=1.0, help="generalized JSD: 1.0 = reverse KL, 0.0 = forward KL")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--vllm-gpu-memory", type=float, default=0.4)
    p.add_argument("--save-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out = Path(args.output_dir or Path("runs") / args.run_name)
    out.mkdir(parents=True, exist_ok=True)
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.rollouts_per_step % (world * args.micro_batch):
        raise SystemExit(f"rollouts-per-step {args.rollouts_per_step} not divisible by GPUs x micro-batch")
    grad_accum = args.rollouts_per_step // (world * args.micro_batch)
    os.environ.setdefault("TENSORBOARD_LOGGING_DIR", str(out / "tb"))
    if int(os.environ.get("RANK", 0)) == 0:
        (out / "args.json").write_text(json.dumps(vars(args) | {"world_size": world}, indent=2))

    pairs = [t.split("=", 1) for t in args.teacher]
    dataset = build_dataset([d for d, _ in pairs], first=args.first)
    from datasets import concatenate_datasets
    dataset = concatenate_datasets([dataset] * args.samples_per_prompt)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Written for Gemma 4 (the only model MOPD was run with); Ministral 3 would need train.load_model here.
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = get_peft_model(base, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                                            target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    teacher_names = {}
    for tasks_dir, adapter in pairs:
        name = "teacher_" + domain_file(tasks_dir).parent.name.replace("-", "_")
        model.load_adapter(adapter, adapter_name=name, is_trainable=False)
        teacher_names[domain_file(tasks_dir).parent.name] = name
    model.set_adapter("default")  # makes "default" the only trainable adapter
    trainable = {n.split(".")[-2] for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"default"}, trainable

    config = DistillationConfig(
        output_dir=str(out), run_name=args.run_name, seed=args.seed,
        num_train_epochs=args.epochs, shuffle_dataset=True,
        learning_rate=args.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=2,
        per_device_train_batch_size=args.micro_batch, gradient_accumulation_steps=grad_accum,
        max_completion_length=args.max_completion_length, temperature=args.temperature, top_p=1.0, top_k=0,
        beta=args.beta, chat_template_kwargs={"enable_thinking": True},
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=args.vllm_gpu_memory,
        vllm_max_model_length=args.max_completion_length + args.max_prompt_length,
        bf16=True, gradient_checkpointing=True, logging_steps=1, report_to=["tensorboard"],
        save_strategy="steps", save_steps=args.save_steps, ddp_find_unused_parameters=False,
    )
    trainer = MultiTeacherDistillationTrainer(
        model=model, args=config, train_dataset=dataset, processing_class=tokenizer,
        teacher_names=teacher_names, reward=PlanReward(out / "completions"),
    )
    trainer.train(resume_from_checkpoint=any(out.glob("checkpoint-*")) or None)
    trainer.save_model(str(out / "final"))


if __name__ == "__main__":
    main()
