"""Fine-tune a LoRA adapter and merge it into the base model."""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    for key in ("model", "data", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=8192)
    a = ap.parse_args()
    if a.steps < 1:
        ap.error("--steps must be positive")
    if a.out.exists():
        raise FileExistsError(a.out)
    with a.data.open(encoding="utf8") as source:
        lines = [json.loads(line) for line in source]
    if not lines:
        raise ValueError("empty SFT training split")
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, local_files_only=True, dtype=torch.bfloat16
    ).cuda()
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter), is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        )
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    steps = 0
    for i in range(max(len(lines), a.steps) * 3):
        row = lines[i % len(lines)]
        prefix = tok.apply_chat_template(row["prompt"], add_generation_prompt=True, tokenize=False)
        q = tok.encode(prefix, add_special_tokens=False)
        r = tok.encode(row["completion"], add_special_tokens=False) + [tok.eos_token_id]
        if len(q) + len(r) > a.max_length:
            continue
        ids = torch.tensor([q + r], device="cuda")
        labels = ids.clone()
        labels[:, : len(q)] = -100
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        opt.zero_grad()
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        steps += 1
        if steps == 1 or steps % 8 == 0:
            print("SFT", steps, loss.item(), g.item(), flush=True)
        if steps == a.steps:
            break
    if steps != a.steps:
        raise ValueError("insufficient short training records")
    model.eval().merge_and_unload().save_pretrained(a.out)
    tok.save_pretrained(a.out)


if __name__ == "__main__":
    main()
