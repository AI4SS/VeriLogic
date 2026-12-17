"""Single-device GRPO training with Hugging Face Transformers."""

import argparse
import copy
import json
from pathlib import Path

import task
import torch
from core import policy_loss
from torch.nn.utils.rnn import pad_sequence


def decode_offsets(tok, ids, eos):
    # Score special reasoning tags as text; terminating EOS is globally supervised.
    body = ids[:-1] if ids and ids[-1] in eos else ids

    def decode(seq):
        return tok.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    text = decode(body)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc.input_ids == body:
        offsets = list(enc.offset_mapping)
    else:
        # Preserve sampled IDs; unstable byte boundaries receive only global credit.
        offsets, previous, stable = [], 0, True
        for i in range(len(body)):
            prefix = decode(body[: i + 1])
            good = text.startswith(prefix) and len(prefix) >= previous
            offsets.append((previous, len(prefix)) if good and stable else (0, 0))
            if good:
                previous = len(prefix)
            stable = good
    return text, offsets + [(0, 0)] * (len(ids) - len(body))


@torch.no_grad()
def rollout(model, prompt, k, limit, eos, pad, temp):
    ids = prompt.expand(k, -1)
    alive = torch.ones(k, dtype=torch.bool, device=ids.device)
    rows = [[] for _ in range(k)]
    for _ in range(limit):
        logits = model(input_ids=ids, use_cache=False).logits[:, -1].float() / temp
        nxt = torch.multinomial(logits.softmax(-1), 1)
        nxt[~alive] = pad
        for i, t in enumerate(nxt.flatten().tolist()):
            if alive[i]:
                rows[i].append(t)
                if t in eos:
                    alive[i] = False
        ids = torch.cat([ids, nxt], dim=1)
        if not alive.any():
            break
    return rows


def logprobs(model, prompt, rows, pad, temp):
    seqs = [torch.tensor(r, device=prompt.device) for r in rows]
    tail = pad_sequence(seqs, batch_first=True, padding_value=pad)
    valid = (
        torch.arange(tail.size(1), device=tail.device)[None, :]
        < tail.new_tensor(list(map(len, rows)))[:, None]
    )
    ids = torch.cat([prompt.expand(len(rows), -1), tail], dim=1)
    # Right padding is strictly after every scored token.
    logits = model(input_ids=ids, use_cache=False).logits[:, prompt.size(1) - 1 : -1].float() / temp
    return logits.log_softmax(-1).gather(-1, tail.unsqueeze(-1)).squeeze(-1), valid


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="local structured SFT checkpoint")
    p.add_argument("--data", required=True, type=Path, help="trusted JSONL records")
    p.add_argument("--out", required=True, type=Path, help="new output directory")
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--device", default="cpu")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--lora", action="store_true", help="rank 16, alpha 32, all linear layers")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--global-only", action="store_true")
    p.add_argument(
        "--advantage-config", default="{}", help="JSON keyword arguments to task.advantages"
    )
    args = p.parse_args()
    if (
        args.out.exists()
        or args.group_size < 2
        or min(args.steps, args.max_new_tokens) < 1
        or args.temperature <= 0
    ):
        p.error("need new output directory, K >= 2 and positive generation limits")
    with args.data.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if not records:
        p.error("empty dataset")
    settings = json.loads(args.advantage_config)
    if not isinstance(settings, dict) or "global_only" in settings:
        p.error("expected an object; select the baseline with --global-only")
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    if not tok.is_fast:
        p.error("a fast tokenizer is required")
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            local_files_only=True,
            torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        )
        .to(args.device)
        .eval()
    )
    if args.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules="all-linear",
                task_type="CAUSAL_LM",
                lora_dropout=0.0,
            ),
        ).eval()
        ref = None
    else:
        ref = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(
        (v for v in model.parameters() if v.requires_grad), lr=args.lr, weight_decay=0.0
    )
    end = model.generation_config.eos_token_id
    eos = set(end if isinstance(end, list) else [end]) - {None}
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    pad = tok.pad_token_id if tok.pad_token_id is not None else next(iter(eos), 0)
    for step in range(args.steps):
        row = records[step % len(records)]
        prompt = tok(row["prompt"], return_tensors="pt").input_ids.to(args.device)
        rows = rollout(
            model, prompt, args.group_size, args.max_new_tokens, eos, pad, args.temperature
        )
        texts, offsets = zip(*(decode_offsets(tok, r, eos) for r in rows))
        a, stats = task.advantages(texts, offsets, row, global_only=args.global_only, **settings)
        with torch.no_grad():
            old, _ = logprobs(model, prompt, rows, pad, args.temperature)
            if ref is None:
                with model.disable_adapter():
                    refp, _ = logprobs(model, prompt, rows, pad, args.temperature)
            else:
                refp, _ = logprobs(ref, prompt, rows, pad, args.temperature)
        logp, valid = logprobs(model, prompt, rows, pad, args.temperature)
        loss = policy_loss(logp, old, refp, a.to(logp.device), valid)
        opt.zero_grad()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(step=step + 1, loss=loss.item(), grad_norm=grad.item(), **stats)))
    args.out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
