"""Formalize problems, generate teacher examples, run inference and verify Lean proofs."""

import argparse
import json
import os
import urllib.request
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from grounding import check_ground, formalize, messages
from refinement import predict
from teacher_sft import generate_demo
from verify import diagnose


def backend(args):
    if args.endpoint:
        if args.adapter:
            raise ValueError("serve the adapter at the endpoint or use a local model")

        def ask(prompt):
            headers = {"Content-Type": "application/json"}
            if args.key_env:
                headers["Authorization"] = "Bearer " + os.environ[args.key_env]
            payload = dict(
                model=args.model,
                messages=[dict(role="user", content=prompt)],
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            req = urllib.request.Request(
                args.endpoint, data=json.dumps(payload).encode(), headers=headers
            )
            with urllib.request.urlopen(req, timeout=args.timeout) as reply:
                return json.load(reply)["choices"][0]["message"]["content"]

        return ask

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("expose exactly one reserved, idle GPU with CUDA_VISIBLE_DEVICES")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype="auto")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model = model.eval().to(args.device)

    def generate(prompt, choices=None):
        template_options = {"enable_thinking": False} if args.stage in ("ground", "sft") else {}
        text = tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=False,
            add_generation_prompt=True,
            **template_options,
        )
        batch = tok(text, add_special_tokens=False, return_tensors="pt").to(args.device)
        sampling = (
            dict(do_sample=False)
            if not args.temperature
            else dict(do_sample=True, temperature=args.temperature)
        )
        eos = model.generation_config.eos_token_id
        stops = [eos] if isinstance(eos, int) else list(eos or ())
        if tok.eos_token_id is not None and tok.eos_token_id not in stops:
            stops.append(tok.eos_token_id)
        if stops:
            sampling["eos_token_id"] = stops
        budget = args.max_tokens
        if choices:
            ids_by_label = [tok.encode(s, add_special_tokens=False) for s in choices]
            prefix_len = batch.input_ids.size(1)

            def allowed(_, ids):
                suffix = ids[prefix_len:].tolist()
                return [
                    seq[len(suffix)] if len(seq) > len(suffix) else tok.eos_token_id
                    for seq in ids_by_label
                    if seq[: len(suffix)] == suffix
                ]

            sampling["prefix_allowed_tokens_fn"] = allowed
            budget = max(map(len, ids_by_label)) + 1
        with torch.inference_mode():
            out = model.generate(**batch, max_new_tokens=budget, **sampling)
        ids = out[0, batch.input_ids.size(1) :].tolist()
        if ids and ids[-1] in stops:
            ids.pop()
        return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    generate.choose = generate
    return generate


def emit(stream, obj):
    print(json.dumps(obj, ensure_ascii=False), file=stream, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("ground", "sft", "infer", "verify"))
    for name in ("input", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument(
        "--train-output", type=Path, help="native GRPO records for retained labeled train rows"
    )
    ap.add_argument("--model")
    ap.add_argument("--sft-output", type=Path, help="use the formalizer as the SFT teacher")
    ap.add_argument("--teacher-retries", type=int, default=2, help="extra full teacher samples")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--endpoint", help="explicit OpenAI-compatible chat completions URL")
    ap.add_argument("--key-env", help="optional name of endpoint token environment variable")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--repairs", type=int, default=3)
    ap.add_argument("--action-mode", choices=("policy", "verdict"), default="policy")
    ap.add_argument("--normalize", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.repairs <= 3 or (
        args.stage != "ground" and (args.train_output or args.sft_output or args.normalize)
    ):
        ap.error("expected 0..3 repairs; normalization and train export are grounding-only")
    if args.teacher_retries < 0:
        ap.error("--teacher-retries must be nonnegative")
    if args.stage != "verify" and not args.model:
        ap.error("--model is required for ground, sft and infer")
    if args.stage != "verify" and not args.endpoint:
        import torch

        torch.manual_seed(args.seed)
    ask = None if args.stage == "verify" else backend(args)
    teacher_stats = Counter()

    def teach(stream, sol):
        prompt = messages(sol["premises"], sol["query"])
        demo, decisions = generate_demo(prompt, sol, ask, args.teacher_retries)
        teacher_stats[decisions[-1]] += 1
        if demo is not None:
            emit(stream, demo)
        return decisions

    with ExitStack() as files:
        inp = files.enter_context(args.input.open(encoding="utf8"))
        out = files.enter_context(args.output.open("x", encoding="utf8"))
        train = (
            files.enter_context(args.train_output.open("x", encoding="utf8"))
            if args.train_output
            else None
        )
        sft = (
            files.enter_context(args.sft_output.open("x", encoding="utf8"))
            if args.sft_output
            else None
        )
        for i, line in enumerate(inp, 1):
            row = json.loads(line)
            ident = row.get("id", i)
            if args.stage == "sft":
                if row.get("split", "train") != "train":
                    raise ValueError("SFT requires training rows")
                sol = json.loads(row["solution"])
                sol["premises"], sol["query"] = check_ground(sol["premises"], sol["query"])
                teach(out, sol)
                continue
            if args.stage == "ground":
                if (train or sft) and ("gold" not in row or row.get("split", "train") != "train"):
                    raise ValueError("training export requires labeled training rows")
                result = formalize(row, ask, args.repairs, args.normalize)
                for key in ("dataset", "split", "context", "question"):
                    if key in row:
                        result[key] = row[key]
                if (train or sft) and result["retained"]:
                    sol = {k: result[k] for k in ("premises", "query", "gold")}
                    if train:
                        prompt = messages(sol["premises"], sol["query"])
                        emit(train, dict(messages=prompt, solution=json.dumps(sol)))
                    if sft:
                        result["teacher_checks"] = teach(sft, sol)
            elif args.stage == "verify":
                try:
                    ctx, query = check_ground(row["premises"], row["query"])
                    if not isinstance(row.get("proof"), str):
                        raise ValueError("expected a proof string")
                    status, feedback = diagnose(ctx, query, row["path"], row["proof"])
                except (KeyError, ValueError) as exc:
                    status, feedback = "ERROR", str(exc)
                result = dict(status=status, feedback=feedback)
            elif row.get("retained") is False:
                result = dict(decision="not_retained", label=None)
            else:
                ctx, query = check_ground(row["premises"], row["query"])
                result = predict(ctx, query, ask, args.repairs, args.action_mode)
            emit(out, dict(id=ident, **result))
    if args.stage == "sft" or args.sft_output:
        print(json.dumps(dict(teacher=teacher_stats)))
        if not teacher_stats["accepted"]:
            raise SystemExit("No teacher examples passed validation")


if __name__ == "__main__":
    main()
