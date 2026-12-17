"""Check adapter weights and generate predictions from a saved checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser()
    for k in ("model", "checkpoint", "data"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument(
        "--export", type=Path, help="optional new PEFT folder for a single-rank verl adapter"
    )
    a = p.parse_args()
    base = AutoModelForCausalLM.from_pretrained(
        a.model, local_files_only=True, dtype=torch.bfloat16
    )
    ck = a.checkpoint
    shard = ck / "model_world_size_1_rank_0.pt"
    if shard.is_file():
        meta = json.loads((ck / "lora_train_meta.json").read_text())
        m = get_peft_model(
            base,
            LoraConfig(
                r=meta["r"],
                lora_alpha=meta["lora_alpha"],
                task_type="CAUSAL_LM",
                target_modules="all-linear",
            ),
        )
        sd = torch.load(shard, map_location="cpu", weights_only=True)
        keys = {k for k, v in m.named_parameters() if v.requires_grad}
        if set(sd) != keys:
            raise ValueError("incomplete or incompatible single-rank LoRA state")
        with torch.no_grad():
            for k, t in sd.items():
                m.get_parameter(k).copy_(t)
        want = sd
        if a.export:
            if a.export.exists():
                raise FileExistsError(a.export)
            m.save_pretrained(a.export)
    else:
        m = PeftModel.from_pretrained(base, ck)
        sd = load_file(ck / "adapter_model.safetensors", device="cpu")
        want = {k.replace(".weight", ".default.weight"): v for k, v in sd.items() if ".lora_" in k}
    for k, v in want.items():
        torch.testing.assert_close(
            m.get_parameter(k).detach().cpu().float(), v.float(), rtol=0, atol=0
        )
    bmax = max(t.abs().max().item() for k, t in want.items() if "lora_B." in k)
    if not bmax > 0:
        raise ValueError("checkpoint has no nonzero LoRA B weights")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    row = json.loads(next(a.data.open()))
    prompt = tok.apply_chat_template(
        row.get("prompt", row.get("messages")), tokenize=False, add_generation_prompt=True
    )
    m = m.eval().to(a.device)
    enc = tok(prompt, return_tensors="pt").to(a.device)
    with torch.no_grad():
        out = m.generate(**enc, do_sample=False, max_new_tokens=a.max_new_tokens)
    tail = out[0, enc.input_ids.shape[-1] :]
    from core import answer
    from task import scores
    from train import decode_offsets

    txt, _ = decode_offsets(tok, tail.tolist(), {tok.eos_token_id})
    obj = answer(txt)
    ex = json.loads(row["solution"])
    _, _, _, accepted, fmt = scores(txt, ex, (0.4, 0.1, 1.0, 1.0, 1.0))
    observed = dict(
        predicted=obj.get("label"), gold=ex["gold"], accepted_proofs=accepted, valid_format=fmt
    )
    print(
        json.dumps(
            dict(
                adapter_tensors_verified=len(want),
                max_abs_lora_B=bmax,
                generated_tokens=len(tail),
                device=a.device,
                **observed,
            )
        )
    )


if __name__ == "__main__":
    main()
