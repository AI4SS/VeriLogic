"""Partition existing Lean prompts for teacher generation and GRPO."""

import argparse
import hashlib
import json
import re
from pathlib import Path

INSTR = (
    "Analyze all three paths. Produce exactly <think><positive>...</positive><negative>...</negative>"
    '<unknown>...</unknown></think><answer>{"label":"True|False|Unknown"}</answer>. In each path '
    "give <verdict>supported or unsupported</verdict> and a problem-specific explanation. "
    "Trace the relevant facts and rules or identify the missing inference. Positive and negative "
    "also require <proof>...</proof>; use a complete Lean tactic body starting with by for a supported "
    "claim and an empty field otherwise. Unknown has no proof. Use the given named premises; simple "
    "tactics include exact, apply, solve_by_elim and simp_all. End with one label, not a list."
)


def read(row):
    blocks = re.findall(r"```lean4?\s*\n(.*?)```", row["prompt"], re.S)
    if len(blocks) != 3:
        return
    ctx = blocks[0].strip()
    # Accept one axiom declaration per line.
    if not ctx or not all(
        re.fullmatch(r"axiom [\w']+\s*:\s*[\w\s().,:→¬∧∨∀∃↔=≠'+\-]+", s.strip())
        for s in ctx.splitlines()
        if s.strip()
    ):
        return
    sig = re.fullmatch(r"\s*theorem\s+\w+\s*:\s*(.+?)\s*:=\s*by\s+sorry\s*", blocks[1], re.S)
    if not sig:
        return
    query = sig.group(1)
    if "\n" in query or not re.fullmatch(r"[\w\s().,:→¬∧∨∀∃↔=≠'+\-]+", query):
        return
    gold = row["ground_truth"].strip().capitalize()
    if gold not in ("True", "False", "Unknown"):
        return
    msgs = [
        dict(
            role="user",
            content=INSTR + "\n\nShared Lean declarations:\n" + ctx + "\n\nQuery P: " + query,
        )
    ]
    return dict(premises=ctx, query=query, gold=gold), msgs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=64)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    seen = set()
    ns = nr = 0
    with (
        a.source.open() as inp,
        (a.out / "train.jsonl").open("w") as rl,
        (a.out / "sft-input.jsonl").open("w") as sf,
    ):
        for line in inp:
            res = read(json.loads(line))
            if not res:
                continue
            e, m = res
            key = hashlib.sha256((e["premises"] + "\n" + e["query"]).encode()).digest()
            if key in seen:
                continue
            seen.add(key)
            record = json.dumps(dict(messages=m, solution=json.dumps(e))) + "\n"
            if key[0] % 2 and nr < a.limit:
                rl.write(record)
                nr += 1
            elif not key[0] % 2 and ns < a.limit:
                sf.write(record)
                ns += 1
            if min(ns, nr) >= a.limit:
                break
    print(dict(rl=nr, teacher_inputs=ns))
    if min(ns, nr) < 4:
        raise RuntimeError("insufficient formalized examples")


if __name__ == "__main__":
    main()
