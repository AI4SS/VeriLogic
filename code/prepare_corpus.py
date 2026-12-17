"""Merge formalized datasets and exclude matching evaluation records."""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

from prepare_native import read

SOURCES = ("esnli", "folio", "logiqa", "multilogic", "proofwriter", "proverqa")


def strip_comments(text):
    return "\n".join(
        s.split("--", 1)[0].rstrip() for s in text.splitlines() if s.split("--", 1)[0].strip()
    )


def target(s):
    if s.strip() and not s.lstrip().startswith("theorem ") and ":=" not in s and "\n" not in s:
        return s.strip()
    match = re.fullmatch(r"\s*theorem\s+\S+\s*:\s*(.*?)\s*:=\s*by\b.*", s, re.S)
    if not match:
        raise ValueError("unexpected evaluation goal syntax")
    return match.group(1)


def key(ctx, q):
    # Match source text modulo whitespace and line comments.
    return ("".join(strip_comments(ctx).split()), "".join(strip_comments(q).split()))


def lines(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    p = argparse.ArgumentParser()
    for k in ("train-dir", "eval-dir", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    hold = set()
    by_key = collections.defaultdict(list)
    stats = {}
    hashes = {}
    for name in SOURCES:
        ev = a.eval_dir / (name + "_eval_final.jsonl")
        for r in lines(ev):
            hold.add(key(r["lean_axioms"], target(r["goal_positive"])))
    for name in SOURCES:
        src = a.train_dir / (name + "_grpo.jsonl")
        hashes[name] = hashlib.sha256(src.read_bytes()).hexdigest()
        count = collections.Counter()
        stats[name] = count
        for i, r in enumerate(lines(src)):
            count["input"] += 1
            # Only remove Lean line comments inside fenced source, not the surrounding problem.
            r["prompt"] = re.sub(
                r"(```lean4?\s*\n)(.*?)(```)",
                lambda m: m[1] + strip_comments(m[2]) + "\n" + m[3],
                r["prompt"],
                flags=re.S,
            )
            result = read(r)
            if result is None:
                count["unsupported_source"] += 1
                continue
            ex, msg = result
            k = key(ex["premises"], ex["query"])
            if k in hold:
                count["exact_eval_overlap"] += 1
                continue
            by_key[k].append((name, i, ex, msg))
    labels = collections.Counter()
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "train.jsonl").open("x", encoding="utf-8") as f:
        for rows in by_key.values():
            if len({r[2]["gold"] for r in rows}) > 1:
                for name, *_ in rows:
                    stats[name]["conflicting_gold"] += 1
                continue
            name, i, ex, msg = rows[0]
            stats[name]["kept"] += 1
            labels[ex["gold"]] += 1
            for n, *_ in rows[1:]:
                stats[n]["duplicate"] += 1
            f.write(
                json.dumps(dict(messages=msg, solution=json.dumps(ex), source=name, source_row=i))
                + "\n"
            )
    for counts in stats.values():
        if counts["input"] != sum(v for k, v in counts.items() if k != "input"):
            raise RuntimeError("row accounting failed")
    report = dict(by_source=stats, labels=labels, sha256=hashes, total_kept=sum(labels.values()))
    (a.out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
