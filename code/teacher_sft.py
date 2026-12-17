"""Generate and validate complete three-path teacher demonstrations."""

import json
import re

from core import answer, unique_block
from grounding import obj
from task import LABELS, PATHS, layout, parse_path
from verify import diagnose

GUIDE = """Solve the problem using only these Lean 4 declarations.
Return a single JSON object with four keys: positive, negative, unknown, label.
Each path is an object with a verdict ("supported" or "unsupported") and an explanation
(a distinct paragraph citing the facts, rules and any missing inference).
Positive analyzes P. Negative analyzes Not P. Unknown explains whether neither follows.
The positive and negative objects must also contain a proof string. Use "" if unsupported.
For a supported proof use a Lean tactic body starting with by. Use exact with named facts
and rule applications, passing explicit arguments. No theorem header or markdown.
Exactly one path is supported. Set label to the corresponding string: True, False or Unknown.
Use this schema, replacing the field descriptions:
{"positive":{"verdict":"...","explanation":"...","proof":"..."},
 "negative":{"verdict":"...","explanation":"...","proof":"..."},
 "unknown":{"verdict":"...","explanation":"..."},"label":"..."}"""


def serialize(reply):
    """Convert teacher fields to the student protocol without inferring any field."""
    if reply.lstrip().startswith("<think>"):
        return reply
    candidate = obj(reply)
    parts = ["<think>"]
    for path in PATHS:
        item = candidate[path]
        if path == "unknown" and isinstance(item, dict) and item.get("proof") == "":
            item.pop("proof")
        fields = {"verdict", "explanation"}
        if path != "unknown":
            fields.add("proof")
        if (
            not isinstance(item, dict)
            or set(item) != fields
            or not all(isinstance(v, str) for v in item.values())
        ):
            raise ValueError("invalid teacher path")
        parts.append(f"<{path}><verdict>{item['verdict']}</verdict>{item['explanation']}")
        if "proof" in item:
            parts.append(f"<proof>{item['proof']}</proof>")
        parts.append(f"</{path}>")
    parts.extend(("</think><answer>", json.dumps({"label": candidate["label"]}), "</answer>"))
    return "".join(parts)


def check(text, example):
    if not layout.fullmatch(text) or not all(
        unique_block(text, tag) for tag in ("think", "answer", *PATHS)
    ):
        return "format"
    if answer(text) != {"label": example["gold"]}:
        return "label"
    explanations = set()
    for path, label in zip(PATHS, LABELS):
        parsed = parse_path(text, path)
        if parsed is None:
            return "format"
        span, supported, proof = parsed
        if supported != (label == example["gold"]):
            return "verdict"
        body = text[slice(*span)]
        reason = re.sub(r"<verdict>.*?</verdict>|<proof>.*?</proof>", "", body, flags=re.S)
        reason = " ".join(reason.casefold().split())
        if (
            not any(c.isalpha() for c in reason)
            or (reason.startswith("[") and reason.endswith("]"))
            or reason in explanations
            or reason in {"todo", "none", "n/a", "supported", "unsupported"}
        ):
            return "explanation"
        explanations.add(reason)
        if path == "unknown":
            continue
        if bool(proof) != supported:
            return "proof"
        if supported:
            status, _ = diagnose(example["premises"], example["query"], path, proof)
            if status != "SUCCESS":
                return "proof"
    return "accepted"


def generate_demo(prompt, example, ask, retries):
    if example["gold"] not in LABELS:
        raise ValueError("invalid training label")
    request = f"Lean declarations:\n{example['premises']}\nQuery P: {example['query']}\n\n{GUIDE}"
    decisions = []
    for _ in range(retries + 1):
        reply = ask(request)
        try:
            text = serialize(reply)
        except (KeyError, ValueError):
            decisions.append("format")
            continue
        decision = check(text, example)
        decisions.append(decision)
        if decision == "accepted":
            return dict(prompt=prompt, completion=text), decisions
    return None, decisions
