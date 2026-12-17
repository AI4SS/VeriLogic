"""PSAR-GRPO: independent path normalization and proof-aware rewards."""

import re

from core import answer, norm, route, unique_block
from verify import ensure_lean, verify

PATHS = ("positive", "negative", "unknown")
LABELS = ("True", "False", "Unknown")
reserved = re.compile(r"</?(?:think|positive|negative|unknown|answer|verdict|proof)>")
layout = re.compile(
    r"\s*<think>\s*<positive>.*?</positive>\s*<negative>.*?</negative>"
    r"\s*<unknown>.*?</unknown>\s*</think>\s*<answer>.*?</answer>\s*",
    re.S,
)


def parse_path(text, path):
    # Answer JSON is outside every reasoning span.
    reasoning = text.partition("<answer>")[0]
    think = unique_block(reasoning, "think")
    if not think or "</answer>" in reasoning:
        return None
    inner = reasoning[slice(*think)]
    span = unique_block(inner, path)
    if not span:
        return None
    start, end = span
    # Reject ambiguous nested/crossing regions without discarding valid siblings.
    for other in PATHS:
        if other != path and (
            f"<{other}>" in inner[start:end]
            or f"</{other}>" in inner[start:end]
            or inner[:start].rfind(f"<{other}>") > inner[:start].rfind(f"</{other}>")
            and f"</{other}>" in inner[end:]
        ):
            return None
    span = (think[0] + start, think[0] + end)
    body = text[slice(*span)]
    verdict = unique_block(body, "verdict")
    ds = body[slice(*verdict)].strip() if verdict else ""
    if ds not in ("supported", "unsupported"):
        return None
    pr = unique_block(body, "proof")
    if path == "unknown" and ("<proof>" in body or "</proof>" in body):
        return None
    if path != "unknown" and pr is None:
        return None
    # Remove recognized fields; other reserved tags imply nesting or ambiguity.
    rest = re.sub(r"<verdict>.*?</verdict>|<proof>.*?</proof>", "", body, flags=re.S)
    proof = body[slice(*pr)].strip() if pr else ""
    if reserved.search(rest) or reserved.search(proof) or not rest.strip():
        return None
    return span, ds == "supported", proof


def scores(text, example, weights, verifier=verify):
    wa, wf, wp, wv, wc = weights
    obj = answer(text)
    pred = obj.get("label")
    paths = [parse_path(text, p) for p in PATHS]
    fmt = bool(layout.fullmatch(text)) and all(paths) and set(obj) == {"label"} and pred in LABELS
    # These violations affect format, not independently parseable path/answer rewards.
    fmt = bool(
        fmt
        and all(unique_block(text, b) for b in ("think", "answer", *PATHS))
        and all(not v or bool(proof) for _, v, proof in paths[:2])
    )
    local, spans, checks = [], [], []
    for path, label, parsed in zip(PATHS, LABELS, paths):
        if parsed is None:
            local.append(0.0)
            spans.append(None)
            continue
        span, verdict, proof = parsed
        spans.append(span)
        ok = False
        if path != "unknown":
            ok = bool(verifier(example["premises"], example["query"], path, proof))
            checks.append(ok)
        correct = verdict == (label == example["gold"])
        agrees = pred in LABELS and verdict == (label == pred)
        consistent = agrees and (path == "unknown" or verdict == ok)
        local.append(wp * correct + wv * ok + wc * consistent)
    return wa * (pred == example["gold"]) + wf * fmt, local, spans, sum(checks), fmt


def advantages(
    texts,
    offsets,
    example,
    *,
    local_weight=0.5,
    global_only=False,
    weights=(0.4, 0.1, 1.0, 1.0, 1.0),
    verifier=verify,
):
    if example["gold"] not in LABELS:
        raise ValueError("gold must be a three-way label string")
    if verifier is verify:
        ensure_lean()
    rewards, local, spans, checks, fmt = zip(
        *(scores(t, example, weights, verifier) for t in texts)
    )
    increments = (0.0 if global_only else local_weight) * norm(local, correction=1)
    return route(norm(rewards, correction=1), increments, spans, offsets), {
        "mean_global_reward": sum(rewards) / len(rewards),
        "accepted_proofs": sum(checks),
        "valid_formats": sum(fmt),
    }
