"""Algorithm 1 inference: three paths, fixed-target Lean repair and label fallback."""

import json

from core import answer
from grounding import LABELS, messages, obj
from task import parse_path
from verify import diagnose


def predict(ctx, query, ask, repairs=3, action_mode="policy"):
    if not 0 <= repairs <= 3:
        raise ValueError("expected 0..3 additional repairs")
    first = ask(messages(ctx, query)[0]["content"])
    paths = {p: parse_path(first, p) for p in ("positive", "negative", "unknown")}
    supported = [p for p in ("positive", "negative") if paths[p] and paths[p][1]]
    state = dict(premises=ctx, query=query, paths=first, attempts=[], repair_outputs=[])
    if action_mode not in ("policy", "verdict"):
        raise ValueError("unsupported action mode")
    if action_mode == "verdict" and len(supported) == 1:
        selected = supported[0]
    elif action_mode == "verdict" and not supported and all(paths.values()):
        selected = "NOPROOF"
    else:
        prompt = "Choose one action: positive, negative or NOPROOF.\n" + json.dumps(state)
        selected = (
            ask.choose(prompt, ("positive", "negative", "NOPROOF")).strip()
            if hasattr(ask, "choose")
            else obj(ask(prompt + "\nReturn JSON with action.")).get("action")
        )
        if selected not in ("positive", "negative", "NOPROOF"):
            raise ValueError("invalid proof action")
    state["action"] = selected
    if selected != "NOPROOF":
        proof = paths[selected][2] if paths[selected] else ""
        for i in range(repairs + 1):
            status, diagnostic = diagnose(ctx, query, selected, proof)
            state["attempts"].append(
                dict(path=selected, proof=proof, status=status, feedback=diagnostic)
            )
            if status == "SUCCESS":
                return dict(
                    label="True" if selected == "positive" else "False",
                    decision="verified",
                    **state,
                )
            if i == repairs:
                break
            reply = ask(
                "Repair only the proof for the same path and goal. Use the Lean diagnostic, "
                "including remaining goals and hypotheses. Return JSON with proof (by ...), "
                "or action NOPROOF. Do not change premises or goal.\n" + json.dumps(state)
            )
            state["repair_outputs"].append(reply)
            try:
                act = obj(reply)
            except ValueError:
                revised = parse_path(reply, selected)
                act = {"proof": revised[2]} if revised else {}
            if act.get("action") == "NOPROOF":
                break
            proof = act.get("proof") if isinstance(act.get("proof"), str) else ""
    label = answer(first).get("label")
    # The initial answer already reflects the three paths on immediate NOPROOF.
    if action_mode == "policy" or state["attempts"] or label not in LABELS:
        prompt = (
            "Predict from the current three paths and repair history. Failed proofs "
            "do not imply Unknown. Choose True, False or Unknown.\n" + json.dumps(state)
        )
        if hasattr(ask, "choose"):
            label = ask.choose(prompt, LABELS).strip()
        else:
            reply = ask(prompt + "\nReturn JSON with string field label.")
            try:
                label = obj(reply).get("label")
            except ValueError:
                label = answer(reply).get("label")
    if label not in LABELS:
        raise ValueError("fallback produced no valid three-way label")
    return dict(label=label, decision="fallback", **state)
