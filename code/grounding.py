"""Restricted natural-language to Lean grounding and labeled data retention."""

import json
import re

from prepare_native import INSTR
from verify import diagnose, ensure_lean, lean_run

LABELS = ("True", "False", "Unknown")
IDENT = r"[A-Za-z][A-Za-z0-9_]*"
LEX = re.compile(
    r"\s+|" + IDENT + r"|->|<->|[():,=\u2192\u2194\u2200\u2203\u00ac\u2227\u2228\u2260]"
)
BUILTINS = set("Prop Type True False Not And Or Iff Exists Nat x y z u v w".split())
GUIDE = (
    "Translate the context alone into shared Lean 4 declarations and translate the question "
    "into a proposition. Do not assume the query or add facts to make it provable. Return JSON "
    "with premises (a string, one axiom NAME : TYPE per line) and query (a one-line term). "
    "Use only atomic declarations, application, parentheses, ordinary first-order logic, "
    "and binders named x,y,z,u,v,w. No imports, tactics or theorem declarations."
    " Return one JSON object and no commentary. Use meaningful fresh ASCII names derived from "
    "the problem for all individuals and predicates, including those appearing only in the question. "
    "Keep people's names and give every distinct English property a distinct readable predicate "
    "name. Do not replace them with opaque symbols. Declare the Entity type, then individuals "
    "and predicate signatures, then only the facts and rules stated by the context. Declarations "
    "alone do not assert facts. Use -> for implication and Not for negation. Preserve conjunction, "
    "disjunction and exclusivity. Do not invent extra facts or add placeholders."
    "\nSyntax demonstration ONLY. Context: Mira is calm. All calm people are patient. "
    "Question: Is Hugo patient? Correct translation:\n"
    + json.dumps(
        dict(
            premises="axiom Entity : Type\naxiom Mira : Entity\naxiom Hugo : Entity\n"
            "axiom Calm : Entity -> Prop\naxiom Patient : Entity -> Prop\n"
            "axiom hMira : Calm Mira\naxiom hAll : \u2200 (x : Entity), Calm x -> Patient x",
            query="Patient Hugo",
        ),
        ensure_ascii=False,
    )
    + "\nEvery fact and rule needs its own declaration name. Notice that Patient Hugo was NOT "
    "added as a premise. Translate the NEW problem below, not the demonstration:"
)


def obj(text):
    text = text.strip()
    blocks = re.findall(r"```(?:json)?[ \t]*\r?\n(.*?)```", text, flags=re.S)
    if len(blocks) == 1:
        text = blocks[0].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


def term(value, names):
    if not isinstance(value, str) or not value or len(value) > 2048 or not value.isprintable():
        raise ValueError("expected a bounded single-line Lean term")
    parts = LEX.findall(value)
    if "".join(parts) != value or any(
        re.fullmatch(IDENT, t) and t not in names | BUILTINS for t in parts
    ):
        raise ValueError("unknown name or unsupported Lean syntax: " + value[:160])


def check_ground(premises, query):
    if not isinstance(premises, str) or len(premises) > 24000:
        raise ValueError("invalid premise block")
    names = set()
    lines = []
    for raw in premises.splitlines():
        if not raw.strip():
            continue
        m = re.fullmatch(r"axiom (" + IDENT + r")\s*:\s*(.+)", raw.strip())
        if (
            not m
            or m[1] in names | BUILTINS
            or m[1] in {"by", "sorry", "admit", "axiom", "verilogicQuery", "verilogicCheckedProof"}
        ):
            raise ValueError(
                "expected 'axiom NAME : TYPE'; invalid or duplicate declaration: " + raw[:160]
            )
        term(m[2], names)
        names.add(m[1])
        lines.append(raw.strip())
    term(query, names)
    ctx = "\n".join(lines)
    code, message = lean_run(ensure_lean(), f"{ctx}\n\ndef verilogicQuery : Prop := ({query})\n")
    if code or "warning:" in message:
        raise ValueError(message[:2400])
    return ctx, query


def messages(ctx, query):
    return [
        {
            "role": "user",
            "content": INSTR + "\n\nShared Lean declarations:\n" + ctx + "\n\nQuery P: " + query,
        }
    ]


def normalize_false(problem, ask):
    reply = ask(
        "The original annotation is False. Return a JSON object with string field label: "
        "False if the context entails the negation, Unknown if neither side follows. "
        "Use only the stated context.\n" + problem
    )
    label = obj(reply).get("label")
    if label not in ("False", "Unknown"):
        raise ValueError("expected False or Unknown")
    return label


def prove(ctx, query, ask, retries):
    attempts = []
    for _ in range(retries + 1):
        reply = ask(
            "Decide which direction follows from the shared Lean declarations. "
            "Return JSON with string fields label and proof. For True prove the query; "
            "for False prove Not (query). Give a Lean proof starting with by, one tactic "
            "per line. Pass explicit individuals before facts when applying rules. "
            "You may use solve_by_elim [names]. Do not add axioms.\n"
            + json.dumps(dict(premises=ctx, query=query, attempts=attempts))
        )
        try:
            candidate = obj(reply)
            label, proof = candidate.get("label"), candidate.get("proof")
            if label not in ("True", "False") or not isinstance(proof, str):
                raise ValueError("expected a True or False label and a Lean proof")
            path = "positive" if label == "True" else "negative"
            status, feedback = diagnose(ctx, query, path, proof)
        except ValueError as exc:
            status, feedback = "ERROR", str(exc)
        attempts.append(dict(attempt=reply, status=status, feedback=feedback))
        if status == "SUCCESS":
            return label, proof, attempts
    return None, None, attempts


def formalize(row, ask, retries, normalize=False):
    problem = {k: row[k] for k in ("context", "question")}
    base = json.dumps(problem, ensure_ascii=False)
    history = []
    for _ in range(retries + 1):
        reply = ask(GUIDE + "\n" + base + "\nPrior translation attempts: " + json.dumps(history))
        try:
            candidate = obj(reply)
            premises = candidate.get("premises")
            if isinstance(premises, list) and all(isinstance(x, str) for x in premises):
                premises = "\n".join(premises)
            if isinstance(premises, str):
                # Normalize bare signatures before Lean elaboration.
                premises = "\n".join(
                    "axiom " + s.strip() if re.match(r"^" + IDENT + r"\s*:", s.strip()) else s
                    for s in premises.splitlines()
                )
            ctx, query = check_ground(premises, candidate.get("query"))
            break
        except ValueError as exc:
            history.append({"attempt": reply, "feedback": str(exc)})
    else:
        return {"retained": False, "stage": "formalization", "history": history}
    result = dict(premises=ctx, query=query, retained=True, history=history)
    if "gold" not in row:
        return result
    label = result["source_gold"] = row["gold"]
    if label not in LABELS:
        raise ValueError("expected a canonical three-way gold label")
    if (
        normalize
        and label == "False"
        and row.get("dataset", "").casefold() in ("logiqa", "multilogic")
    ):
        label = normalize_false(base, ask)
    result["gold"] = label
    if label == "Unknown":
        return result
    proved, proof, attempts = prove(ctx, query, ask, retries)
    result.update(proved_label=proved, retention_checks=attempts, retained=proved == label)
    if proved is None:
        result["stage"] = "proof_failed"
    elif proved != label:
        result["stage"] = "label_mismatch"
    else:
        result["proof"] = proof
    return result
