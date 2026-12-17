"""Check a restricted proof language against the trusted dataset goal in Lean 4."""

import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from textwrap import dedent


@lru_cache(maxsize=8)
def _lean4(binary):
    exe = shutil.which(binary)
    if not exe or not subprocess.check_output([exe, "--version"], text=True, timeout=12).startswith(
        "Lean (version 4."
    ):
        raise RuntimeError("Lean 4 is required. Put lean on PATH or set LEAN_BIN.")
    return str(Path(exe).absolute())


def ensure_lean():
    return _lean4(os.getenv("LEAN_BIN", "lean"))


def lean_run(binary, program):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "Check.lean")
        path.write_text(program, encoding="utf-8")
        try:
            p = subprocess.run(
                [binary, "-T", "44", str(path)], cwd=tmp, capture_output=True, timeout=12
            )
        except subprocess.TimeoutExpired:
            return 1, "Lean timed out"
    return p.returncode, (p.stdout + p.stderr).decode("utf8", "replace").replace(
        str(path), "Check.lean"
    )


@lru_cache(maxsize=4096)
def _check(binary, premises, goal, body, claimed=None):
    name = "verilogicCheckedProof"
    # Check definitional equality in Lean, then check the body against the trusted goal.
    equality = f"example : ({claimed}) = ({goal}) := rfl\n" if claimed is not None else ""
    program = (
        f"{premises}\n\n{equality}theorem {name} : {goal} := by\n{body}\n#print axioms {name}\n"
    )
    code, msg = lean_run(binary, program)
    if code:
        status = "PROGRESS" if "unsolved goals" in msg and "⊢" in msg else "ERROR"
        return status, msg[:4096]
    deps = re.search(r"depends on axioms:\s*\[([^\]]*)\]", msg)
    allowed = set(re.findall(r"(?m)^\s*axiom\s+(\w+)\s*:", premises))
    allowed.update(("propext", "Classical.choice", "Quot.sound"))
    if deps:
        if set(x.strip() for x in deps[1].split(",") if x.strip()) - allowed:
            return "ERROR", "proof depends on an undeclared axiom"
    elif "does not depend on any axioms" not in msg:
        return "ERROR", "missing axiom audit"
    return "SUCCESS", msg.strip()[:4096]


def diagnose(premises, query, path, proof):
    if path not in ("positive", "negative"):
        raise ValueError("Unknown has no proof obligation")
    goal = query if path == "positive" else f"Not ({query})"
    text = proof.strip()
    if len(text) > 2048:
        return "ERROR", "proof exceeds length limit"
    claimed = None
    if text.startswith("theorem "):
        header = re.match(r"theorem [A-Za-z][A-Za-z0-9_]*\s*:\s*([^\r\n]+?)\s*:=\s*(?=by\b)", text)
        if not header:
            return "ERROR", "expected a single theorem signature"
        if header[1] != goal:
            from grounding import term

            names = set(re.findall(r"(?m)^\s*axiom\s+(\w+)\s*:", premises))
            try:
                term(header[1], names)
            except ValueError as exc:
                return "ERROR", str(exc)
            claimed = header[1]
        text = text[header.end() :]
    if not re.match(r"by\s", text):
        return "ERROR", "expected a Lean tactic proof starting with by"
    raw = text[2:]
    body = dedent(raw).strip("\n") if raw.startswith("\n") else raw.lstrip()
    lines = [s.strip() for s in body.splitlines() if s.strip()]
    # Restrict generated tactics to declared names and supported constructors.
    declared = re.findall(r"(?m)^\s*(?:axiom|variable)\s+([A-Za-z][A-Za-z0-9_]*)\s*:", premises)
    name = "(?:h[A-Za-z0-9_]*" + "".join("|" + re.escape(s) for s in declared) + ")"
    lemma = rf"(?:{name}|Or\.inl|Or\.inr|And\.intro)"
    search = rf"solve_by_elim(?: \[{lemma}(?:, ?{lemma})*\])?"
    atom = rf"(?:{name}|False\.elim|And\.(?:intro|left|right)|Or\.(?:inl|inr)|Not|False|True)"

    def is_term(s):
        pieces = re.findall(r"[A-Za-z][\w.]*|[ (),\u27e8\u27e9\u00ac\u2227\u2228\u2192]", s)
        return (
            bool(s)
            and "".join(pieces) == s
            and all(not t[0].isalpha() or re.fullmatch(atom, t) for t in pieces)
        )

    pattern = (
        rf"(?:assumption|rfl|trivial|constructor|{search}|simp_all|(?:apply|intro) {name}"
        rf"|cases {name} with|\| (?:inl|inr) {name} =>)"
    )

    def safe_line(s):
        if re.fullmatch(pattern, s):
            return True
        if s.startswith(("exact ", "apply ")):
            return is_term(s[6:])
        have = re.fullmatch(r"have (h\w*)\s*:\s*(.+?)\s*:=\s*(.*)", s)
        if have:
            return is_term(have[2]) and (have[3] in ("", "by") or is_term(have[3]))
        return False

    # Join indented term continuations before validating individual tactics.
    logical = []
    for s in body.splitlines():
        if not s.strip():
            continue
        indent = len(s) - len(s.lstrip())
        if (
            logical
            and indent > logical[-1][0]
            and is_term(s.strip())
            and logical[-1][1].startswith(("have ", "exact "))
            and not logical[-1][1].endswith(":= by")
        ):
            logical[-1][1] += " " + s.strip()
        else:
            logical.append([indent, s.strip()])
    if not 0 < len(lines) <= 32 or not all(safe_line(s) for _, s in logical):
        return "ERROR", "empty proof or tactic outside the supported fragment"
    return _check(
        ensure_lean(), premises, goal, "\n".join("  " + s for s in body.splitlines()), claimed
    )


def verify(premises, query, path, proof):
    return diagnose(premises, query, path, proof)[0] == "SUCCESS"
