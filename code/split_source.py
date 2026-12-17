"""Honor official train/test splits or partition by source context before grounding."""

import argparse
import hashlib
import json
from pathlib import Path


def partition(rows, fraction, seed):
    seen = {}
    for row in rows:
        dataset = row.get("dataset", "")
        context = row["context"]
        text = (
            " ".join(context.split())
            if isinstance(context, str)
            else json.dumps(context, sort_keys=True)
        )
        # A source context must not cross partitions even if question IDs differ.
        key = json.dumps([dataset, text], ensure_ascii=False)
        origin = row.get("context_id")
        keys = [key] + ([json.dumps([dataset, "id", origin])] if origin is not None else [])
        split = row.get("split")
        if split is None:
            digest = hashlib.sha256((seed + keys[-1]).encode()).digest()[:8]
            split = "test" if int.from_bytes(digest, "big") / 2**64 < fraction else "train"
        if split not in ("train", "test", "validation"):
            raise ValueError("use canonical official split names: train, validation, test")
        if any(k in seen and seen[k] != split for k in keys):
            raise ValueError(
                "a source context crosses splits; resolve the source records before training"
            )
        seen.update((k, split) for k in keys)
        yield split, row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", default="42")
    a = ap.parse_args()
    if not 0 < a.test_fraction < 1:
        ap.error("test fraction must be between zero and one")
    # Validate the full partition before publishing output files.
    with a.input.open(encoding="utf8") as inp:
        for _ in partition(map(json.loads, inp), a.test_fraction, a.seed):
            pass
        inp.seek(0)
        a.out_dir.mkdir(parents=True, exist_ok=False)
        from contextlib import ExitStack

        with ExitStack() as stack:
            out = {
                s: stack.enter_context((a.out_dir / (s + ".jsonl")).open("x", encoding="utf8"))
                for s in ("train", "validation", "test")
            }
            for split, row in partition(map(json.loads, inp), a.test_fraction, a.seed):
                print(json.dumps(dict(row, split=split), ensure_ascii=False), file=out[split])


if __name__ == "__main__":
    main()
