"""Report dataset retention, label changes and human review results."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def counts(rows):
    groups = defaultdict(Counter)
    for row in rows:
        stats = groups[row["dataset"], row["split"]]
        stats["candidates"] += 1
        if not row["retained"]:
            continue
        stats["retained"] += 1
        stats[row["gold"]] += 1
        if row["source_gold"] == "False":
            stats["original_false"] += 1
            stats["false_to_unknown"] += row["gold"] == "Unknown"

    for (dataset, split), stats in sorted(groups.items()):
        original = stats["original_false"]
        changed = stats["false_to_unknown"]
        yield dict(
            dataset=dataset,
            split=split,
            candidates=stats["candidates"],
            retained=stats["retained"],
            labels={label: stats[label] for label in ("True", "False", "Unknown")},
            original_false=original,
            false_to_unknown=changed,
            reassigned_pct=round(100 * changed / original, 2) if original else None,
        )


def sample(rows, count=30, seed=42):
    groups = defaultdict(list)
    for row in rows:
        if "premises" in row and "query" in row:
            groups[row["dataset"]].append(row)
    rng = random.Random(seed)
    for dataset in sorted(groups):
        for row in rng.sample(groups[dataset], count):
            review = {
                k: row[k] for k in ("dataset", "id", "context", "question", "premises", "query")
            }
            review["split"] = row.get("split")
            review["proof_accepted"] = row.get("proved_label") in ("True", "False")
            review["faithful"] = None
            yield review


def summarize(rows):
    total = faithful = accepted = both = 0
    for row in rows:
        if not isinstance(row["faithful"], bool) or not isinstance(row["proof_accepted"], bool):
            raise ValueError("complete every review with a boolean judgment")
        total += 1
        faithful += row["faithful"]
        accepted += row["proof_accepted"]
        both += row["faithful"] and row["proof_accepted"]
    return dict(
        audited=total,
        faithful=faithful,
        accepted=accepted,
        faithful_accepted=both,
        unfaithful_without_proof=total - faithful - accepted + both,
    )


def records(files):
    for path in files:
        with path.open(encoding="utf8") as src:
            yield from map(json.loads, src)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sample-out", type=Path)
    mode.add_argument("--counts", action="store_true")
    ap.add_argument("--per-dataset", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rows = records(args.inputs)
    if args.counts:
        for group in counts(rows):
            print(json.dumps(group))
    elif args.sample_out:
        selected = list(sample(rows, args.per_dataset, args.seed))
        if not selected:
            ap.error("no formalizations to review")
        with args.sample_out.open("x", encoding="utf8") as out:
            for row in selected:
                print(json.dumps(row, ensure_ascii=False), file=out)
    else:
        print(json.dumps(summarize(rows)))
