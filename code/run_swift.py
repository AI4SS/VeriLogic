"""Padded-batch PSAR adapter for ms-swift 4.1.0 native GRPO."""

import inspect
import json
import os
import textwrap

import torch


def route_groups(rows, k, rank, weights, local_weight):
    from task import advantages

    if k < 2 or len(rows) % k:
        raise ValueError("partial prompt group")
    targets = {}
    totals = dict(routed_tokens=0, accepted_proofs=0, valid_formats=0, rollouts=len(rows))
    for start in range(0, len(rows), k):
        group = rows[start : start + k]
        if len({(r[2], r[3]) for r in group}) != 1:
            raise ValueError("mixed prompt groups")
        example = json.loads(group[0][3])
        texts, offsets = zip(*[(r[4], r[5]) for r in group])
        a, stats = advantages(texts, offsets, example, weights=weights, local_weight=local_weight)
        g, _ = advantages(texts, offsets, example, weights=weights, global_only=True)
        totals["routed_tokens"] += int((a != g).sum())
        for key in ("accepted_proofs", "valid_formats"):
            totals[key] += stats[key]
        for j, (owner, index, _, _, _, off) in enumerate(group):
            if owner == rank:
                targets[index] = a[j, : len(off)]
    return targets, totals


def install():
    import trl.import_utils as ti

    probe = getattr(ti, "_is_package_available", None)
    if probe and isinstance(probe("torch"), tuple):
        ti._is_package_available = lambda name, return_version=False: (
            probe(name, return_version=True)
            if return_version
            else probe(name, return_version=True)[0]
        )
    from accelerate.utils import gather_object
    from swift.rewards import ORM, orms
    from swift.rlhf_trainers.grpo_trainer import GRPOTrainer as T
    from task import scores

    weights = tuple(float(x) for x in os.getenv("PSAR_WEIGHTS", ".4,.1,1,1,1").split(","))
    local_weight = float(os.getenv("PSAR_LOCAL_WEIGHT", ".5"))
    if len(weights) != 5 or not torch.isfinite(torch.tensor((*weights, local_weight))).all():
        raise ValueError("invalid PSAR coefficients")
    from train import decode_offsets

    class Global(ORM):
        def __call__(self, completions, solution, **kwargs):
            return [
                scores(t, json.loads(s), weights)[0]
                for t, s in zip(completions, solution, strict=True)
            ]

    orms["psar_global"] = Global
    original = T._compute_advantages

    def compute(self, inputs, rewards, batches):
        scalar = original(self, inputs, rewards, batches)
        if self.template.padding_free:
            raise ValueError("PSAR requires padded batches")
        K = self.num_generations if self.model.training else self.num_generations_eval
        flat = []
        targets = []
        for b in batches:
            mask = b["completion_mask"]
            tail = b["input_ids"][:, -mask.size(1) :]
            targets.append(torch.zeros_like(mask, dtype=torch.float))
            for i in range(len(mask)):
                ids = tail[i, mask[i]].tolist()
                text, offsets = decode_offsets(
                    self.processing_class, ids, {self.processing_class.eos_token_id}
                )
                flat.append((text, offsets, targets[-1][i], mask[i]))
        rank = self.accelerator.process_index
        local = [
            (rank, i, row["prompt_id"], row["solution"], text, off)
            for i, (row, (text, off, _, _)) in enumerate(zip(inputs, flat, strict=True))
        ]
        rows = gather_object(local)
        routed, stats = route_groups(rows, K, rank, weights, local_weight)
        for i, (_, _, slot, mask) in enumerate(flat):
            slot[mask] = routed[i].to(slot)
        self._psar_pending = targets
        if rank == 0:
            print("PSAR_NATIVE", json.dumps(stats), flush=True)
        return scalar

    T._compute_advantages = compute
    generate = T._generate_and_score_completions

    def wrap(self, inputs):
        # Rewards read the raw rows; model batches must not contain their metadata.
        self.template.remove_unused_columns = True
        self.engine.template.remove_unused_columns = True
        batches = generate(self, inputs)
        for b, a in zip(batches, self._psar_pending, strict=True):
            b["advantages"] = a
        del self._psar_pending
        return batches

    T._generate_and_score_completions = wrap
    # PSAR supplies [batch, tokens] instead of one scalar per completion.
    fn = T._compute_loss_and_metrics
    source = textwrap.dedent(inspect.getsource(fn))
    if source.count("advantages.unsqueeze(1)") != 7:
        raise RuntimeError("unrecognized swift loss; review its broadcast sites before running")
    scope = {}
    exec(
        compile(
            source.replace("advantages.unsqueeze(1)", "advantages"), "<psar-swift-loss>", "exec"
        ),
        fn.__globals__,
        scope,
    )
    T._compute_loss_and_metrics = scope[fn.__name__]


if __name__ == "__main__":
    install()
    from swift.pipelines import rlhf_main

    rlhf_main()
