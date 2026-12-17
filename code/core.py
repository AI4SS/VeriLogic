"""Normalize and route token advantages for K completions of one prompt."""

import json

import torch


def norm(values, correction=0, eps=1e-6):
    x = torch.as_tensor(values, dtype=torch.float32).detach()
    if x.shape[0] < 2 or not torch.isfinite(x).all():
        raise ValueError("expected at least two finite rewards per prompt")
    scale = x.std(dim=0, correction=correction)
    return torch.where(x.amax(0) == x.amin(0), 0.0, (x - x.mean(0)) / (scale + eps))


def unique_block(text, name):
    opening, closing = f"<{name}>", f"</{name}>"
    if text.count(opening) != 1 or text.count(closing) != 1:
        return None
    start, end = text.index(opening) + len(opening), text.index(closing)
    return (start, end) if start <= end else None


def answer(text):
    def unique_fields(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON field")
        return obj

    span = unique_block(text, "answer")
    if span:
        try:
            obj = json.loads(text[slice(*span)], object_pairs_hook=unique_fields)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return {}


def route(global_a, increments, span_rows, offsets):
    """Return K x T, with zero padding. Boundary-straddling tokens stay global."""
    k = len(offsets)
    if not k or not (len(span_rows) == len(global_a) == len(increments) == k):
        raise ValueError("inconsistent group dimensions")
    out = global_a.new_zeros(k, max(map(len, offsets)))
    for i, (spans, row) in enumerate(zip(span_rows, offsets)):
        out[i, : len(row)] = global_a[i]
        if len(spans) != len(increments[i]):
            raise ValueError("inconsistent region count")
        for j, (a, b) in enumerate(row):
            hits = [r for r, s in enumerate(spans) if s and s[0] <= a < b <= s[1]]
            if len(hits) > 1:
                raise ValueError("overlapping semantic regions")
            if hits:
                out[i, j] += increments[i, hits[0]]
    return out.detach()


def policy_loss(logp, old, ref, advantage, mask, clip=0.2, beta=0.04):
    """Per-completion mean then group mean; only valid completion tokens count."""
    if not (logp.shape == old.shape == ref.shape == advantage.shape == mask.shape):
        raise ValueError("log probabilities, masks and advantages must align")
    if not mask.bool().any(1).all():
        raise ValueError("empty completion")
    valid = mask.bool()
    delta = (logp - old.detach()).masked_fill(~valid, 0.0)
    dref = (ref.detach() - logp).masked_fill(~valid, 0.0)
    ratio = delta.exp()
    a = advantage.detach()
    pg = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    loss = -pg + beta * (dref.expm1() - dref)
    return (loss.masked_fill(~valid, 0.0).sum(1) / valid.sum(1)).mean()
