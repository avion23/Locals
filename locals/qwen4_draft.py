"""Qwen4-35B-A3B writing with its own drafting head (locals/models/qwen4_moe.py's ``Draft``). Qwen4 only.

A round: the head drafts up to ``drafts`` tokens after the one the model just chose (``Draft.draft``), the model reads
that token and the drafts in one pass (which also keeps the head's caches: ``Draft.absorb``), and the drafts that are
the tokens the model itself chooses are kept, with the model's own token after them; the rest of the pass is taken
back (``TextModel.rewind``). The tokens are the model's own greedy ones: a draft only saves the model a pass of its
own. The engine does the same for a request running alone (hybrid_batch.py's ``_solo``); this is the loop by itself.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import mlx.core as mx


@dataclass
class Written:
    tokens: List[int]
    rounds: int = 0
    drafted: int = 0
    kept: int = 0
    prompt_s: float = 0.0
    write_s: float = 0.0
    kept_by_round: List[int] = field(default_factory=list)


def write(text_model, draft, prompt: Sequence[int], max_tokens: int = 256, drafts: int = 3, stop: Sequence[int] = (),
          chunk: int = 1024, floor: float = 0.0) -> Written:
    """The model's greedy continuation of ``prompt`` (token ids), up to ``max_tokens`` or a token of ``stop``.
    ``draft``: the model's drafting head (made the model's here if it is not yet: ``Draft.bind``).

    ``floor``: a round stops drafting at the draft the head gives that probability or less, and that draft is not
    read: a draft the model will not keep costs the head a pass and the model a row. 0: always ``drafts``."""
    body, head = text_model.model, text_model.lm_head
    if getattr(body, "draft", None) is not draft:
        draft.bind(text_model)
    cache = text_model.make_cache()
    tail = cache[len(cache) - draft.cache_entries:]
    t0 = time.perf_counter()
    for lo in range(0, len(prompt), chunk):
        hidden = body(mx.array([prompt[lo: lo + chunk]]), cache)[:, -1:]
        mx.eval(hidden, [c.state for c in cache])
        if mx.get_cache_memory() > (4 << 30):
            mx.clear_cache()  # prefill chunks allocate unique T-sized buffers MLX's pool never reuses
    if len(prompt) > chunk:
        mx.clear_cache()
    from .spec.policy import ModelRecord, PromptSeeded, RoundRequested, SpecFsm, StepCosts

    token = int(mx.argmax(head(hidden), axis=-1).item())
    base_costs = getattr(text_model, "_step_costs", None) or StepCosts(0.10, 0.10, 0.131, 0.069, 0.48, 0.24)
    fsm = SpecFsm(base_costs, getattr(draft, "_subset_spec", None))
    if prompt:
        fsm.dispatch(PromptSeeded(tuple(prompt[-64:])))
    out = Written([token], prompt_s=time.perf_counter() - t0)
    stop = set(stop)
    text_model.want_states(cache, True)
    was, draft.min_p = draft.min_p, floor
    t0 = time.perf_counter()
    try:
        while len(out.tokens) < max_tokens and token not in stop:
            n = max(0, min(drafts, max_tokens - len(out.tokens) - 1, 15))
            plan = fsm.dispatch(
                RoundRequested(tuple(out.tokens), token, max_tokens - len(out.tokens), True)
            ).plan
            ids = []
            steps_run, p0 = 0, 0.0
            try_model = True if plan is None else plan.try_model
            if n and try_model:
                use_sub = True if plan is None else plan.use_subset
                unr = (floor <= 0.0) or (plan is not None and plan.unroll)
                toks, probs = draft.draft(
                    token, tail, n, min_p1=floor, min_cum=floor, return_lists=True, unroll=unr, use_subset=use_sub
                )
                steps_run = len(toks)
                p0 = probs[0] if probs else 0.0
                ids = [t for t, p in zip(toks, probs) if p > floor or floor <= 0.0]
                n = len(ids)
            else:
                n = 0
            hidden = body(mx.array([[token] + ids]), cache)
            own = [int(x) for x in mx.argmax(head(hidden), axis=-1)[0].tolist()]
            a = 0
            while a < n and ids[a] == own[a] and ids[a] not in stop:
                a += 1
            text_model.rewind(cache, n - a)
            after = (ids[:a] + [own[a]])[: max_tokens - len(out.tokens)]
            token = after[-1]
            out.tokens += after
            if steps_run:
                fsm.dispatch(ModelRecord(len(out.tokens), steps_run, n, a, p0))
            out.rounds, out.drafted, out.kept = out.rounds + 1, out.drafted + n, out.kept + a
            out.kept_by_round.append(a)
    finally:
        draft.min_p = was
    mx.eval([c.state for c in cache])
    out.write_s = time.perf_counter() - t0
    return out
