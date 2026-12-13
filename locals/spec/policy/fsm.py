"""Deterministic, exhaustive speculative-decoding policy FSM.

Pure function ``step(state, event, costs, subset) -> (SpecState, SpecEffect)``:
  - Reads zero clocks, zero RNGs, zero environment variables, and performs zero I/O.
  - Every ``(SpecPhase, SpecEvent)`` transition is matched explicitly with no wildcard catch-all.
  - Publishes a lock-free immutable ``SpecIntrospection`` snapshot on every transition.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional, Tuple

from ..barrier import SnapshotCell
from .types import (
    DraftMode,
    DraftPlan,
    LookupRecord,
    ModelRecord,
    PromptSeeded,
    ResetSpec,
    RoundRequested,
    SpecEffect,
    SpecEvent,
    SpecIntrospection,
    SpecPhase,
    SpecState,
    StepCosts,
    VocabSubsetSpec,
)


def _advance_cooldown(cooldown: int, tokens: Tuple[int, ...], subset: Optional[VocabSubsetSpec]) -> int:
    if subset is None:
        return 0
    c = cooldown
    win = subset.history_window
    for t_id in tokens:
        c = win if subset.outside(t_id) else (c - 1 if c > 0 else 0)
    return c


def _mean_gain(vals: Tuple[float, ...]) -> float:
    return (sum(vals) / len(vals)) if len(vals) >= 2 else 1.0


def _on_prompt(
    state: SpecState,
    ev: PromptSeeded,
    subset: Optional[VocabSubsetSpec],
    *,
    next_phase: SpecPhase,
) -> Tuple[SpecState, SpecEffect]:
    win = subset.history_window if subset is not None else 64
    tail = ev.tail_tokens[-win:] if len(ev.tail_tokens) > win else ev.tail_tokens
    cd = _advance_cooldown(0, tail, subset)
    return replace(state, phase=next_phase, outside_cooldown=cd, out_cursor=0), SpecEffect()


def _advance_round_cursor(
    state: SpecState,
    ev: RoundRequested,
    subset: Optional[VocabSubsetSpec],
) -> Tuple[int, int]:
    n_out = len(ev.out_tokens)
    prior_end = max(0, n_out - 1)
    if prior_end < state.out_cursor:
        win = subset.history_window if subset is not None else 64
        cd = _advance_cooldown(0, ev.out_tokens[max(0, prior_end - win) : prior_end], subset)
    elif prior_end > state.out_cursor:
        cd = _advance_cooldown(state.outside_cooldown, ev.out_tokens[state.out_cursor : prior_end], subset)
    else:
        cd = state.outside_cooldown
    if n_out > state.out_cursor:
        cd = _advance_cooldown(cd, (ev.anchor,), subset)
    return cd, max(state.out_cursor, n_out)


def _on_round(
    state: SpecState,
    ev: RoundRequested,
    subset: Optional[VocabSubsetSpec],
    *,
    phase: SpecPhase,
) -> Tuple[SpecState, SpecEffect]:
    cd, cursor = _advance_round_cursor(state, ev, subset)
    n_out = len(ev.out_tokens)
    can_try = (
        ev.has_model_drafter
        and n_out > 0
        and ev.remaining_budget >= 3
        and phase in (SpecPhase.ACTIVE, SpecPhase.BURST_UNROLL)
    )
    seq = state.round_seq + 1
    if not can_try:
        plan = DraftPlan(try_model=False, prefer_model=False, use_subset=False, unroll=False)
        return replace(state, phase=phase, outside_cooldown=cd, out_cursor=cursor, round_seq=seq), SpecEffect(plan=plan)

    m_gain = _mean_gain(state.src_model_gains)
    l_gain = _mean_gain(state.src_lookup_gains)
    prefer_model = (m_gain >= l_gain) != (seq % 16 == 0)
    use_subset = subset is not None and cd == 0
    unroll = phase == SpecPhase.BURST_UNROLL
    plan = DraftPlan(try_model=True, prefer_model=prefer_model, use_subset=use_subset, unroll=unroll)
    return replace(state, phase=phase, outside_cooldown=cd, out_cursor=cursor, round_seq=seq), SpecEffect(plan=plan)


def _on_round_paused(
    state: SpecState,
    ev: RoundRequested,
    subset: Optional[VocabSubsetSpec],
) -> Tuple[SpecState, SpecEffect]:
    if len(ev.out_tokens) >= state.pause_until:
        return _on_round(state, ev, subset, phase=SpecPhase.ACTIVE)
    return _on_round(state, ev, subset, phase=SpecPhase.PAUSED)


def _on_model_record(
    state: SpecState,
    ev: ModelRecord,
    costs: StepCosts,
) -> Tuple[SpecState, SpecEffect]:
    gain = costs.round_gain(steps_run=max(1, ev.steps_run), verified=ev.verified, kept=ev.kept)
    md_gains = (*state.md_gains[-7:], gain)
    src_m = (*state.src_model_gains[-5:], gain)
    losing = len(md_gains) >= 4 and sum(md_gains) < 0.0
    tries = state.tries + 1
    abstained = state.abstained + (1 if ev.verified == 0 else 0)
    pauses = state.pauses + (1 if losing else 0)

    if losing:
        pause = state.pause_span
        return (
            replace(
                state,
                phase=SpecPhase.PAUSED,
                pause_until=ev.out_len + pause,
                pause_span=min(256, 2 * pause),
                burst_streak=0,
                md_gains=(),
                src_model_gains=src_m,
                tries=tries,
                abstained=abstained,
                pauses=pauses,
            ),
            SpecEffect(recorded_gain=gain),
        )

    pause_span = 32 if sum(md_gains) > 0.0 else state.pause_span
    high_conf = math.isfinite(ev.p0) and ev.p0 > costs.min_p_more and ev.kept >= 1
    streak = (state.burst_streak + 1) if high_conf else 0
    # Break-even q > c1 / (c1 + d_sync) ~= 93% requires 4 consecutive high-confidence rounds.
    next_phase = SpecPhase.BURST_UNROLL if streak >= 4 else SpecPhase.ACTIVE
    return (
        replace(
            state,
            phase=next_phase,
            pause_span=pause_span,
            burst_streak=streak,
            md_gains=md_gains,
            src_model_gains=src_m,
            tries=tries,
            abstained=abstained,
            pauses=pauses,
        ),
        SpecEffect(recorded_gain=gain),
    )


def _on_lookup_record(
    state: SpecState,
    ev: LookupRecord,
    costs: StepCosts,
) -> Tuple[SpecState, SpecEffect]:
    gain = costs.round_gain(steps_run=0, verified=ev.verified, kept=ev.kept)
    src_l = (*state.src_lookup_gains[-5:], gain)
    return replace(state, src_lookup_gains=src_l), SpecEffect(recorded_gain=gain)


def step(
    state: SpecState,
    event: SpecEvent,
    costs: StepCosts,
    subset: Optional[VocabSubsetSpec] = None,
) -> Tuple[SpecState, SpecEffect]:
    """Exhaustive deterministic transition table over ``(SpecPhase, SpecEvent)``."""
    match (state.phase, event):
        case (SpecPhase.IDLE | SpecPhase.ACTIVE | SpecPhase.BURST_UNROLL | SpecPhase.PAUSED, ResetSpec(mode=m)):
            return SpecState(phase=SpecPhase.IDLE, mode=m), SpecEffect()

        case (SpecPhase.IDLE, PromptSeeded() as ev):
            return _on_prompt(state, ev, subset, next_phase=SpecPhase.ACTIVE)
        case (SpecPhase.ACTIVE | SpecPhase.BURST_UNROLL | SpecPhase.PAUSED, PromptSeeded() as ev):
            return _on_prompt(state, ev, subset, next_phase=state.phase)

        case (SpecPhase.IDLE, RoundRequested() as ev):
            return _on_round(state, ev, subset, phase=SpecPhase.ACTIVE)
        case (SpecPhase.ACTIVE | SpecPhase.BURST_UNROLL, RoundRequested() as ev):
            return _on_round(state, ev, subset, phase=state.phase)
        case (SpecPhase.PAUSED, RoundRequested() as ev):
            return _on_round_paused(state, ev, subset)

        case (SpecPhase.IDLE | SpecPhase.PAUSED, ModelRecord()):
            return state, SpecEffect()
        case (SpecPhase.ACTIVE | SpecPhase.BURST_UNROLL, ModelRecord() as ev):
            return _on_model_record(state, ev, costs)

        case (SpecPhase.IDLE, LookupRecord()):
            return state, SpecEffect()
        case (SpecPhase.ACTIVE | SpecPhase.BURST_UNROLL | SpecPhase.PAUSED, LookupRecord() as ev):
            return _on_lookup_record(state, ev, costs)
    raise AssertionError(f"unreachable (phase={state.phase!r}, event={event!r})")


class SpecFsm:
    """Single-owner FSM wrapper publishing lock-free ``SpecIntrospection`` snapshots on every event."""

    __slots__ = ("_costs", "_subset", "_state", "_transitions", "_snapshot")

    def __init__(
        self,
        costs: StepCosts,
        subset: Optional[VocabSubsetSpec] = None,
        mode: DraftMode = DraftMode.LIVE,
    ) -> None:
        self._costs = costs
        self._subset = subset
        self._state = SpecState(phase=SpecPhase.IDLE, mode=mode)
        self._transitions = 0
        self._snapshot = SnapshotCell(self._make_introspection("init"))

    def _make_introspection(self, reason: str) -> SpecIntrospection:
        s = self._state
        return SpecIntrospection(
            phase=s.phase,
            mode=s.mode,
            transitions=self._transitions,
            last_event=reason,
            outside_cooldown=s.outside_cooldown,
            pause_until=s.pause_until,
            tries=s.tries,
            abstained=s.abstained,
            pauses=s.pauses,
        )

    @property
    def state(self) -> SpecState:
        return self._state

    @property
    def costs(self) -> StepCosts:
        return self._costs

    @property
    def subset(self) -> Optional[VocabSubsetSpec]:
        return self._subset

    def introspect(self) -> SpecIntrospection:
        return self._snapshot.load()

    def dispatch(self, event: SpecEvent) -> SpecEffect:
        nxt, eff = step(self._state, event, self._costs, self._subset)
        self._state = nxt
        self._transitions += 1
        self._snapshot.publish(self._make_introspection(type(event).__name__))
        return eff
