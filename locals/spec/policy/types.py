"""Regular value types, dimensionless step units, and closed-form StepCosts invariants.

Pure core module: zero I/O, zero ambient clock reads, zero environment variable reads.
All step costs are dimensionless ratios ``dt / t_target_step1`` (invariant under ``lambda * ms``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class DraftMode(Enum):
    LIVE = "live"
    DRY_RUN = "dry_run"
    REPLAY = "replay"


class SpecPhase(Enum):
    IDLE = "idle"
    ACTIVE = "active"
    BURST_UNROLL = "burst_unroll"
    PAUSED = "paused"


@dataclass(frozen=True)
class VocabSubsetSpec:
    """Disjoint leading ``[0, lead_end)`` + trailing ``[trail_start, vocab_size)`` draft vocabulary."""

    lead_end: int
    trail_start: int
    vocab_size: int
    history_window: int = 64

    def __post_init__(self) -> None:
        if not (0 < self.lead_end <= self.trail_start < self.vocab_size):
            raise ValueError(
                f"invalid subset bounds: [0, {self.lead_end}) U [{self.trail_start}, {self.vocab_size})"
            )
        if self.history_window <= 0:
            raise ValueError(f"history_window must be positive, got {self.history_window}")

    def contains(self, token_id: int) -> bool:
        return (0 <= token_id < self.lead_end) or (self.trail_start <= token_id < self.vocab_size)

    def outside(self, token_id: int) -> bool:
        return self.lead_end <= token_id < self.trail_start


@dataclass(frozen=True)
class StepCosts:
    """Dimensionless speculative decoding cost model (units: 1 full 1-token target step).

    Ledger identity for a round that executed ``steps_run >= 1`` draft steps, sent ``verified >= 0``
    draft tokens to the target verify pass, and had ``kept in [0, verified]`` accepted:

        gain(steps_run, verified, kept) =
            kept
            - (draft_step_0 + max(0, steps_run - 1) * draft_step_more)
            - (verify_overhead + verified * verify_row if verified > 0 else 0.0)

    Because ``draft_step_0`` is already sunk once Step 0 executes, the marginal expected gain of
    verifying ``tok_0`` (``verified = 1``) versus abstaining (``verified = 0``) is:

        E[gain(1, 1, K)] - gain(1, 0, 0) = p_0 - (verify_overhead + verify_row)

    Therefore the sunk-cost Step-0 verification break-even is derived in closed form as
    ``verify_p0 = max(verify_p0_floor, verify_overhead + verify_row)``, guaranteeing that every
    verified Step-0 proposal above ``verify_p0`` has strictly positive marginal expected ledger gain.
    """

    draft_step_0: float
    draft_step_more: float
    verify_row: float
    verify_overhead: float
    min_p_more: float
    min_cum: float
    verify_p0_floor: float = 0.0

    def __post_init__(self) -> None:
        for name, val in (
            ("draft_step_0", self.draft_step_0),
            ("draft_step_more", self.draft_step_more),
            ("verify_row", self.verify_row),
            ("verify_overhead", self.verify_overhead),
            ("min_p_more", self.min_p_more),
            ("min_cum", self.min_cum),
            ("verify_p0_floor", self.verify_p0_floor),
        ):
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if self.min_p_more > 1.0 or self.min_cum > 1.0 or self.verify_p0_floor > 1.0:
            raise ValueError("probability thresholds must be <= 1.0")
        if self.verify_p0 > 1.0:
            raise ValueError(f"verify_p0 ({self.verify_p0}) exceeds 1.0; verification can never pay")

    @classmethod
    def from_latencies_ms(
        cls,
        *,
        target_step1_ms: float,
        draft_step0_ms: float,
        draft_step_more_ms: float,
        verify_row_ms: float,
        verify_overhead_ms: float,
        min_p_more: float,
        min_cum: float,
        verify_p0_floor: float = 0.0,
    ) -> "StepCosts":
        if not (math.isfinite(target_step1_ms) and target_step1_ms > 0.0):
            raise ValueError(f"target_step1_ms must be finite and > 0, got {target_step1_ms!r}")
        inv = 1.0 / target_step1_ms
        return cls(
            draft_step_0=draft_step0_ms * inv,
            draft_step_more=draft_step_more_ms * inv,
            verify_row=verify_row_ms * inv,
            verify_overhead=verify_overhead_ms * inv,
            min_p_more=min_p_more,
            min_cum=min_cum,
            verify_p0_floor=verify_p0_floor,
        )

    @property
    def marginal_break_even_p0(self) -> float:
        return self.verify_overhead + self.verify_row

    @property
    def verify_p0(self) -> float:
        return max(self.verify_p0_floor, self.marginal_break_even_p0)

    def round_gain(self, *, steps_run: int, verified: int, kept: int) -> float:
        if steps_run < 0 or verified < 0 or kept < 0 or kept > verified:
            raise ValueError(f"invalid ledger counts: steps_run={steps_run}, verified={verified}, kept={kept}")
        draft_cost = (self.draft_step_0 + max(0, steps_run - 1) * self.draft_step_more) if steps_run > 0 else 0.0
        verify_cost = (self.verify_overhead + verified * self.verify_row) if verified > 0 else 0.0
        return float(kept) - draft_cost - verify_cost

    def expected_step0_verify_delta(self, p0: float) -> float:
        if not (math.isfinite(p0) and 0.0 <= p0 <= 1.0):
            return -math.inf
        return p0 - self.marginal_break_even_p0

    def filter_proposals(
        self,
        tokens: Tuple[int, ...],
        probs: Tuple[float, ...],
        *,
        probs_are_cumulative: bool,
    ) -> Tuple[int, ...]:
        """Accept proposals satisfying sunk-cost Step-0 and forward cumulative stopping laws."""
        if len(tokens) != len(probs):
            raise ValueError(f"tokens and probs must have equal length, got {len(tokens)} != {len(probs)}")
        kept = []
        cum = 1.0
        p0_gate = self.verify_p0
        for i, (tok, p) in enumerate(zip(tokens, probs)):
            if not (math.isfinite(p) and 0.0 < p <= 1.0):
                break
            if probs_are_cumulative:
                if p > cum:
                    break
                cum = p
            else:
                cum = cum * p
            if not math.isfinite(cum):
                break
            if i == 0:
                if not (p > p0_gate):
                    break
            else:
                if not (cum > self.min_cum):
                    break
            kept.append(tok)
        return tuple(kept)


@dataclass(frozen=True)
class DraftPlan:
    try_model: bool
    prefer_model: bool
    use_subset: bool
    unroll: bool


@dataclass(frozen=True)
class SpecState:
    phase: SpecPhase = SpecPhase.IDLE
    mode: DraftMode = DraftMode.LIVE
    outside_cooldown: int = 0
    out_cursor: int = 0
    pause_until: int = 0
    pause_span: int = 32
    round_seq: int = 0
    burst_streak: int = 0
    md_gains: Tuple[float, ...] = ()
    src_model_gains: Tuple[float, ...] = ()
    src_lookup_gains: Tuple[float, ...] = ()
    tries: int = 0
    abstained: int = 0
    pauses: int = 0


@dataclass(frozen=True)
class PromptSeeded:
    tail_tokens: Tuple[int, ...]


@dataclass(frozen=True)
class RoundRequested:
    out_tokens: Tuple[int, ...]
    anchor: int
    remaining_budget: int
    has_model_drafter: bool


@dataclass(frozen=True)
class ModelRecord:
    out_len: int
    steps_run: int
    verified: int
    kept: int
    p0: float


@dataclass(frozen=True)
class LookupRecord:
    verified: int
    kept: int


@dataclass(frozen=True)
class ResetSpec:
    mode: DraftMode = DraftMode.LIVE


SpecEvent = PromptSeeded | RoundRequested | ModelRecord | LookupRecord | ResetSpec


@dataclass(frozen=True)
class SpecEffect:
    plan: Optional[DraftPlan] = None
    recorded_gain: Optional[float] = None


@dataclass(frozen=True)
class SpecIntrospection:
    phase: SpecPhase
    mode: DraftMode
    transitions: int
    last_event: str
    outside_cooldown: int
    pause_until: int
    tries: int
    abstained: int
    pauses: int
