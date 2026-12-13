"""Wait-free single-writer snapshot and SPSC latest-value cells.

Pure core module:
  - ``SnapshotCell``: single-writer multi-reader latest-state cell, republishing only on change.
  - ``LatestCell``: wait-free single-producer single-consumer latest-value mailbox where the producer
    atomically swaps ``_pub = (seq, value)`` and the consumer exclusively advances ``_cons_seq`` and ``_taken``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, Optional, Tuple, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class LatestIntrospection:
    published: int
    taken: int
    pending: int
    overwritten: int


class LatestCell(Generic[T]):
    """Wait-free SPSC latest-value cell: newest publish wins with bounded staleness 1 and zero shared writes."""

    __slots__ = ("_pub", "_pad0", "_cons_seq", "_taken")

    def __init__(self) -> None:
        self._pub: Optional[Tuple[int, T]] = None
        self._pad0 = (0, 0, 0, 0, 0, 0, 0, 0)
        self._cons_seq = 0
        self._taken = 0

    def publish(self, value: T) -> int:
        """Producer-only wait-free publish, returning the monotonic sequence number."""
        cur = self._pub
        nxt = (cur[0] + 1) if cur is not None else 1
        self._pub = (nxt, value)
        return nxt

    def try_take(self) -> Optional[T]:
        """Consumer-only wait-free take; returns the latest unconsumed value or None."""
        pair = self._pub
        if pair is None:
            return None
        seq, value = pair
        if seq == self._cons_seq:
            return None
        self._cons_seq = seq
        self._taken += 1
        return value

    def peek(self) -> Optional[T]:
        pair = self._pub
        return None if pair is None else pair[1]

    def has_pending(self) -> bool:
        pair = self._pub
        return pair is not None and pair[0] != self._cons_seq

    def introspect(self) -> LatestIntrospection:
        pair = self._pub
        pub_seq = 0 if pair is None else pair[0]
        taken = self._taken
        pending = 1 if (pair is not None and pub_seq != self._cons_seq) else 0
        return LatestIntrospection(
            published=pub_seq,
            taken=taken,
            pending=pending,
            overwritten=max(0, pub_seq - taken - pending),
        )


class SnapshotCell(Generic[T]):
    __slots__ = ("_pair",)

    def __init__(self, initial: T) -> None:
        self._pair: Tuple[int, T] = (0, initial)

    def publish(self, value: T) -> int:
        seq, cur = self._pair
        if value == cur:
            return seq
        nxt = seq + 1
        self._pair = (nxt, value)
        return nxt

    def load(self) -> T:
        return self._pair[1]

    def load_with_seq(self) -> Tuple[int, T]:
        return self._pair
