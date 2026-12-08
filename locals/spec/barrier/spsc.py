"""Lock-free single-producer single-consumer bounded ring buffer (default capacity = 3).

Pure core module:
  - Fixed backing array ``N = capacity + 1`` (default ``capacity = 3 -> N = 4``).
  - Producer exclusively mutates ``_tail`` and writes ``_buf[tail]``; consumer exclusively mutates ``_head``
    and clears ``_buf[head]`` so payload references release immediately upon consumption (minimal RAII scope).
  - Full-queue policy (``BACKPRESSURE``, ``DROP_OLDEST``, ``COALESCE``) is fixed at construction time, and
    every drop/coalesce/backpressure rejection increments a monotonic counter exposed via ``introspect()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Generic, List, Optional, TypeVar

T = TypeVar("T")


class FullPolicy(Enum):
    BACKPRESSURE = "backpressure"
    DROP_OLDEST = "drop_oldest"
    COALESCE = "coalesce"


@dataclass(frozen=True)
class RingIntrospection:
    capacity: int
    policy: FullPolicy
    depth: int
    enqueued: int
    dequeued: int
    overflows: int
    coalesced: int


class SpscRing(Generic[T]):
    """Lock-free SPSC ring of fixed ``capacity`` (default 3: 1 producing, 1 pending, 1 slack)."""

    __slots__ = (
        "_cap",
        "_size",
        "_buf",
        "_policy",
        "_head",
        "_pad0",
        "_tail",
        "_enqueued",
        "_dequeued",
        "_overflows",
        "_coalesced",
    )

    def __init__(self, capacity: int = 3, policy: FullPolicy = FullPolicy.BACKPRESSURE) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if not isinstance(policy, FullPolicy):
            raise TypeError(f"policy must be FullPolicy, got {policy!r}")
        self._cap = capacity
        self._size = capacity + 1
        self._buf: List[Optional[T]] = [None] * self._size
        self._policy = policy
        self._head = 0
        self._pad0 = (0, 0, 0, 0, 0, 0, 0, 0)
        self._tail = 0
        self._enqueued = 0
        self._dequeued = 0
        self._overflows = 0
        self._coalesced = 0

    @property
    def capacity(self) -> int:
        return self._cap

    @property
    def policy(self) -> FullPolicy:
        return self._policy

    def __len__(self) -> int:
        return (self._tail - self._head) % self._size

    def empty(self) -> bool:
        return self._head == self._tail

    def full(self) -> bool:
        return ((self._tail + 1) % self._size) == self._head

    def try_enqueue(self, item: T) -> bool:
        """Producer-only enqueue according to the ring's fixed ``FullPolicy``."""
        t = self._tail
        h = self._head
        nxt = (t + 1) % self._size
        if nxt != h:
            self._buf[t] = item
            self._tail = nxt
            self._enqueued += 1
            return True

        match self._policy:
            case FullPolicy.BACKPRESSURE:
                self._overflows += 1
                return False
            case FullPolicy.COALESCE:
                prev = (t - 1) % self._size
                self._buf[prev] = item
                self._overflows += 1
                self._coalesced += 1
                return True
            case FullPolicy.DROP_OLDEST:
                prev = (t - 1) % self._size
                self._buf[prev] = item
                self._overflows += 1
                return True
        raise AssertionError(f"unhandled policy {self._policy!r}")

    def try_dequeue(self) -> Optional[T]:
        """Consumer-only dequeue releasing the slot reference immediately."""
        h = self._head
        if h == self._tail:
            return None
        item = self._buf[h]
        self._buf[h] = None
        self._head = (h + 1) % self._size
        self._dequeued += 1
        return item

    def drain_latest(self) -> Optional[T]:
        """Consumer-only coalescing / drop-oldest drain returning only the newest item."""
        latest: Optional[T] = None
        count = 0
        while True:
            got = self.try_dequeue()
            if got is None:
                break
            latest = got
            count += 1
        if count > 1:
            self._coalesced += count - 1
        return latest

    def drain_into(self, sink: Callable[[T], None], limit: int = 0) -> int:
        n = 0
        while limit <= 0 or n < limit:
            got = self.try_dequeue()
            if got is None:
                break
            sink(got)
            n += 1
        return n

    def introspect(self) -> RingIntrospection:
        return RingIntrospection(
            capacity=self._cap,
            policy=self._policy,
            depth=len(self),
            enqueued=self._enqueued,
            dequeued=self._dequeued,
            overflows=self._overflows,
            coalesced=self._coalesced,
        )
