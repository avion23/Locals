"""Wait-free single-writer multi-reader latest-state snapshot cell.

Pure core module: the single owner publishes immutable values via atomic reference swap,
republishing only when the value actually changes; readers load ``(seq, value)`` with zero locks.
"""

from __future__ import annotations

from typing import Generic, Tuple, TypeVar

T = TypeVar("T")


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
