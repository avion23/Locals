"""Unified CLI entrypoint: python -m locals.inkling_tune <subcommand> [args...]."""

from __future__ import annotations

import sys
from typing import Callable, Optional, Sequence


def _dispatch() -> dict[str, Callable[[Optional[Sequence[str]]], int]]:
    from . import dpo, extract_overlay, fuse, sft, validate

    return {
        "validate": validate.main,
        "sft": sft.main,
        "dpo": dpo.main,
        "fuse": fuse.main,
        "extract-overlay": extract_overlay.main,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    commands = _dispatch()
    if not args or args[0] in ("-h", "--help"):
        print(
            "usage: python -m locals.inkling_tune <subcommand> [args...]\n\n"
            f"subcommands: {', '.join(sorted(commands))}",
            file=sys.stderr,
        )
        return 0 if args else 2
    cmd = args[0]
    fn = commands.get(cmd)
    if fn is None:
        print(
            f"inkling_tune: unknown subcommand {cmd!r}; expected one of {sorted(commands)}",
            file=sys.stderr,
        )
        return 2
    return int(fn(args[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
