"""Package module entrypoint for `python3 -m zisha_kiln_align`."""

from __future__ import annotations

import sys
from typing import Sequence

from .cli import main


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Invoke the CLI entrypoint and normalize integer exit codes."""
    exit_code = main(argv)
    if not isinstance(exit_code, int):
        return 0
    return exit_code


if __name__ == "__main__":
    raise SystemExit(run_entrypoint(sys.argv[1:]))
