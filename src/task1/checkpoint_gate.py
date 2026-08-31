"""Explicit stage-current source identity gate for Task 1 checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .provenance import verify_checkpoint_source_tree


def main(argv: list[str] | None = None) -> int:
    """Compare a saved stage snapshot with the current authored source tree."""

    parser = argparse.ArgumentParser(description="Verify Task 1 checkpoint source identity")
    parser.add_argument("--checkpoint", required=True, help="checkpoint JSON path")
    parser.add_argument("--root", default=".", help="workspace root")
    arguments = parser.parse_args(argv)
    result = verify_checkpoint_source_tree(
        Path(arguments.checkpoint), root=Path(arguments.root)
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
