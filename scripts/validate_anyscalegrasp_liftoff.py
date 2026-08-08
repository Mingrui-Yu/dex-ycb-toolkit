#!/usr/bin/env python3
"""Validate a DexYCB lift-off/table-frame pilot or full artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from anyscalegrasp.dexycb_liftoff import (
    ContractError,
    validate_liftoff_export,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the independent validator command-line interface."""

    parser = argparse.ArgumentParser(
        description=(
            "Recompute lift selection, table transforms, MANO geometry, "
            "contacts, hashes, and source provenance."
        )
    )
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=(REPOSITORY_ROOT / "config" / "anyscalegrasp_liftoff_table.json"),
    )
    parser.add_argument("--source-root", type=Path, help="Override $DEX_YCB_DIR.")
    parser.add_argument(
        "--mano-model-root", type=Path, help="Override $MANO_MODEL_ROOT."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the validator and print its JSON report."""

    args = build_parser().parse_args(argv)
    try:
        result = validate_liftoff_export(
            output_root=args.output_root,
            config_path=args.config,
            source_root=args.source_root,
            mano_model_root=args.mano_model_root,
        )
    except ContractError as error:
        print(f"Contract error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
