#!/usr/bin/env python3
"""Export DexYCB trajectory handover frames in AnyScaleGrasp format."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from anyscalegrasp import ContractError, export_dataset


def build_parser() -> argparse.ArgumentParser:
    """Build the producer command-line interface."""

    parser = argparse.ArgumentParser(
        description=(
            "Export one physical DexYCB sequence as at most one AnyScaleGrasp "
            "handover record without reading per-camera visual annotations."
        )
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("dry-run", "pilot", "full"),
        help="Execution mode. Full mode additionally requires --confirm-full.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPOSITORY_ROOT / "config" / "anyscalegrasp_source.json",
        help="Producer contract configuration.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="New output root. Required for pilot; full is pinned to $ANYSCALEGRASP_DATA_ROOT/DexYCB.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        help="Pilot record count. The configured 40-record pilot covers every target/side group.",
    )
    parser.add_argument("--source-root", type=Path, help="Override $DEX_YCB_DIR.")
    parser.add_argument(
        "--mano-model-root", type=Path, help="Override $MANO_MODEL_ROOT."
    )
    parser.add_argument(
        "--confirm-full",
        action="store_true",
        help="Required guard for a separately approved formal full export.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the requested export and print its JSON summary."""

    args = build_parser().parse_args(argv)
    try:
        result = export_dataset(
            repository_root=REPOSITORY_ROOT,
            config_path=args.config,
            mode=args.mode,
            output_root=args.output_root,
            max_records=args.max_records,
            confirm_full=args.confirm_full,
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
