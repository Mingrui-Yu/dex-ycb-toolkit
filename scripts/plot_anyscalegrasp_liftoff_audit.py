#!/usr/bin/env python3
"""Plot representative DexYCB lift-off trajectories from an audit artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    """Build the audit-plot command-line interface."""

    parser = argparse.ArgumentParser(
        description=(
            "Plot table-clearance lift brackets for selected DexYCB sequences."
        )
    )
    parser.add_argument("--audit-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--source-key",
        action="append",
        dest="source_keys",
        help=(
            "Physical sequence key to plot; repeat for multiple sequences. "
            "Defaults to the config's required pilot examples."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Render deterministic trajectory plots and a small provenance manifest."""

    args = build_parser().parse_args(argv)
    audit_root = args.audit_root.expanduser().resolve()
    if not audit_root.is_dir():
        raise SystemExit(f"Audit root does not exist: {audit_root}")
    output_dir = args.output_dir.expanduser()
    if output_dir.exists() or output_dir.is_symlink():
        raise SystemExit(f"Output directory already exists: {output_dir}")
    output_dir = output_dir.resolve()

    resolved_config = json.loads(
        (audit_root / "resolved_config.json").read_text(encoding="utf-8")
    )
    config = resolved_config["config"]
    source_keys = args.source_keys or config["pilot"]["required_source_keys"]
    if len(source_keys) != len(set(source_keys)):
        raise SystemExit("Duplicate --source-key values are not allowed")

    inventory_rows = {
        row["source_key"]: row
        for row in _read_jsonl(audit_root / "source_inventory.jsonl")
    }
    trajectory_rows = {
        row["source_key"]: row
        for row in _read_jsonl(audit_root / "trajectory_manifest.jsonl")
    }
    missing = sorted(set(source_keys) - set(inventory_rows))
    if missing:
        raise SystemExit(f"Source keys are missing from audit inventory: {missing}")

    output_dir.mkdir(parents=True)
    plot_rows = []
    for source_key in source_keys:
        inventory = inventory_rows[source_key]
        trajectory = trajectory_rows[source_key]
        displacement_mm = (
            np.asarray(trajectory["lift_displacement_m"], dtype=np.float64) * 1000.0
        )
        frames = np.arange(len(displacement_mm))

        figure, axis = plt.subplots(figsize=(8.0, 4.2), constrained_layout=True)
        axis.plot(frames, displacement_mm, color="#3569a8", linewidth=1.8)
        axis.axhline(
            float(config["selection"]["support_threshold_m"]) * 1000.0,
            color="#4a9c63",
            linestyle="--",
            linewidth=1.2,
            label="supported threshold",
        )
        axis.axhline(
            float(config["selection"]["airborne_threshold_m"]) * 1000.0,
            color="#d77b29",
            linestyle="--",
            linewidth=1.2,
            label="airborne threshold",
        )
        markers = (
            ("last supported", inventory["last_supported_frame"], "#4a9c63"),
            ("first airborne / selected", inventory["first_airborne_frame"], "#d1495b"),
            ("official handover", inventory["official_handover_frame"], "#6f5aa8"),
        )
        for label, frame, color in markers:
            if frame is not None:
                axis.axvline(
                    int(frame), color=color, linewidth=1.3, alpha=0.9, label=label
                )
        axis.set_xlabel("DexYCB temporal frame")
        axis.set_ylabel("target mesh support displacement (mm)")
        axis.set_title(
            f"{source_key}\nstatus={inventory['failure_reason'] or 'valid'}, "
            f"initial table residual={inventory['initial_surface_residual_m'] * 1000.0:.2f} mm"
        )
        axis.grid(alpha=0.25)
        axis.legend(loc="best", fontsize=8)

        filename = source_key.replace("/", "__") + ".png"
        figure.savefig(output_dir / filename, dpi=160)
        plt.close(figure)
        plot_rows.append(
            {
                "source_key": source_key,
                "plot": filename,
                "last_supported_frame": inventory["last_supported_frame"],
                "first_airborne_frame": inventory["first_airborne_frame"],
                "selected_frame": inventory["selected_frame"],
                "official_handover_frame": inventory["official_handover_frame"],
                "failure_reason": inventory["failure_reason"],
            }
        )

    manifest = {
        "schema_version": 1,
        "audit_root": str(audit_root),
        "selection_policy": config["selection"]["policy"],
        "plots": plot_rows,
    }
    (output_dir / "plot_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
