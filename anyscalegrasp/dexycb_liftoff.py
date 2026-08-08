"""Export DexYCB lift-off grasps in a gravity-aligned table frame.

This producer is a versioned alternative to the official handover-keyframe
export.  It keeps the original source data read-only, estimates one tabletop
surface offset per DexYCB extrinsics calibration, detects lift-off from the
posed target-mesh support trajectory, and rigidly transforms both object and
hand geometry into a right-handed table frame whose positive z axis points
upward.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from dex_ycb_toolkit.dex_ycb import (
    _MANO_JOINTS,
    _SERIALS,
    _SUBJECTS,
    _YCB_CLASSES,
)

from .dexycb_source import (
    DATASET_NAME,
    FINGERTIP_JOINT_IDS,
    SOURCE_RELEASE,
    TOOLKIT_COMMIT,
    ContractError,
    ManoNormalizer,
    ObjectGeometryCache,
    SequenceRecord,
    _asset_inventory,
    _copy_assets,
    _environment_metadata,
    _load_mano_betas,
    _read_jsonl,
    _resolve_relative_under,
    _sha256_file,
    _validate_mano_assets,
    _validate_pose_arrays,
    _write_json,
    _write_jsonl,
    object_pose_matrix,
    official_handover_frame,
    official_split_membership,
    resolve_environment_paths,
)

SELECTION_POLICY = "lift_off_event_frame_v1"
COORDINATE_FRAME = "table"
Z_AXIS_CONVENTION = "up_antigravity"


@dataclass(frozen=True)
class RawTrajectory:
    """Validated target-object and hand trajectory for one physical sequence."""

    subject_id: str
    subject_index: int
    sequence_id: str
    sequence_index: int
    source_key: str
    meta_relative_path: str
    pose_relative_path: str
    extrinsics_relative_path: str
    extrinsics_id: str
    frame_count: int
    official_handover_frame: int
    serials: tuple[str, ...]
    ycb_ids: tuple[int, ...]
    ycb_grasp_ind: int
    ycb_id: int
    object_name: str
    handedness: str
    mano_calibration: str
    mano_betas: np.ndarray
    object_trajectory: np.ndarray
    hand_trajectory: np.ndarray
    world_from_apriltag: np.ndarray
    support_height_apriltag_m: np.ndarray
    initial_support_apriltag_m: float
    initial_support_range_m: float
    max_translation_step_m: float
    max_rotation_step_rad: float
    official_splits: dict[str, Any]


@dataclass(frozen=True)
class TableCalibration:
    """One deterministic table-frame calibration for one extrinsics id."""

    extrinsics_id: str
    world_from_apriltag: np.ndarray
    table_from_world: np.ndarray
    world_from_table: np.ndarray
    surface_z_apriltag_m: float
    preliminary_surface_z_apriltag_m: float
    sequence_count: int
    inlier_count: int
    residual_quantiles_m: dict[str, float]
    residual_min_m: float
    residual_max_m: float


@dataclass(frozen=True)
class LiftSelection:
    """Frame-level lift-off bracket derived from one support trajectory."""

    status: str
    last_supported_frame: int | None
    first_airborne_frame: int | None
    selected_frame: int | None
    return_to_support_frame: int | None
    initial_support_apriltag_m: float
    lift_displacement_m: np.ndarray


@dataclass(frozen=True)
class LiftOffRecord:
    """One sequence after table calibration and lift-off policy evaluation."""

    trajectory: RawTrajectory
    calibration: TableCalibration
    selection: LiftSelection
    initial_surface_residual_m: float
    valid: bool
    failure_reason: str | None


@dataclass(frozen=True)
class PreparedLiftOffRecord:
    """Formatted table-frame record plus independent validation values."""

    source: LiftOffRecord
    record: dict[str, Any]
    contacts: np.ndarray
    contact_distances_m: np.ndarray
    min_hand_object_vertex_distance_m: float
    native_common_vertex_max_error_m: float
    native_common_joint_max_error_m: float
    table_transform_vertex_max_error_m: float
    table_transform_joint_max_error_m: float
    object_hand_relative_vertex_max_error_m: float
    object_hand_relative_joint_max_error_m: float
    contact_distance_transform_max_error_m: float


def load_liftoff_config(path: Path) -> dict[str, Any]:
    """Load and validate the lift-off/table-frame producer configuration."""

    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if int(config.get("schema_version", -1)) != 1:
        raise ContractError("Unsupported lift-off config schema_version")
    if config.get("dataset") != DATASET_NAME:
        raise ContractError(f"Config dataset must be {DATASET_NAME}")
    if config.get("release") != SOURCE_RELEASE:
        raise ContractError(f"Config release must be {SOURCE_RELEASE}")
    if config.get("toolkit_commit") != TOOLKIT_COMMIT:
        raise ContractError(f"Config toolkit_commit must be {TOOLKIT_COMMIT}")
    selection = config["selection"]
    if selection.get("policy") != SELECTION_POLICY:
        raise ContractError(f"Selection policy must be {SELECTION_POLICY}")
    if int(selection["initial_frames"]) < 2:
        raise ContractError("selection.initial_frames must be at least 2")
    support_threshold = float(selection["support_threshold_m"])
    airborne_threshold = float(selection["airborne_threshold_m"])
    if not 0.0 < support_threshold < airborne_threshold:
        raise ContractError("Lift thresholds must satisfy 0 < support < airborne")
    if int(selection["persistence_frames"]) <= 0:
        raise ContractError("selection.persistence_frames must be positive")
    if int(selection["return_persistence_frames"]) <= 0:
        raise ContractError("selection.return_persistence_frames must be positive")
    for key in (
        "max_initial_support_range_m",
        "max_translation_step_m",
        "max_rotation_step_rad",
    ):
        if float(selection[key]) <= 0.0:
            raise ContractError(f"selection.{key} must be positive")
    table = config["table_frame"]
    if table.get("name") != COORDINATE_FRAME:
        raise ContractError(f"Table frame name must be {COORDINATE_FRAME}")
    if table.get("z_axis_convention") != Z_AXIS_CONVENTION:
        raise ContractError(f"Table z convention must be {Z_AXIS_CONVENTION}")
    if table.get("units") != "m":
        raise ContractError("Table-frame units must be meters")
    if float(table["surface_trim_tolerance_m"]) <= 0.0:
        raise ContractError("Table surface trim tolerance must be positive")
    if float(table["max_initial_surface_residual_m"]) <= 0.0:
        raise ContractError("Initial surface residual tolerance must be positive")
    if config["mano"]["version"] != "1.2":
        raise ContractError("DexYCB lift-off export requires MANO v1.2")
    if float(config["mano"]["equivalence_tolerance_m"]) <= 0.0:
        raise ContractError("MANO equivalence tolerance must be positive")
    if tuple(config["contact"]["fingertip_joint_ids"]) != FINGERTIP_JOINT_IDS:
        raise ContractError("Configured fingertip joint ids are invalid")
    if float(config["contact"]["threshold_m"]) <= 0.0:
        raise ContractError("Contact threshold must be positive")
    sensitivity_names = [str(row["name"]) for row in config.get("sensitivity", [])]
    if len(sensitivity_names) != len(set(sensitivity_names)):
        raise ContractError("Sensitivity variant names must be unique")
    for row in config.get("sensitivity", []):
        variant_support = float(row["support_threshold_m"])
        variant_airborne = float(row["airborne_threshold_m"])
        if not 0.0 < variant_support < variant_airborne:
            raise ContractError(f"Sensitivity {row['name']} thresholds are invalid")
        if int(row["persistence_frames"]) <= 0:
            raise ContractError(
                f"Sensitivity {row['name']} persistence must be positive"
            )
    return config


def _homogeneous(matrix_3x4: Any, label: str) -> np.ndarray:
    matrix = np.asarray(matrix_3x4, dtype=np.float64).reshape(3, 4)
    if not np.isfinite(matrix).all():
        raise ContractError(f"{label} contains NaN or Inf")
    transform = np.eye(4, dtype=np.float64)
    transform[:3] = matrix
    return transform


def _validate_rigid_transform(
    transform: np.ndarray,
    *,
    label: str,
    orthogonality_tolerance: float,
    determinant_tolerance: float,
) -> None:
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ContractError(f"{label} must be a finite 4x4 matrix")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ContractError(f"{label} has an invalid homogeneous row")
    rotation = transform[:3, :3]
    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=float(orthogonality_tolerance),
        rtol=0.0,
    ):
        raise ContractError(f"{label} rotation is not orthogonal")
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=float(determinant_tolerance), rtol=0.0):
        raise ContractError(f"{label} rotation determinant is {determinant}")


def table_transforms_from_apriltag(
    world_from_apriltag: np.ndarray,
    surface_z_apriltag_m: float,
    *,
    orthogonality_tolerance: float = 1e-5,
    determinant_tolerance: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return table-from-world and its inverse for a tabletop z offset."""

    world_from_apriltag = np.asarray(world_from_apriltag, dtype=np.float64)
    _validate_rigid_transform(
        world_from_apriltag,
        label="T_world_from_apriltag",
        orthogonality_tolerance=orthogonality_tolerance,
        determinant_tolerance=determinant_tolerance,
    )
    apriltag_from_world = np.linalg.inv(world_from_apriltag)
    table_from_apriltag = np.eye(4, dtype=np.float64)
    table_from_apriltag[2, 3] = -float(surface_z_apriltag_m)
    table_from_world = table_from_apriltag @ apriltag_from_world
    world_from_table = np.linalg.inv(table_from_world)
    _validate_rigid_transform(
        table_from_world,
        label="T_table_from_world",
        orthogonality_tolerance=orthogonality_tolerance,
        determinant_tolerance=determinant_tolerance,
    )
    return table_from_world, world_from_table


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a homogeneous transform to row-vector 3D points."""

    points = np.asarray(points, dtype=np.float64)
    transform = np.asarray(transform, dtype=np.float64)
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ContractError(f"Points must end in dimension 3, got {points.shape}")
    return points @ transform[:3, :3].T + transform[:3, 3]


def transform_global_axis_angle(
    global_axis_angle: np.ndarray, table_from_world: np.ndarray
) -> np.ndarray:
    """Rotate a MANO global axis-angle from world into the table frame."""

    world_from_hand = Rotation.from_rotvec(
        np.asarray(global_axis_angle, dtype=np.float64).reshape(3)
    ).as_matrix()
    table_from_hand = np.asarray(table_from_world, dtype=np.float64)[:3, :3] @ (
        world_from_hand
    )
    return Rotation.from_matrix(table_from_hand).as_rotvec().astype(np.float32)


def _support_heights_apriltag(
    object_trajectory: np.ndarray,
    object_vertices: np.ndarray,
    world_from_apriltag: np.ndarray,
) -> np.ndarray:
    """Compute the exact target-mesh minimum z in the AprilTag frame."""

    trajectory = np.asarray(object_trajectory, dtype=np.float64)
    vertices = np.asarray(object_vertices, dtype=np.float64)
    if trajectory.ndim != 2 or trajectory.shape[1] != 7:
        raise ContractError(f"Object trajectory must be [F,7], got {trajectory.shape}")
    quaternion_norms = np.linalg.norm(trajectory[:, :4], axis=1)
    if not np.allclose(quaternion_norms, 1.0, atol=1e-5, rtol=0.0):
        raise ContractError("Object trajectory contains non-unit quaternions")
    apriltag_from_world = np.linalg.inv(world_from_apriltag)
    normal_world = apriltag_from_world[2, :3]
    offset = float(apriltag_from_world[2, 3])
    world_from_object = Rotation.from_quat(trajectory[:, :4]).as_matrix()
    support_directions_object = np.einsum("fji,j->fi", world_from_object, normal_world)
    support_offsets = trajectory[:, 4:] @ normal_world + offset
    support_values = (
        np.min(vertices @ support_directions_object.T, axis=0) + support_offsets
    )
    return support_values.astype(np.float64)


def _first_persistent(predicate: np.ndarray, count: int) -> int | None:
    for index in range(len(predicate) - count + 1):
        if bool(np.all(predicate[index : index + count])):
            return index
    return None


def select_lift_off_event(
    support_height_apriltag_m: np.ndarray,
    *,
    initial_frames: int,
    support_threshold_m: float,
    airborne_threshold_m: float,
    persistence_frames: int,
    return_persistence_frames: int,
) -> LiftSelection:
    """Bracket the first persistent lift and reject a persistent return."""

    support = np.asarray(support_height_apriltag_m, dtype=np.float64).reshape(-1)
    if len(support) < max(initial_frames, persistence_frames):
        raise ContractError("Trajectory is too short for the configured lift policy")
    initial_support = float(np.median(support[:initial_frames]))
    displacement = support - initial_support
    first_airborne = _first_persistent(
        displacement >= float(airborne_threshold_m), int(persistence_frames)
    )
    if first_airborne is None:
        return LiftSelection(
            status="no_confirmed_lift",
            last_supported_frame=None,
            first_airborne_frame=None,
            selected_frame=None,
            return_to_support_frame=None,
            initial_support_apriltag_m=initial_support,
            lift_displacement_m=displacement,
        )
    supported_before = np.flatnonzero(
        displacement[:first_airborne] <= float(support_threshold_m)
    )
    if len(supported_before) == 0:
        return LiftSelection(
            status="no_supported_bracket",
            last_supported_frame=None,
            first_airborne_frame=int(first_airborne),
            selected_frame=None,
            return_to_support_frame=None,
            initial_support_apriltag_m=initial_support,
            lift_displacement_m=displacement,
        )
    last_supported = int(supported_before[-1])
    return_start = first_airborne + int(persistence_frames)
    return_relative = _first_persistent(
        displacement[return_start:] <= float(support_threshold_m),
        int(return_persistence_frames),
    )
    return_frame = (
        None if return_relative is None else int(return_start + return_relative)
    )
    status = "candidate" if return_frame is None else "multiple_lift_or_return"
    return LiftSelection(
        status=status,
        last_supported_frame=last_supported,
        first_airborne_frame=int(first_airborne),
        selected_frame=int(first_airborne),
        return_to_support_frame=return_frame,
        initial_support_apriltag_m=initial_support,
        lift_displacement_m=displacement,
    )


def _load_world_from_apriltag(
    source_root: Path,
    extrinsics_id: str,
    cache: dict[str, tuple[np.ndarray, str]],
) -> tuple[np.ndarray, str]:
    if extrinsics_id in cache:
        transform, relative = cache[extrinsics_id]
        return transform.copy(), relative
    path = (
        source_root / "calibration" / f"extrinsics_{extrinsics_id}" / "extrinsics.yml"
    )
    if not path.is_file():
        raise ContractError(f"Missing DexYCB extrinsics calibration: {path}")
    with path.open("r", encoding="utf-8") as stream:
        payload = yaml.load(stream, Loader=yaml.FullLoader)
    extrinsics = payload.get("extrinsics", {})
    if "apriltag" not in extrinsics:
        raise ContractError(f"Missing apriltag transform in {path}")
    transform = _homogeneous(extrinsics["apriltag"], str(path))
    relative = path.relative_to(source_root).as_posix()
    cache[extrinsics_id] = (transform.copy(), relative)
    return transform, relative


def _trajectory_step_metrics(object_trajectory: np.ndarray) -> tuple[float, float]:
    translations = np.asarray(object_trajectory[:, 4:], dtype=np.float64)
    max_translation = float(
        np.max(np.linalg.norm(np.diff(translations, axis=0), axis=1))
    )
    rotations = Rotation.from_quat(object_trajectory[:, :4])
    relative = rotations[:-1].inv() * rotations[1:]
    max_rotation = float(np.max(relative.magnitude()))
    return max_translation, max_rotation


def _quantile_dict(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0:
        return {}
    quantiles = np.quantile(array, [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0])
    return {
        key: float(value)
        for key, value in zip(
            ("min", "p01", "p05", "p50", "p95", "p99", "max"), quantiles
        )
    }


def _grouped_residual_summary(
    records: Sequence[LiftOffRecord], key_name: str
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for record in records:
        trajectory = record.trajectory
        if key_name == "calibration":
            key = trajectory.extrinsics_id
        elif key_name == "object":
            key = trajectory.object_name
        elif key_name == "subject":
            key = trajectory.subject_id
        else:
            raise ContractError(f"Unsupported residual grouping: {key_name}")
        grouped[key].append(record.initial_surface_residual_m)
    return {
        key: {
            "count": len(values),
            "quantiles_m": _quantile_dict(values),
        }
        for key, values in sorted(grouped.items())
    }


def _calibrate_tables(
    trajectories: Sequence[RawTrajectory], config: dict[str, Any]
) -> dict[str, TableCalibration]:
    grouped: dict[str, list[RawTrajectory]] = defaultdict(list)
    for trajectory in trajectories:
        grouped[trajectory.extrinsics_id].append(trajectory)
    table_config = config["table_frame"]
    trim_tolerance = float(table_config["surface_trim_tolerance_m"])
    calibrations: dict[str, TableCalibration] = {}
    for extrinsics_id, group in sorted(grouped.items()):
        initial_supports = np.asarray(
            [trajectory.initial_support_apriltag_m for trajectory in group],
            dtype=np.float64,
        )
        preliminary = float(np.median(initial_supports))
        inliers = np.abs(initial_supports - preliminary) <= trim_tolerance
        if int(np.sum(inliers)) * 2 < len(initial_supports):
            raise ContractError(
                f"Table calibration {extrinsics_id} has fewer than half inliers"
            )
        surface = float(np.median(initial_supports[inliers]))
        residuals = initial_supports - surface
        world_from_apriltag = group[0].world_from_apriltag
        if any(
            not np.allclose(
                item.world_from_apriltag,
                world_from_apriltag,
                atol=1e-8,
                rtol=0.0,
            )
            for item in group[1:]
        ):
            raise ContractError(
                f"Extrinsics id {extrinsics_id} maps to multiple transforms"
            )
        table_from_world, world_from_table = table_transforms_from_apriltag(
            world_from_apriltag,
            surface,
            orthogonality_tolerance=float(table_config["orthogonality_tolerance"]),
            determinant_tolerance=float(table_config["determinant_tolerance"]),
        )
        calibrations[extrinsics_id] = TableCalibration(
            extrinsics_id=extrinsics_id,
            world_from_apriltag=world_from_apriltag.copy(),
            table_from_world=table_from_world,
            world_from_table=world_from_table,
            surface_z_apriltag_m=surface,
            preliminary_surface_z_apriltag_m=preliminary,
            sequence_count=len(group),
            inlier_count=int(np.sum(inliers)),
            residual_quantiles_m=_quantile_dict(residuals),
            residual_min_m=float(np.min(residuals)),
            residual_max_m=float(np.max(residuals)),
        )
    return calibrations


def inventory_liftoff_dataset(
    source_root: Path, config: dict[str, Any]
) -> tuple[list[LiftOffRecord], dict[str, TableCalibration], dict[str, Any]]:
    """Read all trajectory-only inputs and apply the lift-off policy."""

    source_root = source_root.resolve()
    expected_subjects = tuple(config["expected"]["subjects"])
    if expected_subjects != tuple(_SUBJECTS):
        raise ContractError("Configured subjects differ from pinned toolkit constants")
    geometry_cache = ObjectGeometryCache(source_root)
    mano_cache: dict[str, np.ndarray] = {}
    extrinsics_cache: dict[str, tuple[np.ndarray, str]] = {}
    trajectories: list[RawTrajectory] = []
    frame_counts: Counter[int] = Counter()
    target_counts: Counter[int] = Counter()
    side_counts: Counter[str] = Counter()
    calibration_counts: Counter[str] = Counter()
    for subject_index, subject_id in enumerate(expected_subjects):
        subject_dir = source_root / subject_id
        if not subject_dir.is_dir():
            raise ContractError(f"Missing subject directory: {subject_dir}")
        sequence_dirs = sorted(path for path in subject_dir.iterdir() if path.is_dir())
        expected_sequences = int(config["expected"]["sequences_per_subject"])
        if len(sequence_dirs) != expected_sequences:
            raise ContractError(
                f"{subject_id}: expected {expected_sequences} sequences, "
                f"found {len(sequence_dirs)}"
            )
        for sequence_index, sequence_dir in enumerate(sequence_dirs):
            meta_path = sequence_dir / "meta.yml"
            pose_path = sequence_dir / "pose.npz"
            with meta_path.open("r", encoding="utf-8") as stream:
                meta = yaml.safe_load(stream)
            required_meta = {
                "serials",
                "num_frames",
                "extrinsics",
                "ycb_ids",
                "ycb_grasp_ind",
                "mano_sides",
                "mano_calib",
            }
            missing = sorted(required_meta - set(meta))
            if missing:
                raise ContractError(f"{meta_path}: missing metadata {missing}")
            serials = tuple(str(value) for value in meta["serials"])
            if serials != tuple(_SERIALS):
                raise ContractError(f"{meta_path}: unexpected camera serials")
            if len(meta["mano_sides"]) != 1 or len(meta["mano_calib"]) != 1:
                raise ContractError(f"{meta_path}: expected exactly one MANO hand")
            handedness = str(meta["mano_sides"][0])
            if handedness not in {"left", "right"}:
                raise ContractError(f"{meta_path}: invalid handedness {handedness}")
            pose_y, pose_m = _validate_pose_arrays(pose_path, meta)
            grasp_index = int(meta["ycb_grasp_ind"])
            ycb_ids = tuple(int(value) for value in meta["ycb_ids"])
            if not 0 <= grasp_index < len(ycb_ids):
                raise ContractError(f"{meta_path}: invalid target index {grasp_index}")
            ycb_id = ycb_ids[grasp_index]
            if ycb_id not in _YCB_CLASSES:
                raise ContractError(f"{meta_path}: unknown YCB id {ycb_id}")
            extrinsics_id = str(meta["extrinsics"])
            world_from_apriltag, extrinsics_relative_path = _load_world_from_apriltag(
                source_root, extrinsics_id, extrinsics_cache
            )
            object_trajectory = pose_y[:, grasp_index].copy()
            hand_trajectory = pose_m[:, 0].copy()
            object_vertices, _ = geometry_cache.get(ycb_id)
            support = _support_heights_apriltag(
                object_trajectory, object_vertices, world_from_apriltag
            )
            initial_frames = int(config["selection"]["initial_frames"])
            initial_values = support[:initial_frames]
            initial_support = float(np.median(initial_values))
            initial_range = float(np.ptp(initial_values))
            max_translation, max_rotation = _trajectory_step_metrics(object_trajectory)
            mano_calibration = str(meta["mano_calib"][0])
            betas = _load_mano_betas(source_root, mano_calibration, mano_cache)
            frame_count = int(meta["num_frames"])
            source_key = f"{subject_id}/{sequence_dir.name}"
            trajectories.append(
                RawTrajectory(
                    subject_id=subject_id,
                    subject_index=subject_index,
                    sequence_id=sequence_dir.name,
                    sequence_index=sequence_index,
                    source_key=source_key,
                    meta_relative_path=meta_path.relative_to(source_root).as_posix(),
                    pose_relative_path=pose_path.relative_to(source_root).as_posix(),
                    extrinsics_relative_path=extrinsics_relative_path,
                    extrinsics_id=extrinsics_id,
                    frame_count=frame_count,
                    official_handover_frame=official_handover_frame(frame_count),
                    serials=serials,
                    ycb_ids=ycb_ids,
                    ycb_grasp_ind=grasp_index,
                    ycb_id=ycb_id,
                    object_name=_YCB_CLASSES[ycb_id],
                    handedness=handedness,
                    mano_calibration=mano_calibration,
                    mano_betas=betas,
                    object_trajectory=object_trajectory,
                    hand_trajectory=hand_trajectory,
                    world_from_apriltag=world_from_apriltag,
                    support_height_apriltag_m=support,
                    initial_support_apriltag_m=initial_support,
                    initial_support_range_m=initial_range,
                    max_translation_step_m=max_translation,
                    max_rotation_step_rad=max_rotation,
                    official_splits=official_split_membership(
                        subject_index, sequence_index
                    ),
                )
            )
            frame_counts[frame_count] += 1
            target_counts[ycb_id] += 1
            side_counts[handedness] += 1
            calibration_counts[extrinsics_id] += 1
    expected = config["expected"]
    if len(trajectories) != int(expected["physical_sequences"]):
        raise ContractError(
            f"Expected {expected['physical_sequences']} trajectories, "
            f"found {len(trajectories)}"
        )
    if sum(item.frame_count for item in trajectories) != int(
        expected["total_temporal_frames"]
    ):
        raise ContractError("Total temporal frame count differs from contract")
    source_keys = [item.source_key for item in trajectories]
    if len(source_keys) != len(set(source_keys)):
        raise ContractError("Duplicate physical sequence keys")

    calibrations = _calibrate_tables(trajectories, config)
    selection_config = config["selection"]
    table_config = config["table_frame"]
    records: list[LiftOffRecord] = []
    for trajectory in trajectories:
        calibration = calibrations[trajectory.extrinsics_id]
        selection = select_lift_off_event(
            trajectory.support_height_apriltag_m,
            initial_frames=int(selection_config["initial_frames"]),
            support_threshold_m=float(selection_config["support_threshold_m"]),
            airborne_threshold_m=float(selection_config["airborne_threshold_m"]),
            persistence_frames=int(selection_config["persistence_frames"]),
            return_persistence_frames=int(
                selection_config["return_persistence_frames"]
            ),
        )
        residual = (
            selection.initial_support_apriltag_m - calibration.surface_z_apriltag_m
        )
        failure_reason: str | None = None
        if trajectory.initial_support_range_m > float(
            selection_config["max_initial_support_range_m"]
        ):
            failure_reason = "unstable_initial_support"
        elif abs(residual) > float(table_config["max_initial_surface_residual_m"]):
            failure_reason = "initial_target_not_on_calibrated_table"
        elif trajectory.max_translation_step_m > float(
            selection_config["max_translation_step_m"]
        ) or trajectory.max_rotation_step_rad > float(
            selection_config["max_rotation_step_rad"]
        ):
            failure_reason = "object_pose_discontinuity"
        elif selection.status == "no_confirmed_lift":
            failure_reason = "no_confirmed_lift"
        elif selection.status == "no_supported_bracket":
            failure_reason = "no_supported_lift_bracket"
        elif selection.status == "multiple_lift_or_return":
            failure_reason = "multiple_lift_or_return_to_support"
        elif selection.selected_frame is None:
            failure_reason = "missing_selected_frame"
        elif not np.any(trajectory.hand_trajectory[selection.selected_frame] != 0.0):
            failure_reason = "zero_hand_pose_at_lift_off_frame"
        records.append(
            LiftOffRecord(
                trajectory=trajectory,
                calibration=calibration,
                selection=selection,
                initial_surface_residual_m=float(residual),
                valid=failure_reason is None,
                failure_reason=failure_reason,
            )
        )

    status_counts = Counter(
        "valid" if record.valid else str(record.failure_reason) for record in records
    )
    inventory = {
        "schema_version": 1,
        "dataset": DATASET_NAME,
        "release": SOURCE_RELEASE,
        "toolkit_commit": TOOLKIT_COMMIT,
        "selection_policy": SELECTION_POLICY,
        "coordinate_frame": COORDINATE_FRAME,
        "z_axis_convention": Z_AXIS_CONVENTION,
        "source_root": str(source_root),
        "subject_count": len(expected_subjects),
        "sequence_count": len(records),
        "total_temporal_frames": int(sum(item.frame_count for item in trajectories)),
        "meta_file_access_count": len(records),
        "pose_file_access_count": len(records),
        "extrinsics_file_access_count": len(calibrations),
        "visual_or_per_camera_file_access_count": 0,
        "source_access_policy": (
            "sequence_meta_pose_plus_referenced_extrinsics_and_models"
        ),
        "table_calibration_count": len(calibrations),
        "status_counts": dict(sorted(status_counts.items())),
        "valid_record_count": int(sum(record.valid for record in records)),
        "invalid_record_count": int(sum(not record.valid for record in records)),
        "frame_count_distribution": {
            str(key): value for key, value in sorted(frame_counts.items())
        },
        "target_counts": {
            str(key): value for key, value in sorted(target_counts.items())
        },
        "handedness_counts": dict(sorted(side_counts.items())),
        "calibration_counts": dict(sorted(calibration_counts.items())),
        "target_object_count": len(target_counts),
        "target_object_names": [_YCB_CLASSES[key] for key in sorted(target_counts)],
        "source_model_directory_count": len(
            [path for path in (source_root / "models").iterdir() if path.is_dir()]
        ),
    }
    return records, calibrations, inventory


def _frame_sequence_record(source: LiftOffRecord) -> SequenceRecord:
    trajectory = source.trajectory
    frame = source.selection.selected_frame
    if not source.valid or frame is None:
        raise ContractError(
            f"Cannot prepare invalid lift-off record {trajectory.source_key}"
        )
    selected_hand = trajectory.hand_trajectory[frame]
    selected_object = trajectory.object_trajectory[frame]
    return SequenceRecord(
        subject_id=trajectory.subject_id,
        subject_index=trajectory.subject_index,
        sequence_id=trajectory.sequence_id,
        sequence_index=trajectory.sequence_index,
        source_key=trajectory.source_key,
        meta_relative_path=trajectory.meta_relative_path,
        pose_relative_path=trajectory.pose_relative_path,
        frame_count=trajectory.frame_count,
        selected_frame=frame,
        serials=trajectory.serials,
        ycb_ids=trajectory.ycb_ids,
        ycb_grasp_ind=trajectory.ycb_grasp_ind,
        ycb_id=trajectory.ycb_id,
        object_name=trajectory.object_name,
        handedness=trajectory.handedness,
        mano_calibration=trajectory.mano_calibration,
        mano_betas=trajectory.mano_betas,
        native_global_rot=selected_hand[:3].astype(np.float32, copy=True),
        native_pca=selected_hand[3:48].astype(np.float32, copy=True),
        native_translation_m=selected_hand[48:51].astype(np.float32, copy=True),
        object_quaternion_xyzw=selected_object[:4].astype(np.float32, copy=True),
        object_translation_m=selected_object[4:].astype(np.float32, copy=True),
        official_splits=trajectory.official_splits,
        valid=True,
        failure_reason=None,
    )


def _points_to_object(points: np.ndarray, object_pose: np.ndarray) -> np.ndarray:
    rotation = np.asarray(object_pose[:3, :3], dtype=np.float64)
    translation = np.asarray(object_pose[:3, 3], dtype=np.float64)
    return (np.asarray(points, dtype=np.float64) - translation) @ rotation


def prepare_liftoff_record(
    source: LiftOffRecord,
    *,
    normalizer: ManoNormalizer,
    geometry_cache: ObjectGeometryCache,
    contact_threshold_m: float,
    equivalence_tolerance_m: float,
    selection_config: dict[str, Any],
) -> PreparedLiftOffRecord:
    """Build one table-frame formatted record and validate rigid equivalence."""

    frame_source = _frame_sequence_record(source)
    (
        local_axis_angle,
        wrist_world,
        vertices_world,
        joints_world,
        vertex_error,
        joint_error,
    ) = normalizer.normalize(frame_source)
    object_world = object_pose_matrix(
        frame_source.object_quaternion_xyzw, frame_source.object_translation_m
    ).astype(np.float64)
    table_from_world = source.calibration.table_from_world
    world_from_table = source.calibration.world_from_table
    object_table = (table_from_world @ object_world).astype(np.float32)
    wrist_table = transform_points(wrist_world.reshape(1, 3), table_from_world)[0]
    vertices_table = transform_points(vertices_world, table_from_world)
    joints_table = transform_points(joints_world, table_from_world)
    global_rot_table = transform_global_axis_angle(
        frame_source.native_global_rot, table_from_world
    )
    reconstructed_vertices, reconstructed_joints = normalizer.reconstruct_common(
        side=frame_source.handedness,
        global_rot=global_rot_table,
        local_axis_angle=local_axis_angle,
        betas=frame_source.mano_betas,
        wrist_world_m=wrist_table.astype(np.float32),
    )
    transform_vertex_error = float(
        np.max(np.abs(reconstructed_vertices - vertices_table))
    )
    transform_joint_error = float(np.max(np.abs(reconstructed_joints - joints_table)))
    if (
        transform_vertex_error > equivalence_tolerance_m
        or transform_joint_error > equivalence_tolerance_m
    ):
        raise ContractError(
            f"{frame_source.source_key}: table MANO transform errors "
            f"vertices={transform_vertex_error}, joints={transform_joint_error}"
        )
    _, tree = geometry_cache.get(frame_source.ycb_id)
    vertices_object_world = _points_to_object(vertices_world, object_world)
    vertices_object_table = _points_to_object(vertices_table, object_table)
    joints_object_world = _points_to_object(joints_world, object_world)
    joints_object_table = _points_to_object(joints_table, object_table)
    relative_vertex_error = float(
        np.max(np.abs(vertices_object_world - vertices_object_table))
    )
    relative_joint_error = float(
        np.max(np.abs(joints_object_world - joints_object_table))
    )
    if (
        relative_vertex_error > equivalence_tolerance_m
        or relative_joint_error > equivalence_tolerance_m
    ):
        raise ContractError(
            f"{frame_source.source_key}: object-hand relative geometry errors "
            f"vertices={relative_vertex_error}, joints={relative_joint_error}"
        )
    fingertip_object = joints_object_table[list(FINGERTIP_JOINT_IDS)]
    fingertip_object_world = joints_object_world[list(FINGERTIP_JOINT_IDS)]
    contact_distances_world = tree.query(fingertip_object_world, k=1)[0].astype(
        np.float32
    )
    contact_distances = tree.query(fingertip_object, k=1)[0].astype(np.float32)
    contact_distance_error = float(
        np.max(np.abs(contact_distances_world - contact_distances))
    )
    if contact_distance_error > equivalence_tolerance_m:
        raise ContractError(
            f"{frame_source.source_key}: contact distance transform error "
            f"{contact_distance_error}"
        )
    contacts_world = contact_distances_world < float(contact_threshold_m)
    contacts = contact_distances < float(contact_threshold_m)
    if not np.array_equal(contacts_world, contacts):
        raise ContractError(
            f"{frame_source.source_key}: contact flags changed under table transform"
        )
    contacts = contacts.astype(np.bool_)
    hand_object_distances = tree.query(vertices_object_table, k=1)[0]
    min_hand_object_distance = float(np.min(hand_object_distances))
    trajectory = source.trajectory
    selection = source.selection
    selected_frame = int(selection.selected_frame)
    object_relative_path = (
        Path("object") / "raw_mesh" / trajectory.object_name / "textured_simple.obj"
    ).as_posix()
    hand_payload = {
        "trans": wrist_table.astype(np.float32),
        "rot": global_rot_table.astype(np.float32),
        "mano_pose": local_axis_angle.astype(np.float32, copy=True),
        "mano_betas": trajectory.mano_betas.astype(np.float32, copy=True),
        "scale": 1000.0,
        "contacts": contacts.copy(),
        "joints_3d_table_m": joints_table.astype(np.float32),
        "joint_names": list(_MANO_JOINTS),
    }
    hands = {"left": {}, "right": {}}
    hands[trajectory.handedness] = hand_payload
    record = {
        "object": {
            "name": trajectory.object_name,
            "path": object_relative_path,
            "rel_scale": 1.0,
            "pose": object_table,
        },
        "hand": hands,
        "extra": {
            "dataset": DATASET_NAME,
            "release": SOURCE_RELEASE,
            "toolkit_commit": TOOLKIT_COMMIT,
            "source_key": trajectory.source_key,
            "source_provenance": [
                trajectory.meta_relative_path,
                trajectory.pose_relative_path,
                trajectory.extrinsics_relative_path,
            ],
            "source_meta_path": trajectory.meta_relative_path,
            "source_pose_path": trajectory.pose_relative_path,
            "source_extrinsics_path": trajectory.extrinsics_relative_path,
            "subject_id": trajectory.subject_id,
            "subject_index": trajectory.subject_index,
            "sequence_id": trajectory.sequence_id,
            "sequence_index": trajectory.sequence_index,
            "frame_count": trajectory.frame_count,
            "official_handover_frame": trajectory.official_handover_frame,
            "selected_frame": selected_frame,
            "selection_policy": SELECTION_POLICY,
            "selection_status": selection.status,
            "record_status": "valid",
            "last_supported_frame": int(selection.last_supported_frame),
            "first_airborne_frame": int(selection.first_airborne_frame),
            "selection_uncertainty_interval": [
                int(selection.last_supported_frame),
                int(selection.first_airborne_frame),
            ],
            "support_threshold_m": float(selection_config["support_threshold_m"]),
            "airborne_threshold_m": float(selection_config["airborne_threshold_m"]),
            "persistence_frames": int(selection_config["persistence_frames"]),
            "return_persistence_frames": int(
                selection_config["return_persistence_frames"]
            ),
            "clearance_at_selected_frame_m": float(
                trajectory.support_height_apriltag_m[selected_frame]
                - source.calibration.surface_z_apriltag_m
            ),
            "lift_displacement_at_selected_frame_m": float(
                selection.lift_displacement_m[selected_frame]
            ),
            "initial_surface_residual_m": source.initial_surface_residual_m,
            "coordinate_frame": COORDINATE_FRAME,
            "z_axis_convention": Z_AXIS_CONVENTION,
            "units": "m",
            "table_surface_z_m": 0.0,
            "table_calibration_id": source.calibration.extrinsics_id,
            "table_calibration_method": (
                "per_calibration_trimmed_median_initial_target_mesh_support"
            ),
            "T_table_from_dexycb_world": table_from_world.astype(np.float32),
            "T_dexycb_world_from_table": world_from_table.astype(np.float32),
            "source_object_pose_world": object_world.astype(np.float32),
            "source_hand_global_rot_world": (
                frame_source.native_global_rot.astype(np.float32, copy=True)
            ),
            "source_wrist_world_m": wrist_world.astype(np.float32, copy=True),
            "source_joints_3d_world_m": joints_world.astype(np.float32),
            "camera_serials": list(trajectory.serials),
            "ycb_ids": list(trajectory.ycb_ids),
            "ycb_id": trajectory.ycb_id,
            "ycb_grasp_ind": trajectory.ycb_grasp_ind,
            "handedness_native": trajectory.handedness,
            "mano_calibration": trajectory.mano_calibration,
            "mano_version": "1.2",
            "mano_pose_native_representation": ("global_axis_angle_3+pca_45"),
            "mano_pose_export_representation": (
                "table_global_axis_angle_3+local_axis_angle_45"
            ),
            "mano_translation_native_m": (
                frame_source.native_translation_m.astype(np.float32, copy=True)
            ),
            "mano_pca_coefficients_native": (
                frame_source.native_pca.astype(np.float32, copy=True)
            ),
            "native_common_vertex_max_error_m": vertex_error,
            "native_common_joint_max_error_m": joint_error,
            "table_transform_vertex_max_error_m": transform_vertex_error,
            "table_transform_joint_max_error_m": transform_joint_error,
            "object_hand_relative_vertex_max_error_m": relative_vertex_error,
            "object_hand_relative_joint_max_error_m": relative_joint_error,
            "contact_distance_transform_max_error_m": contact_distance_error,
            "contact_source": "derived",
            "contact_method": "mano_tip_joint_to_posed_object_vertex",
            "contact_fingertip_joint_ids": list(FINGERTIP_JOINT_IDS),
            "contact_threshold_m": float(contact_threshold_m),
            "contact_distances_m": contact_distances.copy(),
            "min_hand_object_vertex_distance_m": min_hand_object_distance,
            "official_splits": trajectory.official_splits,
            "native_split_setup": "s0",
            "native_split": trajectory.official_splits["s0"],
        },
    }
    _validate_liftoff_record(record)
    return PreparedLiftOffRecord(
        source=source,
        record=record,
        contacts=contacts,
        contact_distances_m=contact_distances,
        min_hand_object_vertex_distance_m=min_hand_object_distance,
        native_common_vertex_max_error_m=vertex_error,
        native_common_joint_max_error_m=joint_error,
        table_transform_vertex_max_error_m=transform_vertex_error,
        table_transform_joint_max_error_m=transform_joint_error,
        object_hand_relative_vertex_max_error_m=relative_vertex_error,
        object_hand_relative_joint_max_error_m=relative_joint_error,
        contact_distance_transform_max_error_m=contact_distance_error,
    )


def _finite_array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape or not np.isfinite(array).all():
        raise ContractError(f"{label} must be finite with shape {shape}")
    return array


def _finite_float32_array(value: Any, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = _finite_array(value, shape, label)
    if array.dtype != np.float32:
        raise ContractError(f"{label} must have dtype float32")
    return array


def _validate_liftoff_record(record: dict[str, Any]) -> None:
    if set(record) != {"object", "hand", "extra"}:
        raise ContractError("Lift-off record must contain object, hand, and extra")
    object_info = record["object"]
    if float(object_info.get("rel_scale", -1.0)) != 1.0:
        raise ContractError("DexYCB table-frame rel_scale must be 1.0")
    if not isinstance(object_info.get("name"), str) or not object_info["name"]:
        raise ContractError("object.name must be a non-empty string")
    if not isinstance(object_info.get("path"), str) or not object_info["path"]:
        raise ContractError("object.path must be a non-empty string")
    object_pose = _finite_float32_array(object_info.get("pose"), (4, 4), "object.pose")
    if not np.array_equal(
        object_pose[3], np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    ):
        raise ContractError("object.pose has an invalid homogeneous row")
    object_rotation = object_pose[:3, :3].astype(np.float64)
    if not np.allclose(
        object_rotation.T @ object_rotation,
        np.eye(3),
        atol=1e-5,
        rtol=0.0,
    ) or not np.isclose(np.linalg.det(object_rotation), 1.0, atol=1e-5, rtol=0.0):
        raise ContractError("object.pose rotation is not in SO(3)")
    if set(record["hand"]) != {"left", "right"}:
        raise ContractError("hand must contain exactly left and right entries")
    populated = [side for side in ("left", "right") if record["hand"].get(side)]
    if len(populated) != 1:
        raise ContractError("Exactly one table-frame hand must be populated")
    hand = record["hand"][populated[0]]
    _finite_float32_array(hand.get("trans"), (3,), "hand.trans")
    _finite_float32_array(hand.get("rot"), (3,), "hand.rot")
    _finite_float32_array(hand.get("mano_pose"), (45,), "hand.mano_pose")
    _finite_float32_array(hand.get("mano_betas"), (10,), "hand.mano_betas")
    _finite_float32_array(
        hand.get("joints_3d_table_m"), (21, 3), "hand.joints_3d_table_m"
    )
    if "joints_3d_world_m" in hand:
        raise ContractError(
            "Table-frame hand must not expose world joints as core data"
        )
    contacts = np.asarray(hand.get("contacts"))
    if contacts.shape != (5,) or contacts.dtype != np.bool_:
        raise ContractError("hand.contacts must be bool[5]")
    if list(hand.get("joint_names", [])) != list(_MANO_JOINTS):
        raise ContractError("Unexpected MANO joint order")
    if float(hand.get("scale", -1.0)) != 1000.0:
        raise ContractError("hand.scale must be 1000.0")
    extra = record["extra"]
    if extra.get("dataset") != DATASET_NAME or extra.get("release") != SOURCE_RELEASE:
        raise ContractError("Record dataset release provenance is invalid")
    if extra.get("toolkit_commit") != TOOLKIT_COMMIT:
        raise ContractError("Record toolkit commit provenance is invalid")
    if extra.get("coordinate_frame") != COORDINATE_FRAME:
        raise ContractError("Record coordinate frame is not table")
    if extra.get("z_axis_convention") != Z_AXIS_CONVENTION:
        raise ContractError("Record table z convention is invalid")
    if extra.get("selection_policy") != SELECTION_POLICY:
        raise ContractError("Record lift-off selection policy is invalid")
    if extra.get("selection_status") != "candidate":
        raise ContractError("Valid record selection status must be candidate")
    if extra.get("record_status") != "valid":
        raise ContractError("Valid record status is missing")
    if extra.get("units") != "m" or float(extra.get("table_surface_z_m")) != 0.0:
        raise ContractError("Record table units or surface origin are invalid")
    last_supported = int(extra.get("last_supported_frame"))
    first_airborne = int(extra.get("first_airborne_frame"))
    selected = int(extra.get("selected_frame"))
    if not last_supported < first_airborne or selected != first_airborne:
        raise ContractError("Record lift-off frame bracket is invalid")
    if list(extra.get("selection_uncertainty_interval", [])) != [
        last_supported,
        first_airborne,
    ]:
        raise ContractError("Record selection uncertainty interval is invalid")
    table_from_world = _finite_array(
        extra.get("T_table_from_dexycb_world"),
        (4, 4),
        "extra.T_table_from_dexycb_world",
    )
    world_from_table = _finite_array(
        extra.get("T_dexycb_world_from_table"),
        (4, 4),
        "extra.T_dexycb_world_from_table",
    )
    if not np.allclose(
        table_from_world @ world_from_table,
        np.eye(4),
        atol=2e-6,
        rtol=0.0,
    ):
        raise ContractError("Stored table/world transforms are not inverses")
    _validate_rigid_transform(
        table_from_world,
        label="extra.T_table_from_dexycb_world",
        orthogonality_tolerance=2e-6,
        determinant_tolerance=2e-6,
    )
    _validate_rigid_transform(
        world_from_table,
        label="extra.T_dexycb_world_from_table",
        orthogonality_tolerance=2e-6,
        determinant_tolerance=2e-6,
    )
    if extra.get("handedness_native") != populated[0]:
        raise ContractError("Native handedness differs from populated hand")
    if extra.get("contact_source") != "derived":
        raise ContractError("DexYCB contact source must be labeled derived")
    if tuple(extra.get("contact_fingertip_joint_ids", ())) != FINGERTIP_JOINT_IDS:
        raise ContractError("Record fingertip joint ids are invalid")
    _finite_float32_array(
        extra.get("contact_distances_m"), (5,), "extra.contact_distances_m"
    )
    _finite_float32_array(
        extra.get("source_object_pose_world"),
        (4, 4),
        "extra.source_object_pose_world",
    )
    _finite_float32_array(
        extra.get("source_hand_global_rot_world"),
        (3,),
        "extra.source_hand_global_rot_world",
    )
    _finite_float32_array(
        extra.get("source_wrist_world_m"), (3,), "extra.source_wrist_world_m"
    )
    _finite_float32_array(
        extra.get("source_joints_3d_world_m"),
        (21, 3),
        "extra.source_joints_3d_world_m",
    )


def _table_calibration_row(calibration: TableCalibration) -> dict[str, Any]:
    return {
        "extrinsics_id": calibration.extrinsics_id,
        "sequence_count": calibration.sequence_count,
        "inlier_count": calibration.inlier_count,
        "surface_z_apriltag_m": calibration.surface_z_apriltag_m,
        "preliminary_surface_z_apriltag_m": (
            calibration.preliminary_surface_z_apriltag_m
        ),
        "residual_quantiles_m": calibration.residual_quantiles_m,
        "residual_min_m": calibration.residual_min_m,
        "residual_max_m": calibration.residual_max_m,
        "T_dexycb_world_from_apriltag": (calibration.world_from_apriltag.tolist()),
        "T_table_from_dexycb_world": calibration.table_from_world.tolist(),
        "T_dexycb_world_from_table": calibration.world_from_table.tolist(),
        "coordinate_frame": COORDINATE_FRAME,
        "z_axis_convention": Z_AXIS_CONVENTION,
        "table_surface_z_m": 0.0,
    }


def _source_inventory_row(record: LiftOffRecord) -> dict[str, Any]:
    trajectory = record.trajectory
    selection = record.selection
    return {
        "source_key": trajectory.source_key,
        "subject_id": trajectory.subject_id,
        "subject_index": trajectory.subject_index,
        "sequence_id": trajectory.sequence_id,
        "sequence_index": trajectory.sequence_index,
        "frame_count": trajectory.frame_count,
        "official_handover_frame": trajectory.official_handover_frame,
        "last_supported_frame": selection.last_supported_frame,
        "first_airborne_frame": selection.first_airborne_frame,
        "selected_frame": selection.selected_frame,
        "selection_policy": SELECTION_POLICY,
        "selection_status": selection.status,
        "selection_uncertainty_interval": (
            None
            if selection.last_supported_frame is None
            or selection.first_airborne_frame is None
            else [
                selection.last_supported_frame,
                selection.first_airborne_frame,
            ]
        ),
        "return_to_support_frame": selection.return_to_support_frame,
        "meta_path": trajectory.meta_relative_path,
        "pose_path": trajectory.pose_relative_path,
        "extrinsics_path": trajectory.extrinsics_relative_path,
        "extrinsics_id": trajectory.extrinsics_id,
        "initial_support_apriltag_m": selection.initial_support_apriltag_m,
        "surface_z_apriltag_m": record.calibration.surface_z_apriltag_m,
        "initial_surface_residual_m": record.initial_surface_residual_m,
        "initial_support_range_m": trajectory.initial_support_range_m,
        "max_translation_step_m": trajectory.max_translation_step_m,
        "max_rotation_step_rad": trajectory.max_rotation_step_rad,
        "clearance_at_selected_frame_m": (
            None
            if selection.selected_frame is None
            else float(
                trajectory.support_height_apriltag_m[selection.selected_frame]
                - record.calibration.surface_z_apriltag_m
            )
        ),
        "lift_displacement_at_selected_frame_m": (
            None
            if selection.selected_frame is None
            else float(selection.lift_displacement_m[selection.selected_frame])
        ),
        "ycb_id": trajectory.ycb_id,
        "object_name": trajectory.object_name,
        "handedness": trajectory.handedness,
        "mano_calibration": trajectory.mano_calibration,
        "official_splits": trajectory.official_splits,
        "valid": record.valid,
        "failure_reason": record.failure_reason,
    }


def _trajectory_manifest_row(record: LiftOffRecord) -> dict[str, Any]:
    trajectory = record.trajectory
    return {
        "source_key": trajectory.source_key,
        "support_height_table_m": (
            trajectory.support_height_apriltag_m
            - record.calibration.surface_z_apriltag_m
        ).tolist(),
        "lift_displacement_m": record.selection.lift_displacement_m.tolist(),
    }


def _failure_row(record: LiftOffRecord) -> dict[str, Any]:
    row = _source_inventory_row(record)
    return {
        key: row[key]
        for key in (
            "source_key",
            "subject_id",
            "sequence_id",
            "frame_count",
            "official_handover_frame",
            "last_supported_frame",
            "first_airborne_frame",
            "selected_frame",
            "selection_status",
            "return_to_support_frame",
            "initial_surface_residual_m",
            "initial_support_range_m",
            "ycb_id",
            "object_name",
            "handedness",
            "failure_reason",
        )
    }


def _select_pilot_records(
    valid_records: Sequence[LiftOffRecord],
    *,
    max_records: int,
    required_source_keys: Sequence[str],
) -> list[LiftOffRecord]:
    ordered = sorted(valid_records, key=lambda record: record.trajectory.source_key)
    by_key = {record.trajectory.source_key: record for record in ordered}
    selected: list[LiftOffRecord] = []
    selected_keys: set[str] = set()
    for source_key in required_source_keys:
        if source_key not in by_key:
            raise ContractError(
                f"Required lift-off pilot source key is not valid: {source_key}"
            )
        selected.append(by_key[source_key])
        selected_keys.add(source_key)
    groups = sorted(
        {(record.trajectory.ycb_id, record.trajectory.handedness) for record in ordered}
    )
    if max_records < len(groups):
        raise ContractError(
            f"Pilot max_records={max_records} cannot cover {len(groups)} groups"
        )
    for group in groups:
        if any(
            (record.trajectory.ycb_id, record.trajectory.handedness) == group
            for record in selected
        ):
            continue
        candidate = next(
            record
            for record in ordered
            if (record.trajectory.ycb_id, record.trajectory.handedness) == group
        )
        selected.append(candidate)
        selected_keys.add(candidate.trajectory.source_key)
    for record in ordered:
        if len(selected) >= max_records:
            break
        if record.trajectory.source_key in selected_keys:
            continue
        selected.append(record)
        selected_keys.add(record.trajectory.source_key)
    if len(selected) != max_records:
        raise ContractError(
            f"Requested {max_records} pilot records, selected {len(selected)}"
        )
    return sorted(selected, key=lambda record: record.trajectory.source_key)


def _sensitivity_summary(
    records: Sequence[LiftOffRecord], config: dict[str, Any]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    initial_frames = int(config["selection"]["initial_frames"])
    return_persistence = int(config["selection"]["return_persistence_frames"])
    for variant in config.get("sensitivity", []):
        selected_frames: list[int] = []
        official_delays: list[int] = []
        invalid_hand = 0
        status_counts: Counter[str] = Counter()
        for record in records:
            selection = select_lift_off_event(
                record.trajectory.support_height_apriltag_m,
                initial_frames=initial_frames,
                support_threshold_m=float(variant["support_threshold_m"]),
                airborne_threshold_m=float(variant["airborne_threshold_m"]),
                persistence_frames=int(variant["persistence_frames"]),
                return_persistence_frames=return_persistence,
            )
            status_counts[selection.status] += 1
            if selection.selected_frame is None:
                continue
            selected_frames.append(selection.selected_frame)
            official_delays.append(
                record.trajectory.official_handover_frame - selection.selected_frame
            )
            if not np.any(
                record.trajectory.hand_trajectory[selection.selected_frame] != 0.0
            ):
                invalid_hand += 1
        rows.append(
            {
                "name": variant["name"],
                "support_threshold_m": float(variant["support_threshold_m"]),
                "airborne_threshold_m": float(variant["airborne_threshold_m"]),
                "persistence_frames": int(variant["persistence_frames"]),
                "selection_status_counts": dict(sorted(status_counts.items())),
                "selected_frame_quantiles": _quantile_dict(selected_frames),
                "official_minus_selected_frame_quantiles": _quantile_dict(
                    official_delays
                ),
                "zero_hand_pose_at_candidate_count": invalid_hand,
            }
        )
    return rows


def _summary_payload(
    records: Sequence[LiftOffRecord],
    calibrations: dict[str, TableCalibration],
    inventory: dict[str, Any],
    config: dict[str, Any],
    *,
    mode: str,
    exported_count: int,
    prepared_records: Sequence[PreparedLiftOffRecord] = (),
) -> dict[str, Any]:
    valid = [record for record in records if record.valid]
    selected_frames = [
        int(record.selection.selected_frame)
        for record in records
        if record.selection.selected_frame is not None
    ]
    official_delays = [
        record.trajectory.official_handover_frame - int(record.selection.selected_frame)
        for record in records
        if record.selection.selected_frame is not None
    ]
    bracket_widths = [
        int(record.selection.first_airborne_frame)
        - int(record.selection.last_supported_frame)
        for record in records
        if record.selection.first_airborne_frame is not None
        and record.selection.last_supported_frame is not None
    ]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "dataset": DATASET_NAME,
        "release": SOURCE_RELEASE,
        "toolkit_commit": TOOLKIT_COMMIT,
        "mode": mode,
        "selection_policy": SELECTION_POLICY,
        "coordinate_frame": COORDINATE_FRAME,
        "z_axis_convention": Z_AXIS_CONVENTION,
        "raw_sequence_count": len(records),
        "valid_record_count": len(valid),
        "invalid_record_count": len(records) - len(valid),
        "exported_record_count": exported_count,
        "status_counts": inventory["status_counts"],
        "selected_frame_quantiles": _quantile_dict(selected_frames),
        "official_minus_selected_frame_quantiles": _quantile_dict(official_delays),
        "lift_bracket_width_quantiles": _quantile_dict(bracket_widths),
        "initial_surface_residual_quantiles_m": _quantile_dict(
            [record.initial_surface_residual_m for record in records]
        ),
        "initial_surface_residual_by_calibration": _grouped_residual_summary(
            records, "calibration"
        ),
        "initial_surface_residual_by_object": _grouped_residual_summary(
            records, "object"
        ),
        "initial_surface_residual_by_subject": _grouped_residual_summary(
            records, "subject"
        ),
        "initial_support_range_quantiles_m": _quantile_dict(
            [record.trajectory.initial_support_range_m for record in records]
        ),
        "table_calibration_count": len(calibrations),
        "table_calibrations": [
            _table_calibration_row(calibrations[key]) for key in sorted(calibrations)
        ],
        "sensitivity": _sensitivity_summary(records, config),
    }
    if prepared_records:
        contact_counts = np.sum(
            np.stack([prepared.contacts for prepared in prepared_records]), axis=0
        ).astype(np.int64)
        payload.update(
            {
                "derived_contact_true_counts": contact_counts.tolist(),
                "zero_active_fingertip_contact_count": int(
                    sum(not prepared.contacts.any() for prepared in prepared_records)
                ),
                "max_native_common_vertex_error_m": max(
                    prepared.native_common_vertex_max_error_m
                    for prepared in prepared_records
                ),
                "max_native_common_joint_error_m": max(
                    prepared.native_common_joint_max_error_m
                    for prepared in prepared_records
                ),
                "max_table_transform_vertex_error_m": max(
                    prepared.table_transform_vertex_max_error_m
                    for prepared in prepared_records
                ),
                "max_table_transform_joint_error_m": max(
                    prepared.table_transform_joint_max_error_m
                    for prepared in prepared_records
                ),
                "max_object_hand_relative_vertex_error_m": max(
                    prepared.object_hand_relative_vertex_max_error_m
                    for prepared in prepared_records
                ),
                "max_object_hand_relative_joint_error_m": max(
                    prepared.object_hand_relative_joint_max_error_m
                    for prepared in prepared_records
                ),
                "max_contact_distance_transform_error_m": max(
                    prepared.contact_distance_transform_max_error_m
                    for prepared in prepared_records
                ),
                "max_min_hand_object_vertex_distance_m": max(
                    prepared.min_hand_object_vertex_distance_m
                    for prepared in prepared_records
                ),
            }
        )
    return payload


def _resolved_config_payload(
    config: dict[str, Any],
    *,
    source_root: Path,
    mano_model_root: Path,
    mano_assets: dict[str, dict[str, Any]],
    repository_root: Path,
    mode: str,
    max_records: int | None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "dataset": DATASET_NAME,
        "release": SOURCE_RELEASE,
        "toolkit_commit": TOOLKIT_COMMIT,
        "mode": mode,
        "max_records": max_records,
        "source_root": str(source_root),
        "mano_model_root": str(mano_model_root),
        "mano_assets": mano_assets,
        "config": config,
        "environment": _environment_metadata(repository_root),
    }


def _ensure_new_output_root(output_root: Path) -> Path:
    expanded = output_root.expanduser()
    if expanded.exists() or expanded.is_symlink():
        raise ContractError(f"Output root already exists: {expanded}")
    resolved = expanded.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _reject_legacy_formal_root(output_root: Path, config: dict[str, Any]) -> None:
    processed_value = os.environ.get(str(config["paths"]["processed_root_env"]))
    if processed_value:
        legacy_root = (Path(processed_value).expanduser() / DATASET_NAME).resolve()
        if output_root.expanduser().resolve() == legacy_root:
            raise ContractError(
                "Lift-off/table-frame output must not overwrite the legacy DexYCB root"
            )


def _write_audit_artifact(
    *,
    output_root: Path,
    records: Sequence[LiftOffRecord],
    calibrations: dict[str, TableCalibration],
    inventory: dict[str, Any],
    summary: dict[str, Any],
    resolved_config: dict[str, Any],
) -> None:
    output_root = _ensure_new_output_root(output_root)
    staging_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    )
    try:
        _write_json(staging_root / "dataset_inventory.json", inventory)
        _write_json(
            staging_root / "table_calibration_manifest.json",
            {
                "schema_version": 1,
                "calibrations": [
                    _table_calibration_row(calibrations[key])
                    for key in sorted(calibrations)
                ],
            },
        )
        _write_jsonl(
            staging_root / "source_inventory.jsonl",
            (_source_inventory_row(record) for record in records),
        )
        _write_jsonl(
            staging_root / "selection_manifest.jsonl",
            (
                _source_inventory_row(record)
                for record in records
                if record.selection.selected_frame is not None
            ),
        )
        _write_jsonl(
            staging_root / "trajectory_manifest.jsonl",
            (_trajectory_manifest_row(record) for record in records),
        )
        _write_jsonl(
            staging_root / "failure_manifest.jsonl",
            (_failure_row(record) for record in records if not record.valid),
        )
        _write_json(staging_root / "summary.json", summary)
        _write_json(staging_root / "resolved_config.json", resolved_config)
        os.replace(staging_root, output_root)
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise


def export_liftoff_dataset(
    *,
    repository_root: Path,
    config_path: Path,
    mode: str,
    output_root: Path | None = None,
    max_records: int | None = None,
    confirm_full: bool = False,
    source_root: Path | None = None,
    mano_model_root: Path | None = None,
) -> dict[str, Any]:
    """Run dry-run, audit, pilot, or guarded full table-frame export."""

    if mode not in {"dry-run", "audit", "pilot", "full"}:
        raise ContractError(f"Unsupported lift-off mode: {mode}")
    config = load_liftoff_config(config_path)
    source_root, mano_model_root = resolve_environment_paths(
        config,
        source_root=source_root,
        mano_model_root=mano_model_root,
    )
    if mode == "dry-run":
        if output_root is not None or max_records is not None:
            raise ContractError("Dry-run does not accept output or record limits")
    elif mode == "audit":
        if output_root is None:
            raise ContractError("Audit mode requires --output-root")
        if max_records is not None:
            raise ContractError("Audit mode does not accept --max-records")
        _reject_legacy_formal_root(output_root, config)
    elif mode == "pilot":
        if output_root is None:
            raise ContractError("Pilot mode requires --output-root")
        if max_records is None or max_records <= 0:
            raise ContractError("Pilot mode requires positive --max-records")
        _reject_legacy_formal_root(output_root, config)
    else:
        if not confirm_full:
            raise ContractError("Full mode requires --confirm-full")
        if output_root is None:
            raise ContractError(
                "Full mode requires an explicit approved non-legacy --output-root"
            )
        if max_records is not None:
            raise ContractError("Full mode does not accept --max-records")
        _reject_legacy_formal_root(output_root, config)

    mano_assets = _validate_mano_assets(mano_model_root, config)
    records, calibrations, inventory = inventory_liftoff_dataset(source_root, config)
    valid_records = [record for record in records if record.valid]
    resolved_config = _resolved_config_payload(
        config,
        source_root=source_root,
        mano_model_root=mano_model_root,
        mano_assets=mano_assets,
        repository_root=repository_root,
        mode=mode,
        max_records=max_records,
    )
    if mode == "audit":
        summary = _summary_payload(
            records,
            calibrations,
            inventory,
            config,
            mode=mode,
            exported_count=0,
        )
        assert output_root is not None
        _write_audit_artifact(
            output_root=output_root,
            records=records,
            calibrations=calibrations,
            inventory=inventory,
            summary=summary,
            resolved_config=resolved_config,
        )
        return {**summary, "output_root": str(output_root.expanduser().resolve())}

    if mode == "pilot":
        export_records = _select_pilot_records(
            valid_records,
            max_records=int(max_records),
            required_source_keys=config["pilot"]["required_source_keys"],
        )
    else:
        export_records = sorted(
            valid_records, key=lambda record: record.trajectory.source_key
        )
    normalizer = ManoNormalizer(
        mano_model_root,
        equivalence_tolerance_m=float(config["mano"]["equivalence_tolerance_m"]),
    )
    geometry_cache = ObjectGeometryCache(source_root)
    prepared_records = [
        prepare_liftoff_record(
            record,
            normalizer=normalizer,
            geometry_cache=geometry_cache,
            contact_threshold_m=float(config["contact"]["threshold_m"]),
            equivalence_tolerance_m=float(config["mano"]["equivalence_tolerance_m"]),
            selection_config=config["selection"],
        )
        for record in export_records
    ]
    summary = _summary_payload(
        records,
        calibrations,
        inventory,
        config,
        mode=mode,
        exported_count=len(prepared_records),
        prepared_records=prepared_records,
    )
    if mode == "dry-run":
        return summary

    assert output_root is not None
    output_root = _ensure_new_output_root(output_root)
    staging_root = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.staging-", dir=output_root.parent)
    )
    log_path = staging_root / "dexycb_liftoff_processing.log"
    logger = logging.getLogger("anyscalegrasp.dexycb_liftoff")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        logger.info("Starting %s export with %d records", mode, len(prepared_records))
        asset_rows = _asset_inventory(
            source_root,
            [record.source.trajectory.ycb_id for record in prepared_records],
        )
        copied_assets = _copy_assets(staging_root, asset_rows)
        record_hashes: dict[str, str] = {}
        selection_rows: list[dict[str, Any]] = []
        for prepared in prepared_records:
            trajectory = prepared.source.trajectory
            relative = (
                Path("grasp")
                / trajectory.object_name
                / f"{trajectory.subject_id}__{trajectory.sequence_id}.npy"
            )
            path = staging_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, prepared.record, allow_pickle=True)
            digest = _sha256_file(path)
            record_hashes[relative.as_posix()] = digest
            row = _source_inventory_row(prepared.source)
            row.update(
                {
                    "record_path": relative.as_posix(),
                    "record_sha256": digest,
                    "contacts": prepared.contacts.tolist(),
                    "contact_distances_m": prepared.contact_distances_m.tolist(),
                    "min_hand_object_vertex_distance_m": (
                        prepared.min_hand_object_vertex_distance_m
                    ),
                    "native_common_vertex_max_error_m": (
                        prepared.native_common_vertex_max_error_m
                    ),
                    "native_common_joint_max_error_m": (
                        prepared.native_common_joint_max_error_m
                    ),
                    "table_transform_vertex_max_error_m": (
                        prepared.table_transform_vertex_max_error_m
                    ),
                    "table_transform_joint_max_error_m": (
                        prepared.table_transform_joint_max_error_m
                    ),
                    "object_hand_relative_vertex_max_error_m": (
                        prepared.object_hand_relative_vertex_max_error_m
                    ),
                    "object_hand_relative_joint_max_error_m": (
                        prepared.object_hand_relative_joint_max_error_m
                    ),
                    "contact_distance_transform_max_error_m": (
                        prepared.contact_distance_transform_max_error_m
                    ),
                }
            )
            selection_rows.append(row)
        manifest_root = staging_root / "manifest"
        _write_json(manifest_root / "dataset_inventory.json", inventory)
        _write_json(
            manifest_root / "table_calibration_manifest.json",
            {
                "schema_version": 1,
                "calibrations": [
                    _table_calibration_row(calibrations[key])
                    for key in sorted(calibrations)
                ],
            },
        )
        _write_jsonl(
            manifest_root / "source_inventory.jsonl",
            (_source_inventory_row(record) for record in records),
        )
        _write_jsonl(manifest_root / "selection_manifest.jsonl", selection_rows)
        _write_jsonl(
            manifest_root / "failure_manifest.jsonl",
            (_failure_row(record) for record in records if not record.valid),
        )
        _write_json(
            manifest_root / "object_manifest.json",
            {
                "schema_version": 1,
                "assets": copied_assets,
                "asset_file_count": len(copied_assets),
                "asset_total_bytes": int(
                    sum(row["size_bytes"] for row in copied_assets)
                ),
            },
        )
        _write_json(
            manifest_root / "record_sha256.json",
            {"schema_version": 1, "records": dict(sorted(record_hashes.items()))},
        )
        summary.update(
            {
                "copied_asset_file_count": len(copied_assets),
                "copied_asset_bytes": int(
                    sum(row["size_bytes"] for row in copied_assets)
                ),
                "producer": resolved_config["environment"]["producer"],
            }
        )
        _write_json(manifest_root / "summary.json", summary)
        _write_json(
            staging_root / "dexycb_liftoff_preprocessing_cfg.json", resolved_config
        )
        logger.info("Finished export with %d records", len(prepared_records))
        handler.flush()
        os.replace(staging_root, output_root)
        return {**summary, "output_root": str(output_root)}
    except Exception:
        logger.exception("Lift-off export failed")
        handler.flush()
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def _records_equal(expected: Any, actual: Any, label: str = "record") -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise ContractError(f"{label} dictionary keys differ")
        for key in expected:
            _records_equal(expected[key], actual[key], f"{label}.{key}")
        return
    if isinstance(expected, (list, tuple)):
        if len(expected) != len(actual):
            raise ContractError(f"{label} sequence length differs")
        for index, (left, right) in enumerate(zip(expected, actual)):
            _records_equal(left, right, f"{label}[{index}]")
        return
    if isinstance(expected, np.ndarray) or isinstance(actual, np.ndarray):
        left = np.asarray(expected)
        right = np.asarray(actual)
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ContractError(f"{label} array shape/dtype differs")
        if np.issubdtype(left.dtype, np.floating):
            equal = np.array_equal(left, right, equal_nan=False)
        else:
            equal = np.array_equal(left, right)
        if not equal:
            raise ContractError(f"{label} array values differ")
        return
    if expected != actual:
        raise ContractError(f"{label} differs: {expected!r} != {actual!r}")


def validate_liftoff_export(
    *,
    output_root: Path,
    config_path: Path,
    source_root: Path | None = None,
    mano_model_root: Path | None = None,
) -> dict[str, Any]:
    """Independently validate a pilot or full lift-off/table-frame artifact."""

    expanded = output_root.expanduser()
    if expanded.is_symlink():
        raise ContractError(f"Output root must not be a symlink: {expanded}")
    output_root = expanded.resolve()
    if not output_root.is_dir():
        raise ContractError(f"Output root does not exist: {output_root}")
    config = load_liftoff_config(config_path)
    source_root, mano_model_root = resolve_environment_paths(
        config,
        source_root=source_root,
        mano_model_root=mano_model_root,
    )
    mano_assets = _validate_mano_assets(mano_model_root, config)
    if any(path.is_symlink() for path in output_root.rglob("*")):
        raise ContractError("Lift-off output contains symlinks")
    records, calibrations, inventory = inventory_liftoff_dataset(source_root, config)
    by_key = {record.trajectory.source_key: record for record in records}
    manifest_root = output_root / "manifest"
    required_files = (
        output_root / "dexycb_liftoff_preprocessing_cfg.json",
        output_root / "dexycb_liftoff_processing.log",
        manifest_root / "dataset_inventory.json",
        manifest_root / "table_calibration_manifest.json",
        manifest_root / "source_inventory.jsonl",
        manifest_root / "selection_manifest.jsonl",
        manifest_root / "failure_manifest.jsonl",
        manifest_root / "object_manifest.json",
        manifest_root / "record_sha256.json",
        manifest_root / "summary.json",
    )
    missing_files = [str(path) for path in required_files if not path.is_file()]
    if missing_files:
        raise ContractError(f"Lift-off output is missing files: {missing_files}")
    processing_config = json.loads(
        (output_root / "dexycb_liftoff_preprocessing_cfg.json").read_text()
    )
    artifact_mode = processing_config.get("mode")
    if artifact_mode not in {"pilot", "full"}:
        raise ContractError("Validator accepts only pilot or full artifacts")
    if processing_config.get("config") != config:
        raise ContractError("Stored resolved config differs from requested config")
    if processing_config.get("source_root") != str(source_root):
        raise ContractError("Stored source root differs from resolved source root")
    if processing_config.get("mano_model_root") != str(mano_model_root):
        raise ContractError("Stored MANO root differs from resolved MANO root")
    if processing_config.get("mano_assets") != mano_assets:
        raise ContractError("Stored MANO asset provenance differs")
    producer_state = processing_config.get("environment", {}).get("producer")
    if not isinstance(producer_state, dict) or not producer_state.get("commit"):
        raise ContractError("Stored producer version provenance is incomplete")
    summary = json.loads((manifest_root / "summary.json").read_text())
    stored_inventory = json.loads(
        (manifest_root / "dataset_inventory.json").read_text()
    )
    if stored_inventory != inventory:
        raise ContractError("Dataset inventory differs from recomputation")
    source_inventory = _read_jsonl(manifest_root / "source_inventory.jsonl")
    selections = _read_jsonl(manifest_root / "selection_manifest.jsonl")
    failures = _read_jsonl(manifest_root / "failure_manifest.jsonl")
    record_hashes = json.loads((manifest_root / "record_sha256.json").read_text())[
        "records"
    ]
    object_assets = json.loads((manifest_root / "object_manifest.json").read_text())[
        "assets"
    ]
    if len(source_inventory) != len(records):
        raise ContractError("Source inventory count differs from recomputed inventory")
    expected_source_rows = {
        record.trajectory.source_key: _source_inventory_row(record)
        for record in records
    }
    for row in source_inventory:
        expected = expected_source_rows.get(row["source_key"])
        if expected is None or row != expected:
            raise ContractError(
                f"Source inventory provenance mismatch: {row['source_key']}"
            )
    expected_failure_rows = {
        record.trajectory.source_key: _failure_row(record)
        for record in records
        if not record.valid
    }
    if {row["source_key"]: row for row in failures} != expected_failure_rows:
        raise ContractError("Failure manifest differs from recomputed policy")
    if len({row["source_key"] for row in selections}) != len(selections):
        raise ContractError("Selection manifest contains duplicate source keys")
    if len({row["record_path"] for row in selections}) != len(selections):
        raise ContractError("Selection manifest contains duplicate record paths")
    if artifact_mode == "pilot":
        max_records = processing_config.get("max_records")
        if not isinstance(max_records, int) or max_records <= 0:
            raise ContractError("Pilot artifact has an invalid max_records")
        expected_export_records = _select_pilot_records(
            [record for record in records if record.valid],
            max_records=max_records,
            required_source_keys=config["pilot"]["required_source_keys"],
        )
    else:
        if processing_config.get("max_records") is not None:
            raise ContractError("Full artifact must not store max_records")
        expected_export_records = sorted(
            (record for record in records if record.valid),
            key=lambda record: record.trajectory.source_key,
        )
    expected_selection_keys = {
        record.trajectory.source_key for record in expected_export_records
    }
    if {row["source_key"] for row in selections} != expected_selection_keys:
        raise ContractError("Exported record subset differs from deterministic policy")
    if {row["record_path"] for row in selections} != set(record_hashes):
        raise ContractError("Selection and record hash manifests differ")
    discovered_records = {
        path.relative_to(output_root).as_posix()
        for path in (output_root / "grasp").rglob("*.npy")
        if path.is_file()
    }
    if discovered_records != set(record_hashes):
        raise ContractError("On-disk records differ from record manifest")
    expected_asset_rows = _asset_inventory(
        source_root,
        [record.trajectory.ycb_id for record in expected_export_records],
    )
    expected_copied_assets = []
    for expected_row in expected_asset_rows:
        copied_row = dict(expected_row)
        copied_row.update(
            {
                "output_sha256": expected_row["source_sha256"],
                "output_size_bytes": expected_row["size_bytes"],
                "hardlink": False,
            }
        )
        expected_copied_assets.append(copied_row)
    if object_assets != expected_copied_assets:
        raise ContractError("Object asset manifest differs from deterministic export")
    discovered_assets = {
        path.relative_to(output_root).as_posix()
        for path in (output_root / "object").rglob("*")
        if path.is_file()
    }
    if discovered_assets != {
        row["output_relative_path"] for row in expected_copied_assets
    }:
        raise ContractError("On-disk object assets differ from object manifest")
    for row in object_assets:
        source_path = Path(row["source_path"])
        output_path = _resolve_relative_under(
            output_root, row["output_relative_path"], "Object output path"
        )
        if _sha256_file(source_path) != row["source_sha256"]:
            raise ContractError(f"Source asset hash drift: {source_path}")
        if _sha256_file(output_path) != row["output_sha256"]:
            raise ContractError(f"Output asset hash mismatch: {output_path}")
        source_stat = source_path.stat()
        output_stat = output_path.stat()
        if (
            source_stat.st_dev == output_stat.st_dev
            and source_stat.st_ino == output_stat.st_ino
        ):
            raise ContractError(f"Output asset is a hardlink: {output_path}")
    normalizer = ManoNormalizer(
        mano_model_root,
        equivalence_tolerance_m=float(config["mano"]["equivalence_tolerance_m"]),
    )
    geometry_cache = ObjectGeometryCache(source_root)
    max_record_error = 0.0
    prepared_records: list[PreparedLiftOffRecord] = []
    for selection_row in selections:
        source = by_key.get(selection_row["source_key"])
        if source is None or not source.valid:
            raise ContractError("Selection references invalid source")
        relative = selection_row["record_path"]
        record_path = _resolve_relative_under(output_root, relative, "Record path")
        digest = _sha256_file(record_path)
        if (
            digest != record_hashes[relative]
            or digest != selection_row["record_sha256"]
        ):
            raise ContractError(f"Record hash mismatch: {record_path}")
        actual = np.load(record_path, allow_pickle=True).item()
        _validate_liftoff_record(actual)
        prepared = prepare_liftoff_record(
            source,
            normalizer=normalizer,
            geometry_cache=geometry_cache,
            contact_threshold_m=float(config["contact"]["threshold_m"]),
            equivalence_tolerance_m=float(config["mano"]["equivalence_tolerance_m"]),
            selection_config=config["selection"],
        )
        _records_equal(prepared.record, actual)
        expected_selection_row = _source_inventory_row(source)
        expected_selection_row.update(
            {
                "record_path": relative,
                "record_sha256": digest,
                "contacts": prepared.contacts.tolist(),
                "contact_distances_m": prepared.contact_distances_m.tolist(),
                "min_hand_object_vertex_distance_m": (
                    prepared.min_hand_object_vertex_distance_m
                ),
                "native_common_vertex_max_error_m": (
                    prepared.native_common_vertex_max_error_m
                ),
                "native_common_joint_max_error_m": (
                    prepared.native_common_joint_max_error_m
                ),
                "table_transform_vertex_max_error_m": (
                    prepared.table_transform_vertex_max_error_m
                ),
                "table_transform_joint_max_error_m": (
                    prepared.table_transform_joint_max_error_m
                ),
                "object_hand_relative_vertex_max_error_m": (
                    prepared.object_hand_relative_vertex_max_error_m
                ),
                "object_hand_relative_joint_max_error_m": (
                    prepared.object_hand_relative_joint_max_error_m
                ),
                "contact_distance_transform_max_error_m": (
                    prepared.contact_distance_transform_max_error_m
                ),
            }
        )
        if selection_row != expected_selection_row:
            raise ContractError(
                f"Selection manifest metrics differ: {source.trajectory.source_key}"
            )
        prepared_records.append(prepared)
        max_record_error = max(
            max_record_error,
            prepared.native_common_vertex_max_error_m,
            prepared.native_common_joint_max_error_m,
            prepared.table_transform_vertex_max_error_m,
            prepared.table_transform_joint_max_error_m,
        )
    expected_summary = _summary_payload(
        records,
        calibrations,
        inventory,
        config,
        mode=str(artifact_mode),
        exported_count=len(prepared_records),
        prepared_records=prepared_records,
    )
    expected_summary.update(
        {
            "copied_asset_file_count": len(expected_copied_assets),
            "copied_asset_bytes": int(
                sum(row["size_bytes"] for row in expected_copied_assets)
            ),
            "producer": producer_state,
        }
    )
    if summary != expected_summary:
        raise ContractError("Summary differs from complete recomputation")
    calibration_manifest = json.loads(
        (manifest_root / "table_calibration_manifest.json").read_text()
    )["calibrations"]
    expected_calibrations = [
        _table_calibration_row(calibrations[key]) for key in sorted(calibrations)
    ]
    if calibration_manifest != expected_calibrations:
        raise ContractError("Table calibration manifest differs from recomputation")
    return {
        "output_root": str(output_root),
        "artifact_mode": artifact_mode,
        "producer_commit": producer_state["commit"],
        "record_count": len(selections),
        "failure_count": len(failures),
        "asset_file_count": len(object_assets),
        "table_calibration_count": len(calibrations),
        "max_record_equivalence_error_m": max_record_error,
        "symlink_count": 0,
        "hardlink_count": 0,
        "recomputed_status_counts": inventory["status_counts"],
    }
