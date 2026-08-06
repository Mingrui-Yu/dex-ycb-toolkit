"""Export DexYCB handover frames as AnyScaleGrasp formatted records.

The producer operates only on sequence-level ``meta.yml`` and ``pose.npz``
files. Camera images, depth, segmentation, and per-camera labels are neither
required nor accessed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch
import trimesh
import yaml
from manopth.manolayer import ManoLayer
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dex_ycb_toolkit.dex_ycb import (
    _BOP_EVAL_SUBSAMPLING_FACTOR,
    _MANO_JOINTS,
    _SERIALS,
    _SUBJECTS,
    _YCB_CLASSES,
)

DATASET_NAME = "DexYCB"
SOURCE_RELEASE = "20210415"
TOOLKIT_COMMIT = "64551b001d360ad83bc383157a559ec248fb9100"
SELECTION_POLICY = "official_handover_eval_keyframe"
FINGERTIP_JOINT_IDS = (4, 8, 12, 16, 20)
ASSET_FILENAMES = (
    "textured_simple.obj",
    "textured_simple.obj.mtl",
    "texture_map.png",
)


class ContractError(RuntimeError):
    """Raised when source data or output violates the pinned contract."""


@dataclass(frozen=True)
class SequenceRecord:
    """Sequence-level source record after metadata and pose validation."""

    subject_id: str
    subject_index: int
    sequence_id: str
    sequence_index: int
    source_key: str
    meta_relative_path: str
    pose_relative_path: str
    frame_count: int
    selected_frame: int
    serials: tuple[str, ...]
    ycb_ids: tuple[int, ...]
    ycb_grasp_ind: int
    ycb_id: int
    object_name: str
    handedness: str
    mano_calibration: str
    mano_betas: np.ndarray
    native_global_rot: np.ndarray
    native_pca: np.ndarray
    native_translation_m: np.ndarray
    object_quaternion_xyzw: np.ndarray
    object_translation_m: np.ndarray
    official_splits: dict[str, Any]
    valid: bool
    failure_reason: str | None


@dataclass(frozen=True)
class PreparedRecord:
    """Formatted record plus validation values used by manifests."""

    source: SequenceRecord
    record: dict[str, Any]
    contact_distances_m: np.ndarray
    contacts: np.ndarray
    min_hand_object_vertex_distance_m: float
    native_common_vertex_max_error_m: float
    native_common_joint_max_error_m: float


def load_config(path: Path) -> dict[str, Any]:
    """Load and minimally validate the producer JSON configuration."""

    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if int(config.get("schema_version", -1)) != 1:
        raise ContractError("Unsupported config schema_version")
    if config.get("dataset") != DATASET_NAME:
        raise ContractError(f"Config dataset must be {DATASET_NAME}")
    if config.get("release") != SOURCE_RELEASE:
        raise ContractError(f"Config release must be {SOURCE_RELEASE}")
    if config.get("toolkit_commit") != TOOLKIT_COMMIT:
        raise ContractError(f"Config toolkit_commit must be {TOOLKIT_COMMIT}")
    if config["selection"]["policy"] != SELECTION_POLICY:
        raise ContractError(f"Selection policy must be {SELECTION_POLICY}")
    if int(config["selection"]["bop_subsampling_factor"]) != int(
        _BOP_EVAL_SUBSAMPLING_FACTOR
    ):
        raise ContractError(
            "Configured BOP subsampling factor differs from pinned toolkit"
        )
    if config["mano"]["version"] != "1.2":
        raise ContractError("DexYCB export requires MANO v1.2")
    if float(config["mano"]["equivalence_tolerance_m"]) <= 0.0:
        raise ContractError("MANO equivalence tolerance must be positive")
    if tuple(config["contact"]["fingertip_joint_ids"]) != FINGERTIP_JOINT_IDS:
        raise ContractError(
            "Configured fingertip joint ids differ from the output contract"
        )
    if float(config["contact"]["threshold_m"]) <= 0.0:
        raise ContractError("Contact threshold must be positive")
    return config


def resolve_environment_paths(
    config: dict[str, Any],
    *,
    source_root: Path | None = None,
    mano_model_root: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve source and MANO paths from arguments or configured env vars."""

    source_env = str(config["paths"]["source_env"])
    mano_env = str(config["paths"]["mano_model_env"])
    if source_root is None:
        source_value = os.environ.get(source_env)
        if not source_value:
            raise ContractError(f"Environment variable {source_env} is not set")
        source_root = Path(source_value)
    if mano_model_root is None:
        mano_value = os.environ.get(mano_env)
        if not mano_value:
            raise ContractError(f"Environment variable {mano_env} is not set")
        mano_model_root = Path(mano_value)
    source_root = source_root.expanduser().resolve()
    mano_model_root = mano_model_root.expanduser().resolve()
    if not source_root.is_dir():
        raise ContractError(f"DexYCB source root does not exist: {source_root}")
    if not mano_model_root.is_dir():
        raise ContractError(f"MANO model root does not exist: {mano_model_root}")
    return source_root, mano_model_root


def official_handover_frame(frame_count: int) -> int:
    """Return the last frame used by the pinned official grasp target rule."""

    if frame_count <= 0:
        raise ContractError(f"frame_count must be positive, got {frame_count}")
    last_frame = frame_count - 1
    return (last_frame // _BOP_EVAL_SUBSAMPLING_FACTOR) * _BOP_EVAL_SUBSAMPLING_FACTOR


def official_split_membership(
    subject_index: int,
    sequence_index: int,
) -> dict[str, Any]:
    """Return physical-record membership for the four official setups."""

    if not 0 <= subject_index < len(_SUBJECTS):
        raise ContractError(f"Invalid subject index: {subject_index}")
    if not 0 <= sequence_index < 100:
        raise ContractError(f"Invalid sequence index: {sequence_index}")

    if sequence_index % 5 != 4:
        s0 = "train"
    elif subject_index < 2:
        s0 = "val"
    else:
        s0 = "test"

    if subject_index in (0, 1, 2, 3, 4, 5, 9):
        s1 = "train"
    elif subject_index == 6:
        s1 = "val"
    else:
        s1 = "test"

    grasp_group = sequence_index // 5
    if grasp_group in (3, 19):
        s3 = "val"
    elif grasp_group in (7, 11, 15):
        s3 = "test"
    else:
        s3 = "train"

    return {
        "s0": s0,
        "s1": s1,
        "s2": {
            "kind": "view_dependent",
            "train_serials": list(_SERIALS[:6]),
            "val_serials": [_SERIALS[6]],
            "test_serials": [_SERIALS[7]],
        },
        "s3": s3,
    }


def object_pose_matrix(
    quaternion_xyzw: np.ndarray, translation_m: np.ndarray
) -> np.ndarray:
    """Build ``T_world_from_object`` from DexYCB quaternion and translation."""

    quaternion_xyzw = np.asarray(quaternion_xyzw, dtype=np.float64).reshape(4)
    translation_m = np.asarray(translation_m, dtype=np.float64).reshape(3)
    if not np.isfinite(quaternion_xyzw).all() or not np.isfinite(translation_m).all():
        raise ContractError("Object pose contains NaN or Inf")
    quaternion_norm = float(np.linalg.norm(quaternion_xyzw))
    if not np.isclose(quaternion_norm, 1.0, atol=1e-5):
        raise ContractError(f"Object quaternion norm is {quaternion_norm}, expected 1")
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = (
        Rotation.from_quat(quaternion_xyzw).as_matrix().astype(np.float32)
    )
    transform[:3, 3] = translation_m.astype(np.float32)
    return transform


def _load_mano_betas(
    source_root: Path,
    calibration_name: str,
    cache: dict[str, np.ndarray],
) -> np.ndarray:
    if calibration_name in cache:
        return cache[calibration_name].copy()
    path = source_root / "calibration" / f"mano_{calibration_name}" / "mano.yml"
    if not path.is_file():
        raise ContractError(f"Missing MANO calibration: {path}")
    with path.open("r", encoding="utf-8") as stream:
        payload = yaml.safe_load(stream)
    betas = np.asarray(payload.get("betas"), dtype=np.float32)
    if betas.shape != (10,) or not np.isfinite(betas).all():
        raise ContractError(f"Invalid MANO betas in {path}: shape={betas.shape}")
    cache[calibration_name] = betas.copy()
    return betas.copy()


def _validate_pose_arrays(
    pose_path: Path,
    meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(pose_path, allow_pickle=False) as payload:
        if set(payload.files) != {"pose_y", "pose_m"}:
            raise ContractError(
                f"Unexpected pose keys in {pose_path}: {sorted(payload.files)}"
            )
        pose_y = payload["pose_y"].copy()
        pose_m = payload["pose_m"].copy()
    frame_count = int(meta["num_frames"])
    expected_y = (frame_count, len(meta["ycb_ids"]), 7)
    expected_m = (frame_count, len(meta["mano_sides"]), 51)
    if pose_y.shape != expected_y:
        raise ContractError(f"{pose_path}: pose_y {pose_y.shape} != {expected_y}")
    if pose_m.shape != expected_m:
        raise ContractError(f"{pose_path}: pose_m {pose_m.shape} != {expected_m}")
    if pose_y.dtype != np.float32 or pose_m.dtype != np.float32:
        raise ContractError(
            f"{pose_path}: expected float32, got pose_y={pose_y.dtype}, pose_m={pose_m.dtype}"
        )
    if not np.isfinite(pose_y).all() or not np.isfinite(pose_m).all():
        raise ContractError(f"{pose_path}: pose arrays contain NaN or Inf")
    return pose_y, pose_m


def inventory_dataset(
    source_root: Path,
    config: dict[str, Any],
) -> tuple[list[SequenceRecord], dict[str, Any]]:
    """Read and validate the complete trajectory-only DexYCB source root."""

    source_root = source_root.resolve()
    expected_subjects = tuple(config["expected"]["subjects"])
    if expected_subjects != tuple(_SUBJECTS):
        raise ContractError("Config subject list differs from pinned toolkit constants")

    calibration_cache: dict[str, np.ndarray] = {}
    records: list[SequenceRecord] = []
    frame_counts: Counter[int] = Counter()
    target_counts: Counter[int] = Counter()
    side_counts: Counter[str] = Counter()
    for subject_index, subject_id in enumerate(expected_subjects):
        subject_dir = source_root / subject_id
        if not subject_dir.is_dir():
            raise ContractError(f"Missing subject directory: {subject_dir}")
        sequence_dirs = sorted(path for path in subject_dir.iterdir() if path.is_dir())
        if len(sequence_dirs) != int(config["expected"]["sequences_per_subject"]):
            raise ContractError(
                f"{subject_id}: expected 100 sequence directories, found {len(sequence_dirs)}"
            )

        for sequence_index, sequence_dir in enumerate(sequence_dirs):
            meta_path = sequence_dir / "meta.yml"
            pose_path = sequence_dir / "pose.npz"
            if not meta_path.is_file() or not pose_path.is_file():
                raise ContractError(
                    f"Missing meta.yml or pose.npz under {sequence_dir}"
                )
            with meta_path.open("r", encoding="utf-8") as stream:
                meta = yaml.safe_load(stream)
            required_meta = {
                "serials",
                "num_frames",
                "ycb_ids",
                "ycb_grasp_ind",
                "mano_sides",
                "mano_calib",
            }
            missing_meta = sorted(required_meta - set(meta))
            if missing_meta:
                raise ContractError(f"{meta_path}: missing keys {missing_meta}")
            serials = tuple(str(value) for value in meta["serials"])
            if serials != tuple(_SERIALS):
                raise ContractError(
                    f"{meta_path}: camera serials differ from pinned constants"
                )
            if len(meta["mano_sides"]) != 1 or len(meta["mano_calib"]) != 1:
                raise ContractError(f"{meta_path}: expected exactly one MANO hand")
            handedness = str(meta["mano_sides"][0])
            if handedness not in {"left", "right"}:
                raise ContractError(f"{meta_path}: invalid handedness {handedness}")

            pose_y, pose_m = _validate_pose_arrays(pose_path, meta)
            frame_count = int(meta["num_frames"])
            selected_frame = official_handover_frame(frame_count)
            grasp_index = int(meta["ycb_grasp_ind"])
            ycb_ids = tuple(int(value) for value in meta["ycb_ids"])
            if not 0 <= grasp_index < len(ycb_ids):
                raise ContractError(f"{meta_path}: invalid ycb_grasp_ind {grasp_index}")
            ycb_id = ycb_ids[grasp_index]
            if ycb_id not in _YCB_CLASSES:
                raise ContractError(f"{meta_path}: unknown YCB id {ycb_id}")

            selected_object = pose_y[selected_frame, grasp_index]
            object_pose_matrix(selected_object[:4], selected_object[4:])
            selected_hand = pose_m[selected_frame, 0]
            valid = bool(np.any(selected_hand != 0.0))
            failure_reason = (
                None if valid else "zero_hand_pose_at_official_handover_frame"
            )
            calibration_name = str(meta["mano_calib"][0])
            betas = _load_mano_betas(source_root, calibration_name, calibration_cache)
            source_key = f"{subject_id}/{sequence_dir.name}"
            record = SequenceRecord(
                subject_id=subject_id,
                subject_index=subject_index,
                sequence_id=sequence_dir.name,
                sequence_index=sequence_index,
                source_key=source_key,
                meta_relative_path=meta_path.relative_to(source_root).as_posix(),
                pose_relative_path=pose_path.relative_to(source_root).as_posix(),
                frame_count=frame_count,
                selected_frame=selected_frame,
                serials=serials,
                ycb_ids=ycb_ids,
                ycb_grasp_ind=grasp_index,
                ycb_id=ycb_id,
                object_name=_YCB_CLASSES[ycb_id],
                handedness=handedness,
                mano_calibration=calibration_name,
                mano_betas=betas,
                native_global_rot=selected_hand[:3].astype(np.float32, copy=True),
                native_pca=selected_hand[3:48].astype(np.float32, copy=True),
                native_translation_m=selected_hand[48:51].astype(np.float32, copy=True),
                object_quaternion_xyzw=selected_object[:4].astype(
                    np.float32, copy=True
                ),
                object_translation_m=selected_object[4:].astype(np.float32, copy=True),
                official_splits=official_split_membership(
                    subject_index, sequence_index
                ),
                valid=valid,
                failure_reason=failure_reason,
            )
            records.append(record)
            frame_counts[frame_count] += 1
            target_counts[ycb_id] += 1
            side_counts[handedness] += 1

    if len(records) != int(config["expected"]["physical_sequences"]):
        raise ContractError(f"Expected 1000 records, found {len(records)}")
    source_keys = [record.source_key for record in records]
    if len(source_keys) != len(set(source_keys)):
        raise ContractError("Duplicate sequence source keys detected")

    inventory = {
        "schema_version": 1,
        "dataset": DATASET_NAME,
        "release": SOURCE_RELEASE,
        "toolkit_commit": TOOLKIT_COMMIT,
        "source_root": str(source_root),
        "subject_count": len(expected_subjects),
        "sequence_count": len(records),
        "meta_file_access_count": len(records),
        "pose_file_access_count": len(records),
        "visual_or_per_camera_file_access_count": 0,
        "source_access_policy": "sequence_meta_and_pose_only",
        "valid_handover_count": sum(record.valid for record in records),
        "invalid_handover_count": sum(not record.valid for record in records),
        "total_temporal_frames": int(sum(record.frame_count for record in records)),
        "frame_count_distribution": {
            str(key): value for key, value in sorted(frame_counts.items())
        },
        "handedness_counts": dict(sorted(side_counts.items())),
        "target_counts": {
            str(key): value for key, value in sorted(target_counts.items())
        },
        "source_model_directory_count": len(
            [
                path
                for path in (source_root / "models").resolve().iterdir()
                if path.is_dir()
            ]
        ),
        "source_model_directory_names": sorted(
            path.name
            for path in (source_root / "models").resolve().iterdir()
            if path.is_dir()
        ),
        "target_object_count": len(target_counts),
        "target_object_names": sorted(_YCB_CLASSES[ycb_id] for ycb_id in target_counts),
    }
    _validate_inventory_contract(inventory, config)
    return records, inventory


def _validate_inventory_contract(
    inventory: dict[str, Any], config: dict[str, Any]
) -> None:
    expected = config["expected"]
    scalar_fields = {
        "subject_count": len(expected["subjects"]),
        "sequence_count": int(expected["physical_sequences"]),
        "meta_file_access_count": int(expected["physical_sequences"]),
        "pose_file_access_count": int(expected["physical_sequences"]),
        "visual_or_per_camera_file_access_count": 0,
        "valid_handover_count": int(expected["valid_handover_records"]),
        "invalid_handover_count": int(expected["invalid_handover_records"]),
        "total_temporal_frames": int(expected["total_temporal_frames"]),
        "source_model_directory_count": int(expected["source_model_directories"]),
        "target_object_count": int(expected["target_objects"]),
    }
    for field, expected_value in scalar_fields.items():
        if inventory[field] != expected_value:
            raise ContractError(
                f"Inventory field {field}={inventory[field]} != expected {expected_value}"
            )
    expected_sides = {
        str(key): int(value) for key, value in expected["handedness_counts"].items()
    }
    if inventory["handedness_counts"] != expected_sides:
        raise ContractError(
            f"Handedness counts {inventory['handedness_counts']} != expected {expected_sides}"
        )
    expected_targets = {
        str(key): int(value) for key, value in expected["target_counts"].items()
    }
    if inventory["target_counts"] != expected_targets:
        raise ContractError(
            f"Target counts {inventory['target_counts']} != expected {expected_targets}"
        )
    expected_model_names = sorted(_YCB_CLASSES.values())
    if inventory["source_model_directory_names"] != expected_model_names:
        raise ContractError(
            "Source model directory names differ from pinned YCB classes"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_mano_assets(
    mano_model_root: Path,
    config: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    expected_hashes = config["mano"]["model_sha256"]
    for side in ("left", "right"):
        filename = f"MANO_{side.upper()}.pkl"
        path = mano_model_root / filename
        if not path.is_file():
            raise ContractError(f"Missing MANO model: {path}")
        digest = _sha256_file(path)
        expected = str(expected_hashes[side])
        if digest != expected:
            raise ContractError(f"{filename} SHA-256 {digest} != expected {expected}")
        manifest[side] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": digest,
        }
    return manifest


class ManoNormalizer:
    """Reconstruct native DexYCB MANO and emit the common wrist-centered form."""

    def __init__(
        self,
        mano_model_root: Path,
        equivalence_tolerance_m: float,
    ) -> None:
        self.mano_model_root = mano_model_root
        self.equivalence_tolerance_m = float(equivalence_tolerance_m)
        self._layers: dict[str, tuple[ManoLayer, ManoLayer]] = {}

    def _get_layers(
        self,
        side: str,
    ) -> tuple[ManoLayer, ManoLayer]:
        if side not in self._layers:
            native = ManoLayer(
                center_idx=None,
                flat_hand_mean=False,
                ncomps=45,
                side=side,
                mano_root=str(self.mano_model_root),
                use_pca=True,
                root_rot_mode="axisang",
                joint_rot_mode="axisang",
            )
            common = ManoLayer(
                center_idx=0,
                flat_hand_mean=True,
                ncomps=45,
                side=side,
                mano_root=str(self.mano_model_root),
                use_pca=False,
                root_rot_mode="axisang",
                joint_rot_mode="axisang",
            )
            native.eval()
            common.eval()
            self._layers[side] = (native, common)
        return self._layers[side]

    def normalize(
        self,
        record: SequenceRecord,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Return common pose, wrist, vertices, joints, and equivalence errors."""

        if not record.valid:
            raise ContractError(f"Cannot normalize invalid record {record.source_key}")
        native_layer, common_layer = self._get_layers(record.handedness)
        pose_native = np.concatenate(
            (record.native_global_rot, record.native_pca)
        ).astype(np.float32)
        pose_native_t = torch.from_numpy(pose_native).reshape(1, 48)
        betas_t = torch.from_numpy(record.mano_betas.astype(np.float32)).reshape(1, 10)
        translation_t = torch.from_numpy(record.native_translation_m).reshape(1, 3)
        with torch.no_grad():
            native_vertices_mm, native_joints_mm = native_layer(
                pose_native_t,
                th_betas=betas_t,
                th_trans=translation_t,
            )
            local_axis_angle_t = (
                pose_native_t[:, 3:].mm(native_layer.th_selected_comps)
                + native_layer.th_hands_mean
            )
            common_pose_t = torch.cat((pose_native_t[:, :3], local_axis_angle_t), dim=1)
            common_vertices_mm, common_joints_mm = common_layer(
                common_pose_t,
                th_betas=betas_t,
            )

        native_vertices_m = native_vertices_mm / 1000.0
        native_joints_m = native_joints_mm / 1000.0
        wrist_world_m = native_joints_m[:, 0:1, :]
        common_vertices_m = common_vertices_mm / 1000.0 + wrist_world_m
        common_joints_m = common_joints_mm / 1000.0 + wrist_world_m
        vertex_error = float(
            torch.max(torch.abs(native_vertices_m - common_vertices_m))
        )
        joint_error = float(torch.max(torch.abs(native_joints_m - common_joints_m)))
        if (
            vertex_error > self.equivalence_tolerance_m
            or joint_error > self.equivalence_tolerance_m
        ):
            raise ContractError(
                f"{record.source_key}: MANO normalization errors vertices={vertex_error}, "
                f"joints={joint_error}, tolerance={self.equivalence_tolerance_m}"
            )
        return (
            common_pose_t[0, 3:].cpu().numpy().astype(np.float32, copy=True),
            wrist_world_m[0, 0].cpu().numpy().astype(np.float32, copy=True),
            common_vertices_m[0].cpu().numpy().astype(np.float32, copy=True),
            common_joints_m[0].cpu().numpy().astype(np.float32, copy=True),
            vertex_error,
            joint_error,
        )

    def reconstruct_common(
        self,
        *,
        side: str,
        global_rot: np.ndarray,
        local_axis_angle: np.ndarray,
        betas: np.ndarray,
        wrist_world_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct vertices and joints from a formatted common hand record."""

        _, common_layer = self._get_layers(side)
        pose = np.concatenate((global_rot, local_axis_angle)).astype(np.float32)
        pose_t = torch.from_numpy(pose).reshape(1, 48)
        betas_t = torch.from_numpy(np.asarray(betas, dtype=np.float32)).reshape(1, 10)
        with torch.no_grad():
            vertices_mm, joints_mm = common_layer(pose_t, th_betas=betas_t)
        wrist = torch.from_numpy(np.asarray(wrist_world_m, dtype=np.float32)).reshape(
            1, 1, 3
        )
        vertices_m = vertices_mm / 1000.0 + wrist
        joints_m = joints_mm / 1000.0 + wrist
        return (
            vertices_m[0].cpu().numpy().astype(np.float32, copy=True),
            joints_m[0].cpu().numpy().astype(np.float32, copy=True),
        )


class ObjectGeometryCache:
    """Cache canonical target-object vertices and KD trees by YCB object."""

    def __init__(self, source_root: Path) -> None:
        self.source_root = source_root
        self._cache: dict[int, tuple[np.ndarray, cKDTree]] = {}

    def get(self, ycb_id: int) -> tuple[np.ndarray, cKDTree]:
        if ycb_id not in self._cache:
            object_name = _YCB_CLASSES[ycb_id]
            mesh_path = (
                self.source_root / "models" / object_name / "textured_simple.obj"
            )
            loaded = trimesh.load(
                str(mesh_path), process=False, force="mesh", skip_materials=True
            )
            if not isinstance(loaded, trimesh.Trimesh) or len(loaded.vertices) == 0:
                raise ContractError(f"Invalid target mesh: {mesh_path}")
            vertices = np.asarray(loaded.vertices, dtype=np.float64)
            if (
                vertices.ndim != 2
                or vertices.shape[1] != 3
                or not np.isfinite(vertices).all()
            ):
                raise ContractError(f"Invalid target vertices: {mesh_path}")
            self._cache[ycb_id] = (vertices, cKDTree(vertices))
        return self._cache[ycb_id]


def _world_to_object_points(
    points_world: np.ndarray, object_pose: np.ndarray
) -> np.ndarray:
    rotation = np.asarray(object_pose[:3, :3], dtype=np.float64)
    translation = np.asarray(object_pose[:3, 3], dtype=np.float64)
    return (np.asarray(points_world, dtype=np.float64) - translation) @ rotation


def prepare_record(
    source: SequenceRecord,
    *,
    normalizer: ManoNormalizer,
    geometry_cache: ObjectGeometryCache,
    contact_threshold_m: float,
) -> PreparedRecord:
    """Build and validate one formatted record from one selected sequence."""

    local_axis_angle, wrist, vertices, joints, vertex_error, joint_error = (
        normalizer.normalize(source)
    )
    pose = object_pose_matrix(
        source.object_quaternion_xyzw, source.object_translation_m
    )
    _, tree = geometry_cache.get(source.ycb_id)
    fingertip_world = joints[list(FINGERTIP_JOINT_IDS)]
    fingertip_object = _world_to_object_points(fingertip_world, pose)
    contact_distances = tree.query(fingertip_object, k=1)[0].astype(np.float32)
    contacts = (contact_distances < float(contact_threshold_m)).astype(np.bool_)
    hand_object_distances = tree.query(_world_to_object_points(vertices, pose), k=1)[0]
    min_hand_object_distance = float(np.min(hand_object_distances))
    object_relative_path = (
        Path("object") / "raw_mesh" / source.object_name / "textured_simple.obj"
    ).as_posix()
    hand_payload = {
        "trans": wrist.astype(np.float32, copy=True),
        "rot": source.native_global_rot.astype(np.float32, copy=True),
        "mano_pose": local_axis_angle.astype(np.float32, copy=True),
        "mano_betas": source.mano_betas.astype(np.float32, copy=True),
        "scale": 1000.0,
        "contacts": contacts.copy(),
        "joints_3d_world_m": joints.astype(np.float32, copy=True),
        "joint_names": list(_MANO_JOINTS),
    }
    hands = {"left": {}, "right": {}}
    hands[source.handedness] = hand_payload
    formatted = {
        "object": {
            "name": source.object_name,
            "path": object_relative_path,
            "rel_scale": 1.0,
            "pose": pose,
        },
        "hand": hands,
        "extra": {
            "dataset": DATASET_NAME,
            "release": SOURCE_RELEASE,
            "toolkit_commit": TOOLKIT_COMMIT,
            "source_key": source.source_key,
            "source_provenance": [source.meta_relative_path, source.pose_relative_path],
            "source_meta_path": source.meta_relative_path,
            "source_pose_path": source.pose_relative_path,
            "subject_id": source.subject_id,
            "subject_index": source.subject_index,
            "sequence_id": source.sequence_id,
            "sequence_index": source.sequence_index,
            "selected_frame": source.selected_frame,
            "selection_policy": SELECTION_POLICY,
            "frame_count": source.frame_count,
            "camera_serials": list(source.serials),
            "ycb_ids": list(source.ycb_ids),
            "ycb_id": source.ycb_id,
            "ycb_grasp_ind": source.ycb_grasp_ind,
            "handedness_native": source.handedness,
            "mano_calibration": source.mano_calibration,
            "mano_version": "1.2",
            "mano_pose_native_representation": "global_axis_angle_3+pca_45",
            "mano_pose_export_representation": "global_axis_angle_3+local_axis_angle_45",
            "mano_translation_native_m": source.native_translation_m.astype(
                np.float32, copy=True
            ),
            "mano_pca_coefficients_native": source.native_pca.astype(
                np.float32, copy=True
            ),
            "native_common_vertex_max_error_m": vertex_error,
            "native_common_joint_max_error_m": joint_error,
            "contact_source": "derived",
            "contact_method": "mano_tip_joint_to_posed_object_vertex",
            "contact_fingertip_joint_ids": list(FINGERTIP_JOINT_IDS),
            "contact_threshold_m": float(contact_threshold_m),
            "contact_distances_m": contact_distances.copy(),
            "min_hand_object_vertex_distance_m": min_hand_object_distance,
            "official_splits": source.official_splits,
            "native_split_setup": "s0",
            "native_split": source.official_splits["s0"],
        },
    }
    _validate_formatted_record(formatted)
    return PreparedRecord(
        source=source,
        record=formatted,
        contact_distances_m=contact_distances,
        contacts=contacts,
        min_hand_object_vertex_distance_m=min_hand_object_distance,
        native_common_vertex_max_error_m=vertex_error,
        native_common_joint_max_error_m=joint_error,
    )


def _validate_float_array(
    value: Any,
    expected_shape: tuple[int, ...],
    label: str,
) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != expected_shape:
        raise ContractError(f"{label}: shape {array.shape} != {expected_shape}")
    if array.dtype != np.float32:
        raise ContractError(f"{label}: dtype {array.dtype} != float32")
    if not np.isfinite(array).all():
        raise ContractError(f"{label}: contains NaN or Inf")
    return array


def _validate_formatted_record(record: dict[str, Any]) -> None:
    if set(record) != {"object", "hand", "extra"}:
        raise ContractError("Formatted record must contain object, hand, and extra")
    object_info = record["object"]
    if not isinstance(object_info.get("name"), str) or not object_info["name"]:
        raise ContractError("object.name must be a non-empty string")
    if not isinstance(object_info.get("path"), str) or not object_info["path"]:
        raise ContractError("object.path must be a non-empty string")
    pose = _validate_float_array(object_info["pose"], (4, 4), "object.pose")
    if not np.array_equal(pose[3], np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)):
        raise ContractError("object.pose must be a rigid homogeneous transform")
    rotation = pose[:3, :3].astype(np.float64)
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-5
    ):
        raise ContractError("object.pose rotation is not in SO(3)")
    if float(object_info["rel_scale"]) != 1.0:
        raise ContractError("DexYCB object rel_scale must be 1.0")
    if set(record["hand"]) != {"left", "right"}:
        raise ContractError("hand must contain exactly left and right entries")
    populated = [side for side in ("left", "right") if record["hand"][side]]
    if len(populated) != 1:
        raise ContractError("Exactly one hand side must be populated")
    hand = record["hand"][populated[0]]
    _validate_float_array(hand["trans"], (3,), "hand.trans")
    _validate_float_array(hand["rot"], (3,), "hand.rot")
    _validate_float_array(hand["mano_pose"], (45,), "hand.mano_pose")
    _validate_float_array(hand["mano_betas"], (10,), "hand.mano_betas")
    _validate_float_array(hand["joints_3d_world_m"], (21, 3), "hand.joints_3d_world_m")
    if list(hand.get("joint_names", [])) != list(_MANO_JOINTS):
        raise ContractError("hand.joint_names differ from the pinned MANO joint order")
    contacts = np.asarray(hand["contacts"])
    if contacts.shape != (5,) or contacts.dtype != np.bool_:
        raise ContractError("hand.contacts must be bool[5]")
    if float(hand["scale"]) != 1000.0:
        raise ContractError("hand.scale must be 1000.0")
    extra = record["extra"]
    if extra.get("dataset") != DATASET_NAME or extra.get("release") != SOURCE_RELEASE:
        raise ContractError("Record dataset release provenance is invalid")
    if extra.get("toolkit_commit") != TOOLKIT_COMMIT:
        raise ContractError("Record toolkit commit provenance is invalid")
    if extra.get("selection_policy") != SELECTION_POLICY:
        raise ContractError("Record selection policy is invalid")
    if extra.get("handedness_native") != populated[0]:
        raise ContractError("Record native handedness differs from populated hand")
    if extra.get("contact_source") != "derived":
        raise ContractError("DexYCB contact source must be labeled derived")
    if tuple(extra.get("contact_fingertip_joint_ids", ())) != FINGERTIP_JOINT_IDS:
        raise ContractError("Record fingertip joint ids are invalid")


def _source_inventory_row(record: SequenceRecord) -> dict[str, Any]:
    return {
        "source_key": record.source_key,
        "subject_id": record.subject_id,
        "subject_index": record.subject_index,
        "sequence_id": record.sequence_id,
        "sequence_index": record.sequence_index,
        "frame_count": record.frame_count,
        "selected_frame": record.selected_frame,
        "selection_policy": SELECTION_POLICY,
        "meta_path": record.meta_relative_path,
        "pose_path": record.pose_relative_path,
        "ycb_id": record.ycb_id,
        "object_name": record.object_name,
        "handedness": record.handedness,
        "mano_calibration": record.mano_calibration,
        "official_splits": record.official_splits,
        "valid": record.valid,
        "failure_reason": record.failure_reason,
    }


def select_pilot_records(
    valid_records: Sequence[SequenceRecord],
    *,
    max_records: int,
    required_source_keys: Sequence[str],
) -> list[SequenceRecord]:
    """Select a deterministic pilot covering every target-object/side pair."""

    ordered = sorted(valid_records, key=lambda record: record.source_key)
    by_key = {record.source_key: record for record in ordered}
    selected: list[SequenceRecord] = []
    selected_keys: set[str] = set()
    for source_key in required_source_keys:
        if source_key not in by_key:
            raise ContractError(f"Required pilot source key is not valid: {source_key}")
        selected.append(by_key[source_key])
        selected_keys.add(source_key)

    groups = sorted({(record.ycb_id, record.handedness) for record in ordered})
    if max_records < len(groups):
        raise ContractError(
            f"Pilot max_records={max_records} cannot cover {len(groups)} target/side groups"
        )
    for group in groups:
        if any((record.ycb_id, record.handedness) == group for record in selected):
            continue
        candidate = next(
            record for record in ordered if (record.ycb_id, record.handedness) == group
        )
        selected.append(candidate)
        selected_keys.add(candidate.source_key)
    for record in ordered:
        if len(selected) >= max_records:
            break
        if record.source_key in selected_keys:
            continue
        selected.append(record)
        selected_keys.add(record.source_key)
    if len(selected) != max_records:
        raise ContractError(
            f"Requested {max_records} pilot records, selected {len(selected)}"
        )
    return sorted(selected, key=lambda record: record.source_key)


def _asset_inventory(
    source_root: Path,
    object_ids: Iterable[int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ycb_id in sorted(set(object_ids)):
        object_name = _YCB_CLASSES[ycb_id]
        for filename in ASSET_FILENAMES:
            source_path = (source_root / "models" / object_name / filename).resolve()
            if not source_path.is_file():
                raise ContractError(f"Missing object asset: {source_path}")
            rows.append(
                {
                    "ycb_id": ycb_id,
                    "object_name": object_name,
                    "filename": filename,
                    "source_path": str(source_path),
                    "output_relative_path": (
                        Path("object") / "raw_mesh" / object_name / filename
                    ).as_posix(),
                    "size_bytes": source_path.stat().st_size,
                    "source_sha256": _sha256_file(source_path),
                }
            )
    return rows


def _validate_asset_inventory(
    rows: Sequence[dict[str, Any]], config: dict[str, Any]
) -> None:
    expected = config["expected"]
    file_count = len(rows)
    total_bytes = int(sum(row["size_bytes"] for row in rows))
    if file_count != int(expected["target_asset_files"]):
        raise ContractError(
            f"Target asset file count {file_count} != expected {expected['target_asset_files']}"
        )
    if total_bytes != int(expected["target_asset_bytes"]):
        raise ContractError(
            f"Target asset bytes {total_bytes} != expected {expected['target_asset_bytes']}"
        )


def _copy_assets(
    staging_root: Path, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    output_rows: list[dict[str, Any]] = []
    for row in rows:
        source_path = Path(row["source_path"])
        output_path = staging_root / row["output_relative_path"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, output_path)
        output_hash = _sha256_file(output_path)
        if output_hash != row["source_sha256"]:
            raise ContractError(f"Copied asset hash mismatch: {output_path}")
        source_stat = source_path.stat()
        output_stat = output_path.stat()
        if (
            source_stat.st_dev == output_stat.st_dev
            and source_stat.st_ino == output_stat.st_ino
        ):
            raise ContractError(f"Copied asset is a hardlink: {output_path}")
        output_row = dict(row)
        output_row.update(
            {
                "output_sha256": output_hash,
                "output_size_bytes": output_stat.st_size,
                "hardlink": False,
            }
        )
        output_rows.append(output_row)
    return output_rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def _repository_state(repository_root: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(repository_root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    status = git("status", "--porcelain")
    return {
        "repository": "Mingrui-Yu/dex-ycb-toolkit",
        "branch": git("branch", "--show-current"),
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(status),
        "dirty_status": status.splitlines(),
    }


def _environment_metadata(repository_root: Path) -> dict[str, Any]:
    import manopth.manolayer as manolayer_module

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "trimesh": trimesh.__version__,
        "pyyaml": yaml.__version__,
        "manopth_module": str(Path(manolayer_module.__file__).resolve()),
        "producer": _repository_state(repository_root),
    }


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


def _failure_rows(records: Sequence[SequenceRecord]) -> list[dict[str, Any]]:
    return [
        {
            "source_key": record.source_key,
            "subject_id": record.subject_id,
            "sequence_id": record.sequence_id,
            "selected_frame": record.selected_frame,
            "frame_count": record.frame_count,
            "ycb_id": record.ycb_id,
            "object_name": record.object_name,
            "handedness": record.handedness,
            "reason": record.failure_reason,
        }
        for record in records
        if not record.valid
    ]


def _dry_run_report(
    records: Sequence[SequenceRecord],
    inventory: dict[str, Any],
    prepared_records: Sequence[PreparedRecord],
    asset_rows: Sequence[dict[str, Any]],
    mano_assets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    contact_counts = np.zeros(5, dtype=np.int64)
    zero_contact_count = 0
    for prepared in prepared_records:
        contact_counts += prepared.contacts.astype(np.int64)
        zero_contact_count += int(not prepared.contacts.any())
    return {
        "mode": "dry-run",
        "dataset_inventory": inventory,
        "validated_record_count": len(prepared_records),
        "failure_count": sum(not record.valid for record in records),
        "asset_file_count": len(asset_rows),
        "asset_total_bytes": int(sum(row["size_bytes"] for row in asset_rows)),
        "mano_assets": mano_assets,
        "derived_contact_true_counts": contact_counts.tolist(),
        "zero_active_fingertip_contact_count": zero_contact_count,
        "max_native_common_vertex_error_m": max(
            prepared.native_common_vertex_max_error_m for prepared in prepared_records
        ),
        "max_native_common_joint_error_m": max(
            prepared.native_common_joint_max_error_m for prepared in prepared_records
        ),
        "max_min_hand_object_vertex_distance_m": max(
            prepared.min_hand_object_vertex_distance_m for prepared in prepared_records
        ),
    }


def export_dataset(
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
    """Run dry-run, pilot, or full export according to the pinned contract."""

    if mode not in {"dry-run", "pilot", "full"}:
        raise ContractError(f"Unsupported mode: {mode}")
    config = load_config(config_path)
    source_root, mano_model_root = resolve_environment_paths(
        config,
        source_root=source_root,
        mano_model_root=mano_model_root,
    )
    processed_env = str(config["paths"]["processed_root_env"])
    processed_value = os.environ.get(processed_env)
    formal_output_root = (
        (Path(processed_value).expanduser() / DATASET_NAME).resolve()
        if processed_value
        else None
    )
    if mode == "pilot":
        if output_root is None:
            raise ContractError("Pilot mode requires an explicit --output-root")
        if max_records is None or max_records <= 0:
            raise ContractError("Pilot mode requires positive --max-records")
        if (
            formal_output_root is not None
            and output_root.expanduser().resolve() == formal_output_root
        ):
            raise ContractError(
                "Pilot mode cannot write to the formal DexYCB output root"
            )
    elif mode == "full":
        if not confirm_full:
            raise ContractError("Full mode requires --confirm-full")
        if max_records is not None:
            raise ContractError("Full mode does not accept --max-records")
        if formal_output_root is None:
            raise ContractError(f"Environment variable {processed_env} is not set")
        if output_root is None:
            output_root = formal_output_root
        elif output_root.expanduser().resolve() != formal_output_root:
            raise ContractError(
                f"Full mode output must be the formal root {formal_output_root}"
            )
    elif output_root is not None or max_records is not None:
        raise ContractError("Dry-run mode does not accept output or record limits")

    mano_assets = _validate_mano_assets(mano_model_root, config)
    records, inventory = inventory_dataset(source_root, config)
    valid_records = [record for record in records if record.valid]
    expected_valid = int(config["expected"]["valid_handover_records"])
    expected_invalid = int(config["expected"]["invalid_handover_records"])
    if (
        len(valid_records) != expected_valid
        or len(records) - len(valid_records) != expected_invalid
    ):
        raise ContractError(
            f"Selection counts differ from contract: valid={len(valid_records)}, "
            f"invalid={len(records) - len(valid_records)}"
        )

    if mode == "pilot":
        export_records = select_pilot_records(
            valid_records,
            max_records=int(max_records),
            required_source_keys=config["pilot"]["required_source_keys"],
        )
    else:
        export_records = sorted(valid_records, key=lambda record: record.source_key)

    normalizer = ManoNormalizer(
        mano_model_root,
        equivalence_tolerance_m=float(config["mano"]["equivalence_tolerance_m"]),
    )
    geometry_cache = ObjectGeometryCache(source_root)
    contact_threshold_m = float(config["contact"]["threshold_m"])
    prepared_records = [
        prepare_record(
            record,
            normalizer=normalizer,
            geometry_cache=geometry_cache,
            contact_threshold_m=contact_threshold_m,
        )
        for record in export_records
    ]
    asset_rows = _asset_inventory(
        source_root, [record.ycb_id for record in export_records]
    )
    _validate_asset_inventory(asset_rows, config)
    if mode == "dry-run":
        return _dry_run_report(
            records, inventory, prepared_records, asset_rows, mano_assets
        )

    assert output_root is not None
    output_root = output_root.expanduser().resolve()
    if output_root.exists() or output_root.is_symlink():
        raise ContractError(f"Output root already exists: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.staging-", dir=str(output_root.parent)
        )
    )
    log_path = staging_root / "dexycb_processing.log"
    logger = logging.getLogger("anyscalegrasp.dexycb")
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    try:
        logger.info("Starting %s export with %d records", mode, len(prepared_records))
        copied_assets = _copy_assets(staging_root, asset_rows)
        record_hashes: dict[str, str] = {}
        selection_rows: list[dict[str, Any]] = []
        for prepared in prepared_records:
            record_relative = (
                Path("grasp")
                / prepared.source.object_name
                / f"{prepared.source.subject_id}__{prepared.source.sequence_id}.npy"
            )
            record_path = staging_root / record_relative
            record_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(record_path, prepared.record, allow_pickle=True)
            digest = _sha256_file(record_path)
            record_hashes[record_relative.as_posix()] = digest
            selection_rows.append(
                {
                    "source_key": prepared.source.source_key,
                    "subject_id": prepared.source.subject_id,
                    "sequence_id": prepared.source.sequence_id,
                    "selected_frame": prepared.source.selected_frame,
                    "selection_policy": SELECTION_POLICY,
                    "ycb_id": prepared.source.ycb_id,
                    "object_name": prepared.source.object_name,
                    "handedness": prepared.source.handedness,
                    "record_path": record_relative.as_posix(),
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
                }
            )

        manifest_root = staging_root / "manifest"
        _write_json(manifest_root / "dataset_inventory.json", inventory)
        _write_jsonl(
            manifest_root / "source_inventory.jsonl",
            (_source_inventory_row(record) for record in records),
        )
        _write_jsonl(manifest_root / "selection_manifest.jsonl", selection_rows)
        failures = _failure_rows(records)
        _write_jsonl(manifest_root / "failure_manifest.jsonl", failures)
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
        resolved_config = _resolved_config_payload(
            config,
            source_root=source_root,
            mano_model_root=mano_model_root,
            mano_assets=mano_assets,
            repository_root=repository_root,
            mode=mode,
            max_records=max_records,
        )
        _write_json(staging_root / "dexycb_preprocessing_cfg.json", resolved_config)
        contact_counts = np.sum(
            np.stack([prepared.contacts for prepared in prepared_records]), axis=0
        ).astype(np.int64)
        summary = {
            "schema_version": 1,
            "dataset": DATASET_NAME,
            "release": SOURCE_RELEASE,
            "mode": mode,
            "raw_sequence_count": len(records),
            "valid_handover_count": len(valid_records),
            "invalid_handover_count": len(failures),
            "exported_record_count": len(prepared_records),
            "pilot_not_selected_count": len(valid_records) - len(prepared_records),
            "exported_object_count": len(
                {record.source.ycb_id for record in prepared_records}
            ),
            "copied_asset_file_count": len(copied_assets),
            "copied_asset_bytes": int(sum(row["size_bytes"] for row in copied_assets)),
            "derived_contact_true_counts": contact_counts.tolist(),
            "zero_active_fingertip_contact_count": sum(
                not prepared.contacts.any() for prepared in prepared_records
            ),
            "max_native_common_vertex_error_m": max(
                prepared.native_common_vertex_max_error_m
                for prepared in prepared_records
            ),
            "max_native_common_joint_error_m": max(
                prepared.native_common_joint_max_error_m
                for prepared in prepared_records
            ),
            "max_min_hand_object_vertex_distance_m": max(
                prepared.min_hand_object_vertex_distance_m
                for prepared in prepared_records
            ),
            "selection_policy": SELECTION_POLICY,
            "record_hash_manifest": "manifest/record_sha256.json",
            "selection_manifest": "manifest/selection_manifest.jsonl",
            "failure_manifest": "manifest/failure_manifest.jsonl",
            "producer": resolved_config["environment"]["producer"],
        }
        _write_json(manifest_root / "summary.json", summary)
        logger.info("Finished export with %d records", len(prepared_records))
        handler.flush()
        os.replace(staging_root, output_root)
        return summary
    except Exception:
        logger.exception("Export failed")
        handler.flush()
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _resolve_relative_under(root: Path, relative_path: str, label: str) -> Path:
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ContractError(f"{label} must be relative: {relative_path}")
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ContractError(f"{label} escapes its root: {relative_path}") from error
    return resolved


def validate_export(
    *,
    output_root: Path,
    config_path: Path,
    source_root: Path | None = None,
    mano_model_root: Path | None = None,
) -> dict[str, Any]:
    """Validate hashes, schema, geometry, source provenance, and no-hardlink policy."""

    expanded_output_root = output_root.expanduser()
    if expanded_output_root.is_symlink():
        raise ContractError(
            f"Output root must not be a symlink: {expanded_output_root}"
        )
    output_root = expanded_output_root.resolve()
    if not output_root.is_dir():
        raise ContractError(f"Output root does not exist: {output_root}")
    config = load_config(config_path)
    source_root, mano_model_root = resolve_environment_paths(
        config,
        source_root=source_root,
        mano_model_root=mano_model_root,
    )
    _validate_mano_assets(mano_model_root, config)
    summary = json.loads((output_root / "manifest" / "summary.json").read_text())
    record_manifest = json.loads(
        (output_root / "manifest" / "record_sha256.json").read_text()
    )["records"]
    object_manifest = json.loads(
        (output_root / "manifest" / "object_manifest.json").read_text()
    )["assets"]
    selections = _read_jsonl(output_root / "manifest" / "selection_manifest.jsonl")
    failures = _read_jsonl(output_root / "manifest" / "failure_manifest.jsonl")
    source_inventory = _read_jsonl(output_root / "manifest" / "source_inventory.jsonl")
    if any(path.is_symlink() for path in output_root.rglob("*")):
        raise ContractError("Output contains symlinks")

    expected = config["expected"]
    source_keys = [row["source_key"] for row in source_inventory]
    if len(source_inventory) != int(expected["physical_sequences"]):
        raise ContractError("Source inventory does not contain all physical sequences")
    if len(source_keys) != len(set(source_keys)):
        raise ContractError("Source inventory contains duplicate source keys")
    source_by_key = {row["source_key"]: row for row in source_inventory}
    if sum(bool(row["valid"]) for row in source_inventory) != int(
        expected["valid_handover_records"]
    ):
        raise ContractError("Source inventory valid count differs from the contract")
    if sum(not bool(row["valid"]) for row in source_inventory) != int(
        expected["invalid_handover_records"]
    ):
        raise ContractError("Source inventory invalid count differs from the contract")

    selection_by_path = {row["record_path"]: row for row in selections}
    if len(selection_by_path) != len(selections):
        raise ContractError("Selection manifest contains duplicate record paths")
    if len({row["source_key"] for row in selections}) != len(selections):
        raise ContractError("Selection manifest contains duplicate source keys")
    if set(selection_by_path) != set(record_manifest):
        raise ContractError("Selection and record-hash manifest paths differ")
    discovered_records = {
        path.relative_to(output_root).as_posix()
        for path in (output_root / "grasp").rglob("*.npy")
        if path.is_file()
    }
    if discovered_records != set(record_manifest):
        raise ContractError(
            "On-disk grasp records differ from the record-hash manifest"
        )

    if len(object_manifest) != int(expected["target_asset_files"]):
        raise ContractError("Object manifest asset count differs from the contract")
    if sum(int(row["size_bytes"]) for row in object_manifest) != int(
        expected["target_asset_bytes"]
    ):
        raise ContractError("Object manifest asset bytes differ from the contract")
    asset_relative_paths = {row["output_relative_path"] for row in object_manifest}
    if len(asset_relative_paths) != len(object_manifest):
        raise ContractError("Object manifest contains duplicate output paths")
    discovered_assets = {
        path.relative_to(output_root).as_posix()
        for path in (output_root / "object" / "raw_mesh").rglob("*")
        if path.is_file()
    }
    if discovered_assets != asset_relative_paths:
        raise ContractError("On-disk object assets differ from the object manifest")
    summary_expected = {
        "raw_sequence_count": int(expected["physical_sequences"]),
        "valid_handover_count": int(expected["valid_handover_records"]),
        "invalid_handover_count": int(expected["invalid_handover_records"]),
        "exported_object_count": int(expected["target_objects"]),
        "copied_asset_file_count": int(expected["target_asset_files"]),
        "copied_asset_bytes": int(expected["target_asset_bytes"]),
    }
    for field, expected_value in summary_expected.items():
        if int(summary[field]) != expected_value:
            raise ContractError(
                f"Summary field {field}={summary[field]} != expected {expected_value}"
            )
    valid_source_keys = {row["source_key"] for row in source_inventory if row["valid"]}
    if not {row["source_key"] for row in selections}.issubset(valid_source_keys):
        raise ContractError(
            "Selection manifest references an invalid or unknown source key"
        )

    for row in object_manifest:
        source_path = Path(row["source_path"])
        try:
            source_path.resolve().relative_to((source_root / "models").resolve())
        except ValueError as error:
            raise ContractError(
                f"Object source asset escapes models root: {source_path}"
            ) from error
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
    calibration_cache: dict[str, np.ndarray] = {}
    max_joint_error = 0.0
    max_contact_error = 0.0
    max_native_vertex_error = 0.0
    max_native_joint_error = 0.0
    for relative_path, expected_hash in sorted(record_manifest.items()):
        record_path = _resolve_relative_under(output_root, relative_path, "Record path")
        if _sha256_file(record_path) != expected_hash:
            raise ContractError(f"Record hash mismatch: {record_path}")
        record = np.load(record_path, allow_pickle=True).item()
        _validate_formatted_record(record)
        side = "left" if record["hand"]["left"] else "right"
        hand = record["hand"][side]
        vertices, joints = normalizer.reconstruct_common(
            side=side,
            global_rot=np.asarray(hand["rot"], dtype=np.float32),
            local_axis_angle=np.asarray(hand["mano_pose"], dtype=np.float32),
            betas=np.asarray(hand["mano_betas"], dtype=np.float32),
            wrist_world_m=np.asarray(hand["trans"], dtype=np.float32),
        )
        stored_joints = np.asarray(hand["joints_3d_world_m"], dtype=np.float32)
        joint_error = float(np.max(np.abs(joints - stored_joints)))
        max_joint_error = max(max_joint_error, joint_error)
        if joint_error > float(config["mano"]["equivalence_tolerance_m"]):
            raise ContractError(
                f"Stored joint mismatch in {record_path}: {joint_error}"
            )
        extra = record["extra"]
        selection = selection_by_path[relative_path]
        if selection["source_key"] != extra["source_key"]:
            raise ContractError(f"Selection source key mismatch: {record_path}")
        if selection["record_sha256"] != expected_hash:
            raise ContractError(f"Selection record hash mismatch: {record_path}")
        meta_path = _resolve_relative_under(
            source_root, extra["source_meta_path"], "Source metadata path"
        )
        pose_path = _resolve_relative_under(
            source_root, extra["source_pose_path"], "Source pose path"
        )
        with meta_path.open("r", encoding="utf-8") as stream:
            source_meta = yaml.safe_load(stream)
        selected_frame = int(extra["selected_frame"])
        if selected_frame != official_handover_frame(int(source_meta["num_frames"])):
            raise ContractError(f"Selected frame provenance mismatch: {record_path}")
        if int(extra["frame_count"]) != int(source_meta["num_frames"]):
            raise ContractError(f"Frame count provenance mismatch: {record_path}")
        if source_meta["mano_sides"] != [side]:
            raise ContractError(f"Handedness metadata mismatch: {record_path}")
        if source_meta["mano_calib"] != [extra["mano_calibration"]]:
            raise ContractError(f"MANO calibration metadata mismatch: {record_path}")
        if int(source_meta["ycb_grasp_ind"]) != int(extra["ycb_grasp_ind"]):
            raise ContractError(f"Target index metadata mismatch: {record_path}")
        ycb_id = int(source_meta["ycb_ids"][int(extra["ycb_grasp_ind"])])
        if (
            ycb_id != int(extra["ycb_id"])
            or _YCB_CLASSES[ycb_id] != record["object"]["name"]
        ):
            raise ContractError(f"Target object metadata mismatch: {record_path}")
        expected_splits = official_split_membership(
            int(extra["subject_index"]), int(extra["sequence_index"])
        )
        if extra["official_splits"] != expected_splits:
            raise ContractError(f"Official split metadata mismatch: {record_path}")
        expected_betas = _load_mano_betas(
            source_root, str(extra["mano_calibration"]), calibration_cache
        )
        if not np.array_equal(expected_betas, np.asarray(hand["mano_betas"])):
            raise ContractError(f"MANO betas provenance mismatch: {record_path}")
        with np.load(pose_path, allow_pickle=False) as source_pose:
            selected_hand = source_pose["pose_m"][selected_frame, 0]
            selected_object = source_pose["pose_y"][
                selected_frame, int(extra["ycb_grasp_ind"])
            ]
        if not np.array_equal(selected_hand[:3], np.asarray(hand["rot"])):
            raise ContractError(
                f"Native global rotation provenance mismatch: {record_path}"
            )
        if not np.array_equal(
            selected_hand[3:48], np.asarray(extra["mano_pca_coefficients_native"])
        ):
            raise ContractError(f"Native PCA provenance mismatch: {record_path}")
        if not np.array_equal(
            selected_hand[48:51], np.asarray(extra["mano_translation_native_m"])
        ):
            raise ContractError(
                f"Native translation provenance mismatch: {record_path}"
            )
        native_layer, _ = normalizer._get_layers(side)
        selected_pose_t = torch.from_numpy(selected_hand[:48]).reshape(1, 48)
        expected_betas_t = torch.from_numpy(expected_betas).reshape(1, 10)
        native_translation_t = torch.from_numpy(selected_hand[48:51]).reshape(1, 3)
        with torch.no_grad():
            native_vertices_mm, native_joints_mm = native_layer(
                selected_pose_t,
                th_betas=expected_betas_t,
                th_trans=native_translation_t,
            )
            expected_local_pose = (
                selected_pose_t[:, 3:].mm(native_layer.th_selected_comps)
                + native_layer.th_hands_mean
            )[0]
        if not np.allclose(
            expected_local_pose.cpu().numpy(),
            np.asarray(hand["mano_pose"]),
            atol=1e-7,
            rtol=0.0,
        ):
            raise ContractError(f"Decoded local MANO pose mismatch: {record_path}")
        native_vertices = native_vertices_mm[0].cpu().numpy() / 1000.0
        native_joints = native_joints_mm[0].cpu().numpy() / 1000.0
        if not np.allclose(
            native_joints[0], np.asarray(hand["trans"]), atol=1e-7, rtol=0.0
        ):
            raise ContractError(f"World wrist provenance mismatch: {record_path}")
        native_vertex_error = float(np.max(np.abs(native_vertices - vertices)))
        native_joint_error = float(np.max(np.abs(native_joints - joints)))
        max_native_vertex_error = max(max_native_vertex_error, native_vertex_error)
        max_native_joint_error = max(max_native_joint_error, native_joint_error)
        equivalence_tolerance = float(config["mano"]["equivalence_tolerance_m"])
        if (
            native_vertex_error > equivalence_tolerance
            or native_joint_error > equivalence_tolerance
        ):
            raise ContractError(
                f"Native/common MANO mismatch in {record_path}: "
                f"vertices={native_vertex_error}, joints={native_joint_error}"
            )
        expected_object_pose = object_pose_matrix(
            selected_object[:4], selected_object[4:]
        )
        if not np.array_equal(
            expected_object_pose, np.asarray(record["object"]["pose"])
        ):
            raise ContractError(f"Object pose provenance mismatch: {record_path}")
        _, tree = geometry_cache.get(ycb_id)
        tip_object = _world_to_object_points(
            joints[list(FINGERTIP_JOINT_IDS)], expected_object_pose
        )
        distances = tree.query(tip_object, k=1)[0]
        stored_distances = np.asarray(extra["contact_distances_m"], dtype=np.float64)
        contact_error = float(np.max(np.abs(distances - stored_distances)))
        max_contact_error = max(max_contact_error, contact_error)
        if contact_error > 1e-7:
            raise ContractError(
                f"Contact distance mismatch in {record_path}: {contact_error}"
            )
        expected_contacts = distances < float(extra["contact_threshold_m"])
        if not np.array_equal(expected_contacts, np.asarray(hand["contacts"])):
            raise ContractError(f"Contact flag mismatch: {record_path}")
        object_path = _resolve_relative_under(
            output_root, record["object"]["path"], "Record object path"
        )
        if not object_path.is_file():
            raise ContractError(f"Missing object path for {record_path}")
        if vertices.shape != (778, 3):
            raise ContractError(f"Unexpected MANO vertex shape for {record_path}")

    if len(record_manifest) != int(summary["exported_record_count"]):
        raise ContractError("Summary exported count differs from record manifest")
    if len(selections) != len(record_manifest):
        raise ContractError("Selection manifest count differs from record manifest")
    if len(failures) != int(summary["invalid_handover_count"]):
        raise ContractError("Failure manifest count differs from summary")
    expected_failure_keys = {
        row["source_key"] for row in source_inventory if not bool(row["valid"])
    }
    if {failure["source_key"] for failure in failures} != expected_failure_keys:
        raise ContractError(
            "Failure manifest keys differ from invalid source inventory keys"
        )
    for failure in failures:
        source_row = source_by_key.get(failure["source_key"])
        if source_row is None or bool(source_row["valid"]):
            raise ContractError(
                "Failure manifest entry is not invalid in source inventory"
            )
        if failure["reason"] != "zero_hand_pose_at_official_handover_frame":
            raise ContractError("Unexpected failure reason")
        if failure["reason"] != source_row["failure_reason"]:
            raise ContractError("Failure reason differs from source inventory")
        selected_frame = int(source_row["selected_frame"])
        if selected_frame != official_handover_frame(int(source_row["frame_count"])):
            raise ContractError(
                "Failure selected frame does not follow the official policy"
            )
        pose_path = _resolve_relative_under(
            source_root, source_row["pose_path"], "Failed source pose path"
        )
        with np.load(pose_path, allow_pickle=False) as source_pose:
            selected_hand = source_pose["pose_m"][selected_frame, 0]
        if np.any(selected_hand != 0.0):
            raise ContractError("Failure source hand is not zero at the selected frame")
    return {
        "output_root": str(output_root),
        "record_count": len(record_manifest),
        "asset_file_count": len(object_manifest),
        "failure_count": len(failures),
        "max_reconstructed_joint_error_m": max_joint_error,
        "max_recomputed_contact_distance_error_m": max_contact_error,
        "max_native_common_vertex_error_m": max_native_vertex_error,
        "max_native_common_joint_error_m": max_native_joint_error,
        "symlink_count": 0,
        "hardlink_count": 0,
    }
