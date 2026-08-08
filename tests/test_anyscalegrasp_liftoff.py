"""Contract tests for DexYCB lift-off selection and table-frame export."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from anyscalegrasp.dexycb_liftoff import (
    COORDINATE_FRAME,
    SELECTION_POLICY,
    Z_AXIS_CONVENTION,
    ContractError,
    _calibrate_tables,
    _support_heights_apriltag,
    _trajectory_step_metrics,
    export_liftoff_dataset,
    inventory_liftoff_dataset,
    load_liftoff_config,
    prepare_liftoff_record,
    select_lift_off_event,
    table_transforms_from_apriltag,
    transform_global_axis_angle,
    transform_points,
)
from anyscalegrasp.dexycb_source import ManoNormalizer, ObjectGeometryCache

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPOSITORY_ROOT / "config" / "anyscalegrasp_liftoff_table.json"
HAS_REAL_SOURCE = bool(
    os.environ.get("DEX_YCB_DIR") and os.environ.get("MANO_MODEL_ROOT")
)


class PureLiftOffContractTests(unittest.TestCase):
    """Exercise transform, event, ambiguity, and safety contracts."""

    def test_config_contract(self) -> None:
        config = load_liftoff_config(CONFIG_PATH)
        self.assertEqual(config["selection"]["policy"], SELECTION_POLICY)
        self.assertEqual(config["table_frame"]["name"], COORDINATE_FRAME)
        self.assertEqual(config["table_frame"]["z_axis_convention"], Z_AXIS_CONVENTION)

    def test_table_transform_and_point_round_trip(self) -> None:
        rotation = Rotation.from_euler("xyz", [20.0, -15.0, 35.0], degrees=True)
        world_from_apriltag = np.eye(4, dtype=np.float64)
        world_from_apriltag[:3, :3] = rotation.as_matrix()
        world_from_apriltag[:3, 3] = [0.4, -0.2, 1.1]
        table_from_world, world_from_table = table_transforms_from_apriltag(
            world_from_apriltag, surface_z_apriltag_m=0.012
        )
        np.testing.assert_allclose(
            table_from_world @ world_from_table, np.eye(4), atol=1e-10
        )
        surface_origin_world = transform_points(
            np.asarray([[0.0, 0.0, 0.012]]), world_from_apriltag
        )
        surface_origin_table = transform_points(surface_origin_world, table_from_world)
        np.testing.assert_allclose(surface_origin_table, [[0.0, 0.0, 0.0]], atol=1e-10)
        points_world = np.asarray([[0.3, -0.4, 0.8], [1.0, 2.0, 3.0]])
        round_trip = transform_points(
            transform_points(points_world, table_from_world), world_from_table
        )
        np.testing.assert_allclose(round_trip, points_world, atol=1e-10)
        self.assertAlmostEqual(np.linalg.det(table_from_world[:3, :3]), 1.0)

    def test_global_axis_angle_left_multiplication(self) -> None:
        table_from_world = np.eye(4, dtype=np.float64)
        table_from_world[:3, :3] = Rotation.from_euler(
            "z", 90.0, degrees=True
        ).as_matrix()
        transformed = transform_global_axis_angle(
            np.zeros(3, dtype=np.float32), table_from_world
        )
        np.testing.assert_allclose(
            Rotation.from_rotvec(transformed).as_matrix(),
            table_from_world[:3, :3],
            atol=1e-7,
        )

    def test_single_lift_bracket(self) -> None:
        support = np.asarray([0.0, 0.0001, -0.0001, 0.0, 0.001, 0.006, 0.008, 0.010])
        selection = select_lift_off_event(
            support,
            initial_frames=4,
            support_threshold_m=0.002,
            airborne_threshold_m=0.005,
            persistence_frames=3,
            return_persistence_frames=3,
        )
        self.assertEqual(selection.status, "candidate")
        self.assertEqual(selection.last_supported_frame, 4)
        self.assertEqual(selection.first_airborne_frame, 5)
        self.assertEqual(selection.selected_frame, 5)
        self.assertIsNone(selection.return_to_support_frame)

    def test_no_lift_is_explicit(self) -> None:
        selection = select_lift_off_event(
            np.asarray([0.0, 0.0, 0.0001, -0.0001, 0.001, 0.002, 0.003]),
            initial_frames=4,
            support_threshold_m=0.002,
            airborne_threshold_m=0.005,
            persistence_frames=3,
            return_persistence_frames=3,
        )
        self.assertEqual(selection.status, "no_confirmed_lift")
        self.assertIsNone(selection.selected_frame)

    def test_transient_noise_does_not_trigger_lift(self) -> None:
        support = np.asarray(
            [0.0, 0.0001, -0.0001, 0.0, 0.006, 0.001, 0.0, 0.006, 0.007, 0.008]
        )
        selection = select_lift_off_event(
            support,
            initial_frames=4,
            support_threshold_m=0.002,
            airborne_threshold_m=0.005,
            persistence_frames=3,
            return_persistence_frames=3,
        )
        self.assertEqual(selection.first_airborne_frame, 7)
        self.assertEqual(selection.last_supported_frame, 6)

    def test_mesh_support_handles_table_pivot_before_lift(self) -> None:
        vertices = np.asarray(
            [
                [x, y, z]
                for x in (-0.01, 0.01)
                for y in (-0.01, 0.01)
                for z in (-0.01, 0.01)
            ],
            dtype=np.float64,
        )
        rotations = [Rotation.identity()] * 4 + [
            Rotation.from_euler("y", 60.0, degrees=True)
        ] * 4
        lift = [0.0, 0.0, 0.0, 0.0, 0.0, 0.006, 0.007, 0.008]
        trajectory = []
        origin_heights = []
        for rotation, clearance in zip(rotations, lift):
            rotated = vertices @ rotation.as_matrix().T
            translation_z = -float(np.min(rotated[:, 2])) + clearance
            trajectory.append([*rotation.as_quat(), 0.0, 0.0, translation_z])
            origin_heights.append(translation_z)
        support = _support_heights_apriltag(np.asarray(trajectory), vertices, np.eye(4))
        np.testing.assert_allclose(support, lift, atol=1e-12)
        self.assertGreater(abs(origin_heights[4] - origin_heights[3]), 0.002)
        selection = select_lift_off_event(
            support,
            initial_frames=4,
            support_threshold_m=0.002,
            airborne_threshold_m=0.005,
            persistence_frames=3,
            return_persistence_frames=3,
        )
        self.assertEqual(selection.selected_frame, 5)

    def test_initial_airborne_outlier_is_trimmed_from_table_surface(self) -> None:
        config = load_liftoff_config(CONFIG_PATH)
        identity = np.eye(4, dtype=np.float64)
        supports = [0.0, 0.001, -0.001, 0.0005, 0.05]
        trajectories = [
            SimpleNamespace(
                extrinsics_id="synthetic",
                initial_support_apriltag_m=value,
                world_from_apriltag=identity,
            )
            for value in supports
        ]
        calibration = _calibrate_tables(trajectories, config)["synthetic"]
        self.assertEqual(calibration.inlier_count, 4)
        self.assertLess(abs(calibration.surface_z_apriltag_m), 0.001)
        self.assertGreater(
            supports[-1] - calibration.surface_z_apriltag_m,
            float(config["table_frame"]["max_initial_surface_residual_m"]),
        )

    def test_pose_discontinuity_metric_detects_jump(self) -> None:
        trajectory = np.zeros((5, 7), dtype=np.float64)
        trajectory[:, 3] = 1.0
        trajectory[:, 4:] = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.001, 0.0, 0.0],
                [0.002, 0.0, 0.0],
                [0.4, 0.0, 0.0],
                [0.401, 0.0, 0.0],
            ]
        )
        max_translation, max_rotation = _trajectory_step_metrics(trajectory)
        self.assertGreater(max_translation, 0.39)
        self.assertAlmostEqual(max_rotation, 0.0)

    def test_short_trajectory_is_rejected(self) -> None:
        with self.assertRaisesRegex(ContractError, "too short"):
            select_lift_off_event(
                np.asarray([0.0, 0.006]),
                initial_frames=4,
                support_threshold_m=0.002,
                airborne_threshold_m=0.005,
                persistence_frames=3,
                return_persistence_frames=3,
            )

    def test_persistent_return_is_ambiguous(self) -> None:
        support = np.asarray(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.001,
                0.006,
                0.008,
                0.010,
                0.001,
                0.001,
                0.001,
                0.006,
                0.009,
                0.012,
            ]
        )
        selection = select_lift_off_event(
            support,
            initial_frames=4,
            support_threshold_m=0.002,
            airborne_threshold_m=0.005,
            persistence_frames=3,
            return_persistence_frames=3,
        )
        self.assertEqual(selection.status, "multiple_lift_or_return")
        self.assertEqual(selection.first_airborne_frame, 5)
        self.assertEqual(selection.return_to_support_frame, 8)

    def test_output_guards_preserve_legacy_root(self) -> None:
        config = load_liftoff_config(CONFIG_PATH)
        with tempfile.TemporaryDirectory() as temporary:
            source_root = Path(temporary) / "source"
            mano_root = Path(temporary) / "mano"
            source_root.mkdir()
            mano_root.mkdir()
            with self.assertRaisesRegex(ContractError, "requires --confirm-full"):
                export_liftoff_dataset(
                    repository_root=REPOSITORY_ROOT,
                    config_path=CONFIG_PATH,
                    mode="full",
                    output_root=Path(temporary) / "new-output",
                    source_root=source_root,
                    mano_model_root=mano_root,
                )
        self.assertEqual(config["dataset"], "DexYCB")


@unittest.skipUnless(
    HAS_REAL_SOURCE, "DexYCB and MANO environment variables are required"
)
class RealSourceLiftOffContractTests(unittest.TestCase):
    """Validate the complete source inventory and representative table geometry."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_liftoff_config(CONFIG_PATH)
        cls.source_root = Path(os.environ["DEX_YCB_DIR"]).resolve()
        cls.mano_root = Path(os.environ["MANO_MODEL_ROOT"]).resolve()
        cls.records, cls.calibrations, cls.inventory = inventory_liftoff_dataset(
            cls.source_root, cls.config
        )
        cls.by_key = {record.trajectory.source_key: record for record in cls.records}

    def test_complete_inventory_and_statuses(self) -> None:
        self.assertEqual(len(self.records), 1000)
        self.assertEqual(len(self.calibrations), 10)
        self.assertEqual(self.inventory["total_temporal_frames"], 72746)
        self.assertEqual(self.inventory["visual_or_per_camera_file_access_count"], 0)
        self.assertEqual(
            self.inventory["status_counts"],
            {
                "initial_target_not_on_calibrated_table": 21,
                "multiple_lift_or_return_to_support": 2,
                "no_confirmed_lift": 5,
                "valid": 970,
                "zero_hand_pose_at_lift_off_frame": 2,
            },
        )

    def test_calibrations_are_rigid_and_table_aligned(self) -> None:
        for calibration in self.calibrations.values():
            np.testing.assert_allclose(
                calibration.table_from_world @ calibration.world_from_table,
                np.eye(4),
                atol=1e-10,
            )
            self.assertAlmostEqual(
                np.linalg.det(calibration.table_from_world[:3, :3]), 1.0
            )
            self.assertGreaterEqual(calibration.inlier_count, 97)

    def test_representative_left_and_right_records(self) -> None:
        normalizer = ManoNormalizer(
            self.mano_root,
            equivalence_tolerance_m=float(
                self.config["mano"]["equivalence_tolerance_m"]
            ),
        )
        geometry_cache = ObjectGeometryCache(self.source_root)
        seen_sides = set()
        expected_frames = {
            "20201015-subject-09/20201015_144545": 12,
            "20200709-subject-01/20200709_141754": 36,
        }
        for source_key, expected_frame in expected_frames.items():
            source = self.by_key[source_key]
            self.assertTrue(source.valid)
            self.assertEqual(source.selection.selected_frame, expected_frame)
            prepared = prepare_liftoff_record(
                source,
                normalizer=normalizer,
                geometry_cache=geometry_cache,
                contact_threshold_m=float(self.config["contact"]["threshold_m"]),
                equivalence_tolerance_m=float(
                    self.config["mano"]["equivalence_tolerance_m"]
                ),
                selection_config=self.config["selection"],
            )
            side = source.trajectory.handedness
            seen_sides.add(side)
            hand = prepared.record["hand"][side]
            self.assertIn("joints_3d_table_m", hand)
            self.assertNotIn("joints_3d_world_m", hand)
            self.assertEqual(prepared.record["extra"]["coordinate_frame"], "table")
            self.assertLessEqual(
                prepared.table_transform_vertex_max_error_m,
                float(self.config["mano"]["equivalence_tolerance_m"]),
            )
            self.assertLessEqual(
                prepared.table_transform_joint_max_error_m,
                float(self.config["mano"]["equivalence_tolerance_m"]),
            )
            self.assertLessEqual(
                prepared.object_hand_relative_vertex_max_error_m,
                float(self.config["mano"]["equivalence_tolerance_m"]),
            )
            self.assertLessEqual(
                prepared.object_hand_relative_joint_max_error_m,
                float(self.config["mano"]["equivalence_tolerance_m"]),
            )
            self.assertLessEqual(
                prepared.contact_distance_transform_max_error_m,
                float(self.config["mano"]["equivalence_tolerance_m"]),
            )
        self.assertEqual(seen_sides, {"left", "right"})


if __name__ == "__main__":
    unittest.main()
