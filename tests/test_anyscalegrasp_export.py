"""Contract tests for the DexYCB AnyScaleGrasp producer."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from anyscalegrasp.dexycb_source import (
    ContractError,
    ManoNormalizer,
    ObjectGeometryCache,
    export_dataset,
    inventory_dataset,
    load_config,
    object_pose_matrix,
    official_handover_frame,
    official_split_membership,
    prepare_record,
    select_pilot_records,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPOSITORY_ROOT / "config" / "anyscalegrasp_source.json"
HAS_REAL_SOURCE = bool(
    os.environ.get("DEX_YCB_DIR") and os.environ.get("MANO_MODEL_ROOT")
)


class PureContractTests(unittest.TestCase):
    """Exercise selection, transforms, split semantics, and safety guards."""

    def test_config_and_official_handover_frame(self) -> None:
        config = load_config(CONFIG_PATH)
        self.assertEqual(config["release"], "20210415")
        self.assertEqual(official_handover_frame(72), 68)
        self.assertEqual(official_handover_frame(73), 72)
        self.assertEqual(official_handover_frame(1), 0)
        with self.assertRaises(ContractError):
            official_handover_frame(0)

    def test_official_split_semantics(self) -> None:
        split = official_split_membership(subject_index=0, sequence_index=4)
        self.assertEqual(split["s0"], "val")
        self.assertEqual(split["s1"], "train")
        self.assertEqual(split["s3"], "train")
        self.assertEqual(len(split["s2"]["train_serials"]), 6)
        self.assertEqual(len(split["s2"]["val_serials"]), 1)
        self.assertEqual(len(split["s2"]["test_serials"]), 1)
        self.assertEqual(official_split_membership(2, 4)["s0"], "test")
        self.assertEqual(official_split_membership(6, 0)["s1"], "val")
        self.assertEqual(official_split_membership(7, 0)["s1"], "test")
        self.assertEqual(official_split_membership(0, 15)["s3"], "val")
        self.assertEqual(official_split_membership(0, 35)["s3"], "test")

    def test_object_pose_is_world_from_object(self) -> None:
        half_turn_z = np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        translation = np.asarray([0.1, -0.2, 0.3], dtype=np.float32)
        pose = object_pose_matrix(half_turn_z, translation)
        point_object = np.asarray([0.02, 0.03, 0.04, 1.0], dtype=np.float32)
        point_world = pose @ point_object
        np.testing.assert_allclose(point_world[:3], [0.08, -0.23, 0.34], atol=1e-7)

    @unittest.skipUnless(
        HAS_REAL_SOURCE, "DexYCB and MANO environment variables are required"
    )
    def test_full_and_pilot_output_guards(self) -> None:
        config = load_config(CONFIG_PATH)
        source_root = Path(os.environ[config["paths"]["source_env"]])
        mano_root = Path(os.environ[config["paths"]["mano_model_env"]])
        formal_root = Path(os.environ[config["paths"]["processed_root_env"]]) / "DexYCB"
        with self.assertRaisesRegex(ContractError, "Pilot mode cannot write"):
            export_dataset(
                repository_root=REPOSITORY_ROOT,
                config_path=CONFIG_PATH,
                mode="pilot",
                output_root=formal_root,
                max_records=40,
                source_root=source_root,
                mano_model_root=mano_root,
            )
        with self.assertRaisesRegex(ContractError, "requires --confirm-full"):
            export_dataset(
                repository_root=REPOSITORY_ROOT,
                config_path=CONFIG_PATH,
                mode="full",
                source_root=source_root,
                mano_model_root=mano_root,
            )


@unittest.skipUnless(
    HAS_REAL_SOURCE, "DexYCB and MANO environment variables are required"
)
class RealSourceContractTests(unittest.TestCase):
    """Validate the pinned real source and representative left/right geometry."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(CONFIG_PATH)
        cls.source_root = Path(os.environ[cls.config["paths"]["source_env"]]).resolve()
        cls.mano_root = Path(
            os.environ[cls.config["paths"]["mano_model_env"]]
        ).resolve()
        cls.records, cls.inventory = inventory_dataset(cls.source_root, cls.config)
        cls.by_key = {record.source_key: record for record in cls.records}

    def test_complete_source_inventory(self) -> None:
        self.assertEqual(len(self.records), 1000)
        self.assertEqual(self.inventory["valid_handover_count"], 995)
        self.assertEqual(self.inventory["invalid_handover_count"], 5)
        self.assertEqual(self.inventory["total_temporal_frames"], 72746)
        self.assertEqual(self.inventory["source_model_directory_count"], 21)
        self.assertEqual(self.inventory["target_object_count"], 20)
        self.assertNotIn("051_large_clamp", self.inventory["target_object_names"])

    def test_deterministic_pilot_covers_all_target_side_groups(self) -> None:
        valid = [record for record in self.records if record.valid]
        pilot_a = select_pilot_records(
            valid,
            max_records=int(self.config["pilot"]["record_count"]),
            required_source_keys=self.config["pilot"]["required_source_keys"],
        )
        pilot_b = select_pilot_records(
            list(reversed(valid)),
            max_records=int(self.config["pilot"]["record_count"]),
            required_source_keys=self.config["pilot"]["required_source_keys"],
        )
        self.assertEqual(
            [record.source_key for record in pilot_a],
            [record.source_key for record in pilot_b],
        )
        self.assertEqual(len(pilot_a), 40)
        self.assertEqual(
            len({(record.ycb_id, record.handedness) for record in pilot_a}), 40
        )

    def test_left_and_right_native_common_equivalence(self) -> None:
        normalizer = ManoNormalizer(
            self.mano_root,
            equivalence_tolerance_m=float(
                self.config["mano"]["equivalence_tolerance_m"]
            ),
        )
        geometry_cache = ObjectGeometryCache(self.source_root)
        representative_keys = (
            self.config["pilot"]["representative_left_source_key"],
            self.config["pilot"]["representative_right_source_key"],
        )
        seen_sides = set()
        for source_key in representative_keys:
            prepared = prepare_record(
                self.by_key[source_key],
                normalizer=normalizer,
                geometry_cache=geometry_cache,
                contact_threshold_m=float(self.config["contact"]["threshold_m"]),
            )
            side = prepared.source.handedness
            seen_sides.add(side)
            hand = prepared.record["hand"][side]
            self.assertLessEqual(
                prepared.native_common_vertex_max_error_m,
                float(self.config["mano"]["equivalence_tolerance_m"]),
            )
            self.assertLessEqual(
                prepared.native_common_joint_max_error_m,
                float(self.config["mano"]["equivalence_tolerance_m"]),
            )
            self.assertEqual(np.asarray(hand["joints_3d_world_m"]).shape, (21, 3))
            self.assertEqual(np.asarray(hand["contacts"]).shape, (5,))
            self.assertEqual(len(hand["joint_names"]), 21)
        self.assertEqual(seen_sides, {"left", "right"})


if __name__ == "__main__":
    unittest.main()
