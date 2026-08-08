# DexYCB lift-off grasps in a table frame

This producer implements the contract tracked by
[`DexGrasp-TH/AnyScaleGraspMain#58`](https://github.com/DexGrasp-TH/AnyScaleGraspMain/issues/58).
It is a versioned alternative to the Issue #34 official handover-keyframe
export. The two policies coexist; this producer never overwrites the existing
world-frame DexYCB artifact.

## Scope and source contract

- Dataset: DexYCB 20210415 trajectory release.
- Toolkit reference: `NVlabs/dex-ycb-toolkit@64551b001d360ad83bc383157a559ec248fb9100`.
- Statistical key: `subject_id/sequence_id`; synchronized cameras never create
  duplicate records.
- Read inputs: sequence `meta.yml`, sequence `pose.npz`, the referenced
  `calibration/extrinsics_<id>/extrinsics.yml`, YCB target meshes, subject MANO
  calibration, and licensed MANO v1.2 assets.
- Not read: RGB, depth, segmentation, or per-camera `labels_*.npz`.

DexYCB world coordinates are tied to the calibration master camera, so world
`+z` is not gravity. The producer resolves the AprilTag transform named by
`meta.yml["extrinsics"]` and emits a right-handed table frame with:

```text
+z: upward / anti-gravity
x,y: AprilTag-aligned tabletop axes
units: meters
physical tabletop surface: z = 0
```

DexYCB does not contain an IMU gravity annotation. The contract therefore
means a validated tabletop-normal frame under the horizontal-table assumption,
not sensor-measured exact gravity.

## Table surface calibration

AprilTag orientation supplies the axes, but AprilTag `z=0` is not silently
treated as the physical tabletop. For each of the ten extrinsics calibration
ids, the producer:

1. transforms every target object's canonical mesh through the first four
   trajectory frames;
2. computes the median mesh-support height for each physical sequence;
3. takes the calibration-level median, removes sequences farther than 15 mm,
   and recomputes the inlier median;
4. places table `z=0` at that deterministic surface estimate.

The calibration manifest stores the preliminary and final offsets, inlier
counts, residual quantiles, and both table/world transforms. A sequence whose
initial target support is more than 15 mm from the calibrated table is labeled
`initial_target_not_on_calibrated_table`; it is not reinterpreted as a tabletop
lift.

## Lift-off selection

For target mesh vertices `V_object`, the producer computes every frame's exact
minimum table-normal support height:

```text
V_table(t) = T_table_from_world @ T_world_from_object(t) @ V_object
support(t) = min(V_table(t).z)
```

Selection uses displacement relative to the sequence's initial four-frame
support median. The pinned default is:

```text
last supported: displacement <= 0.002 m
first airborne: displacement >= 0.005 m for 3 consecutive frames
selected frame: first airborne frame
ambiguity: return to support for 3 consecutive frames after the first lift
```

This mesh-support rule avoids treating object-origin motion or table-pivoting
as direct height. The record retains `last_supported_frame`,
`first_airborne_frame`, the uncertainty bracket, table clearance, relative
lift displacement, thresholds, persistence, explicit selection/record status,
and the official handover frame.

The producer explicitly rejects:

- an initial target outside the calibrated tabletop tolerance;
- unstable initial support;
- an invalid/discontinuous object trajectory;
- no persistent lift;
- no supported-to-airborne bracket;
- a persistent return to support/multiple lift;
- an all-zero MANO pose at the selected lift-off frame.

There is no official-frame fallback, last-valid-hand fallback, MANO
interpolation, or contact-maximizing frame search.

## Formatted record contract

Core object and hand geometry is expressed in the same table frame:

```text
object.pose                 = T_table_from_object
hand.<side>.trans           = wrist_table_m
hand.<side>.rot             = table-frame global axis-angle
hand.<side>.mano_pose       = local axis-angle 45 (unchanged)
hand.<side>.joints_3d_table_m
```

The producer applies:

```text
T_table_from_object = T_table_from_world @ T_world_from_object
wrist_table = T_table_from_world @ wrist_world
R_table_from_hand = R_table_from_world @ R_world_from_hand
joints_table = T_table_from_world @ joints_world
```

MANO betas, local joint pose, scale, handedness, object-relative geometry,
fingertip distances, and derived contact flags remain invariant. Source world
poses/joints, native PCA values, exact transforms, and calibration provenance
remain in `extra`. Table joints are never mislabeled as
`joints_3d_world_m`. Every prepared record stores numeric errors for native
MANO reconstruction, world/table MANO reconstruction, object-relative
vertices/joints, and fingertip-distance invariance; the configured tolerance
is 0.5 micrometers.

## Execution

Use the same runtime and licensed MANO assets as the Issue #34 producer:

```bash
export DEX_YCB_DIR=/path/to/DexYCB
export MANO_MODEL_ROOT=/path/to/mano_v1_2/models
export ANYSCALEGRASP_DATA_ROOT=/path/to/AnyScaleGrasp
```

Run a full in-memory validation without writing artifacts:

```bash
python scripts/export_anyscalegrasp_liftoff.py --mode dry-run
```

Write full selection/calibration evidence without processed grasp records:

```bash
python scripts/export_anyscalegrasp_liftoff.py \
  --mode audit \
  --output-root /path/to/new/dexycb-liftoff-audit
```

Write the deterministic 40-record pilot to a new isolated root and validate it:

```bash
python scripts/export_anyscalegrasp_liftoff.py \
  --mode pilot \
  --max-records 40 \
  --output-root /path/to/new/DexYCB-liftoff-pilot-40

python scripts/validate_anyscalegrasp_liftoff.py \
  --output-root /path/to/new/DexYCB-liftoff-pilot-40
```

Render the pinned representative trajectory evidence from a new audit:

```bash
python scripts/plot_anyscalegrasp_liftoff_audit.py \
  --audit-root /path/to/new/dexycb-liftoff-audit \
  --output-dir /path/to/new/dexycb-liftoff-plots
```

`audit`, `pilot`, and `full` reject existing output roots. `pilot` and `full`
also reject the legacy `$ANYSCALEGRASP_DATA_ROOT/DexYCB` root. Full mode is
implemented but must receive a separately approved new output name/path and
requires both an explicit `--output-root` and `--confirm-full`.

## Output evidence

Audit output contains:

```text
dataset_inventory.json
table_calibration_manifest.json
source_inventory.jsonl
selection_manifest.jsonl
trajectory_manifest.jsonl
failure_manifest.jsonl
summary.json
resolved_config.json
```

Pilot/full output adds formatted records, copied self-contained target assets,
record/asset hashes, processing config, and a processing log. The independent
validator recomputes the complete source inventory, deterministic pilot/full
record set, table calibrations, selection policy, MANO normalization,
table-frame transforms, object-relative geometry, contacts, per-record
manifest rows, summary, hashes, object asset inventory, and
no-symlink/no-hardlink guards.

## Tests

```bash
python -m unittest tests.test_anyscalegrasp_liftoff -v
```

Without `DEX_YCB_DIR` and `MANO_MODEL_ROOT`, pure synthetic transform,
selection, ambiguity, and safety tests run while real-source tests are skipped
with an explicit reason. The existing Issue #34 tests remain independent and
must continue to pass.
