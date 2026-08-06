# DexYCB to AnyScaleGrasp export

This producer implements the contract tracked by
[`DexGrasp-TH/AnyScaleGraspMain#34`](https://github.com/DexGrasp-TH/AnyScaleGraspMain/issues/34).
DexYCB-specific code remains in `Mingrui-Yu/dex-ycb-toolkit:anyscalemain`;
`HumanGraspData` is only a generic formatted-record consumer.

## Pinned inputs and statistical unit

- Dataset: DexYCB 20210415 trajectory release.
- Toolkit base: `NVlabs/dex-ycb-toolkit@64551b001d360ad83bc383157a559ec248fb9100`.
- Statistical key: `subject_id/sequence_id`; synchronized cameras never create duplicate records.
- Required sequence files: only `meta.yml` and `pose.npz`.
- Representative frame: `max(frame_id where frame_id % 4 == 0)`, matching the pinned toolkit's `is_grasp_target` rule.
- Invalid hand policy: an all-zero `pose_m` at that frame enters `failure_manifest.jsonl`; there is no last-valid-frame fallback.
- MANO: v1.2, native handedness and subject betas, with the left/right model hashes pinned in the source config.

The configured source inventory is 10 subjects, 1,000 physical sequences,
72,746 temporal frames, 995 valid handover records, and 5 invalid handover
records. There are 21 source model directories but only 20 actual grasp
targets; `051_large_clamp` is not exported as a target.

## Record contract

Each successful sequence produces one `.npy` dictionary with `object`, `hand`,
and `extra` entries:

- `object.pose` is `T_world_from_object`, decoded from DexYCB quaternion `xyzw` and translation in meters.
- `object.path` is processed-root-relative and `object.rel_scale` is `1.0` because YCB meshes are already in meters.
- Exactly one of `hand.left` or `hand.right` is populated.
- Native `global_axis_angle_3 + PCA_45` is decoded to common `global_axis_angle_3 + local_axis_angle_45`.
- `hand.trans` is the reconstructed world-frame wrist in meters; `hand.scale` remains `1000.0` for the existing formatted-record MANO convention.
- Native PCA coefficients and native MANO translation are retained in `extra`.
- `joints_3d_world_m` stores the 21 world-frame MANO joints with explicit joint names.
- `official_splits` stores S0, S1, S2, and S3 membership. S2 remains view-dependent serial membership; the explicit scalar compatibility field is labeled `native_split_setup="s0"`.

DexYCB does not provide the formatted dataset's five native fingertip contact
flags. The producer therefore stores a clearly labeled derived contact:

```text
MANO fingertip joints [4, 8, 12, 16, 20]
  -> nearest posed target-mesh vertex
  -> distance < 0.02 m
```

Distances, threshold, joint ids, and method are retained. Contacts neither
select frames nor filter records.

## Environment

Use an environment containing the toolkit runtime dependencies, `manopth`,
SciPy, and Trimesh. The producer resolves data and licensed MANO assets through
environment variables rather than machine-specific paths in source code:

```bash
export DEX_YCB_DIR=/path/to/DexYCB
export MANO_MODEL_ROOT=/path/to/mano_v1_2/models
export ANYSCALEGRASP_DATA_ROOT=/path/to/AnyScaleGrasp
```

The source root is read-only. The formal output is pinned to
`$ANYSCALEGRASP_DATA_ROOT/DexYCB`.

## Execution modes

Run a full read-only inventory, selection, MANO equivalence, geometry, contact,
and asset contract check without creating processed data:

```bash
python scripts/export_anyscalegrasp.py --mode dry-run
```

Write the deterministic 40-record pilot to a new isolated root. It covers all
20 target objects for both native hand sides and retains the full source and
failure manifests:

```bash
python scripts/export_anyscalegrasp.py \
  --mode pilot \
  --max-records 40 \
  --output-root /path/to/new/DexYCB-pilot-40

python scripts/validate_anyscalegrasp.py \
  --output-root /path/to/new/DexYCB-pilot-40
```

Every writing mode fails if the output root already exists. Pilot mode rejects
the formal DexYCB root. It writes through a staging directory and atomically
renames the completed artifact.

Formal full export is intentionally guarded and must be separately approved:

```bash
python scripts/export_anyscalegrasp.py --mode full --confirm-full
```

`full` rejects an alternate destination and writes only to
`$ANYSCALEGRASP_DATA_ROOT/DexYCB`. Do not run this command as part of ordinary
testing or pilot validation.

## Output layout

```text
DexYCB/
├── grasp/<object_name>/<subject_id>__<sequence_id>.npy
├── object/raw_mesh/<object_name>/
│   ├── textured_simple.obj
│   ├── textured_simple.obj.mtl
│   └── texture_map.png
├── manifest/
│   ├── dataset_inventory.json
│   ├── source_inventory.jsonl
│   ├── selection_manifest.jsonl
│   ├── failure_manifest.jsonl
│   ├── object_manifest.json
│   ├── summary.json
│   └── record_sha256.json
├── dexycb_preprocessing_cfg.json
└── dexycb_processing.log
```

The 20 target bundles contain 60 byte-copied files. Source and output SHA-256
values are recorded and the validator rejects symlinks and hardlinks.

## Tests

The standard-library suite includes pure selection/transform/split tests plus
real-source inventory, deterministic pilot selection, and left/right MANO
normalization checks when the environment variables above are available:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The validator independently reloads each record, checks hashes and source
provenance, reconstructs common MANO joints, and recomputes derived contacts.
