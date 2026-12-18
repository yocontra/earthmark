# Reference evaluation data

The reference set is the answer key for Earthmark evaluation. It is frozen so a
model run, a crop rebuild, or a labeler export cannot silently change the data a
reported score was computed against.

The reference files themselves are local-only and gitignored; the frozen
manifest is not shipped because it contains private label paths. Reviewers with
the private data export can reproduce the freeze with the command below.

## What is frozen

`scripts/freeze_reference_data.py` writes
`data_hires/audit/reference_manifest.json`, outside the frozen files themselves.
The manifest currently pins 74 files (846,176,335 bytes):

| Group | Files |
|---|---|
| `labels` | `data_hires/labels/human.gpkg`, `data_hires/labels/sample_frozen.gpkg` |
| `split` | `data_hires/labels/splits.json`, `data/frontier/raw/arizona/split.json`, `data/frontier/raw/uk/split.json`, `data/frontier/raw/ireland/split.json` |
| `human_frame` | `.json` and `.png` annotation frames for the nine human crops: `heldout_03`, `kinishba`, `perry_mesa_s1`–`s4`, `pueblo_grande_s1`, `tuzigoot`, `wupatki_s4` |
| `sample_frame` | `.json` and `.png` annotation frames for the three frozen sample crops: `circlestone`, `cane_spring`, `queen_valley` |
| `evaluation_tile` | Nine `data/frontier/raw/arizona/tiles/*.npz` human-mask tiles; nine `arizona/instance_tiles/*.npz`; three `arizona/instance_samples/*.npz`; the UK holdout tiles listed in `uk/split.json`; the Ireland holdout tiles listed in `ireland/split.json` |

Each record stores the repository-relative path, group, source description,
byte size, SHA-256, creation time, and modification time. The manifest also
records its own creation time, the reviewed-label export destination, and the
protected export paths.

The frozen files are evaluation-only. Do not train on `human.gpkg`,
`sample_frozen.gpkg`, or the frozen sample crops, and do not rewrite them.

## Commands

```bash
# Hash the current reference set and replace the manifest
make reference-freeze
# or: uv run python scripts/freeze_reference_data.py

# Check every recorded file; exits 1 on any missing or changed file
make reference-verify
# or: uv run python scripts/freeze_reference_data.py --verify
```

Expected output when the tree is unchanged:

```text
OK: 74 reference files match the manifest.
```

A failed check reports each issue as `[missing]`, `[size_changed]`, or
`[hash_changed]` with the path and expected/actual values. The command exits
non-zero, so CI or a release check can gate on it. A missing or malformed
manifest is reported as `[manifest_invalid]`.

## Labeler export safety

**The labeler export destination must not be `data_hires/labels/human.gpkg`
or `data_hires/labels/human.geojson`.** Both files are frozen oracle data.

The labeler's canonical export writes only
`data_hires/labels/reviewed_labels.gpkg` after calling `assert_safe_export`.
`GET /api/export.geojson` writes that GeoPackage and streams the current
review labels as an in-memory GeoJSON FeatureCollection in the HTTP response;
it never writes `human.geojson` or `human.gpkg`.

Export code must call the guard before writing:

```python
from scripts.freeze_reference_data import assert_safe_export

assert_safe_export(destination)  # raises FrozenWriteError for a frozen path
destination.parent.mkdir(parents=True, exist_ok=True)
destination.replace(...)
```

The standalone check is also available for scripts and CI:

```bash
make reference-guard DEST=data_hires/labels/reviewed_labels.gpkg
uv run python scripts/freeze_reference_data.py --guard-export data_hires/labels/human.gpkg
```

The second command exits 1 and instructs the caller to export reviewed labels
to `data_hires/labels/reviewed_labels.gpkg` instead. Never bypass, delete, or
rename a frozen file to make an export succeed; change the export destination.

The guard knows the built-in protected paths even before a manifest exists, and
adds every manifest record when the manifest is present.

## Updating the freeze

Re-freezing is an explicit, reviewed data change, not a side effect of a run:

1. Confirm the new content is intended to become the evaluation reference.
2. Run `make reference-freeze`.
3. Run `make reference-verify`.
4. Preserve the manifest change with the data change so reviewers can see both.
   `data_hires/` is git-ignored by default; archive the manifest with the
   reference data, or force-add this one path if your workflow versions it.

Rebuilding derived evaluation tiles for a new experiment is not a reason to
re-freeze the reference set. Use a separate output directory for experimental
tiles.

## Limits

- Verification checks the recorded files only. Extra files added to a frozen
  directory are not detected.
- The manifest is not cryptographically signed and lives in the same repository
  as the data. It detects accidental drift, not a deliberate rewrite of both
  the data and the manifest.
- Creation and modification times are informational. SHA-256 and size are the
  authoritative checks.
- `--verify` does not recompute the expected file list from `split.json`; if a
  split changes, re-freeze and review the manifest diff.
