# Configs

YAML inputs for the pilot, the hi-res track, and the frontier stack. Paths are
repository-relative; run commands from the repository root.

## Regions

| File | Purpose | Status |
|---|---|---|
| `regions/az.yaml` | Arizona pilot AOIs, roles, projects | Archived pilot |
| `regions/az_hires.yaml` | Hi-res structure-track AOIs | Current hi-res track |
| `regions/mx_maya.yaml` | Yucatán preset for Chactún work | Extension preset, not evaluated here |
| `regions/us_ak.yaml` | Alaska preset | Extension preset, not evaluated here |
| `regions/us_co.yaml` | Colorado preset | Extension preset, not evaluated here |

## Training

| File | Purpose | Status |
|---|---|---|
| `train_az.yaml` | Archived 1 m patch + U-Net pilot | Historical |
| `train_general_fast.yaml` | Archived Arizona generalization run | Historical; manual input to `earthmark train --config` |
| `train_az_hires.yaml` | 0.5 m structure-boundary training | Current hi-res track |

## Frontier

| File | Purpose |
|---|---|
| `frontier_omni.yaml` | Default frontier config: data root, views, seed, localizer, Micro-Jev, gates |
| `frontier_holdout.yaml` | Holdout A site lists; documentation record, not read by current code |

Gate definitions live in `src/earthmark/frontier/evaluate.py::gate_table`;
`frontier_omni.yaml` supplies the configurable thresholds `chactun_ap`,
`az_min_area_m2`, `az_recall`, and `az_fp_per_km2` read by those gates. See
[`docs/frontier/README.md`](../docs/frontier/README.md).

## Evaluation and release

| File | Purpose |
|---|---|
| `eval.yaml` | Matching, bootstrap, threshold, and negative-control defaults |
| `web.yaml` | Site name, imagery service, attribution, image size |
| `taxonomy.yaml` | Canonical feature types and aliases |
