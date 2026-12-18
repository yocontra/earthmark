# Scripts

Standalone research and operations scripts. Run them from the repository root:

```bash
uv run python scripts/<name>.py --help
```

Frontier and SAM-bootstrap scripts need the optional extra:
`uv run --extra frontier python scripts/<name>.py`.

Direct execution puts `scripts/` on `sys.path`, so the sibling imports used by
the native-tile and triage scripts resolve. `scripts/labeling/` is the current
labeling app; `docs/` explains the protocols and caveats.

## Hi-res acquisition and annotation

| Script | Purpose |
|---|---|
| `fetch_hires_az.py` | Acquire AZGeo 2023 NAIP orthoimagery at native 0.3 m |
| `fetch_hires_lidar.py` | Acquire 3DEP lidar and build 0.5 m bare-earth terrain |
| `fetch_hires_naip.py` | Fetch native NAIP rasters without upsampling |
| `align_lidar_legacy.py` | Align native relief to legacy annotation-crop pixels |
| `make_crops.py` | Fetch a metric-square NAIP crop with bounds metadata |
| `make_lidar_crops.py` | Fetch 1 m DEM crops and render lidar relief |
| `make_structure_visual.py` | Render the structure layer used by the labeler |
| `bootstrap_ai_labels.py` | AI bootstrap labels for unlabeled Arizona crops |
| `codex_fill_batch.py` | Ask Codex to fill structure footprints, then export GeoJSON |
| `codex_multimodal.py` | Two-pass NAIP + lidar annotation |
| `refine_codex_multimodal.py` | Move AI proposals onto visible wall outlines |
| `ingest_codex_mm.py` | Ingest reviewed multimodal proposals as a GeoPackage |
| `ingest_filled.py` | Convert filled-mask GeoJSON to a training GeoPackage |
| `merge_labels.py` | Merge label GeoPackages, deduplicating by `feature_id` |

Source detail and measured A/B results: [`docs/hires/DATA_SOURCES.md`](../docs/hires/DATA_SOURCES.md).
Annotation protocol: [`docs/hires/ANNOTATION.md`](../docs/hires/ANNOTATION.md).

## Frontier and site detector

| Script | Purpose |
|---|---|
| `build_fast_terrain.py` | Build six-band 1 m terrain from a fast DEM export |
| `build_negative_tiles.py` | Build all-zero negative-control tiles |
| `build_osm_presence_dataset.py` | Build OSM presence crops and negatives |
| `train_presence_classifier.py` | Train and scan the OSM presence classifier |
| `build_site_detector_dataset.py` | Build full 300 m positive/negative tiles |
| `train_site_detector.py` | Train the joint presence + bbox detector |
| `geometric_site_detector.py` | Ring and line candidate detector for terrain |
| `model_soup.py` | Average compatible checkpoints into a model soup |
| `hillclimb_fold0.py` | Record and rank fold-0 small-structure experiments |
| `train_small_structure_fold0.py` | Train the fold-0 small-structure arm |
| `eval_small_structure_fold0.py` | Evaluate the small-structure arm |
| `eval_site_boxes.py` | Evaluate one ruin-site bbox per fold-0 crop |
| `eval_all_site_boxes.py` | Evaluate bboxes on every labeled instance crop |

`site_bbox_common.py` holds the shared bbox, model-loading, and reference-bbox
helpers imported by both site evaluators.

These reproduce the experiments recorded in
[`docs/frontier/HISTORY.md`](../docs/frontier/HISTORY.md), not the current gate
result. `build_osm_presence_dataset` is imported by
`train_presence_classifier`; `build_site_detector_dataset` feeds
`train_site_detector`.

## Native statewide screening

| Script | Purpose |
|---|---|
| `native_tile_scan.py` | Scan one 1 m DEM tile, one window at a time |
| `native_tile_loop.py` | Sequential scan over all Arizona 1 m DEM tiles |
| `triage_candidates.py` | Triage candidates against real NAIP imagery |
| `triage_tile_worker.py` | Per-tile triage with the NAIP field gate |
| `package_candidates.py` | Merge per-tile triage into a candidate package |
| `ingest_candidate_audit.py` | Ingest audit labels as positive/negative tiles |

`triage_candidates`, `triage_tile_worker`, and `ingest_candidate_audit` share
the model loader and triage helpers; both triage entry points use the same
candidate selection, dedupe radius, and record schema. Keep those modules
together. The campaign is documented in
[`docs/frontier/HISTORY.md`](../docs/frontier/HISTORY.md).

## Reference and utility

| Script | Purpose |
|---|---|
| `freeze_reference_data.py` | Freeze and verify evaluation reference data |
| `fetch_osm_positives.py` | Refetch shared OSM positive crops |
| `labeling/register_lidar_layers.py` | Render aligned lidar previews for annotation crops |
| `labeling/` | FastAPI labeling harness and static UI |

Reference-data policy: [`docs/REFERENCE_DATA.md`](../docs/REFERENCE_DATA.md).
Labeling protocol: [`docs/ANNOTATION.md`](../docs/ANNOTATION.md).
