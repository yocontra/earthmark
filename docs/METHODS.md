# Methods

This document describes what the Arizona pilot actually ran. Where a planned step was not executed, it says so. Numbers match `runs/`, `data/labels/`, `data/patches/index.parquet`, and `data/chips/index.parquet` at the time of writing.

## 1. Scope and claims

Earthmark is a candidate detector for terrain-visible ancestral earthworks in the US Southwest. It answers one narrow question: *does this 112 m terrain crop look like it contains a built structure, and where should a human look next?*

It does not determine age, cultural affiliation, function, or significance. It does not replace field survey. It does not publish new-site coordinates before tribal and SHPO review. The output vocabulary is deliberately "candidate" and "potential earthwork".

The pilot is a negative result. See [`RESULTS.md`](RESULTS.md) for the exact numbers and [`LIMITATIONS.md`](LIMITATIONS.md) for why they should not be extrapolated.

## 2. Region adapter and coverage

`src/earthmark/regions/us_3dep.py` implements the `RegionSource` protocol:

- `query_dem(bbox)` and `query_lidar(bbox)` against `https://tnmaccess.nationalmap.gov/api/v1/products`.
- Dataset names `Digital Elevation Model (DEM) 1 meter` and `Lidar Point Cloud (LPC)`.
- Pagination for AOI-sized queries only. Statewide coverage uses the TNM total plus EPT object listings; it does not paginate 253k lidar tiles.
- Downloads stream to `.part`, verify size, rename, and retry 429/5xx with exponential backoff.
- A coverage audit writes `data/regions/az_coverage.csv`; it is a manifest, not a guarantee of QL.

The historical pilot configuration defines 15 AOIs: 3 test sites, 7 training areas, 1 validation area, 1 test-extra area, and 3 negative controls. The restricted Queen Valley AOI was removed from the public config, leaving 14 AOIs and 2 public test sites. Terrain was built for 13 pilot AOIs. A separate native 1 m statewide pass processed 2,988 unique tiles; it is not a precision-validated statewide screen.

### DEM selection and terrain

Input is the 3DEP 1 m DEM COG. Each AOI is clipped with a 200 m buffer in its native UTM zone. Where DEM projects overlap, the tile with the highest valid fraction at the AOI center is selected; the choice is recorded in `manifest.json`.

For each AOI the current `terrain.py` pipeline writes:

| Product | Definition |
|---|---|
| `dem_1m.tif` | clipped DEM at target resolution (`dem_{resolution}m.tif`), nodata recorded as -9999 |
| `dem_normalized.tif` | masked DEM array under a legacy filename; the percentile-normalized DEM is stack band 0 |
| `slrm_5m.tif`, `lrm_5m.tif` | 5 m smoothed local relief (`DEM - gaussian_filter(DEM, sigma=5 m)`, clipped to ±3 m); `lrm_5m.tif` is a legacy alias of the same array |
| `svf_5m.tif` | sky-view factor from 5 m horizon rays in 16 directions, normalized to 1 on flat ground |
| `positive_openness_5m.tif` | positive openness from the same 5 m, 16-direction horizon, normalized to 1 on flat ground |
| `slope.tif` | Horn 3×3 slope in degrees |
| `hillshade_45.tif`, `hillshade_135.tif`, `hillshade_225.tif`, `hillshade_315.tif` | Horn 3×3 hillshade, altitude 45°, z-factor 2 |
| `stack_az45.tif`, `stack_az135.tif`, `stack_az225.tif`, `stack_az315.tif` | six-band float32 stacks `[dem, slrm_5m, svf_5m, positive_openness_5m, slope, hillshade_<azimuth>]`, nodata -9999; DEM, SLRM, slope, and hillshade percentile-normalized, SVF/openness on their 0–1 scale |
| `stack.tif` | copy of `stack_az315.tif` for legacy consumers |
| `native_800m.tif` | centered 800 m crop of the native-resolution six-band stack |
| `preview.png`, `preview_0.25m.png` | hillshade 315° and SLRM side-by-side; the 0.25 m file is a 2× nearest-neighbor QA preview, not a measurement |
| `manifest.json`, `preview.json`, `terrain_qa.json` | output and parameter record (`stack_bands`, `azimuths`, `outputs`, `parameters`, `valid_fraction_gate`, preview metadata), QA, and preview metadata |

`manifest.json` records `stack_bands: ["dem", "slrm_5m", "svf_5m", "positive_openness_5m", "slope", "hillshade_315"]`, the four azimuths, output filenames, parameters, and `valid_fraction_gate`; `ground_qa.json` is added when the DEM is built from LAZ. The archived pilot model results below predate the six-band layout and used the legacy three-band subset `[10 m LRM, hillshade 315°, slope]`.

The valid-fraction gate is 95%. The Circlestone, Cane Spring, Queen Valley, Perry Mesa, Flagstaff, and Pueblo Grande stacks passed. Circlestone's manifest records `valid_fraction: 1.0`, CRS `EPSG:26912`, and 1 m pixels. A 0.5 m PDAL path exists in the code but was not used for this pilot; no 0.5 m products are present in `data/derived/`.

## 3. Site registry and weak labels

`src/earthmark/sites.py` builds a public-record registry:

| Source | Records | Notes |
|---|---|---|
| NRHP locations | 406 | no coordinate verification; categories are noisy |
| OpenStreetMap | 229 | ODbL; archaeology tags vary in quality |
| Wikipedia / Wikidata | 71 | coordinates from page metadata |
| Seed sites | 3 | Circlestone, Cane Spring, Queen Valley |
| **Total** | **709** | 74 flagged `verified` (seed + Wikipedia), mostly not archaeology-checked |

Instagram reference posts (Circlestone and Cane Spring) are used as benchmarks, not as registry records; their images are not redistributed. AZSITE was not accessed. Its access policy restricts data to qualified users; no licensed export was supplied, so no AZSITE records are present.

Weak labels are site centers, not structure polygons. `labels bootstrap` turns each AOI-assigned site into a point feature with:

- `confidence = low`, `annotator = weak`, `notes = weak label from <source>`;
- type inherited from the registry, usually `unknown_structure`;
- `sigma = 20 m` when rasterised;
- test sites forced into fold 0.

The resulting label set has **47 features**: 45 `unknown_structure`, 1 `circular_enclosure` (Circlestone), and 1 `rectangular_compound` (Cane Spring Instagram post). Fold counts are 10 / 11 / 7 / 10 / 9. Fold 0 is test, fold 1 is validation, folds 2-4 train. There are **zero manual structure polygons** and **zero negative polygons** in `data/labels/az_labels.gpkg`.

A separate generalization label set (`data/labels/az_labels_general.gpkg`) has 82 features (fold 0: 12) from a 248-record filtered target registry, with 72 physical groups at 100 m and no split violations at 100 m. The general dataset has 1,104 positive / 2,824 negative patch crops (13 features produced fewer than 16 positives) and 217 positive / 651 negative chips. The generalized run is final and negative: patch validation AP 0.889, U-Net AP 0.198 / Dice 0.096 (3 epochs), held-out AP 0.000 with 0 TP over 169.18 km², 5.25 FP/km², and 12.14 FP/km² on negative controls. It is not usable and is not the pilot model.

The four records used in the held-out seed test are the three seed centers plus the Instagram-derived Cane Spring compound label. The Cane Spring seed and Instagram records are 0 m apart, so the test set is three physical locations. That is a tiny, highly local test set.

## 4. Crops and chips

`patches build` reads the six-band `stack.tif` and samples 112×112 px crops at 1 m (112 m field of view). The archived pilot datasets used the legacy three-channel subset `[10 m LRM, hillshade 315°, slope]`:

- 10 positives per feature, sampled over the feature point;
- 25 negatives per feature from a 50-300 m ring plus random AOI negatives;
- crops with more than 5% nodata are skipped;
- stored as float16 shards with an index.

Pilot dataset: **624 positive and 1,600 negative patches (2,224 total)**. By AOI: Perry Mesa 2,000, Cane Spring 112, Circlestone 56, Queen Valley 56. By fold: 504 test, 560 validation, 1,160 train.

`chips build` samples 512×512 px chips at 1 m (512 m field of view), 50% overlap, Gaussian heatmap targets (sigma 20 m for weak labels):

- **107 positive and 321 negative chips (428 total)**;
- chips are concentrated in Perry Mesa (237) and Flagstaff (133), with 22 in Queen Valley, 21 in Circlestone, and 15 in Cane Spring.

These counts meet the planned dataset minimums (≥600 positive patches, ≥1,500 negative patches, ≥40 positive chips, ≥300 negative chips). They do not fix the label-quality problem.

## 5. Models

### Stage A: patch classifier

- `timm.create_model("resnet18", pretrained=True, num_classes=1)`.
- Input 3×112×112, ImageNet normalization, one logit.
- AdamW, learning rate 1e-4, weight decay 1e-4, batch 64, 10 epochs, BCE-with-logits.
- Augmentation: flips, 90° rotations, color/brightness jitter, noise, blur, channel dropout, random resized crop.
- Best checkpoint at epoch 9; train loss 0.234, validation loss 0.306.
- Validation AP 0.883, accuracy 0.877 on 560 crops; **optimistic because of cross-fold leakage** (near-duplicate sites 36-82 m apart split across folds; 137 positive crops contain cross-fold features).

The validation AP is high because the positive crops are centered on the same weak site points used to generate them, and because near-duplicate records leak across folds. It does not imply candidate-level precision.

### Stage B: context U-Net

- `segmentation_models_pytorch.Unet`, encoder `efficientnet-b0`, ImageNet weights, 3 input channels, 1 output class.
- Input 3×512×512.
- Loss `0.5 * BCEWithLogitsLoss(pos_weight=10) + 0.5 * Dice`.
- AdamW, learning rate 1e-4, weight decay 1e-4, cosine schedule, batch 8, 30 epochs maximum, early-stopping patience 8.
- Best epoch 16; 25 epochs run. Last-epoch validation AP 0.347, Dice 0.180 on 165 chips; best-checkpoint metrics were not recorded.

The U-Net did not converge to a useful localizer. Its last-epoch AP is far below the patch classifier's, and the Dice score shows the predicted heatmaps overlap the weak 20 m targets poorly. The reported numbers are from the final epoch, not the selected checkpoint.

### Inference and ranking

`infer` slides 112 m crops at 5 m stride, averages overlaps into a 5 m probability grid, thresholds at 0.55, keeps connected components of at least two cells, and scores candidates as:

```
patch_score = mean probability in the component
candidate_score = 0.7 * patch_score + 0.3 * unet_score
```

NMS merges candidates within 20 m. Ranks are assigned by score: Rank I is the top 10%, Rank II the next 30%, Rank III the rest. On a small AOI this makes rank thresholds unstable; 16 candidates produce 2 Rank I, 5 Rank II, and 9 Rank III.

A coarse-to-fine statewide path (`screen.py`) exists but was not executed in the pilot. A separate native tile pass processed 2,988 unique footprints, and two audited negative batches were added to the detector. Neither makes the detector release-ready.

## 6. Evaluation

`eval.py` matches predictions greedily, highest score first, one-to-one, to ground-truth features within `max(15 m, 0.5 × feature diameter)` of the feature centroid.

Reported metrics:

- AP and precision/recall at thresholds 0.30, 0.50, 0.70;
- FP/km² over the evaluated AOI area;
- `recall_within_30m` and `recall_within_50m`;
- site detection (any candidate within 50 m);
- Rank I/II/III precision;
- suggestions per matched label;
- bootstrap 95% CI by site, 1,000 resamples.

The pilot run `runs/patch_unet_test` evaluates the three test AOIs. Its `meta.json` records `area_km2: 9.0`, which is wrong: each 1.5 km-buffer stack is about 3.4 km × 3.4 km, and the three stacks total 34.66 km². The stored `fp_per_km2 = 17.44` is therefore not used. The corrected rate is 157 / 34.66 = 4.53 FP/km². The artifact is left as generated and flagged in `RESULTS.md`.

The baseline comparison in `runs/baseline_*` originally ran on all 47 weak labels and 160.2 km². Those numbers are not comparable to the 4-record seed test. DINOv2 was re-run after a chip-metadata fix; on the fair set it produced 58 scored candidates, 7 selected, 7 false positives, and 0 true positives. The fair baseline numbers on the same 4 records / 34.66 km² are reported in `RESULTS.md`.

### Harness defects and the follow-up audit

The pilot ran before the follow-up audit. These defects affected the reported numbers:

- Fold assignment keyed on site ID, not spatial clustering. OSM way and NRHP IDs 36-82 m apart were split across folds; 137 positive crops contain cross-fold features. Patch validation AP 0.883 is optimistic.
- The patch classifier's fold-0 crop AP is 0.921, driven by 5 Perry Mesa OSM features. Seed-site patch probabilities are 0.13-0.40. This is not detection.
- `evaluate_run` evaluated fold-0 runs against all 47 labels, not the 4-record test subset. The old fold-0 baseline metrics are invalid for headline use.
- U-Net metrics were reported for the last epoch, not the best checkpoint.
- The four test records include a 0 m duplicate (Cane Spring seed + Instagram), so they represent three physical locations.

A follow-up audit added 100 m physical-site grouping, cross-split crop rejection, fold/AOI-filtered ground truth, stack-derived area, best-epoch metrics, 50 m dedupe, manual-low-confidence sigma, and lattice-aware overlays. The pilot numbers reported here predate those fixes and have not been recomputed; they remain the historical negative result. The generalized retrain is final and negative: AP 0.000, zero true positives, 5.25 FP/km², and 12.14 FP/km² on negative controls.

## 7. Desk verification packets

`findings verify` writes one directory per shortlisted candidate:

- `lidar_1m_hs315.jpg`, `lidar_1m_hs45.jpg`, `lidar_1m_lrm.jpg`, `lidar_1m_slope.jpg`;
- `satellite.jpg` from USGS The National Map Orthoimagery, same extent;
- `overlay.png` with model heatmap and candidate circle;
- `patch_probability.png`;
- `context.json` with scores, rank, elevation, slope, distance to nearest known site, and sources;
- `notes.md` with the model summary, alternative explanations, and empty analyst fields.

`verification_level` is set to `L1_lidar` when the lidar renderings exist. That is a statement about files, not about human judgement. L2 requires satellite/context corroboration and a public-record check; L3 requires expert review and a publication decision. No finding is L2 or L3.

The packet generator also writes `data/findings/findings.gpkg` and `public_findings.json`. All 16 current records are withheld (`public = false`, `sensitive = true`), `reviewer = ""`, and `screening_minutes = 0`; `public_findings.json` is empty. The public website build is intentionally empty until review, while the private review build shows the full atlas. See [`SENSITIVITY.md`](SENSITIVITY.md).

## 8. Reproducing the pilot

```bash
uv sync --group dev
uv run earthmark coverage --region az --out data/regions/az_coverage.csv
uv run earthmark fetch --region az --aoi circlestone --kind dem
uv run earthmark terrain --region az --aoi circlestone --resolution 1
uv run earthmark sites build --region az
uv run earthmark labels bootstrap --region az
uv run earthmark patches build --region az --resolution 1 --size 112
uv run earthmark chips build --region az --resolution 1 --size 512
uv run earthmark train --config configs/train_az.yaml
uv run earthmark eval compare --runs "baseline_random baseline_classical baseline_dino patch_unet_test"
uv run earthmark infer --aoi circlestone
uv run earthmark findings verify --limit 200
uv run python web/build.py
uv run earthmark release-check
```

Hardware: Apple M2 Max, MPS backend, float32. Training used the cached 3DEP DEMs, not raw LAZ. Environment: Python 3.15, GDAL 3.8+, PDAL 2.10+.

## 9. What the pilot did not run

- The legacy statewide coarse-to-fine inference path. A separate native tile pass did run; see `docs/frontier/HISTORY.md` for its negative-result campaign.
- Manual structure annotation or negative polygons.
- 0.5 m lidar reconstruction.
- Hard-negative mining or active learning inside the pilot. The later native pass added audited negatives, but no validated positives.
- ADAF, Q2000, or any external model transfer.
- Cross-state generalization (not run; the generalized-Arizona run is negative).
- Any field visit.

These omissions are part of the result, not footnotes. The pipeline is a scaffold with a working end-to-end shape and a failing detector.
