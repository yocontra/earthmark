# Hi-res structure-boundary model

Status: **infrastructure complete; the 0.5 m model was trained on provisional
labels (iter1) and failed; acceptance gates are blocked by inputs, not by
code.** The 0.5 m QL1/held-out/field claims are not made here. This page records
exactly what ran and what did not. Source acquisition and A/B detail are in
[`DATA_SOURCES.md`](DATA_SOURCES.md).

## What changed

The pilot model scored coarse candidate centers from 112 m crops on a 5 m
lattice and was trained on weak site centers. The hi-res path predicts a filled
structure footprint instead:

- six-band terrain stack `[dem, slrm_5m, svf_5m, positive_openness_5m, slope,
  hillshade_az]` for az in 45/135/225/315;
- 0.5 m filled-polygon labels, binary masks, 112 m patches and 512 m chips;
- AOI-first U-Net segmentation, 5 m component merge, polygon vectorization,
  then a patch score fused as `0.6*patch + 0.4*unet`;
- bbox center/corner/IoU/boundary metrics in a per-region metric CRS, with
  one-to-one assignment so one component cannot satisfy two features;
- 520 m cross-fold isolation, role-forced folds, frozen thresholds and hashes;
- US 3DEP acquisition for other states (no non-US adapter is implemented).

Polygon drawing rules and freeze requirements are in
[`ANNOTATION.md`](ANNOTATION.md).

## Commands

```bash
uv run earthmark hires preflight --region az_hires
uv run earthmark hires fetch --region az_hires --aoi circlestone
uv run earthmark hires terrain --region az_hires --aoi circlestone --resolution 0.5
uv run earthmark hires labels assign --region az_hires
uv run earthmark hires labels validate --region az_hires
uv run earthmark hires patches --region az_hires --size 224
uv run earthmark hires chips --region az_hires --size 1024 --stride 256
uv run earthmark hires train --config configs/train_az_hires.yaml --run-id iter1
uv run earthmark hires hillclimb --run-id iter1 --resolution 0.5
uv run earthmark hires city --run-id iter1
uv run earthmark hires negative --run-id iter1
uv run earthmark hires eval-heldout --run-id iter1
uv run earthmark hires acceptance --run-id iter1
uv run earthmark hires heldout-select
uv run earthmark hires pretrain --epochs 100 --tiles 300000
```

## Measured preflight (2026-11-24)

TNM LPC header probes, 1 km tiles, density = header point count / tile area.
`coverage` is the union of tile footprints vs AOI + 200 m clip (1 m tolerance).

| AOI | Role | Tiles | Density pts/m² | Quality | Coverage |
|---|---|---:|---:|---|---|
| circlestone | sample | 12 | 35.4 | QL1 | yes |
| cane_spring | sample | 21 | 9.7 | QL1 | yes |
| queen_valley | sample | 20 | 20.8 | QL1 | yes |
| perry_mesa | train | 9 | 13.7 | QL1 | yes |
| pueblo_grande | train | 9 | probe 429 | unknown | yes |
| mercer | train | 9 | 12.3 | QL1 | yes |
| gila_basin | train | 13 | 15.6 | QL1 | yes |
| sears_kay | train | 9 | 21.6 | QL1 | yes |
| wupatki | train | 4 | 3.8 | QL2 (dropped) | yes |
| flagstaff | validation | 11 | 13.8 | QL1 | yes |

`AZ_NorthCentral_B23` is QL1 for Circlestone/Queen Valley; Cane Spring is
covered by `AZ_USFSR3_D23` (2023) and `CA_AZ_FEMA_R9_Lidar_2017_D18`, and the
tile-header density (9.7 pts/m²) meets the QL1 floor. `wupatki` (QL2, 3.8) is
dropped from training; `pueblo_grande` needs a header re-probe after a 429.

## AI-provisional annotation (operator-authorized)

The operator authorized provisional AI labels for a desk-only run. The pipeline
is generic and never tells the model what is present:

1. Proposal: a ChatGPT vision model sees a NAIP crop plus a matched 1 m lidar
   local-relief crop. It is asked to outline every archaeological feature and to
   label each room/wall/enclosure/platform separately. No site, count, or type
   is supplied.
2. Review: an independent pass sees the same images and classifies every
   proposal as `archaeological_structure`, `natural_feature`, `modern_feature`,
   or `uncertain`. Natural/modern proposals are dropped; uncertain proposals are
   kept as low confidence.
3. Vectorization: pixel polygons are converted to lon/lat, filtered to
   1.5-3000 m², simplified at 0.25 m, and written to a GeoPackage with the
   exact prompt/review text preserved in `notes`.

Current labels: 213 polygons (193 train/sample, 4 validation, 16 held-out
pilot). Sample reference: 4 frozen polygons, including three measured Queen
Valley circles and a southeast wall. Held-out pilot: 16 features / 3 sites, so
it is reported as a pilot, not proof. The 0.5 m gate and field gate remain
unverified by operator decision.

Model result (iter1): patch AP 0.787, U-Net validation AP 0.0003, sample 1 m
0/4 hits, held-out pilot site recall 0.0 (0/16 features, CI 0-0), negative
controls 0.25 FP/km² (upper 95% 0.45). The U-Net does not localize the sparse
AI labels; the model is not usable and no gate beyond negative controls passes.

## What ran

- 1 m six-band terrain for `circlestone`, `cane_spring`, `queen_valley`,
  `pueblo_grande`: 6 bands, 4 azimuth stacks, SVF/openness, native 800 m crop,
  0.25 m QA preview, `terrain_qa.json` with zero nodata in a 10 m buffer.
- Provisional sample polygons traced from 1 m lidar: Circlestone ring (~35 m
  outer diameter; the published seed point is ~61 m north of the ring center),
  Cane Spring west/east compounds. Queen Valley is not traceable at 1 m; it is
  not frozen.
- 72 provisional patches and 4 masks; one-epoch smoke training (ConvNeXt-T +
  EfficientNet-B0 U-Net) to exercise the six-band, polygon-mask, checkpoint and
  threshold-loading path. The smoke 1 m sample run scored 2/3 available features
  with 0/3 bbox passes (IoU ~1e-4, boundary p95 ~2.2 km), an untrained-model
  sanity result, not a detection claim.
- `acceptance.json` with every gate marked `pass=false` and `missing` where no
  artifact exists.
- 25 deterministic NRHP held-out AOIs (`data_hires/heldout/`), selected by
  OBJECTID and excluding sites within 5 km of sample/training AOIs. Polygons are
  not drawn; the AOIs alone do not satisfy the held-out gate.
- One-epoch DINO-style SSL smoke run (`runs/hires/ssl/ssl_backbone.pt`,
  loss 5.31); the 100-epoch 2×A100 run remains blocked.

## Blockers (cannot be solved by more code)

1. **QL1 provenance.** Cane Spring's QL1 status is inferred from tile density,
   not a project QL field; `pueblo_grande` has an unresolved header probe. The
   plan's QL1 condition is met empirically, but the provenance is `empirical`.
2. **Manual annotations.** The plan needs 100–140 training polygons, ≥15
   validation polygons, and ≥50 held-out polygons across ≥20 sites, each
  two-annotator adjudicated. The repository has 213 AI-provisional polygons
  (193 train/sample, 4 validation, 16 held-out pilot); no human adjudication
  exists. The code refuses to report a sample or held-out proof without these.
3. **QL1 download throughput.** `rockyweb.usgs.gov` served ~50–60 KB/s per tile
   and stalled at ~150/195 MB in this session; the Circlestone AOI alone is 12
   tiles (~2.6 GB). The partial file was removed; that session did not complete
   a full-AOI 0.5 m run. Subsequent builds completed 0.5 m terrain for 11 AOIs
   (see [`DATA_SOURCES.md`](DATA_SOURCES.md)); this blocker now applies to
   statewide acquisition, not the priority AOIs.
4. **GPU/SSL.** No 2×A100. `ssl.enabled=false`; the hi-res config records the
   ImageNet fallback. HRNet-W18 at 1024 px was smoke-tested, not trained for 40
   epochs.
5. **Field review.** No landowner/tribal/SHPO permits, no visits, zero
   field-confirmed sites. No discovery claim is made.
6. **Held-out/cross-region labels.** No held-out or Mexico/Colorado/Alaska
   polygons; `cross_region.json` records the missing labels as a blocker.
7. **GitHub Pages.** The private repo has the Pages workflow, but the account
   plan returns `422` for Pages on a private repo and Actions is over budget.
   The public site is not deployed; `web/public` remains empty of coordinates.

## Gate definition of done

A future run may claim the hi-res result only when `acceptance.json` has
`"passed": true` and `review_hires/SIGNOFF.md` is checked by the operator. The
sample set is a development target; held-out recall with cluster CIs and field
confirmation are the proof.
