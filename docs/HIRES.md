# Hi-res structure-boundary model

Status: **infrastructure complete; acceptance gates blocked by inputs, not by
code.** The 0.5 m QL1/held-out/field claims are not made here. This page records
exactly what ran and what did not.

## What changed

The pilot model scored coarse candidate centres from 112 m crops on a 5 m
lattice and was trained on weak site centres. The hi-res path predicts a filled
structure footprint instead:

- six-band terrain stack `[dem, slrm_5m, svf_5m, positive_openness_5m, slope,
  hillshade_az]` for az in 45/135/225/315;
- 0.5 m filled-polygon labels, binary masks, 112 m patches and 512 m chips;
- AOI-first U-Net segmentation, 5 m component merge, polygon vectorization,
  then a patch score fused as `0.6*patch + 0.4*unet`;
- bbox centre/corner/IoU/boundary metrics in a per-region metric CRS, with
  one-to-one assignment so one component cannot satisfy two features;
- 520 m cross-fold isolation, role-forced folds, frozen thresholds and hashes;
- region adapters for local COG/LAZ, G-LiHT Yucatan, and 3DEP (Colorado/Alaska).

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
uv run earthmark hires hillclimb --run-id iter1
uv run earthmark hires city --run-id iter1
uv run earthmark hires negative --run-id iter1
uv run earthmark hires eval-heldout --run-id iter1
uv run earthmark hires acceptance --run-id iter1
```

## Measured preflight (2026-11-24)

TNM LPC header probes, 1 km tiles, density = header point count / tile area.
`coverage` is the union of tile footprints vs AOI + 200 m clip (1 m tolerance).

| AOI | Role | Tiles | Density pts/m² | Quality | Coverage |
|---|---|---:|---:|---|---|
| circlestone | sample | 12 | 33.6 | QL1 | yes |
| cane_spring | sample | 21 | 6.1 | QL2 | yes |
| queen_valley | sample | 20 | 20.0 | QL1 | yes |
| perry_mesa | train | 9 | probe 429 | unknown | yes |
| pueblo_grande | train | 9 | 14.8 | QL1 | yes |
| mercer | train | 9 | 15.5 | QL1 | yes |
| gila_basin | train | 13 | 11.1 | QL1 | yes |
| sears_kay | train | 9 | probe 429 | unknown | yes |
| wupatki | train | 4 | 3.8 | QL2 | yes |
| flagstaff | validation | 11 | 11.9 | QL1 | yes |

`AZ_NorthCentral_B23` is QL1 for Circlestone/Queen Valley; Cane Spring is only
covered by `AZ_USFSR3_D23` (2023) and `CA_AZ_FEMA_R9_Lidar_2017_D18`, which are
QL2. The plan requires QL1 for every sample AOI, so the 0.5 m sample gate stops
at Cane Spring by design. No 1 m substitution is made for the sample.

## What ran

- 1 m six-band terrain for `circlestone`, `cane_spring`, `queen_valley`,
  `pueblo_grande`: 6 bands, 4 azimuth stacks, SVF/openness, native 800 m crop,
  0.25 m QA preview, `terrain_qa.json` with zero nodata in a 10 m buffer.
- Provisional sample polygons traced from 1 m lidar: Circlestone ring (~35 m
  outer diameter; the published seed point is ~61 m north of the ring centre),
  Cane Spring west/east compounds. Queen Valley is not traceable at 1 m; it is
  not frozen.
- 72 provisional patches and 4 masks; one-epoch smoke training (ConvNeXt-T +
  EfficientNet-B0 U-Net) to exercise the six-band, polygon-mask, checkpoint and
  threshold-loading path.
- `acceptance.json` with every gate marked `pass=false` and `missing` where no
  artifact exists.

## Blockers (cannot be solved by more code)

1. **QL1 at Cane Spring.** Cane Spring has no 2025 QL1 project footprint;
   requiring QL1 blocks the 0.5 m sample gate. Operator decision needed: accept
   QL2 for Cane Spring (lowers the plan gate) or obtain QL1 from another source.
2. **Manual annotations.** The plan needs 100–140 training polygons, ≥15
   validation polygons, and ≥50 held-out polygons across ≥20 sites, each
   two-annotator adjudicated. The repository has 3 provisional training shapes
   and 3 provisional sample shapes; no human adjudication exists. The code
   refuses to report a sample or held-out proof without these.
3. **QL1 download throughput.** `rockyweb.usgs.gov` served ~50–60 KB/s per tile
   in this session; the Circlestone AOI alone is 12 tiles (~2.6 GB). The 0.5 m
   full-AOI run is therefore not completed here; one tile was left downloading.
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
