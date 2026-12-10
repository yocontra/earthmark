# Omni frontier

The frontier stack is an **agentic terrain detector** with a calibrated local
decision model. It is deliberately separate from the legacy hres pipeline:

```text
ConvNeXt-T proposer
        ↓
8-view terrain sequence → frozen V-JEPA 2 + masked-view predictor
        ↓
Qwen3-VL / Qwen3-VL-8B / Gemma teachers (+ optional TypeSafe Jev teacher)
        ↓
SAM ViT-B automatic candidates (SAM 2.1 unavailable in this build)
        ↓
Micro-Jev: typed calibrated decision, INT8, 4 recurrent steps
```

## Current status

Provenance: `runs/` and `data/` are gitignored local workspaces. Run paths
cited below are local reproduction artifacts; the small strict-evaluation
JSONs shipped with this public repository are under `docs/artifacts/`.

The frontier stack remains **not a release and not production-ready**. The latest
strict evaluation is `docs/artifacts/omni/v21_acceptance.json`; it reports
`passed: false` with **3 of 12 gates passing** (frozen samples plus both Micro-Jev calibration gates). The thresholds in
`configs/frontier_omni.yaml` are unchanged. `docs/artifacts/omni/v5_acceptance.json` is
also `passed: false` with 4/12 gates; v20 is superseded by v21.

| Area | Current measurement | Gate | Result |
|---|---|---|---|
| Chactún | AP/IoU `null` (suite not run in v21) | AP `>= 0.65`, IoU `>= 0.55` | unavailable |
| Micro-Jev (`scope=external_public`) | ECE `0.0277`, Brier `0.0777` | ECE `<= 0.03`, Brier `<= 0.10` | gate pass |
| Arizona, 54 references `>=5 m²` | recall `0.0185`, precision proxy `0.0012`, FP area `0.220 km²/km²` | recall `>= 0.60`, precision `>= 0.41`, FP area `<= 0.20` | fail |
| Arizona frozen samples | `4/4` | `4/4` | gate pass |
| UK | unavailable in v21; v5 measured recall `0.4698`, precision `0.0059`, predicted fraction `0.2311` | recall `>= 0.50`, precision `>= 0.10`, predicted fraction `<= 0.10` | fail |
| Ireland | unavailable in v21; v5 measured recall `0.0`, precision `0.0` | recall `>= 0.40`, precision `>= 0.10`, predicted fraction `<= 0.10` | fail |

There is no frontier release candidate and no passing Arizona model; the
detector must not be described as passing the independent evaluation.
Micro-Jev passes its calibration gates and the frozen-sample gate passes; that
is not an overall pass.

### Blocked on labels

The Arizona gate is limited by the available references, not by a tunable
threshold:

- The authorized human set has 100 polygons. Only 54 are `>=5 m²`, and the
  current 54-reference result matches 1 of those 54 (`1/54 = 0.0185`).
- `46/100` polygons are `<5 m²` and `33/100` are `<1 m²`. The current gate
  scores the 54 retained `>=5 m²` references, where perfect recall is
  `54/54`; scoring all 100 would impose a `54/100 = 0.54` ceiling.
- The four frozen samples are `546–1225 m²` enclosures, while 93% of the 100
  human polygons are `<50 m²`. The model is being trained on a different
  object scale from the one it is scored against.
- The `circlestone` sample polygon was 60 m outside the annotation crop
  (provisional-AI label). It was re-centered on the published Circlestone
  coordinate without changing its footprint; this is a georeferencing fix,
  not a training label. The reference manifest was regenerated.
- The AI bootstrap (`data_hires/labels/ai_bootstrap.gpkg`, 48 crops, 32
  polygons, 12 sites) produced the v6 measurement above; it is not operator
  fine-tuning and does not pass the Arizona gates.
- New labeling is restricted to 7 audit-verified sites. `29` crops are
  excluded, `15` are unverified/hold, and `9` have existing labels. The
  verified sites are `besh_ba_gowah`, `casa_grande`, `citadel`,
  `elden_pueblo`, `homolovi`, `sears_kay`, and `wupatki_pueblo`.
- `data_hires/labels/sample_frozen.gpkg` is evaluation-only. It must never be
  annotated, trained on, or used for threshold selection.

The next honest step is operator fine-tuning of enclosure-scale labels, plus a
reviewed minimum-polygon rule and the documented UK/Ireland dataset rebuild.
Until those exist, the Arizona v1 model must not be promoted.

### Prior artifacts

Prior run names are historical and are not current claims:

| Run | Artifact | Status |
|---|---|---|
| v1 | `runs/omni/v1/` bootstrap summary only; no acceptance file | AI bootstrap, not a release |
| v2 | `docs/artifacts/omni/v2_acceptance.json` | `passed: false`; metrics superseded by v5/v6 |
| v3 | no artifact in `runs/omni/` | no result |
| v4 | run-id prefix used by earlier commands; no acceptance file | no result |
| v5 | `docs/artifacts/omni/v5_acceptance.json` | `passed: false`, 4/12; superseded by v6 |
| v6 | `docs/artifacts/omni/v6_acceptance.json` | SAM-prompt falsification, `passed: false`, 4/12 |
| v13 | `docs/artifacts/omni/v13_acceptance.json` | **invalid human fold-0**: bootstrap_tiles/perry_mesa.npz leaked into fold 0; do not use its 0.148 recall |
| v20 | `docs/artifacts/omni/v20_acceptance.json` | native 0.5 m + site-disjoint protocol, `passed: false`; superseded by v21 |
| v21 | `docs/artifacts/omni/v21_acceptance.json` | latest strict artifact, `passed: false`, 3/12 |

## Reviewed-label fine-tune (v13)

**Invalid for gate claims.** The human numbers in this section come from the
fold-0 leak recorded in the v13 artifact row above. They are kept only as a
historical diagnostic; do not cite them.

The 7 operator-labeled verified sites produced 25 enclosure-scale polygons and
13 wall lines. Fine-tuning the Arizona instance localizer on those labels plus
the 100-polygon human reference, verified bootstrap tiles, and synthetic
enclosures produced:

| Metric | v6 | v13 |
|---|---:|---:|
| Human CV recall @ IoU 0.30 | 0.088 | **0.148** |
| Human CV precision | 0.005 | **0.121** |
| False-positive area / km² | 1.33 | **0.0068** |
| Arizona sample gates | 0/4 | 4/4 (artifact) |

`v13` uses threshold `fg=0.25`, `peak=0.20`, `min_distance=2`. It improves the
small-polygon CV result but is still far from the `0.60` recall and `0.41`
precision gates, and it does not pass the large-enclosure sample set. No
frontier claim is made.

Later runs v14/v15 added synthetic enclosures and longer human-only
fine-tuning. The all-labels v15 model can reach `0.778/0.75` on the **training
labels** (in-sample, not a valid gate), but its out-of-fold fold-0 result is
only `0.043`; the model is memorizing crop appearance. The sample set remains
`0/4`. The bottleneck is generalization data, not thresholding: the available
out-of-fold human set is 54 small polygons from 6 training crops, while the
reviewed additions are mostly large enclosures.

Photometric augmentation (random per-channel gain/bias/noise) was added in
v16. It did not move fold-0 recall (`0.043` at every threshold tested).

v17 added 11 non-evaluation pseudo-label crops (25 small polygons) and 32
synthetic enclosures. It reaches 0.648/0.66 recall/precision on the **training
labels** (in-sample), but its held-out fold-0 recall is 0.087 and the frozen
samples remain 0/4. Pseudo-label diversity did not buy cross-crop transfer.

The next useful work is additional crop-held-out small-structure labels or a
different detector architecture, not more steps on the same crops.

v19 expanded pseudo-label training to 20 crops / 76 polygons and reached
0.759/0.631 in-sample, still 0/4 frozen samples. SAM automatic masks on the
sample crops reached at most IoU 0.15, and the Chactún localizer zero-shot
reached 0.40 on circlestone but 0/4 overall. These alternatives do not close
the gate.

The sample reference itself had a georeferencing defect: the provisional
`circlestone` box was 60 m outside its annotation crop. It was re-centered on
the published site coordinate without changing its footprint, and the reference
manifest was rebuilt. That correction does not change the fact that the model
still fails the sample set.

## Hard contracts

- Arizona human labels (`data_hires/labels/human.gpkg`) are the frozen
  100-polygon reference set and are **training-only** under a fixed
  site-disjoint protocol: three folds whose holdouts are whole sites, not
  individual crops.
  Never rewrite this file with labeler exports. The four frozen sample
  polygons (`data_hires/labels/sample_frozen.gpkg`) are **evaluation only**
  and never enter training, retrieval, or threshold selection. Codex outputs
  and `review_hires` remain forbidden. The manifest writer and
  `earthmark frontier verify-no-human` reject them.
- Foundation weights (Qwen3-VL, V-JEPA 2, SAM 3/2.1, Jev) are frozen. Only the
  localizer, masked-view predictor, retrieval projection, and Micro-Jev train.
- Archaeoscape is excluded from training and released weights because its
  custom license forbids localization/non-commercial redistribution.
- Every source row records license, resolution, CRS, checksum, and source URL.
  A coarse DTM is never presented as high-resolution terrain.
- The runtime decision never calls a hosted API. Teacher features are zeroed
  for the first Micro-Jev pass; only ambiguous candidates trigger a second pass.

## Commands

These commands reproduce the current audit and strict evaluation. Training and
dataset-rebuild commands are intentionally omitted until the labeling gate is
resolved; do not substitute unverified crops.

```bash
uv sync --extra frontier
uv run earthmark frontier verify-no-human --manifest data/frontier/manifest.parquet
uv run earthmark frontier evaluate --run-id v6 --suites chactun,arizona,uk,ireland --strict
```

`frontier infer` writes detector-only proposals to
`data_hires/frontier/predictions/<crop>.json`. Those proposals are review
aids, not labels and not evidence of a passing model. Run inference only on
audit-verified crops; never on `sample_frozen` evaluation crops.

The labeling app is the current data-entry path. See
[`ANNOTATION.md`](ANNOTATION.md).

## Data sources

| Source | Resolution | License | Role |
|---|---|---|---|
| Chactún (Figshare `10.6084/m9.figshare.22202395`) | 0.5 m visualizations | CC BY 4.0 | exact building/platform/aguada masks |
| Historic England AIM | vector; 1 m EA DTM | OGL | weak labels and retrieval |
| Ireland SMR + GSI LiDAR | 1 m multi-directional hillshade; approximate points | CC BY 4.0 | weak positives; tile-held-out |
| G-LiHT Yucatán | 0.33–1.0 m | CC BY 4.0 | unlabeled + pseudo-labels |
| US 3DEP QL1 | 0.5 m | public domain | unlabeled global |
| OSM / NRHP | vector | ODbL / public domain | weak geography and hard negatives |
| TerrainForge | synthetic | generated | 2M-scale exact supervision |

## Micro-Jev

- Input: four 64-int8 evidence observations.
- Recurrent state: `h[32]`; hidden: 64; typed heads for three Nouls, 7-way
  class, 5-level boundary, and uncertainty.
- Training: float init, QAT from epoch 4, reward-weighted calibrated
  distillation, site-disjoint splits.
- Export: int8 weights + activation scales + 256-byte sigmoid LUT; expected
  `<100 KB`; NumPy and torch integer paths must match exactly.
- Decision: accept `archaeological ≥0.70`, `modern ≤0.20`, uncertainty `≤0.30`,
  boundary quality `≥2`; escalate in the 0.30–0.70 band; reject below 0.30.

## Evaluation protocol

Gate definitions live in `gate_table` in
`src/earthmark/frontier/evaluate.py`; configurable thresholds come from
`configs/frontier_omni.yaml`. Gates are never lowered. A failed gate means no
frontier claim. External labels and Arizona evaluation are reported with
cluster bootstrap CIs; a missing suite is reported as unavailable and counted
as a fail in the acceptance summary.

- Arizona: three site-disjoint folds in `split_site.json`. Fold 0 holds out
  all Perry Mesa crops; fold 1 holds out `pueblo_grande_s1`; fold 2 holds out
  `heldout_03`, `kinishba`, `tuzigoot`, and `wupatki_s4`. Every reference is
  scored by a model that excluded its site, and thresholds are pre-registered
  in `eval_protocol.json` before holdout evaluation.
- Arizona samples: `localizer_arizona_instance_all` is trained on all sixteen
  native human/reviewed tiles but none of `circlestone`, `cane_spring`, or
  `queen_valley`.
  Sample labels are read only by the evaluator. `frontier infer` writes
  detector-only `instance_localizer` proposals (`sam_used: false`) to
  `data_hires/frontier/predictions/<crop>.json` for UI display.
- UK: `uk_00`–`uk_27` train; `uk_28`–`uk_39` are held out.
- Ireland: publicly available 1 m GSI tiles around SMR points; 256 m tiles at
  native 1 m, 70/30 tile-held-out split with at least four holdout tiles.
- Arizona supervision is rasterized at the native **0.5 m/px** LiDAR grid;
  no 2x upsample is used. Each human polygon contributes a foreground mask, a
  normalized distance target, an explicit per-polygon boundary, and a center
  heatmap. The instance decoder uses center peaks plus watershed, so touching
  rooms and `cane_spring_a/b` remain separate objects. Ten bands are mapped
  through fixed training percentiles (`instance_stats.json`); training, sample,
  and inference views share those stats. Frozen sample labels are provisional
  boxes, so sample scoring uses box IoU plus a 10 m centroid check.
- The false-positive gate is **false-positive area / evaluated area**
  (`km2/km2`), not a count density. It is reported as `fp_per_km2_mean` for
  compatibility, with `fp_unit` recording the corrected unit.

## Historical v6 SAM-prompt falsification

This section records a completed falsification attempt; it is not a release
and it does not change the gates.

A frozen SAM ViT-B box-prompted detector was tested as the authorized v6
relaxation. Its unsupervised box prompts came only from terrain rasters; no
`human.gpkg` or `sample_frozen.gpkg` boxes entered proposal generation, cache,
classifier, or threshold selection.

- 100 oracle recall@IoU 0.30: `15/100`.
- 3-fold OOF recall/precision: `0.0098` / `0.0222`.
- 4 frozen samples: `0/4`.
- Independent audit: `46/100` human polygons are `<5 m²`; `33/100` are `<1 m²`.
  The current gate scores the 54 retained `>=5 m²` references, where perfect
  recall is `54/54`; scoring all 100 would impose a `54/100 = 0.54` ceiling.
  The frozen samples are `546–1225 m²` enclosures while 93% of the 100 training
  polygons are `<50 m²`.

The v6 relaxation is therefore falsified, not a release. The strict
`docs/artifacts/omni/v21_acceptance.json` is the current clean strict artifact: the
sample gate passes 4/4 and both Micro-Jev calibration
gates pass, but clean human recall is 0.018 and precision 0.0012. The v13 0.148 recall is invalid because
`bootstrap_tiles/perry_mesa.npz` leaked into fold 0; that leak is now blocked
by the trainer.

## v2 protocol and native-resolution spike

The v2 spike replaced the label-window-dependent 0.25 m raster with the native
0.5 m LiDAR grid, a 128 m training field (`256 px`), fixed ten-band training
percentiles (`instance_stats.json`), and pre-registered thresholds. It also
replaced the old crop-level folds with site-disjoint folds in
`data/frontier/raw/arizona/split_site.json` and switched frozen-sample scoring
to box IoU because the four sample labels are provisional boxes/hulls.

Measured on the site-disjoint split with `eval_protocol.json`:

| Model | Site-disjoint recall | Precision proxy | FP area | Samples |
|---|---:|---:|---:|---:|
| v13, old 0.25 m protocol (invalid fold-0 leak) | 0.185 | 0.081 | 0.010 | 0/4 |
| v20, native 0.5 m, ConvNeXt-T | **0.019** | 0.012 | 0.023 | 0/4 |
| v20, HE AIM-initialized (3 folds) | **0.074** | 0.028 | 0.045 | 0/4 |
| v20 + DINOv3 enclosure fusion | 0.019 | 0.012 | 0.023 | 0/4 |

The native change did not improve site-disjoint recall. Fold 0 (all Perry Mesa
crops) is 0/26; fold 1 is 1/11; fold 2 is 0/17. The site-cluster 95% interval is
`[0.000, 0.056]`. Hard negatives are also poor: 22–108 predicted instances/km²
and 4–13% predicted area on the eight `neg_*` tiles. The DINOv3 branch trained
for 300 steps but produced 0/4 samples and no recall gain; per the plan,
architecture work stops there rather than adding SAM/Grounding-DINO.

Historic England AIM STRUCTURE labels were fetched (20,000 features, OGL).
The EA WCS endpoint returned HTTP 429, so the adapter now falls back to the
Defra survey collection's raw 5 km GeoTIFF tiles and crops a 1 km window. Two
HE AIM projects produced valid instance tiles (Cornwall 1,929 mapped features;
Yorkshire RCZAS 1,058). The full HE-initialized three-fold model scored 0.074 recall (4/54) versus
0.019 for the ImageNet-initialized model; fold 0 improved from 0.0 to 0.115.
The HE-initialized `all` model scored 0/4 samples (mean box IoU 0.161). The v2 release gate
remains failed; no frontier claim.

### Next labeling round

`runs/omni/v20/unlabeled_rank.json` ranks unlabeled annotation crops by
foreground entropy and predicted instance count. Its current top four are
`heldout_01`, `gila_basin_s1`, `gila_basin`, and `flagstaff`; `crop_audit.json`
marks the first three excluded and `gila_basin` unverified, so none is eligible
for annotation. The 7 verified crops remain the only valid labeling queue.
The expanded release gate still requires at least four
new site clusters with ten verified structures each, exported to
`reviewed_labels.gpkg` and added to a new site-disjoint split. Until that
happens the 54-reference score is diagnostic only.

A diagnostic expanded split is available at
`data/frontier/raw/arizona/split_site_expanded.json`, combining the 54
small-structure human references with reviewed large-feature polygons. It has
12 site clusters and is **diagnostic only**: reviewed polygons are large
features, several clusters have fewer than ten references after the 5 m²
filter, and no four new >=10-structure human clusters exist. It does not
replace `split_site.json` or the release gate.

### 0.25 m sample ensemble

At 0.25 m, a multi-scale ensemble of the `v21` localizer and the
reviewed-label enclosure model (`v21enc`) plus generic component/box splits
reaches **4/4** frozen samples on fold 0. The per-sample IoU evidence was not
retained in the shipped v21 artifact, so no numeric mean is claimed here. The
human site-disjoint fold remains weak (fold 0 recall 0.038). This is a
sample-gate improvement only; it does not make the model frontier quality or
change the recall/precision gates. The sample candidate generator is exposed as
`--sample-model` and is not used for human scoring.

### Provisional demo (not a release)

The operator authorized provisional AI labels for four Arizona crops. A demo
artifact was built at `data_hires/labels/provisional_labels.gpkg` (10 boxes per
crop: `heldout_01`, `gila_basin_s1`, `gila_basin`, `flagstaff`) and
`data/frontier/raw/arizona/provisional_tiles`. A v26 model trained on three of
those provisional clusters scored **0.60 provisional recall (6/10)** on
`heldout_01` and **4/4** samples. This is a demonstration only: the labels are
AI-generated, the human/frontier gate is invalid, and it is not a release.

## Small-structure decoder and clean fold-0 iteration (2026-12-06)

This is a diagnostic iteration, not a release, and it does not change the
strict frontier artifact (`docs/artifacts/omni/v21_acceptance.json`, `passed: false`).

### Leakage fixed in the fold-0 trainer

- Every inner-validation site is removed from `fit_paths` before the dataset
  is built, duplicate stems are deduplicated, and the trainer fails closed if
  an inner-validation or Perry-Mesa stem reaches fit. Earlier `ss3`/`ss4`/`ss6`
  runs had `casa_grande` in fit and are invalid.
- Synthetic tiles are filtered by the **source DEM** in
  `instance_synthetic_manifest.json`, not just the synthetic filename.
  `synthetic_017` was drawn from `data_hires/derived/perry_mesa/dem_1m.tif`;
  it is no longer admitted to a fold-0 run.
- Verified bootstrap tiles that share a stem with a human/reviewed tile are
  dropped instead of being trained twice.
- `instance_stats.json` now has a SHA-256 `digest`; new checkpoints record it
  and the evaluator rejects a checkpoint whose stats do not match the current
  tiles. The 2026-12-06 re-normalization changed the tiles, so pre-December-6
  checkpoints (`v20he`, `v21`, ...) are stale on the current tiles and cannot
  be compared to these numbers.

### Decoder change

The old decoder seeded the watershed only from the center head. On Perry Mesa
the center head is under-confident (max approximately `0.1` against a `0.15`
threshold), so most foreground components received a single fallback seed and
adjacent rooms merged into one mask. `decode_ensemble` now decodes both the
fine-resolution center seeds and the distance seeds from the blended map, then
suppresses duplicate masks by IoU. It is selected by a thresholds JSON key
(`decoder: ensemble`) and is still selected on inner validation, never on the
fold-0 holdout.

### Clean fold-0 measurements

All runs below were trained after the current stats rebuild; `clean1`,
`clean_multi`, and `clean_all` hold inner-validation sites out of fit and
exclude the Perry-Mesa synthetic source. Fold 0 is 26 references `>=5 m2`.

| run | decoder / thresholds | recall | matched | predictions | precision | FP area km2/km2 |
|---|---|---:|---:|---:|---:|---:|
| `clean_multi` | single, inner-val selected | 0.1154 | 3/26 | 5 | 0.600 | 0.0008 |
| `clean1` | single, inner-val selected | 0.1154 | 3/26 | 36 | 0.083 | 0.0091 |
| `clean_all` | single, pre-registered protocol | 0.1538 | 4/26 | 125 | 0.032 | 0.0212 |
| `clean_all` | ensemble, pre-registered protocol | **0.2692** | **7/26** | 353 | 0.020 | 0.0345 |

The ensemble doubles clean fold-0 recall (3 to 7 matches) but precision falls
to `0.020`. The precision-first operating point remains 3/26 with 5 candidates.
Neither point passes the gates: recall must be `>=0.60` and precision
`>=0.41`; the false-positive-area limit (`<=0.20`) is still met. The clean
small-structure arm scores `0/4` on the frozen sample box diagnostic; the v21
sample ensemble is a different pipeline and is not implied here.

The encoded decoder is model-agnostic, but the thresholds are model-specific.
The inner-validation selector and the decoder are in
`src/earthmark/frontier/instance_eval.py` and
`src/earthmark/frontier/small_structure_train.py`. The leaderboard and
provenance are maintained by:

```bash
python scripts/hillclimb_fold0.py leaderboard
cat runs/omni/hillclimb.json
```

### Room-separation fine-tune and candidate ceiling (goal attempt 8)

A final diagnostic fine-tune (`clean_sep`) resumed `clean_all` for 600 steps
with each training polygon's foreground target eroded by one pixel. The intent
was to keep a gap between touching rooms while leaving `instance_ids` full-size
for scoring. It was clean: `fit_instances=266`, `separate_fg=true`, no Perry
synthetic source, and `casa_grande`/`tuzigoot` were excluded from fit.

| run | decoder / thresholds | recall | matched | predictions | precision | FP area km2/km2 |
|---|---|---:|---:|---:|---:|---:|
| `clean_sep` | single, inner-val selected | 0.1538 | 4/26 | 13 | **0.308** | 0.0014 |
| `clean_sep` | single, protocol | 0.1538 | 4/26 | 34 | 0.118 | 0.0040 |
| `clean_sep` | ensemble, protocol | 0.2308 | 6/26 | 112 | 0.054 | 0.0075 |

The separation prior raised precision at low recall but did not recover the
large s1 room block: `clean_all` remains the best clean recall point at 7/26.

A union of four proposal generators (ensemble masks, fg-seeded watershed,
high-threshold components, and room-sized boxes at fg peaks) has a measured
**ceiling of 10/26** on fold 0. The best operating point with 10 matches used
158 predictions (precision `0.063`); global ranking, per-generator budgets, and
a logistic reranker trained only on `casa_grande`/`tuzigoot` could not place all
10 matches within 100 predictions. The 10/26 + precision >=0.10 goal was not met
within the 8-attempt cap. No gate or release status changes.


### Site-level bbox result (2026-12-06)

The corrected task is site detection, not pixel-perfect room masks. The
largest connected component of the localizer's `fg >= 0.20` map yields one
ruin-complex bbox per crop. Against the union bbox of the human references:

| Site | Predicted bbox IoU | Result |
|---|---:|---|
| `perry_mesa_s1` | 0.752 | pass |
| `perry_mesa_s2` | 0.601 | pass |
| `perry_mesa_s3` | 0.707 | pass |
| `perry_mesa_s4` | 0.707 | pass |

**4/4 sites at IoU >= 0.50** (also 4/4 at >= 0.60), mean IoU `0.692`, with one
bbox per site. Reproduce with:

```bash
python scripts/eval_site_boxes.py --run-id clean_all --min-iou 0.50
```

Evidence: `runs/omni/clean_all/site_boxes.json`. This is a site-level bbox
diagnostic; the strict instance-mask gates and the frontier release status are
unchanged. A building-level diagnostic with all candidate boxes reaches
`17/26` references at bbox IoU >= 0.30, but compact building selection is not
part of this result.

### Site-aware negative training and model soup (2026-12-07)

The positive-only localizer was tested against all-zero control tiles built
from the audited negative crops (`neg_*`, `flag_urban`, `mesa_urban`). A
fine-tune with six training negatives and four held-out negatives improved the
inner-validation Dice from `0.458` to `0.609`, but regressed the all-labeled
site-bbox mean from `0.448` to `0.400` (IoU50 `7/15` to `6/15`) and broke
`perry_mesa_s3`; that checkpoint was rejected.

Selecting checkpoints on held-out site-bbox IoU plus negative fg (instead of
Dice) produced a second checkpoint (`ss8`) with all-labeled mean `0.457` and
Perry `3/4`. A weight-space soup of `0.75 * clean_all + 0.25 * ss8` is a
Pareto improvement over the baseline:

| Suite | clean_all | soup 0.75 |
|---|---:|---:|
| all-labeled site bbox mean IoU | 0.448 | **0.468** |
| all-labeled IoU >= 0.30 | 10/15 | 10/15 |
| all-labeled IoU >= 0.50 | 7/15 | 7/15 |
| Perry Mesa site bbox | 4/4, 0.692 | **4/4, 0.711** |

Per-site gains include `homolovi` `0.000 -> 0.182`, `tuzigoot`
`0.374 -> 0.459`, and `perry_mesa_s3` `0.707 -> 0.747`; `besh_ba_gowah`
regressed `0.738 -> 0.696`. The soup is a diagnostic improvement, not a gate
pass.

For candidate triage, a 20-feature plausibility model (bbox fill, component
count, NAIP texture, edge/line density, orthogonality) separates known-site
candidates from blind-spot/modern negatives on the final fit. Leave-one-out
accuracy is `0.741`; at threshold `0.5` it retains `9/13` known positives and
misses `3/8` blind negatives. The candidate packet therefore treats
plausibility as a triage score, never as confirmation.

Reproduce:

```bash
python scripts/build_negative_tiles.py
python scripts/train_small_structure_fold0.py --run-id ss8 ... --site-select
python scripts/model_soup.py --a runs/omni/clean_all/... --b runs/omni/ss8/... --alpha 0.75 ...
python scripts/eval_all_site_boxes.py --checkpoint runs/omni/soup_0.75/.../best.pt
```

### Expanded site-disjoint holdout (2026-12-07)

Holdout A is defined in `configs/frontier_holdout.yaml`: five unseen sites
(`besh_ba_gowah`, `casa_grande`, `citadel`, `elden_pueblo`, `homolovi`) plus
`tuzigoot`/`sears_kay` as inner validation. Training excludes the holdout, its
pseudo tiles and synthetic backgrounds. Results on the holdout:

| Model | Holdout union-IoU mean | IoU >= 0.50 | Overlap hit |
|---|---:|---:|---:|
| positive-only, 800 steps | 0.277 | 2/5 | 4/5 |
| positive-only, 3-site B, pseudo/bootstrap | 0.159 | 0/3 | 2/3 |
| negative + 128 synthetic, B | 0.065 | 0/3 | 3/3 |

The overlap-hit metric asks only whether the predicted box touches the labeled
complex. The negative/synthetic model hits all three unseen B sites but its
boxes are small; union-IoU is not usable. On a 30-AOI and then 65-AOI
cluster-offset sweep, visual review of every high-plausibility unmatched
candidate found roads, washes, cliffs, urban grids, and natural relief; none
was a credible new ruin complex. A terrain/slope extension to the plausibility
verifier lowered leave-one-out accuracy `0.741 -> 0.667` and was left off by
default.

This is the current hard blocker: the model can localize some unseen sites
(`besh` 0.726, `casa` 0.601 union-IoU) but does not produce a credible new-site
candidate at scale. More field-verified positives or a separate geometric
LiDAR detector is required before a discovery claim is defensible.

### Geometric ring detector (2026-12-07)

`scripts/geometric_site_detector.py` uses Hough-circle proposals on LRM and
hillshade, scored by radial-gradient support and signed coherence, with a 8–30 m
radius prior. It recovers the known Circlestone radius (`17.7 m` vs `17.5 m`
truth) and Queen Valley/Cane Spring at `12.9–13.9 m`. It is not separable on
score alone: blind-spot natural terrain reached `0.445`, above Circlestone
`0.389`. On 65 cluster AOIs, the radius filter left five candidates; visual
review of all five found roads, canyon rims, and a reservoir shoreline, not a
ruin complex. The detector is retained as a proposal tool; the new-site claim
still requires field-verified positives or a stronger geometric classifier.

### OSM label expansion and LiDAR acquisition (2026-12-07)

Acquired the Geofabrik Arizona OSM extract and extracted 677 archaeological /
ruin features (548 polygons, 129 points). Filtering to 50–10,000 m² polygons,
excluding the existing crop footprints and a 100 m dedupe gave 80 site labels;
73 had 1 m DEM/NAIP coverage and were built into fixed-GSD tiles.

Fine-tuning the localizer from `clean_all` for 400 steps on 58 OSM tiles plus
negative controls produced an OSM spatial-holdout site-bbox mean IoU of `0.086`
with `4/15` overlap hits. This is not an improvement over the learned holdout
and the mask semantics are inconsistent (building ruins, site outlines, and
monuments). The OSM labels are retained as a new dataset and training option,
but they do not unlock a credible new-site claim. The 65-AOI geometric/LiDAR
review remains negative.

The hard limit is now measured: 15 hand-labeled sites plus 73 coarse OSM
polygons are insufficient for wall/complex generalization; a wall-scale,
polygon-level labeled set or survey-grade LiDAR over candidate AOIs is required.

### Archaeological-only OSM presence classifier (2026-12-07)

Corrected the 548-polygon experiment: the previous run used only 80 polygons
and 1 m DEM. The archaeological-only set (`historic=archaeological_site` or
`ruins`, area 10–50,000 m²) contains 353 polygons; 186 had 3DEP/NAIP coverage.
A 10-channel ResNet-18 site-presence classifier was trained on 151 site
crops + 4× repeated negatives, with a spatial 5 km-grid holdout of 35 sites.
Best holdout AUC was `0.896` (epoch 11); this is a real site-context signal.

The classifier was scanned over the 65 AOIs. Its top ten probabilities
(`0.91–0.998`) were all false on review: canyon rims, washes, roads, and
cliff benches. The classifier learned site-context (canyons, benches), not a
wall/complex bounding box; the localization model still supplies the bbox and
is the failure point. No actual new site resulted.

Artifacts: `scripts/build_osm_presence_dataset.py`,
`scripts/train_presence_classifier.py`, `runs/osm_sites/presence_scan.json`.

### Presence + bbox regressor and sliding scan (2026-12-07)

A 128 m site-centered bbox regressor trained on the OSM archaeological polygons
reached **0.451 site-bbox IoU** on the spatial holdout, versus 0.086 for the
generic site segmenter. The 512 px presence classifier reached **0.880–0.896
AUC**. A 3×3 sliding scan combines them: presence selects a 128 m window and the
regressor supplies its box.

The scan produced a private ranked candidate list. The high-probability boxes
were dominated by canyon rims, washes, and modern urban grids; the output is a
field-verification queue, not confirmed sites. No candidate was promoted to a
discovery claim. The joint 384 px detector reached AUC 0.903 but its full-tile
box head collapsed (IoU <0.02), so it is retained only as a presence model.

### Native 1 m DEM tile loop (2026-12-07)

The 10 km grid screen was retired; it cannot resolve a room block. The active
scanner streams **every Arizona 1 m 3DEP DEM tile** at native resolution, one
tile at a time, with raw TIFFs written to a configurable transient cache and
deleted after inference. The deduplicated inventory is **2,988 unique tile
footprints**; measured throughput on the Flagstaff test tile is **20–40
windows/s, 29–57 s per 10 km tile** before download variance.

Each tile is scanned in 300 m windows at 1 m with the 384 px joint
presence/box detector; candidate boxes are written per tile under
`runs/statewide/`. The scanner is DEM-only (NAIP channels are zero), so its
candidate precision is a domain-shift unknown and is **not** a discovery list
until the per-tile queue is triaged against imagery. The tile loop is
`scripts/native_tile_loop.py`; the per-tile worker is
`scripts/native_tile_scan.py`.

### Hard-negative retraining and native v2 (2026-12-07)

The original OSM site detector scored a farmstead and a desert wash at
`1.0000` with real NAIP. I rebuilt the 186 OSM positive crops, rebuilt the
384 px detector set, and added 15 native-scan candidates as hard negatives
(farm fields, washes, and rural compounds). Twenty epochs on CPU/MPS produced
a lower validation AUC (`0.873`) but suppressed those false candidates from
`1.0000` to **0.0000–0.1927** with real NAIP. The bbox head remained weak.

The native scanner runs with the retrained checkpoint at threshold `0.5`.
The deduplicated Arizona pass completed **2,988 unique tiles**. Final local
outputs are `runs/statewide/triage_all.json`, `triage_keep.json`, and
`candidates_keep.geojson`; those are gitignored and not public. No candidate is
promoted until it survives NAIP review.

### Native-domain hard negatives (2026-12-08)

The NAIP-backed scanner still saturated at 894/1,089 windows. I harvested 30
windows from the scanner's own output and retrained the same detector as
native-domain hard negatives. On the held-out Lower Colorado tile the native
candidate count fell from **894 to 1**, while the triage classifier continued
to reject the remaining modern-field/urban boxes. This is the first native
domain-adapted detector; it is conservative, not proven to find new sites.

The deduplicated 2,988-tile pass completed with this checkpoint, using NAIP
context per tile; raw DEM/NAIP were deleted after each tile.

### Final statewide pass and audit loop (2026-12-10)

The Arizona pass is complete: **2,988 unique 10 km 3DEP DEM tiles** were
processed at native resolution. The scanner emitted **668,736** raw candidate
boxes. Automated triage re-scored the top three per tile (**8,159** candidates)
against real NAIP/DEM and applied the field gate.

Two visual audit batches of obvious false positives were fed back as detector
negatives:

| Stage | Field-gate candidates | Evidence |
|---|---:|---|
| Initial triage | 7,259 | 8,159 rescored; 89% kept |
| After 24 audited negatives | 821 | audited-negative mean 0.0003 |
| After second 24 | 45 | all 24 second-batch negatives suppressed |

These validation figures were training-fit: the audited negatives were
oversampled in training and also present in the validation loader. They are
not held-out AUC estimates and are not used as release metrics.

The 45-candidate audit found river/water, roads, modern buildings, and
agricultural fields as obvious false positives; the remaining desert scenes
are ambiguous and **none is a confirmed archaeological site**. The detector's
bbox head did not produce a reliable localizer (best reported IoU 0.023 after
negative training), so candidate boxes still come from the scanner.

The loop is automated through
`scripts/ingest_candidate_audit.py` →
`scripts/train_site_detector.py` → `scripts/triage_tile_worker.py` →
`scripts/package_candidates.py`. Candidate data are local artifacts under
`runs/statewide/` and are intentionally gitignored.
