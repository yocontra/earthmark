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

The frontier stack is **not a release and not production ready**. The latest
strict evaluation is `runs/omni/v6/acceptance.json`; it reports
`passed: false` with **4 of 12 gates passing**. The thresholds in
`configs/frontier_omni.yaml` are unchanged. `runs/omni/v5/acceptance.json` is
also `passed: false` with 4/12 gates; v6 supersedes it.

| Area | Current measurement | Gate | Result |
|---|---|---|---|
| Chactún | AP `0.7785`, IoU `0.6164` | AP `>= 0.65`, IoU `>= 0.55` | gate pass |
| Micro-Jev (`scope=external_public`) | ECE `0.0277`, Brier `0.0777` | ECE `<= 0.03`, Brier `<= 0.10` | gate pass |
| Arizona, 56 references `>=5 m²` | recall `0.0179`, precision `0.0083`, FP area `0.008 km²/km²` | recall `>= 0.60`, precision `>= 0.41`, FP area `<= 0.20` | fail |
| Arizona frozen samples | `0/4` | `4/4` | fail |
| UK | unavailable in v6; v5 measured recall `0.4698`, precision `0.0059`, predicted fraction `0.2311` | recall `>= 0.50`, precision `>= 0.10` | fail |
| Ireland | unavailable in v6; v5 measured recall `0.0`, precision `0.0` | recall `>= 0.40`, precision `>= 0.10` | fail |

There is no frontier release candidate, no passing Arizona model, and no
permission to describe the detector as passing the independent evaluation.
Chactún and Micro-Jev pass their individual gates; that is not an overall pass.

### Blocked on labels

The Arizona gate is limited by the available references, not by a tunable
threshold:

- The authorized human set has 102 polygons. Only 56 are `>=5 m²`, and the
  current 56-reference result matches 1 of those 56 (`1/56 = 0.0179`).
- `46/102` polygons are `<5 m²` and `33/102` are `<1 m²`. Even perfect recall
  on every `>=5 m²` reference caps recall at `56/102 = 0.549`, below the
  `0.60` gate.
- The four frozen samples are `546–1225 m²` enclosures, while 93% of the 102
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
| v2 | `runs/omni/v2/acceptance.json` | `passed: false`; metrics superseded by v5/v6 |
| v3 | no artifact in `runs/omni/` | no result |
| v4 | run-id prefix used by earlier commands; no acceptance file | no result |
| v5 | `runs/omni/v5/acceptance.json` | `passed: false`, 4/12; superseded by v6 |
| v6 | `runs/omni/v6/acceptance.json` | latest strict result, `passed: false`, 4/12 |

## Reviewed-label fine-tune (v13)

The 7 operator-labeled verified sites produced 25 enclosure-scale polygons and
13 wall lines. Fine-tuning the Arizona instance localizer on those labels plus
the 100-polygon human reference, verified bootstrap tiles, and synthetic
enclosures produced:

| Metric | v6 | v13 |
|---|---:|---:|
| Human CV recall @ IoU 0.30 | 0.088 | **0.148** |
| Human CV precision | 0.005 | **0.121** |
| False-positive area / km² | 1.33 | **0.0068** |
| Arizona sample gates | 0/4 | 0/4 |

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
  102-polygon reference set and are **training-only** under a fixed
  leave-crop-out protocol: three folds of six train / three holdout crops.
  Never rewrite this file with labeler exports. The four frozen sample
  polygons (`data_hires/labels/sample_frozen.gpkg`) are **evaluation only**
  and never enter training, retrieval, or threshold selection. Codex outputs
  and `review_hires` remain forbidden. The manifest writer and
  `earthmark frontier verify-no-human` reject them.
- Foundation weights (Qwen3-VL, V-JEPA 2, SAM 3/2.1, Jev) are frozen. Only the
  localizer, masked-view predictor, retrieval projection, and Micro-Jev train.
- Archaeoscape is excluded from training and released weights because its
  custom licence forbids localisation/non-commercial redistribution.
- Every source row records licence, resolution, CRS, checksum, and source URL.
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

| Source | Resolution | Licence | Role |
|---|---|---|---|
| Chactún (Figshare `10.6084/m9.figshare.22202395`) | 0.5 m visualisations | CC BY 4.0 | exact building/platform/aguada masks |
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

Gates are in `configs/frontier_omni.yaml` and are never lowered. A failed gate
means no frontier claim. External labels and Arizona evaluation are reported
with cluster bootstrap CIs; a missing suite is reported as unavailable and
counted as a fail in the acceptance summary.

- Arizona: three fixed leave-crop-out folds over the authorized human crops.
  Fold 0 holds out `heldout_03`, `kinishba`, `perry_mesa_s1`; fold 1
  `perry_mesa_s2/s3/s4`; fold 2 `pueblo_grande_s1`, `tuzigoot`, `wupatki_s4`.
  Every reference is scored by a model that excluded its crop.
- Arizona samples: `localizer_arizona_instance_all` is trained on all nine
  human crops but none of `circlestone`, `cane_spring`, or `queen_valley`.
  Sample labels are read only by the evaluator. `frontier infer` writes
  detector-only `instance_localizer` proposals (`sam_used: false`) to
  `data_hires/frontier/predictions/<crop>.json` for UI display.
- UK: `uk_00`–`uk_27` train; `uk_28`–`uk_39` are held out.
- Ireland: publicly available 1 m GSI tiles around SMR points; 256 m tiles at
  native 1 m, 70/30 tile-held-out split with at least four holdout tiles.
- Arizona supervision is rasterized at fixed **0.25 m/px** from the 0.5 m
  annotation-aligned LiDAR window. Each human polygon contributes a foreground
  mask, a normalized distance target, an explicit per-polygon boundary, and a
  center heatmap. The instance decoder uses center peaks plus watershed, so
  touching rooms and `cane_spring_a/b` remain separate objects. Evaluation uses
  the same fixed GSD and sliding-window inference for training crops and frozen
  samples.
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

- 102 oracle recall@IoU 0.30: `15/102`.
- 3-fold OOF recall/precision: `0.0098` / `0.0222`.
- 4 frozen samples: `0/4`.
- Independent audit: `46/102` human polygons are `<5 m²`; `33/102` are `<1 m²`.
  Even perfect recall on all 56 polygons `>=5 m²` caps recall at `56/102=0.549`,
  below the `0.60` gate. The frozen samples are `546–1225 m²` enclosures while
  93% of the 102 training polygons are `<50 m²`.

The v6 relaxation is therefore falsified, not a release. The strict v6
`runs/omni/v6/acceptance.json` remains the latest strict artifact and still
fails 8 of 12 gates.
