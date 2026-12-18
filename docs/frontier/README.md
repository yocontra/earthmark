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
  polygons, 12 sites) produced the v21 measurement above; it is not operator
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
| v2 | `docs/artifacts/omni/v2_acceptance.json` | `passed: false`; historical |
| v3 | no artifact in `runs/omni/` | no result |
| v4 | run-id prefix used by earlier commands; no acceptance file | no result |
| v5 | `docs/artifacts/omni/v5_acceptance.json` | `passed: false`, 4/12; historical |
| v6 | `docs/artifacts/omni/v6_acceptance.json` | SAM-prompt falsification, `passed: false`, 4/12; historical |
| v13 | `docs/artifacts/omni/v13_acceptance.json` | **invalid human fold-0**: bootstrap_tiles/perry_mesa.npz leaked into fold 0; do not use its 0.148 recall |
| v20 | `docs/artifacts/omni/v20_acceptance.json` | 0.25 m tile GSD (2x upsample of 0.5 m LiDAR) + site-disjoint protocol, `passed: false`; superseded by v21 |
| v21 | `docs/artifacts/omni/v21_acceptance.json` | latest strict artifact, `passed: false`, 3/12 |


Dated fine-tunes, falsification attempts, and the statewide campaign are in
[HISTORY.md](HISTORY.md).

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
uv run earthmark frontier evaluate --run-id v21 --suites chactun,arizona,uk,ireland --strict
```

`frontier infer` writes detector-only proposals to
`data_hires/frontier/predictions/<crop>.json`. Those proposals are review
aids, not labels and not evidence of a passing model. Run inference only on
audit-verified crops; never on `sample_frozen` evaluation crops.

The labeling app is the current data-entry path. See
[`ANNOTATION.md`](../ANNOTATION.md).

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
`src/earthmark/frontier/evaluate.py`. Only the thresholds named in
`configs/frontier_omni.yaml` (`chactun_ap`, `az_min_area_m2`, `az_recall`,
`az_fp_per_km2`) are read from the config; the remaining gates are fixed in
`gate_table`. Gates are never lowered. A failed gate means no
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
- Arizona supervision is rasterized at the **0.25 m/px** tile GSD, a 2x
  upsample of the 0.5 m LiDAR source grid. Each human polygon contributes a foreground mask, a
  normalized distance target, an explicit per-polygon boundary, and a center
  heatmap. The instance decoder uses center peaks plus watershed, so touching
  rooms and `cane_spring_a/b` remain separate objects. Ten bands are mapped
  through fixed training percentiles (`instance_stats.json`); training, sample,
  and inference views share those stats. Frozen sample labels are provisional
  boxes, so sample scoring uses box IoU plus a 10 m centroid check.
- The false-positive gate is **false-positive area / evaluated area**
  (`km2/km2`), not a count density. It is reported as `fp_per_km2_mean` for
  compatibility, with `fp_unit` recording the corrected unit.
