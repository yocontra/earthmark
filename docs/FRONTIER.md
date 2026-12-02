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

## Hard contracts

- Arizona human labels (`data_hires/labels/human.gpkg`) are **training-only**
  under a fixed leave-crop-out protocol: three folds of six train / three
  holdout crops. The four frozen sample polygons
  (`data_hires/labels/sample_frozen.gpkg`) are **evaluation only** and never
  enter training, retrieval, or threshold selection. Codex outputs and
  `review_hires` remain forbidden. The manifest writer and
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

From the repository root:

```bash
uv sync --extra frontier
uv run earthmark frontier dataset fetch --source chactun
uv run earthmark frontier dataset az-tiles --root .
uv run earthmark frontier dataset az-instance-tiles --root .
uv run earthmark frontier dataset az-synthetic-instance --root . --count 32
uv run earthmark frontier dataset ireland-tiles --root .
uv run earthmark frontier verify-no-human --manifest data/frontier/manifest.parquet
uv run earthmark frontier synth smoke --count 8 --seed 1 --out /tmp/omni_synth
uv run earthmark frontier train-instance-localizer --run-id v4 --max-steps 1200 --device mps --pretrained --exclude heldout_03,kinishba,perry_mesa_s1 --output-name localizer_arizona_instance_fold0
uv run earthmark frontier train-instance-localizer --run-id v4 --max-steps 1200 --device mps --pretrained --exclude perry_mesa_s2,perry_mesa_s3,perry_mesa_s4 --output-name localizer_arizona_instance_fold1
uv run earthmark frontier train-instance-localizer --run-id v4 --max-steps 1200 --device mps --pretrained --exclude pueblo_grande_s1,tuzigoot,wupatki_s4 --output-name localizer_arizona_instance_fold2
uv run earthmark frontier train-instance-localizer --run-id v4 --max-steps 1200 --device mps --pretrained --output-name localizer_arizona_instance_all
uv run earthmark frontier train-localizer --run-id v4 --domain arizona --pretrained --device mps --max-steps 1200 --output-name localizer_arizona_all
uv run earthmark frontier train-localizer --run-id v4 --domain uk --pretrained --device mps --max-steps 1200
uv run earthmark frontier train-localizer --run-id v4 --domain ireland --pretrained --device mps --max-steps 1200
uv run earthmark frontier evaluate --run-id v4 --suites chactun,arizona,uk,ireland --strict
uv run earthmark frontier infer --run-id v4 --aoi circlestone --no-teacher --device mps
```

Micro-Jev can be trained on synthetic evidence for parity/smoke and on
`jev_external.npz` for public external mask features. Calibration reports the
scope explicitly; synthetic calibration never satisfies the external gate.

`frontier infer` writes `data_hires/frontier/predictions/<crop>.json`. The
labeling app prefers those proposals over the legacy Codex path.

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

## Evaluation

Gates are in `configs/frontier_omni.yaml` and are never lowered. A failed gate
means no frontier claim. External labels and Arizona evaluation are reported
with cluster bootstrap CIs; a missing suite is reported as unavailable.

## Independent v4 protocol

- Arizona: three fixed leave-crop-out folds over the authorized human crops.
  Fold 0 holds out `heldout_03`, `kinishba`, `perry_mesa_s1`; fold 1
  `perry_mesa_s2/s3/s4`; fold 2 `pueblo_grande_s1`, `tuzigoot`, `wupatki_s4`.
  Every one of the 102 references is scored by a model that excluded its crop.
- Arizona samples: `localizer_arizona_instance_all` is trained on all nine human crops
  but none of `circlestone`, `cane_spring`, or `queen_valley`. Sample labels are
  read only by the evaluator. `frontier infer` writes detector-only
  `instance_localizer` proposals (`sam_used: false`) to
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

## v2 measured status

Template retrieval and weak-suite reports have been removed from detector
evaluation. The independent held-out run reports:

- Chactún AP `0.7785`, IoU `0.6164`: pass.
- Micro-Jev holdout ECE `0.0277`, Brier `0.0777`: pass.
- Arizona sample `0/4`: fail; genuine proposals reach best IoU `0.534`.
- Arizona 102 recall `0.0882`, precision `0.0051`, FP `1,332,021/km²`: fail.
- UK/Ireland: unavailable; no held-out detector suite passes.

The independent pipeline is functional and uses only detector proposals, but
the detector does not pass the Arizona sample/recall, Codex, or external gates.
No frontier claim is made.

## v5 measured status

All thresholds in `configs/frontier_omni.yaml` remain unchanged (`verify-no-human` passes with `human_rows == 0`, `runs/omni/v5/acceptance.json` reports `passed: false`, 4/12 gates pass):

- Chactún: AP `0.7785` (>= `0.65`), IoU `0.6164` (>= `0.55`): pass.
- Micro-Jev (`scope=external_public`): ECE `0.0277` (<= `0.03`), Brier `0.0777` (<= `0.10`): pass.
- Arizona 102 (3-fold leave-crop-out, 10-ch terrain+NAIP `ConvNextInstanceUNet`): recall `0.0196` (< `0.60`), precision `0.0036` (< `0.41`), FP area `0.028 km²/km²` (<= `0.20`): fail.
- Arizona frozen samples: `0/4` (< `4/4`): fail.
- No-SAM proposal/probe confirmation: frozen DINOv2 probe (`heldout_03` `0/4`), Grounding DINO-tiny (`circlestone` box IoU `0.15`, whole-window boxes), Qwen3-VL-4B (wrong location, IoU `0.0`), and frozen SAM ViT-B encoder linear probe (`circlestone` ROC-AUC `0.429`). Under zero new human labels, ~8 leave-crop-out training sites, and no automatic SAM gating, no viable no-SAM proposal model passes the Arizona gates.
- UK (`uk_28..39`, native 256 inference, `runs/omni/v5/acceptance.json`): recall `0.4698` (< `0.50`), precision `0.0059` (< `0.10`), predicted fraction `0.2311` (> `0.10`): fail.
- Ireland (`ie_08..11`, native 256 inference): recall `0.0` (< `0.40`), precision `0.0` (< `0.10`), predicted fraction `0.0096`: fail.

### Release scope

`runs/omni/v5/acceptance.json` is a scoped release candidate, not a passing
frontier release: **4/12 gates pass**. Chactún and Micro-Jev are release-ready;
Arizona, UK, and Ireland are documented experimental failures. Do not describe
the detector as passing the independent evaluation or remove the failed gates.

## v6 SAM-prompt falsification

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

The v6 relaxation is therefore falsified, not a release. Passing the gates
requires a data/scope decision (new enclosure-scale labels or a reviewed
minimum-polygon gate rule), plus the documented UK/Ireland dataset rebuild.
The strict v5 `runs/omni/v5/acceptance.json` remains the release candidate.

## v1 AI-bootstrap Arizona result

The operator-authorized AI/Codex bootstrap produced `48` labeled crops and `32`
polygons across `12` sites in `data_hires/labels/ai_bootstrap.gpkg`; the nine
human crops and the three frozen sample crops were hard-blocked. Training
`localizer_arizona_instance_*` on the bootstrap tiles plus the human
training crops, with the approved `>=5 m²` Arizona reference rule (56
references), produced:

- 102-subset recall `0.0357`, precision `0.0190`.
- Frozen samples: `0/4`.
- Oracle ceiling with the same 56 references: `56/56` recall, `4/4` samples.

This is an AI bootstrap, not human fine-tuning, and it does not pass the v1
Arizona gates. The model and inference must not be promoted until the
operator's fine-tuned labels are available.

The clean compatible v6 retrain (center loss restored, 28 bootstrap tiles,
1000 steps/fold, min-area 5 m²) then measured **0.0179 recall / 0.0083
precision** on the 56 references and **0/4** samples. The SAM-snapped
`cane_spring` diagnostic was not a gate result. AI bootstrap alone is not
sufficient; the next step is operator fine-tuning of `ai_bootstrap.gpkg`.
