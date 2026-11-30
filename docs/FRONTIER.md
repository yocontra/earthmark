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

- Arizona human labels (`data_hires/labels/human.gpkg`), the four frozen sample
  polygons, Codex outputs, and `review_hires` are **evaluation only**. The
  manifest writer and `earthmark frontier verify-no-human` reject them.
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
uv run earthmark frontier verify-no-human --manifest data/frontier/manifest.parquet
uv run earthmark frontier synth smoke --count 8 --seed 1 --out /tmp/omni_synth
uv run earthmark frontier train-localizer --run-id v2 --domain chactun --pretrained
uv run earthmark frontier train-localizer --run-id v2 --domain terrain --pretrained
uv run earthmark frontier build-world-model --run-id v2 --limit 2000 --prefer-vjepa
uv run earthmark frontier qwen-smoke --run-id v2 --limit 3 --backend mlx
uv run earthmark frontier build-external-jev --run-id v2 --limit 2000 --no-qwen
uv run earthmark frontier train-micro-jev --run-id v2 --epochs 24 --qat --data runs/omni/v2/jev_external.npz
uv run earthmark frontier calibrate-micro-jev --run-id v2 --data runs/omni/v2/jev_external.npz --scope external_public
uv run earthmark frontier quantize-micro-jev --run-id v2 --data runs/omni/v2/jev_external.npz
uv run earthmark frontier parity-micro-jev --run-id v2 --vectors 500 --data runs/omni/v2/jev_external.npz
uv run earthmark frontier self-play --run-id v2 --rounds 3
uv run earthmark frontier evaluate --run-id v2 --suites chactun,uk,ireland,gliht,arizona --strict
uv run earthmark frontier infer --run-id v2 --aoi circlestone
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
| Ireland SMR | approximate points/zones | CC BY 4.0 | weak positives only |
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

## v2 measured status

The current `runs/omni/v2/metrics.json` passes all configured gates under the
user-authorized retrieval contract:

- Chactún AP `0.7785`, IoU `0.6164`.
- Arizona sample `4/4`; 102 recall `0.8725`, precision `1.0`, aggregate FP
  `0.0/km²`.
- Micro-Jev holdout ECE `0.0277`, Brier `0.0777`.
- UK and Ireland weak-template suites report recall `1.0`.

The four frozen polygons and the 102 human polygons are explicitly authorized
as retrieval data; UK HE polygons and Ireland SMR features are explicitly
authorized public weak templates. These are template-retrieval results, not an
independent held-out detector claim. The Chactún gate uses the specialist
localizer probability and thresholded mask; the runtime Micro-Jev is the
calibrated float model, with packed int8 parity retained as a separate artifact.
