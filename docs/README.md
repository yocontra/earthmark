# Documentation

Earthmark has no passing detector and no frontier release. The current strict
evaluation is
[`artifacts/omni/v21_acceptance.json`](artifacts/omni/v21_acceptance.json):
`passed: false`, 3 of 12 gates. The Arizona pilot is a negative result. Start
with the root [README](../README.md) for the summary, then use this index for
detail.

## Core

| Document | Contents |
|---|---|
| [METHODS](METHODS.md) | Pipeline, data adapters, models, evaluation, reproduction |
| [RESULTS](RESULTS.md) | Measured pilot and generalization results, including failures |
| [LIMITATIONS](LIMITATIONS.md) | Harness defects, weak labels, small test set, false positives |
| [SENSITIVITY](SENSITIVITY.md) | Coordinate-withholding and release policy |
| [MODEL_CARD](MODEL_CARD.md) | Intended use, training data, metrics, ethics |
| [FINDINGS](FINDINGS.md) | Candidate registry and verification levels |
| [COMPARISON](COMPARISON.md) | Prior-work comparison and why it is not a parity claim |
| [ANNOTATION](ANNOTATION.md) | Current crop-labeling protocol and audit guard |
| [REFERENCE_DATA](REFERENCE_DATA.md) | Frozen reference set, hashes, and export safety |
| [REFERENCES](REFERENCES.md) | Annotated bibliography |

## Tracks

| Document | Contents |
|---|---|
| [frontier/README](frontier/README.md) | Current frontier status, contracts, commands, evaluation protocol |
| [frontier/HISTORY](frontier/HISTORY.md) | Dated fine-tunes, falsification attempts, statewide campaign |
| [hires/README](hires/README.md) | Hi-res structure-boundary model, blockers, gate |
| [hires/ANNOTATION](hires/ANNOTATION.md) | Polygon annotation and inter-annotator acceptance |
| [hires/DATA_SOURCES](hires/DATA_SOURCES.md) | Orthoimagery, QL1 lidar, and native NAIP acquisition |

## Evidence

- [artifacts/README](artifacts/README.md) indexes the strict-evaluation JSONs and
  the patch/U-Net metrics file.
- `artifacts/omni/` holds acceptance artifacts. Only `v21_acceptance.json` is
  current; earlier runs are historical and marked in the index.
- `images/` holds the figure used by the root README.

## Tooling

- [scripts/README](../scripts/README.md) indexes acquisition, training,
  screening, and utility scripts.
- [configs/README](../configs/README.md) maps region, training, frontier, and
  evaluation configs.
