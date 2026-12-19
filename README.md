# Earthmark v2

Physics-first discovery of ancestral archaeological earthworks in the US Southwest, built for local Apple Silicon training and auditable field review.

**D1 target region:** US Southwest (Arizona & Four Corners), `EPSG:32612`, `0.5 m` ground sample distance, `4.0 GiB` on-disk source cache cap. Phase 2 extends the same pipeline to multi-region transfer sources (Ireland, Maya lowlands, UK) through `earthmark.sources.transfer.TRANSFER_SOURCES`.

Earthmark v2 replaces the v1 1 m patch-classifier pilot with a deterministic, physics-first five-stage pipeline: fixed-metric terrain encoding, cross-view self-supervised pretraining, a dual-stream GeoFM proposer, a zero-ML physics/GIS veto stack, a local multi-witness VLM critic, and a sealed evidence ledger. The pre-v2 codebase is archived at Git tag `v1` (commit `e23081c`).

## Architecture

| Stage | Responsibility | Modules |
| --- | --- | --- |
| 0 | Real-data ingestion, sources, PDAL DFM, fixed-metric 8-band stack, radial cross-sections, planted tiles | `pipeline/ingest.py`, `sources/us_3dep.py`, `sources/naip.py`, `sources/vectors.py`, `sources/transfer.py`, `terrain/lidar.py`, `terrain/relief.py`, `terrain/cross_section.py`, `terrain/planted.py` |
| 1 | DINO-CV cross-view SSL, dual-stream proposer, site-disjoint anti-shortcut training | `models/device.py`, `models/dino_cv.py`, `models/proposer.py`, `models/train.py` |
| 2 | Deterministic physics and GIS veto stack | `vetoes/stack.py` |
| 3 | 6-panel diagnostic plates, 5 competing hypotheses, local VLM critic, SFT export and LoRA preparation | `critic/plates.py`, `critic/hypotheses.py`, `critic/vlm.py`, `critic/lora.py` |
| 4 | Site evaluation, sealed evidence ledger, public catalog export, site-disjoint metrics, planted calibration | `pipeline/infer.py`, `evidence/graph.py`, `eval/metrics.py`, `eval/planted_bench.py` |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for exact interfaces, thresholds, band encodings, and module boundaries.

## Setup (macOS Apple Silicon)

Target workstation: M2 Max with 64 GB unified RAM. The project requires Python 3.15 (`requires-python = ">=3.15"`), Homebrew `pdal` and `gdal`, and the optional `vlm` extra (`mlx-vlm`; macOS arm64 only).

```bash
brew install pdal gdal
uv sync                    # core pipeline (PyTorch, timm, rasterio, geopandas, ...)
uv sync --extra vlm        # optional: mlx-vlm for Stage 3 local VLM critic and LoRA training
```

`make check` runs `ruff check src tests`, `ty check`, and `ruff format --check src tests`; `make test` runs `pytest -q`. All Makefile targets set `PYTHONPATH=src` and use the local `.venv`.

## CLI quickstart

The package entry point is `earthmark = "earthmark.cli:app"` in `pyproject.toml` (`src/earthmark/cli.py`). Command surface:

```bash
earthmark info
earthmark terrain --dem <path> --out <dir>
earthmark terrain --synthetic --out <dir>
earthmark planted-bench --tiles 6 --size 512 --resolution-m 0.5 --seed 42 --out <dir>
earthmark pretrain-ssl --data-dir <dir> --out <dir>
earthmark pretrain-ssl --synthetic-tiles 16 --out <dir>
earthmark train --manifest <path> --out <dir>
earthmark train --synthetic --out <dir>
earthmark export-vlm-sft --manifest <path> --out <dir>
earthmark export-vlm-sft --synthetic --out <dir>
earthmark build-vlm-sft --train-manifest <path> --out <dir>
earthmark ingest-sw --out <dir>
earthmark refresh-vectors --test-manifest <path>
earthmark run-eval --checkpoint <path> --test-manifest <path> --out <dir>
earthmark eval --pred <path> --ref <path> --out <path>
```

`planted-bench` is the calibration gate that must pass before field or human review. See [`docs/TRAINING.md`](docs/TRAINING.md) for the local training playbook and budget.

## Configuration

Region metadata and role-labelled AOIs live in [`configs/regions/us_southwest.yaml`](configs/regions/us_southwest.yaml), loaded and validated by `earthmark.config.load_region_config` into `RegionConfig` and `AoiSpec`. Stage-specific thresholds live with their implementing modules (`FixedMetricConfig`, `VetoThresholds`, `VetoStack`). Default working roots are `data_v2/` and `runs_v2/` (both gitignored).

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — five-stage pipeline, exact modules, bands, vetoes, and evaluation contracts.
- [`docs/TRAINING.md`](docs/TRAINING.md) — M2 Max training playbook, cache budget, splits, VLM LoRA fine-tuning, and Phase 2 transfer sources.

## License

Apache-2.0. See `LICENSE` and `THIRD_PARTY_LICENSES.md`.
