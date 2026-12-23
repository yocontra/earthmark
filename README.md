# Earthmark v2

Physics-first discovery of ancestral archaeological earthworks in the US Southwest, built for local Apple Silicon training and auditable field review.

**D1 target region:** US Southwest (Arizona & Four Corners), `EPSG:32612`, `0.5 m` ground sample distance, `4.0 GiB` on-disk source cache cap. Phase 2 extends the same pipeline to multi-region transfer sources (Ireland, Maya lowlands, UK) through `earthmark.sources.transfer.TRANSFER_SOURCES`.

Earthmark v2 replaces the v1 1 m patch-classifier pilot with a deterministic, physics-first five-stage pipeline: fixed-metric terrain encoding, cross-view self-supervised pretraining, a dual-stream GeoFM proposer, a zero-ML physics/GIS veto stack, a local multi-witness VLM critic, and a sealed evidence ledger. The pre-v2 codebase is archived at Git tag `v1` (commit `e23081c`).

**Arizona discovery findings:** see [`FINDINGS.md`](FINDINGS.md) for the 9-corridor Arizona scan summary and the 25-plate, 6-panel visual proof gallery (14 top unmatched candidates, 8 public known-site confirmations, and 3 audited modern/natural false positives).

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
earthmark scan --checkpoint <path> --out <dir>
earthmark scan-az --proposer-checkpoint <path> --out-dir <dir>
earthmark build-report --scan-dir <dir> --out <dir>
earthmark export-release --proposer-checkpoint <path> --out <dir> --repo-id <id> --version <version>
```

`planted-bench` is the calibration gate that must pass before field or human review. See [`docs/TRAINING.md`](docs/TRAINING.md) for the local training playbook and budget.

## Verified Benchmarks (`v1`, `v2.0.0`, and locked `proposer_soup_a80`)

Metrics below are copied from the bundled `eval_report.json` for release `earthmark-v2-sw-d1` (`sw_v2_run8`) and from the locked `proposer_soup_a80` evaluation summary; none are rounded beyond the reported precision.

| Evaluation | Scope | Verified result |
| --- | --- | --- |
| Frozen held-out `sw_test_v2` | `22` public SW ruins + `14` negative controls, `@0.115`, `Qwen2.5-VL-3B-Instruct-4bit` LoRA | Recall `0.455` (95% CI `[0.273, 0.636]`, `24.6x` vs `v1` `0.0185`); precision `0.588` (95% CI `[0.416, 0.833]`, `490x` vs `v1` `0.0012`); `P@10 = 0.700`; `8.72 FP/km²` (`12/14` negative controls rejected); `19/19` valid critic verdicts (`0/19` inconsistent) |
| Locked ensemble `proposer_soup_a80` (`0.8 * run11 + 0.2 * run12`) + `run8` 3B critic | Held-out `sw_test_v2` (`22` public SW ruins + `14` negatives) and size-stress `sw_test_v3_512` | `sw_test_v2`: recall `63.6%` (`14/22`), post-critic precision `63.6%` (`14/22`), `AUROC = 0.9091`, `P@10 = 1.000`, `8.72 FP/km²`; `sw_test_v3_512`: recall `45.5%` (`10/22`), `AUROC = 0.8929` |
| Secondary held-out `sw_real` | `4` ruins + `6` negative controls, `@0.115` | Recall `0.500`; precision `1.000` (`P@10 = 1.000`); `4/4` valid critic verdicts (`0/4` inconsistent) |
| Stage 1B proposer | `VAL` (`n=40`, NAIP-matched) and `sw_test_v2`; shift equivariance; `planted-bench` | `VAL` `dual_auc = 0.785` / `terrain_auc = 0.782`; `sw_test_v2` `dual_auc = 0.799` / `terrain_auc = 0.789` (`8.7x` median separation `0.244` vs `0.028`); shift equivariance (`+48, +48` px) `0.748–0.944` across `6` public ruins; `planted-bench` (`size=512`) `0/18` (`0.0%`) decoys, `5/8` (`62.5%`) in `>=5` medium density (`stone_ring`, `rectangular_compound`, `mound` at `100%` precision; negative-relief `linear_canal` conservatively suppressed) |
| Stage 3 critic | `Qwen2.5-VL-3B-Instruct-4bit` language LoRA; Eval C | `val_loss = 0.0713`; `val_token_accuracy = 97.48%`; `peak_memory = 6.11 GB` (runs on 16 GB Apple Silicon Macs); Eval C (`36` held-out plates, zero `score=` leak) `auroc_arch_score = 0.900`, `auroc_prob = 0.858`, `0/35` inconsistent (`35/36` valid JSON; 1 synthetic-peak fallback failure on `neg_urban_phx`, while end-to-end `eval_v2` achieved `19/19` valid including `neg_urban_phx`) |

The locked `proposer_soup_a80` ensemble (`0.8 * sw_v2_run11 + 0.2 * sw_v2_run12`) is reported alongside the `v2.0.0` (`sw_v2_run8`) release benchmark: on `sw_test_v2` it raises recall to `63.6%` (`14/22`) and post-critic precision to `63.6%` (`14/22`) while keeping the same `8.72 FP/km²` negative-control rate. The published `v2.0.0` release artifacts are unchanged.

## Release Bundle & HuggingFace Upload

`release/earthmark-v2-sw-d1/` (`487 MB`, `13` files) is the publication bundle for `earthmark/earthmark-v2-sw-d1` (`v2.0.0`): `safetensors` weights (`proposer.safetensors`, `ssl_encoder.safetensors`), `proposer_config.json`, `ssl_config.json`, `critic_lora/` adapter files, `eval_report.json`, the HuggingFace model card (`README.md`), `5` public 6-panel showcase plates in `assets/`, and `SHA256SUMS.txt` covering every bundled file.

```python
from earthmark import load_proposer_from_release, verify_release_checksums

model, config, device = load_proposer_from_release("release/earthmark-v2-sw-d1")
assert verify_release_checksums("release/earthmark-v2-sw-d1")
```

- `load_proposer_from_release(release_dir: Path | str, *, device: str | torch.device | None = "auto") -> tuple[DualStreamProposer, dict[str, object], torch.device]` rebuilds `DualStreamProposer` from `proposer_config.json`, loads `proposer.safetensors` with `strict=True`, and resolves `device="auto"` to CUDA → MPS → CPU.
- `verify_release_checksums(release_dir: Path | str) -> bool` re-hashes every entry in `SHA256SUMS.txt`; shell equivalent is `sha256sum -c SHA256SUMS.txt`.

One-command upload:

```bash
hf upload earthmark/earthmark-v2-sw-d1 release/earthmark-v2-sw-d1
```

## Configuration

Region metadata and role-labelled AOIs live in [`configs/regions/us_southwest.yaml`](configs/regions/us_southwest.yaml), loaded and validated by `earthmark.config.load_region_config` into `RegionConfig` and `AoiSpec`. Stage-specific thresholds live with their implementing modules (`FixedMetricConfig`, `VetoThresholds`, `VetoStack`). Default working roots are `data_v2/` and `runs_v2/` (both gitignored).

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — five-stage pipeline, exact modules, bands, vetoes, and evaluation contracts.
- [`docs/TRAINING.md`](docs/TRAINING.md) — M2 Max training playbook, cache budget, splits, VLM LoRA fine-tuning, verified `sw_v2_run8` recipe, and Phase 2 transfer sources.
- [`FINDINGS.md`](FINDINGS.md) — Arizona Discovery Findings & 6-Panel Visual Proof Gallery: 9-corridor scan summary, `25` audited 6-panel plates in `docs/findings/plates/`, public known-site confirmations, and ethical/redaction notes.

## License

Apache-2.0. See `LICENSE` and `THIRD_PARTY_LICENSES.md`.
