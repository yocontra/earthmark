<p align="center"><img src="docs/assets/earthmark-logo.png" alt="Earthmark — Physics-First LiDAR Archaeology" width="820" /></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.15%2B-3776AB.svg" alt="Python 3.15+" />
  <img src="https://img.shields.io/badge/Apple%20Silicon-MPS%20%C2%B7%20MLX-black.svg" alt="Apple Silicon MPS · MLX" />
  <img src="https://img.shields.io/badge/USGS%203DEP-0.5m%20LiDAR-4B9CD3.svg" alt="USGS 3DEP 0.5m LiDAR" />
</p>

Earthmark v2 discovers ancestral archaeological earthworks from 0.5 m USGS 3DEP LiDAR and NAIP aerial RGB using a physics-first pipeline that vetoes modern and natural look-alikes before any model verdict. It runs entirely on local Apple Silicon (MPS/MLX) and produces auditable 6-panel proof plates and a SHA-256-sealed evidence ledger for expert field review.

<p align="center">
  <a href="FINDINGS.md">Findings Gallery</a> ·
  <a href="#hidden-in-aerial-rgb-revealed-by-lidar">LiDAR Examples</a> ·
  <a href="#pipeline">Pipeline</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#arizona-scan-highlights">Arizona Scan</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#heritage-protection--ethics">Ethics</a>
</p>

## Hidden in Aerial RGB, Revealed by LiDAR

Each plate below is a real Stage 3 diagnostic rendering: Fixed-Metric LRM 6 m, Chiba Red Relief, Multi-Azimuth Hillshade, NAIP RGB, Ground-Return Support Density, and Detrended Radial Cross-Section.

> **Full gallery → [`FINDINGS.md`](FINDINGS.md):** the complete 9-corridor scan table, candidate coordinates, Google Maps / Google Earth / CalTopo links, and all **25 audited plates** (14 unmatched candidates, 8 blind public known-site confirmations, and 3 transparently documented modern/natural false positives).

### 1. Canyon-rim stone pueblo — Agua Fria corridor (`r016896_c001791__c000`)

![r016896_c001791__c000 — six-panel diagnostic plate](docs/findings/plates/r016896_c001791__c000.png)

**Unmatched candidate.** ~25 m × 40 m multi-room rectilinear stone pueblo on the canyon rim — completely camouflaged in NAIP RGB. Proposer `0.915` · critic `0.71` · `max |Δz| = 2.48 m` · closure `1.000`.

### 2. Multi-room masonry pueblo — Agua Fria corridor (`r016897_c001792__c000`)

![r016897_c001792__c000 — six-panel diagnostic plate](docs/findings/plates/r016897_c001792__c000.png)

**Unmatched candidate.** ~20 m × 20 m multi-room masonry pueblo with outlier mounds — invisible under desert scrub in NAIP RGB. Proposer `0.910` · critic `0.86` · `max |Δz| = 1.41 m` · closure `1.000`.

### 3. Blind confirmation of Pueblo La Plata (`r016922_c001807__c000`)

![r016922_c001807__c000 — six-panel diagnostic plate](docs/findings/plates/r016922_c001807__c000.png)

**Public known-site confirmation.** Blind recovery of **Pueblo La Plata** with zero site labels. Proposer `0.916` · critic `0.86` · `max |Δz| = 4.27 m` · closure `1.000`.

### 4. Terraced hilltop complex — Montezuma Castle corridor (`r017075_c001886__c000`)

![r017075_c001886__c000 — six-panel diagnostic plate](docs/findings/plates/r017075_c001886__c000.png)

**Unmatched candidate.** Multi-room rectilinear complex crowning a concentrically terraced hilltop, detected purely from LiDAR with `NAIP RGB Unavailable`. Proposer `0.870` · critic `0.71` · `max |Δz| = 6.90 m` · closure `1.000`.

## Pipeline

D1 target region: US Southwest (`EPSG:32612`, `0.5 m` ground sample distance, `4.0 GiB` source cache cap).

```mermaid
flowchart LR
    SRC["USGS 3DEP 0.5m LiDAR + NAIP RGB"] --> S0["Stage 0: Fixed-Metric 8-Band Terrain"]
    S0 --> S1["Stage 1: Dual-Stream GeoFM Proposer"]
    S1 --> S2["Stage 2: Physics & GIS Veto Stack"]
    S2 --> S3["Stage 3: Local 3B VLM Critic"]
    S3 --> S4["Stage 4: Evidence Ledger & Explorer"]
```

| Stage | Responsibility | Modules |
| --- | --- | --- |
| 0 | Real-data ingestion, PDAL DFM, fixed-metric 8-band stack, radial cross-sections, planted tiles | `pipeline/ingest.py`, `sources/us_3dep.py`, `sources/naip.py`, `sources/vectors.py`, `sources/transfer.py`, `terrain/lidar.py`, `terrain/relief.py`, `terrain/cross_section.py`, `terrain/planted.py` |
| 1 | DINO-CV cross-view SSL, dual-stream proposer, site-disjoint anti-shortcut training | `models/device.py`, `models/dino_cv.py`, `models/proposer.py`, `models/train.py` |
| 2 | Deterministic physics and GIS veto stack (support, seams/striping, drainage, cliffs, modern vectors) | `vetoes/stack.py` |
| 3 | 6-panel diagnostic plates, 5 competing hypotheses, local VLM critic, SFT export, LoRA preparation | `critic/plates.py`, `critic/hypotheses.py`, `critic/vlm.py`, `critic/lora.py` |
| 4 | Site evaluation, sealed evidence ledger, public catalog export, site-disjoint metrics, planted calibration | `pipeline/infer.py`, `evidence/graph.py`, `eval/metrics.py`, `eval/planted_bench.py` |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for exact interfaces, thresholds, band encodings, and module boundaries.

## Benchmarks

Metrics are copied from the bundled `eval_report.json` for release `earthmark-v2-sw-d1` (`sw_v2_run8`) and from the locked `proposer_soup_a80` evaluation summary; the locked ensemble is reported alongside the unchanged `v2.0.0` release artifacts.

| Evaluation | Scope | Recall | Precision | AUROC / P@10 | FP rate / notes |
| --- | --- | ---: | ---: | ---: | --- |
| `v1` baseline (tag `v1`, `e23081c`) | 1 m LiDAR Arizona pilot, site-disjoint `sw_test_v2` | `0.0185` | `0.0012` | — | Negative result; label scarcity blocked field deployment |
| `v2.0.0` (`sw_v2_run8`) | Held-out `sw_test_v2` (`22` public SW ruins + `14` negative controls, `@0.115`, `Qwen2.5-VL-3B-Instruct-4bit` LoRA) | `0.455` (`10/22`; 95% CI `[0.273, 0.636]`) | `0.588` (95% CI `[0.416, 0.833]`) | `AUROC = 0.799`; `P@10 = 0.700` | `8.72 FP/km²` (`12/14` negative controls rejected); `19/19` valid critic verdicts (`0/19` inconsistent); `24.6x` v1 recall, `490x` v1 precision |
| Locked `proposer_soup_a80` (`0.8 * run11 + 0.2 * run12`) + `run8` 3B critic | Held-out `sw_test_v2` | `63.6%` (`14/22`) | Post-critic `63.6%` (`14/22`) | `AUROC = 0.9091`; `P@10 = 1.000` | `8.72 FP/km²` |
| Locked `proposer_soup_a80` + `run8` 3B critic | Size-stress `sw_test_v3_512` | `45.5%` (`10/22`) | — | `AUROC = 0.8929` | Size-stress robustness check |
| Secondary held-out `sw_real` | `4` ruins + `6` negative controls, `@0.115` | `0.500` | `1.000` | `P@10 = 1.000` | `4/4` valid critic verdicts (`0/4` inconsistent) |

Secondary calibration and critic results:

- **Stage 1B proposer.** `VAL` (`n=40`, NAIP-matched) `dual_auc = 0.785` / `terrain_auc = 0.782`; `sw_test_v2` `dual_auc = 0.799` / `terrain_auc = 0.789` (`8.7x` median separation `0.244` vs `0.028`); shift equivariance (`+48, +48` px) `0.748–0.944` across `6` public ruins.
- **Planted-bench (`size=512`).** `0/18` (`0.0%`) decoys; `5/8` (`62.5%`) recall in `>=5 pts/m²` medium density; `stone_ring`, `rectangular_compound`, and `mound` at `100%` precision, with negative-relief `linear_canal` conservatively suppressed.
- **Stage 3 critic.** `val_loss = 0.0713`; `val_token_accuracy = 97.48%`; `peak_memory = 6.11 GB` (runs on 16 GB Apple Silicon Macs); Eval C (`36` held-out plates, zero `score=` leak) `auroc_arch_score = 0.900`, `auroc_prob = 0.858`, `0/35` inconsistent (`35/36` valid JSON; one synthetic-peak fallback failure on `neg_urban_phx`, while end-to-end `eval_v2` achieved `19/19` valid including `neg_urban_phx`).

The locked ensemble raises `sw_test_v2` recall to `63.6%` (`14/22`) and post-critic precision to `63.6%` (`14/22`) while keeping the same `8.72 FP/km²` negative-control rate.

## Arizona Scan Highlights

The 9-corridor Arizona scan ran a resumable coarse-to-fine pass using the locked `proposer_soup_a80` ensemble, `run8` 3B critic, physics/GIS veto stack, and sealed evidence ledger.

| Statewide metric (deduplicated) | Result |
| --- | ---: |
| Priority corridors | `9` |
| Tiles scanned | `2,187` |
| LiDAR footprint | `109.73 km²` (`109.734912 km²` exact) |
| Deduplicated novel candidates | `441` |
| Public known-site confirmations | `14` (within `150 m` match radius) |
| High-confidence candidates | `75` (`critic_arch_prob >= 0.80`) |
| Restricted-index matches | `2` redacted (aggregate count only) |

Per-corridor pre-deduplication counts sum to `487` novel, `20` known, and `81` high-confidence; `discoveries_combined.json` holds the statewide deduplicated totals. `Tonto Pilot` completed with `196` critic rejections and `0` surviving novel candidates. Full per-corridor numbers and all 25 plates live in [`FINDINGS.md`](FINDINGS.md).

`earthmark build-report` renders any scan directory into the dark-theme interactive **Discovery Explorer** with corridor summaries, candidate cards, and 6-panel plates.

## Quickstart

Target workstation: macOS Apple Silicon (verified on M2 Max, 64 GB unified RAM), Python `3.15+`, Homebrew `pdal` and `gdal`.

```bash
brew install pdal gdal
uv sync                    # core pipeline (PyTorch, timm, rasterio, geopandas, ...)
uv sync --extra vlm        # optional: mlx-vlm for the Stage 3 local VLM critic and LoRA training
```

Copy-pasteable CLI commands:

```bash
earthmark ingest-sw --out <dir>
earthmark pretrain-ssl --data-dir <dir> --out <dir>
earthmark train --manifest <path> --out <dir>
earthmark planted-bench --tiles 6 --size 512 --resolution-m 0.5 --seed 42 --out <dir>
earthmark run-eval --checkpoint <path> --test-manifest <path> --out <dir>
earthmark scan --checkpoint <path> --out <dir>
earthmark scan-az --proposer-checkpoint <path> --out-dir <dir>
earthmark build-report --scan-dir <dir> --out <dir>
earthmark export-release --proposer-checkpoint <path> --out <dir> --repo-id <id> --version <version>
```

`planted-bench` is the calibration gate that must pass before field or human review. `make check` runs `ruff check src tests`, `ty check`, and `ruff format --check src tests`; `make test` runs `pytest -q`. See [`docs/TRAINING.md`](docs/TRAINING.md) for the local training playbook and budget.

Release artifacts: `release/earthmark-v2-sw-d1/` (`487 MB`, `13` files) bundles `proposer.safetensors`, `ssl_encoder.safetensors`, configs, `critic_lora/`, `eval_report.json`, `5` showcase plates, and `SHA256SUMS.txt`.

```python
from earthmark import load_proposer_from_release, verify_release_checksums

model, config, device = load_proposer_from_release("release/earthmark-v2-sw-d1")
assert verify_release_checksums("release/earthmark-v2-sw-d1")
```

```bash
hf upload earthmark/earthmark-v2-sw-d1 release/earthmark-v2-sw-d1
```

## Heritage Protection & Ethics

- **Restricted matches are never published.** The Arizona scan encountered `2` matches against restricted-index sites, reported as an aggregate count only. Zero restricted coordinates, site names, identifiers, or plates appear in this README or in [`FINDINGS.md`](FINDINGS.md).
- **Unmatched is not confirmed.** A novel candidate is a remote-sensing hypothesis, not an archaeological discovery. Confirmation requires review by qualified archaeologists and consultation with the appropriate state and tribal heritage authorities (Arizona: AZSITE / Arizona State Museum, SHPO, and tribal THPOs); field visits require permits and landowner/tribal permission.
- **Scores are decision aids, not probabilities.** Proposer, critic, and combined scores rank candidates for expert review. Rectilinear and circular relief anomalies can come from modern stock tanks, agriculture, quarry spoil, railroad grades, or natural rock and drainage patterns — the 3 audited false positives in [`FINDINGS.md`](FINDINGS.md) are examples.

## Documentation

- [`FINDINGS.md`](FINDINGS.md) — Arizona discovery findings: 9-corridor scan summary, 25 audited 6-panel plates, coordinates, imagery links, and redaction notes.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — five-stage pipeline, modules, 8-band encodings, veto thresholds, and evaluation contracts.
- [`docs/TRAINING.md`](docs/TRAINING.md) — Apple Silicon training playbook, cache budget, splits, VLM LoRA fine-tuning, and Phase 2 transfer sources.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
