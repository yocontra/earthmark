# Earthmark v2 Architecture

Earthmark v2 is a physics-first, five-stage pipeline for detecting ancestral archaeological earthworks in the US Southwest D1 target region (`EPSG:32612`, `0.5 m` resolution, `4.0 GiB` cache cap). Every stage is local to Apple Silicon, deterministic where possible, and sealed into an auditable evidence ledger.

```mermaid
flowchart LR
    S0["Stage 0: Sources & Terrain"] --> S1["Stage 1: SSL & Proposer"]
    S1 --> S2["Stage 2: Physics/GIS Vetoes"]
    S2 --> S3["Stage 3: Plates & VLM Critic"]
    S3 --> S4["Stage 4: Evidence & Eval"]
```

Shared primitives live in `src/earthmark/config.py` (Pydantic `FrozenModel` configs and `load_region_config`), `geo.py` (`bbox_around`, `haversine_m`, `round_coords_for_public`), `hashing.py` (`sha256_bytes`, `sha256_file`), and `jsonio.py` (`read_json`, `write_json`).

## Stage 0 — Sources, terrain, and planted tiles

### Source adapters (`src/earthmark/sources/`)

- `sources/us_3dep.py` — `US3DEP` adapter over the USGS National Map product API (`TNM_PRODUCTS_URL`) and the public 3DEP lidar S3 bucket (`S3_BUCKET_URL`). `query_dem` / `query_lidar` paginate `DemTile` and `LidarTile` records; `query_lidar` keeps `.laz` products and filters declared quality levels (`QL1` by default). `download` streams atomically through a `.part` file with size verification and exponential backoff. `enforce_cache_budget(cache_dir, max_bytes)` evicts least-recently-modified files (ignoring in-flight `.part` files) until the cache fits the region `max_cache_gb: 4.0` budget.
- `sources/naip.py` — `build_naip_export_url` and `fetch_naip_rgba` request NAIP RGB(A) from the USGS National Map ImageServer (`NAIP_EXPORT_URL`) in `EPSG:32612` by default and return a `(4, H, W)` float32 array in `[0, 1]`.
- `sources/vectors.py` — `VetoLayers` holds `roads`, `buildings`, `water`, `powerlines`, and `mines`; `build_overpass_query` emits an OSM Overpass QL query for those five families; `load_veto_layers_from_dir` loads `.gpkg`/`.geojson`/`.parquet` layers matched by name keyword and reprojects them to `EPSG:32612`.
- `sources/transfer.py` — Phase 2 multi-region catalog (`TRANSFER_SOURCES`) plus `load_preserved_southwest_labels` for clean, valid Southwest label GeoJSON.

### Raw lidar / DFM and support (`src/earthmark/terrain/lidar.py`)

`build_pdal_dfm_pipeline` produces a PDAL JSON pipeline for the Digital Feature Model (DFM), ground support, and DTM rasters. Ground is class `2`, buildings are class `6`, and noise classes `(7, 18)` are excluded. `run_pdal_pipeline` executes a local binary (found via `find_pdal_binary`, checking `PATH` then `/opt/homebrew/bin/pdal` and `/usr/local/bin/pdal`). `compute_support_mask` returns ground-return support cells reaching a points-per-m² threshold.

### Fixed-metric 8-band stack (`src/earthmark/terrain/relief.py`)

`METRIC_BAND_NAMES` defines the exact band order, and `derive_fixed_metric_stack` returns a `(8, H, W)` float32 stack in `[0, 1]` with no per-tile stretching, percentile matching, or min-max rescaling:

| Index | Band | Encoding |
| --- | --- | --- |
| 0 | `lrm_2m` | Signed local relief at 2 m scale, clipped at ±1.5 m; 0.5 at zero relief |
| 1 | `lrm_6m` | Signed local relief at 6 m scale, clipped at ±3.0 m |
| 2 | `lrm_15m` | Signed local relief at 15 m scale, clipped at ±6.0 m |
| 3 | `pos_openness` | Yokoyama positive openness mapped from 45°..115° to `[0, 1]` |
| 4 | `neg_openness` | Yokoyama negative openness mapped from 45°..115° to `[0, 1]` |
| 5 | `svf` | Horizon sky-view factor in `[0, 1]` |
| 6 | `slope_deg` | Horn slope divided by 45° max |
| 7 | `support_log` | `log1p(pts/m²) / log1p(25)` clipped to `[0, 1]`; full support `1.0` when omitted |

`FixedMetricConfig` sets `scales_m=(2.0, 6.0, 15.0)`, `clips_m=(1.5, 3.0, 6.0)`, `openness_bounds_deg=(45.0, 115.0)`, `slope_max_deg=45.0`, `support_max_pts_m2=25.0`, `openness_radius_m=15.0`, and `openness_radii_steps=8`. `topographic_openness_and_svf` computes true 8-direction horizons. `render_chiba_red_relief` and `render_multi_hillshade` provide display RGB composites.

### Radial cross-sections (`src/earthmark/terrain/cross_section.py`)

`measure_candidate_sections` samples `n_spokes` diameters from `-1.5R` to `+1.5R`, linearly detrends each profile against outer baseline bands (`1.25R..1.5R`), and searches rims in `0.7R..1.3R`. `CrossSectionReport` exposes `max_delta_z_m` as the largest absolute detrended deviation (magnitude, so trenches/pits report depth), `closure_ratio` over `2 * n_spokes` crossings, and `mean_slope_deg` computed from the raw profiles so regional tilt and cliff faces survive for vetoes. `interior_delta_z_m`, `mean_rim_relief_m`, `distances_m`, and `spokes_detrended_m` feed downstream checks and plates.

### Planted tiles (`src/earthmark/terrain/planted.py`)

`generate_synthetic_hill_dem`, `inject_planted_features`, and `simulate_lidar_density` build deterministic benchmark tiles with truth, simulated-LiDAR observation, and labels. `POSITIVE_KINDS` are `stone_ring`, `rectangular_compound`, `mound`, `linear_canal`; `DECOY_KINDS` are `ranch_berm`, `gully_cut`, `natural_outcrop`; `DENSITY_STRATA` are `"0.5-1"`, `"1-5"`, and `">=5"` pts/m². `PlantedFeature` and `PlantedTile` carry geometry, relief, azimuth, and `support_pts_m2`.

## Stage 1 — Self-supervised pretraining and proposer

### Device and DINO-CV (`models/device.py`, `models/dino_cv.py`)

`resolve_device` selects CUDA, then MPS, then CPU. `TerrainEncoder` adapts the first `Conv2d` stem to `TERRAIN_CHANNELS = 8` and keeps all backbone parameters trainable (`requires_grad = True`), so early layers are never frozen. `make_terrain_cross_views` masks complementary bands, flips, and adds amplitude-scaled noise (`NOISE_STD = 0.02`) to produce two augmented views. `DinoCVModel` runs a student/teacher DINO distillation with EMA `update_teacher`, centered teacher targets, and `DinoCVTrainer.train_epoch` symmetrically distills view A/B embeddings. The band constants in `models/dino_cv.py` align with `METRIC_BAND_NAMES`: view A zeroes `(lrm_15m, neg_openness, slope_deg)` and view B zeroes `(lrm_2m, pos_openness, svf)`, while `lrm_6m` and `support_log` stay shared across both views.

### Dual-stream GeoFM proposer (`models/proposer.py`)

`DualStreamProposer` encodes terrain (default `convnext_small`) and optional 4-channel aerial imagery (default `resnet18`) through `TerrainEncoder` streams. Spatially gated fusion (`fusion_gates` producing sigmoid gates over concatenated terrain/aerial features) feeds a top-down FPN (`_top_down`) with `hidden_dim=128`, then `fg_head` and `class_head` over `CLASS_NAMES = ("background", "enclosure", "compound", "mound", "linear_earthwork")`. Aerial dropout defaults to `AERIAL_DROPOUT = 0.30` during training, forcing terrain-only competence; `DINOV3_SAT493M_BACKBONE = "vit_large_patch16_dinov3.sat493m"` is the satellite backbone constant. `proposer_loss` combines weighted BCE (`pos_weight=6.0`), soft Dice, and multi-class cross-entropy. `decode_enclosures` converts foreground probability maps into scored connected-component `ProposerBox` candidates.

### Anti-shortcut training (`models/train.py`)

- `assert_site_disjoint(train, val, test)` fails closed when any `site_id` appears in more than one split.
- `TopographyMatchedSampler` bins negatives by `(mean_slope_deg, mean_elevation_m, curvature_std)` and matches them to positive landforms, falling back to the nearest occupied Manhattan bin.
- `HardNegativeBank` stores mined negatives, rejects positives, and supports `draw_wide_area` sampling of large false-positive masks.
- `train_proposer` runs grouped AdamW training with gradient accumulation, evaluates on validation tiles, and restores the best-val state.

## Stage 2 — Deterministic physics and GIS veto stack

`vetoes/stack.py` is zero-ML. `VetoStack.evaluate` computes a `VetoDecision(passed, reasons, metrics)` from:

- **Ground support** — `support_pts_m2 >= min_support_pts_m2` (default `2.0`).
- **D8 flow accumulation** — `compute_d8_flow_accumulation` finds steepest-descent receivers and accumulates cells. The veto limit allows closed enclosures: `thalweg_limit = max(max_thalweg_flow_acc, 1.5 * pi * radius_px^2)` (default `max_thalweg_flow_acc = 1500.0` cells), so a ring-shaped basin is not rejected as a stream.
- **Seams and striping** — `detect_seam_and_striping` checks the largest row/column median step against `max_seam_step_m = 0.75` and compares peak high-frequency axial FFT magnitude against mean off-axis magnitude (`max_striping_ratio = 12.0`). Low axial frequencies below `max(4, dim // 6)` are excluded so circular stone rings are not misread as periodic stripes.
- **Vector buffers** — `STRtree` intersection against buffered `roads` (`12 m`), `buildings` (`10 m`), `water` (`8 m`), `powerlines` (`15 m`), and `mines` (`25 m`) geometries from `VetoLayers`.
- **Relief, cliff, and enclosure** — `radial_section_stats` (or a supplied `SectionStats`) rejects `max_delta_z_m < 0.15`, `mean_slope_deg > 38.0`, and, when `require_closure` is enabled, `closure_ratio < 0.25`.

`VetoConfig` in `config.py` holds the pipeline-level thresholds for public-land, elevation, area, and distance-to-known-site checks.

## Stage 3 — Diagnostic plates, competing hypotheses, VLM critic

### 6-panel plates (`critic/plates.py`)

`render_six_panel_plate` writes a 1200×800 dark-theme PNG (12×8 in at 100 dpi) with six panels: Fixed-Metric LRM 6 m, Chiba Red Relief, Multi-Azimuth Hillshade, NAIP RGB (or an Unavailable card), Ground-Return Support Density, and Detrended Radial Cross-Section. Precomputed layers are optional; NumPy/SciPy fallbacks derive from the DEM.

### Competing hypotheses (`critic/hypotheses.py`)

`HYPOTHESIS_NAMES` requires scores for all five hypotheses: `archaeological_earthwork`, `natural_geology`, `modern_ranching_or_mining`, `hydrology_or_drainage`, and `lidar_artifact`. `parse_critic_verdict` extracts strict JSON from bare text, markdown fences, or prose and validates `CriticVerdict` (`scores`, `winning_hypothesis`, `calibrated_arch_prob`, `evidence_observations`, `falsifying_check`, `backend`).

### Local VLM critic and SFT export (`critic/vlm.py`)

`LocalVLMCritic` supports `backend` in `auto`, `mlx`, or `ollama`. Defaults are `DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"` and `DEFAULT_OLLAMA_MODEL = "qwen2.5vl:7b"` with `OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"`. `judge_plate` caches verdicts under a SHA-256 key over the plate bytes, backend, active model, and candidate context. `export_unsloth_mlx_sft_dataset` writes `{"images": [...], "messages": [system, user, assistant]}` JSONL for `mlx-tune` (Unsloth-compatible Mac LoRA) and `mlx-vlm` fine-tuning.

## Stage 4 — Sealed evidence and evaluation

### Evidence ledger (`evidence/graph.py`)

`EvidenceRecord` is an immutable `FrozenModel` carrying `candidate_id`, `site_hint`, coordinates, `proposer_score`, `class_name`, `input_hashes`, veto and cross-section summaries, `critic_verdict`, `human_review_status`, and `sensitivity`. `compute_seal` hashes canonical JSON excluding `record_seal` with SHA-256. `EvidenceLedger.append` seals and fsyncs one JSONL line; `read_all(verify=True)` fails closed on malformed lines or seal mismatches. `export_public_catalog` writes schema `earthmark.public_catalog.v1`, withholds records whose `sensitivity != "public"`, and rounds coordinates via `round_coords_for_public`.

### Site-disjoint evaluation (`eval/metrics.py`)

`evaluate_site_detections` greedily matches `DetectionItem` candidates to `ReferenceItem` labels by bbox IoU (`iou_threshold=0.30`) or distance (`MIN_MATCH_DISTANCE_M = 15.0`), then reports recall, precision, false positives per km², `precision@10/25/50`, and site-cluster bootstrap confidence intervals (`bootstrap_iters=500` by default).

### Planted calibration (`eval/planted_bench.py`)

`baseline_relief_detector` is the support-aware zero-ML detector over fixed-metric bands 0/1/7. `run_planted_calibration` runs relief, detection, and optional vetoes over planted tiles, comparing detections to known positives and decoys and reporting `positive_recall`, `decoy_fp_rate`, and breakdowns `by_class` and `by_density` (`void`, `low`, `medium`, `high`).

## How v2 addresses v1, and how it differs

The archived v1 release (Git tag `v1`, commit `e23081c`) was a 1 m LiDAR Arizona pilot with a patch classifier plus context U-Net; its own README reported a **negative result** with 3/12 frontier gates passing, site-disjoint recall `0.0185`, precision proxy `0.0012`, and field-blocking label scarcity. v2 changes the substrate rather than tuning that model: `0.5 m` fixed-metric 8-band physics encoding with no per-tile stretch, DINO-CV cross-view SSL plus a dual-stream GeoFM proposer with aerial dropout, hard topography matching and fail-closed site-disjoint splits, a deterministic veto stack that filters seams, striping, drainage, cliffs, and modern vectors before any model verdict, a local VLM critic that must score five competing hypotheses and name a falsifying check, and a sealed evidence ledger plus planted calibration harness that gates review.

Compared with `indiana-jones` and `palimpsest`/`japanscan`, Earthmark v2 is scoped and enforceable as a single auditable contract: fixed-metric terrain bands, deterministic physics vetoes, site-disjoint splits, planted-feature calibration, and a hash-sealed ledger with sensitivity gating live in this repository and are exercised by `earthmark eval` and `earthmark planted-bench`. No head-to-head benchmark against those projects exists in this tree; treat cross-project performance claims as unvalidated until measured with the same evaluation pipeline.
