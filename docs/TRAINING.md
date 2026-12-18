# Earthmark v2 Local Training Playbook

Target hardware: Apple Silicon M2 Max, 64 GB unified RAM. All stages run locally on MPS/CPU through `earthmark.models.device.resolve_device`; the optional Stage 3 VLM critic and LoRA fine-tune use `mlx-vlm` and `mlx-tune`.

## Disk and cache budget

- Working data root: `data_v2/`; run outputs: `runs_v2/` (both gitignored, along with `data/`, `runs/`, `*.laz`, `*.las`, `*.tif`, `*.pt`, `*.gpkg`).
- Source cache cap comes from `configs/regions/us_southwest.yaml` (`max_cache_gb: 4.0`) and is enforced by `enforce_cache_budget(cache_dir, max_bytes)` in `src/earthmark/sources/us_3dep.py`. It evicts least-recently-modified files first and ignores in-flight `.part` downloads; keep `max_bytes = int(max_cache_gb * 1024**3)`.
- Large DEM/LiDAR/checkpoint artifacts are not committed. Keep checkpoints under `runs_v2/`, not in the worktree root.

## Site-disjoint splits

`configs/regions/us_southwest.yaml` (loaded by `earthmark.config.load_region_config`) defines 26 AOIs. `RegionConfig.aois_for_role` / `role_names` return exact names; do not build splits by hand.

| Role | Count | AOIs |
| --- | --- | --- |
| `test` | 4 | `circlestone`, `cane_spring`, `chaco_bonito`, `aztec_ruins` |
| `val` | 3 | `casa_grande`, `tuzigoot`, `sears_kay` |
| `train` | 11 | `perry_mesa`, `wupatki_pueblo`, `citadel`, `wukoki`, `lomaki`, `pueblo_grande`, `besh_ba_gowah`, `kinishba`, `montezuma_well`, `elden_pueblo`, `homolovi` |
| `negative_control` | 8 | `neg_lava_east`, `neg_mesa_rim`, `neg_canyon_bench`, `neg_ag_east`, `neg_mining`, `neg_modern_earthworks`, `neg_urban_phx`, `neg_forest_east` |

All sites are `sensitivity: public`. `assert_site_disjoint(train, val, test)` in `src/earthmark/models/train.py` fails closed if any `site_id` appears in more than one split; keep it on every training and evaluation run.

## Stage 1 — DINO-CV pretraining and proposer training

Pretraining uses PyTorch on MPS (`resolve_device` picks CUDA → MPS → CPU):

1. Build 0.5 m terrain tiles and fixed-metric 8-band stacks with `derive_fixed_metric_stack` (`METRIC_BAND_NAMES`: `lrm_2m`, `lrm_6m`, `lrm_15m`, `pos_openness`, `neg_openness`, `svf`, `slope_deg`, `support_log`). For synthetic smoke runs use `generate_synthetic_hill_dem` / `inject_planted_features`.
2. Pretrain `DinoCVModel` with `DinoCVTrainer.train_epoch`. `make_terrain_cross_views` masks complementary bands and adds amplitude-scaled noise; Wave 2 aligns `models/dino_cv.py` band constants to `METRIC_BAND_NAMES` while keeping `lrm_6m` and `support_log` shared across both views. `save_encoder` writes student weights.
3. Train `DualStreamProposer` with `train_proposer` over `SiteTileSample` items. Keep `aerial_dropout=0.30` so the terrain stream remains useful when NAIP is unavailable, and unfreeze the full `TerrainEncoder` backbone (early layers are never frozen).
4. Counter shortcut learning with `TopographyMatchedSampler` (bins on `mean_slope_deg`, `mean_elevation_m`, `curvature_std`) and `HardNegativeBank` (mined negatives plus `draw_wide_area` false positives). `train_proposer` restores the best-val state and writes checkpoints to `runs_v2/`.

CLI contract (implemented in `src/earthmark/cli.py` by `em-w7-cli`):

```bash
earthmark pretrain-ssl --data-dir data_v2/<run>/tiles --out runs_v2/<run>/ssl
earthmark pretrain-ssl --synthetic-tiles 16 --out runs_v2/<run>/ssl
earthmark train --manifest runs_v2/<run>/manifest.json --out runs_v2/<run>/model
earthmark train --synthetic --out runs_v2/<run>/model
```

## Stage 3 — Local VLM critic fine-tuning via Unsloth/MLX

1. Install the optional extra: `uv sync --extra vlm` (`mlx-vlm>=0.1` and `mlx-tune>=0.1` on macOS arm64).
2. Generate 6-panel plates with `render_six_panel_plate` (`critic/plates.py`) and collect adjudicated critic records (mapping with `images`, `context`, and a `CriticVerdict` or `critic_verdict` JSON field).
3. Export SFT JSONL with `export_unsloth_mlx_sft_dataset` (`critic/vlm.py`). Each line is `{"images": [...], "messages": [system, user, assistant]}` using `CRITIC_SYSTEM_PROMPT` and the strict 5-hypothesis JSON verdict.
4. Fine-tune a 4-bit LoRA adapter locally against the default backbone `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` using `mlx-tune` (Unsloth-compatible Mac LoRA trainer) or `mlx-vlm` LoRA. The same exported JSONL is accepted by both.
5. Evaluate with `LocalVLMCritic` (`judge_plate`); verdicts are cached under a SHA-256 key over plate bytes, backend, model, and context, so repeated reviews do not re-run the VLM.

CLI contract:

```bash
earthmark export-vlm-sft --manifest runs_v2/<run>/plate_manifest.json --out runs_v2/<run>/critic_sft.jsonl
earthmark export-vlm-sft --synthetic --out runs_v2/<run>/critic_sft.jsonl
```

## Calibration gate before field or human review

Run the planted benchmark before requesting human desk review or field work:

```bash
earthmark planted-bench --tiles 6 --size 512 --resolution-m 0.5 --seed 42 --out runs_v2/planted
```

`run_planted_calibration` (`eval/planted_bench.py`) evaluates `baseline_relief_detector` over planted positives (`stone_ring`, `rectangular_compound`, `mound`, `linear_canal`) and decoys (`ranch_berm`, `gully_cut`, `natural_outcrop`) across `DENSITY_STRATA` (`"0.5-1"`, `"1-5"`, `">=5"` pts/m²), with optional Stage 2 veto filtering, and reports `positive_recall`, `decoy_fp_rate`, `by_class`, and `by_density`. Gate field/human review on acceptable positive recall and decoy false-positive rate at the target density strata; do not promote candidates whose vetoes failed or whose benchmark strata are untested.

For real sites, evaluate detections against site-disjoint references with `evaluate_site_detections` (`eval/metrics.py`) and seal accepted candidates into `EvidenceLedger` (`evidence/graph.py`). Use `export_public_catalog` only for records with `sensitivity == "public"`; non-public records are withheld and public coordinates are rounded.

## Phase 2 — Global transfer sources

`sources/transfer.py` defines `TRANSFER_SOURCES`, the open multi-region catalog for Global transfer:

| Key | Name | Region | License | Supervision |
| --- | --- | --- | --- | --- |
| `adaf_ireland` | ADAF Ireland | Ireland | Apache-2.0 | `exact_masks` |
| `chactun_maya` | Chactun Maya | Maya lowlands (Mexico) | CC BY 4.0 | `exact_masks` |
| `historic_england_aim_uk` | Historic England AIM UK | United Kingdom | OGL | `public_external_weak` |

Use exact-mask sources for supervised transfer and treat the Historic England AIM featureserver as weak external supervision only. Preserve source CRS and clean geometries with `load_preserved_southwest_labels` / `make_valid` when loading labels. Transfer runs still require site-disjoint splits and the planted-benchmark gate in their target region before review.
