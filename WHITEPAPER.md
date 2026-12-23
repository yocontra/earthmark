# Earthmark v2: A Region-Agnostic Fixed-Metric and VLM-Critic Pipeline for Airborne LiDAR Archaeology, Validated in the US Southwest

**Authors:** Earthmark Contributors  
**Date:** December 2026  
**arXiv categories:** `cs.CV` (primary), `cs.LG`, Archaeological Remote Sensing  
**Code:** <https://github.com/yocontra/earthmark> (Apache-2.0; `v1` tag `e23081c`)  
**Release:** `earthmark/earthmark-v2-sw-d1` (`v2.0.0`, 487 MB, 13 files, `SHA256SUMS.txt`)  
**Documentation:** `README.md`, `FINDINGS.md`  
**Data sources:** USGS 3DEP LiDAR, USDA NAIP RGB, OpenStreetMap / Overpass vectors, preserved public site labels

> **Ethics & Redaction notice.** This manuscript reports restricted-index matches only in aggregate. No restricted site name, identifier, coordinate, or plate is published. Restricted matches encountered during scanning are withheld before aggregation and catalog export. An unmatched candidate is a remote-sensing hypothesis — not a confirmed archaeological site — and remote-sensing geometry alone cannot establish cultural origin, age, or significance. Publication of any candidate requires review by qualified archaeologists and coordination with the appropriate state, federal, and tribal heritage authorities.

---

## Abstract

We present Earthmark v2, a general, fully local, auditable five-stage pipeline for discovering archaeological earthworks in airborne LiDAR across landscapes worldwide, with Phase 1 benchmarked and deployed in the arid US Southwest. Its core design is region-agnostic by construction: fixed-metric bare-earth relief without per-tile stretching, terrain-primary fusion with optional optical imagery, deterministic metric and OpenStreetMap GIS vetoes, and a competing-hypotheses VLM critic make no assumptions tied to one study region. Earthmark v1 was a negative result: a 1 m LiDAR patch-classifier pilot achieved site-disjoint recall of `0.0185` and precision proxy of `0.0012`, blocked by extreme label scarcity and shortcut-prone negative terrain. Earthmark v2 changes the substrate rather than tuning that model. It encodes each 0.5 m tile into a fixed-metric, eight-band terrain stack with no per-tile stretching; pretrains a cross-view DINO terrain encoder; trains a terrain-primary dual-stream (`convnext_small` + `resnet18`) proposer with a gated residual aerial path, `0.65` aerial dropout, Tversky + weighted BCE + 25×25-dilated negative-peak suppression; passes every candidate through a zero-ML deterministic metric and GIS veto stack; renders 768×512 six-panel diagnostic plates for a local `Qwen2.5-VL-3B-Instruct-4bit` LoRA critic with score-free context and JSON-schema-constrained decoding; and seals surviving evidence in a SHA-256 ledger with a resumable statewide scanner and Discovery Explorer.

On the frozen 22-ruin, 14-negative-control `sw_test_v2` benchmark, the v2.0.0 release (`sw_v2_run8`) achieves recall `0.455` (95% CI `[0.273, 0.636]`), precision `0.588` (`[0.416, 0.833]`), AUROC `0.799`, and `8.72` negative-control false positives per km² (`12/14` negative controls rejected) — `24.6×` v1 recall and `490×` v1 precision. A zero-training linear model soup `θ_soup = 0.8·θ_run11 + 0.2·θ_run12` (`soup_a80`) reaches Stage 1B+2 recall `0.636` (`14/22`) and precision `0.609` (`14/23`), AUROC `0.9091`, and same negative-control rate; adding the run8 critic yields post-critic recall and precision `0.636` (`14/22`) with `25/25` valid critic verdicts. On the 512 px size-stress benchmark `sw_test_v3_512`, `soup_a80` reaches recall `0.455` (`10/22`) and AUROC `0.8929`. In a blind statewide Arizona deployment over nine priority corridors (`2,187` tiles, `109.73 km²` of 0.5 m LiDAR footprint), the pipeline produced `441` deduplicated novel candidates, `14` blind public known-site confirmations within a `150 m` match radius, `75` high-confidence candidates (`critic_arch_prob ≥ 0.80`), and `2` restricted-index matches reported only in aggregate and withheld. We document failure modes — untagged quarries, missing OSM railways, agricultural rows, a 256→512 px scale gap, NAIP `502/504` outages, and wide confidence intervals at `n = 22` — and provide a heritage-safe reproducibility contract.

---

## 1. Introduction

### 1.1 Problem framing

Airborne LiDAR has transformed archaeological prospection worldwide, revealing low-relief earthworks beneath tropical canopy, temperate pasture, and arid scrub [1,3,5]. Low stone wall alignments `0.2–3.0 m` high, ditches, banks, and platforms occur across many landscapes, yet regional models fail when they tie relief encoding to per-tile stretches or depend on local optical imagery shortcuts. The arid US Southwest poses a distinct set of Phase 1 challenges: masonry pueblos and fieldhouses survive as low stone wall alignments; the same terrain contains abundant natural basalt rims, mesas, washes, and modern ranching, mining, agricultural, and transportation earthworks; public site inventories are sparse, imbalanced, and partly restricted; and NAIP optical imagery often hides stone architecture beneath desert scrub. A detector that succeeds by painting large foreground blobs or by exploiting modern vector context will fail on both scientific and heritage-protection grounds.

Earthmark treats detection as a staged evidence problem. Fixed-metric relief encodings, deterministic vetoes, and a site-disjoint protocol run before any learned or multimodal verdict, and every accepted record is sealed into a tamper-evident ledger. The study has a two-phase scope: Phase 1 (D1) validates and deploys the pipeline end-to-end on public USGS 3DEP LiDAR in the arid US Southwest, while Phase 2 extends the same region-agnostic pipeline to global open LiDAR regions through pluggable `RegionConfig` definitions and catalogued transfer datasets (`adaf_ireland`, `chactun_maya`, `historic_england_aim_uk`, and future regions). The pipeline runs entirely on local Apple Silicon (MPS/MLX) so restricted site data need not leave the workstation.

### 1.2 The Earthmark v1 negative result

The archived v1 release (git tag `v1`, commit `e23081c`) was a 1 m LiDAR Arizona pilot combining a patch classifier with a context U-Net. Its own documentation reported site-disjoint recall `0.0185`, precision proxy `0.0012`, and label scarcity that blocked field deployment. The failure was informative: a 1 m substrate blurs sub-metre stone walls, per-tile normalization erases absolute relief evidence, sparse positives encourage background shortcuts, and positive-only supervision cannot separate archaeological rings from look-alike modern or natural landforms. Earthmark v2 addresses each failure explicitly.

### 1.3 Contributions

1. **Fixed-metric terrain encoding.** A deterministic, no-stretch eight-band 0.5 m stack (`lrm_2m`, `lrm_6m`, `lrm_15m`, positive/negative openness, sky-view factor, slope, log support) plus 8-diameter detrended radial cross-sections with explicit closure, rim relief, slope, and relief statistics.
2. **Cross-view terrain SSL and dual-stream fusion.** DINO-CV pretraining with complementary band masking, followed by a terrain-primary `DualStreamProposer` with gated tanh residual aerial fusion (`aerial_residual_scale = 0.35`), `AERIAL_DROPOUT = 0.65`, and an inference terrain floor.
3. **Sparse-segmentation objective and anti-blob decoding.** Weighted BCE (`pos_weight = 3.5` default; `5.0` in run12), Tversky (`α = 0.45`, `β = 0.55` default; `0.40/0.60` in run12), cross-entropy, and a `25×25`-dilated top-64 negative-peak loss, with two-pass tight-peak decoding (`60%`/`72%`) and four-view D4 TTA.
4. **Zero-ML metric and GIS vetoes.** Fixed-metric relief, ground-support, unpadded box-support void, D8 thalweg, seam/striping, vector-buffer, relief, cliff, and closure checks, plus corridor-level Overpass prefetch and a per-mirror circuit breaker.
5. **Local VLM critic with score-free context.** 768×512 six-panel plates, strict five-hypothesis JSON verdicts, completion-only LoRA SFT via a native `mlx-vlm` runner, JSON-schema constrained decoding, and cached verdicts under a 20 GB MLX memory cap (inside a ≤24 GB unified-memory envelope).
6. **Auditable statewide deployment and heritage safeguards.** SHA-256-sealed evidence ledger, resumable coarse-to-fine scanner, Discovery Explorer, strict aggregate-only redaction of restricted matches, and full CLI/data/checksum reproducibility.

---

## 2. Related Work

### 2.1 Airborne LiDAR archaeology

Airborne laser scanning has revealed settlement landscapes at regional scale, from Maya urbanism in Guatemala [5] to predictive modeling of Amazonian site distributions [12]. More recent work paired machine learning with high-resolution survey to accelerate geoglyph discovery [17]. Earthmark differs from site-discovery campaigns in two ways: it targets low, physically subtle stone architecture in an arid, publicly imaged landscape, and it makes rejection (vetoes and competing hypotheses) first-class rather than relying on a single detector score.

### 2.2 Relief visualization

Local Relief Models — band-passed residual relief at an explicit metric scale — are the standard tool for isolating low earthworks from regional trend [1]. Chiba Red Relief combines slope with positive and negative openness into a single perceptually robust composite [2]. Sky-view factor and openness quantify horizon occlusion and are widely paired in multi-visualization workflows [3,4]. Earthmark retains absolute metric scales (`2/6/15 m`) with no per-tile normalization; its 6-panel plates combine LRM 6 m, Chiba red relief, multi-azimuth hillshade, NAIP RGB, ground-return density, and detrended radial cross-sections so a critic can inspect evidence from complementary views.

### 2.3 Self-supervised geospatial representation learning

DINO established self-distillation with a momentum teacher, centered/sharpened teacher targets, and multi-view augmentation for label-free visual pretraining [6]. DINOv2 showed that such self-supervised features transfer broadly across dense prediction tasks [16], motivating local terrain pretraining. Earthmark's DINO-CV variant adapts ConvNeXt-Small [7] to eight terrain channels and constructs complementary masked views aligned to the metric bands (`lrm_6m` and `support_log` remain shared), so the encoder learns cross-band consistency rather than relying on a single cue.

### 2.4 Dual-stream fusion

Terrain and optical modalities fail differently: LiDAR sees walls hidden under scrub, while NAIP provides color and land-use context. Earthmark uses a terrain-primary residual gate — terrain features are never overwritten by aerial features — and randomly removes the entire aerial stream during training (`p = 0.65`), forcing terrain-only competence when NAIP is unavailable.

### 2.5 Loss functions for sparse segmentation

Strong foreground–background imbalance makes plain cross-entropy unstable. Tversky loss generalizes Dice with separate false-positive and false-negative weights [8]; Earthmark uses a recall-weighted Tversky term (`α = 0.45`, `β = 0.55`) plus weighted BCE and a negative-peak term that suppresses localized false-positive blobs outside a `25×25`-dilated foreground neighborhood. This directly targets the “blob-cheat” failure mode where a detector broadens a component until it overlaps a reference.

### 2.6 Model soups

Averaging weights of multiple fine-tuned models from one initialization can improve accuracy without inference overhead [9]. Earthmark evaluates a zero-training linear soup between the run11 and run12 proposers, `θ_soup = α·θ_11 + (1−α)·θ_12`, and finds `α = 0.8` yields the best balanced test operating point.

### 2.7 VLM verification and heritage-safe machine learning

Vision-language models such as Qwen2.5-VL can inspect multi-panel scientific figures and produce structured verdicts [10]; LoRA adapts large models with low-rank updates [11]. Earthmark restricts the critic to five competing hypotheses, demands a falsifying check, removes detector scores from its context to avoid sycophancy, enforces a JSON schema during decoding, and uses the critic only after deterministic vetoes. Heritage-safe practice follows archaeological heritage-protection frameworks such as the U.S. Archaeological Resources Protection Act (`16 U.S.C. §470aa et seq.`) and international heritage-protection principles, with sensitivity gating and aggregate-only restricted reporting.

---

## 3. Study Region, Data Curation & Anti-Leakage Evaluation Protocol

### 3.1 Study region and source data

The Phase 1 (D1) region configuration is `configs/regions/us_southwest.yaml`, covering the US Southwest (Arizona and Four Corners) at metric CRS `EPSG:32612` (UTM Zone 12N), `0.5 m` ground sample distance, and a `4.0 GiB` source cache cap. The pipeline is parameterized by `RegionConfig`: a new region supplies its own projected metric CRS, terrain/LiDAR source, optional optical imagery, and global OpenStreetMap Overpass veto layers without changing the Stage 0–3 code. The Phase 1 inputs are:

- **USGS 3DEP QL1 LiDAR** [13] via EPT / S3 resources and the National Map product API. EPT tiles are streamed with PDAL (`readers.ept`, `ignore_unreadable=True`), reprojected to `EPSG:32612`, and filtered to ground class `2` for the EPT DFM; the QL1 LAZ DFM path drops ASPRS noise classes `7` and `18`, runs SMRF ground classification, and keeps bare earth plus non-building returns whose height above ground is `[0, 2.5] m`, preserving low walls while excluding roof structures and tall vegetation.
- **NAIP RGB(A)** [14] from the USGS National Map ImageServer in `EPSG:32612` by default, returned as `(4, H, W)` float32 RGBA in `[0, 1]`. Transient HTTP statuses `{429, 500, 502, 503, 504}` are retried up to three times with linear backoff; the scanner uses a `20 s` NAIP timeout per cell.
- **OpenStreetMap veto vectors** [15] queried through Overpass for five families: roads, buildings, water, powerlines, and mines. Archaeological-tagged buildings (`building=ruins`, `ruins=yes`, or `historic` in `{ruins, archaeological_site, fort, monument, memorial, heritage}`) and non-vehicular highway types (footway, path, steps, track, cycleway, etc.) are excluded from veto layers so that archaeological features and trails are not vetoed as modern structures.
- **Preserved public site catalog** `data_v2/preserved_v1_labels/known_sites.json` contains `2,118` records: `2,092` public and `26` restricted. It supplies training positives, building-type hard negatives (`903` building records), and the blind known-match index. Restricted records are used only for withholding logic and are never published.

**Rasterization and catalog composition.** EPT/LAZ DFM rasters are written at `0.5 m` with inverse-distance interpolation and separate ground-return counts; `EPT_MIN_VALID_FRACTION = 0.5` requires at least `0.50` valid DEM, remaining NaNs are nearest-filled, and support is counts per m² (`PDAL_BOUNDS_PAD_M = 8`). The catalog spans source fields `nrhp` (`1,139`), `public` (`696`), `osm` (`257`), and small reviewed/provisional subsets; type counts include `903 building`, `600 unknown_structure`, `165 archaeological_site`, `129 structure`, `54 district`, `49 site`, and `21 pueblo_room_block`, alongside petroglyph and cliff-dwelling classes. Positive training types are restricted to `archaeological_site`, `pueblo_room_block`, `hilltop_fort_or_wall`, `settlement`, `ruins`, `fortification`, `site`, `district`, and `label_cluster`; `building` records feed hard negatives.

### 3.2 Split construction and leakage control

Training and evaluation use site-disjoint splits with fail-closed verification (`assert_site_disjoint` raises if any `site_id` appears in more than one split). The frozen evaluation manifests hold `22` public ruins and `14` negative controls at the two primary scales, and `4` ruins / `6` controls for `sw_real`:

| Manifest | Tile span | Ruins | Neg. controls | Footprint | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `data_v2/sw_test_v2` | `256 px` (`128 m`) | 22 | 14 | `0.360448 km²` test area; `0.229376 km²` neg. area | Frozen primary benchmark |
| `data_v2/sw_test_v3_512` | `512 px` (`256 m`) | 22 | 14 | `1.441792 km²` test area; `0.917504 km²` neg. area | Size-stress check |
| `data_v2/sw_real` | `256 px` (`128 m`) | 4 | 6 | `0.065536 km²` test area; `0.098304 km²` neg. area | Secondary held-out check |

The current curated split `data_v2/sw_real_v7` contains `598` training tile samples (`294` positive, `304` background-offset negatives across `344` base site IDs) and `40` validation samples (`20` positive, `20` negative across `20` site IDs, zero base-site overlap). Minimum great-circle separation from every sample in both frozen test sets (`sw_test_v2`, `sw_test_v3_512`) is **`5,013.3 m`** (reported as `≥ 5,013 m`; the closest pair is `arch_cluster_0095` vs `neg_yavapai_ranch`). The earlier release recipe `sw_real_v5` used `302` tiles (`151` positive + `151` negative), `302` SSL stacks, `20+20` validation tiles, and `5,001.7 m` separation. The region configuration defines `52` AOIs: `22` test, `3` validation, `11` training, and `16` negative-control AOIs.

**Cluster, offset, and leakage constants.** Catalog ingestion clusters preserved polygons at `2,000 m` (`CLUSTER_MERGE_RADIUS_M`), enforces `5,000 m` separation from excluded held-out geometries (`load_known_sites_for_training(..., min_separation_m=5000)`), caps positives at `300` with `20 m` disk radius (`KNOWN_SITE_DISK_RADIUS_M`) and `250 m` deduplication (`KNOWN_SITE_DEDUP_RADIUS_M`), and places background offsets at `800 m` (`BACKGROUND_OFFSET_M`). Localized clusters are capped at `7,500 m²` (`LOCALIZED_CLUSTER_MAX_AREA_M2`); building hard negatives are deduplicated at `250 m` and kept at least `1,000 m` from positives.

### 3.3 Hard-negative mining and augmentation

Hard negatives come from three sources. First, catalog building records (`903` building entries; capped at `40` per ingest, deduplicated at `250 m`, and kept at least `1,000 m` from catalog positives) supply modern-structure negatives. Second, `TopographyMatchedSampler` bins negatives by `(mean_slope_deg, mean_elevation_m, curvature_std)` into quantile bins and matches them to positive landforms, falling back to the nearest occupied Manhattan-distance bin so easy flat-background negatives are not overrepresented. The negative-control suite includes basalt/lava fields and mesa rims (`neg_lava_east`, `neg_mesa_rim`, `neg_canyon_bench`) along with agricultural, mining, modern-earthwork, urban, and forest controls. Third, `HardNegativeBank` stores mined false-positive tiles (rejecting positives) and can draw wide-area masks (`min_wide_area_px = 64`) for additional mining rounds.

### 3.4 Evaluation protocol and anti-blob-cheat metrics

Site-level matching is greedy: a detection matches a reference if box IoU `≥ 0.30` or center distance `≤ max(15 m, r_ref)` (`evaluate_site_detections`); recall, precision, false positives per km², `precision@10/25/50`, and 95% confidence intervals are computed with `500` site-cluster bootstrap resamples. Because a detector can inflate recall by painting giant blobs, the soup evaluation additionally records adversarial diagnostics:

- `neg_tile_med` — median negative-tile score (background floor; lower is better);
- `neg_max_med` and `pos_peak_med` — median tile maxima for negatives and positives;
- `big_gt_4k` — count of decoded boxes larger than `4,000 m²`;
- `peak_dist_le_15m` / `peak_dist_le_30m` — peak localization within `15 m` / `30 m` of the reference;
- `box_hit_le_15m_or_r` / `box_hit_le_30m` — box hits within `15 m` or the reference equivalent radius `r_eq`, and within `30 m`.

Negative-control false positives per km² are computed from surviving candidates on the negative-control tiles (`2/14` tiles at `sw_test_v2` = `8.72 FP/km²`; `16` survivors at `sw_test_v3_512` = `17.44 FP/km²`). Positive-tile `fp_per_km2` in the JSON summaries counts false detections inside ruin tiles (`24.97 km⁻²` for Stage 1B+2 soup on `sw_test_v2`) and is distinct from negative-control rate.

### 3.5 Heritage redaction contract

The scanner partitions accepted candidates into three streams: **novel** (no catalog match within `150 m`), **public known confirmations** (public catalog match within `150 m`), and **restricted matches** (any catalog match whose sensitivity is not `public`). Restricted matches increment an aggregate counter and are dropped before evidence sealing, discovery export, and report rendering. Evidence records carry a `sensitivity` field; public catalog export withholds all records with `sensitivity != "public"` and rounds coordinates via `round_coords_for_public` (`export_public_catalog` passes `decimals=2`; the helper's standalone default is `3`). The Arizona scan encountered exactly **`2`** restricted-index matches, both in the Agua Fria corridor; they are reported here only as that aggregate count.

---

## 4. System Architecture (Earthmark v2)

```mermaid
flowchart LR
    S0["Stage 0: Sources and Terrain"] --> S1["Stage 1: SSL and Dual-Stream Proposer"]
    S1 --> S2["Stage 2: Physics and GIS Veto Stack"]
    S2 --> S3["Stage 3: Six-Panel Plates and Local VLM Critic"]
    S3 --> S4["Stage 4: Sealed Evidence Ledger and Explorer"]
```

### 4.1 Stage 0: Fixed-metric terrain encoding and cross-sections

For a filled DEM `z` (metres), the eight bands occupy `[0, 1]` with fixed metric constants (`FixedMetricConfig`) and no per-tile rescaling. With Gaussian low-pass `G_σ` (`σ = scale/2`, truncation at `±scale`), the signed local-relief bands are

$$b_k = 0.5 + 0.5\,\mathrm{clip}\!\left(\frac{z - G_{\sigma_k}(z)}{c_k},-1,1\right),\qquad (s_k,c_k)\in\{(2,1.5),(6,3.0),(15,6.0)\}\ \mathrm{m},$$

so zero relief encodes as `0.5` (indices `0,1,2`: `lrm_2m`, `lrm_6m`, `lrm_15m`). Openness uses eight compass horizons sampled on eight log-spaced radial steps out to `15 m`: positive openness is `90° − mean(horizon)` on the surface, negative openness is the same on the inverted surface, and sky-view factor is `mean(cos²(max(horizon,0)))`. Bands `3,4` map openness from `[45°,115°]` to `[0,1]`; band `5` is SVF; band `6` is Horn slope divided by `45°`; band `7` is `log1p(points/m²)/log1p(25)` clipped to `[0,1]` (full support `1.0` when support is omitted). Invalid cells are zeroed in every band.

Cross-sections (`measure_candidate_sections`) sample `n_spokes = 8` diameters (`n_samples = 65`) from `−1.5R` to `+1.5R`, linearly detrending each profile against outer baseline bands `1.25R–1.5R`. For each side, the rim search window is `0.7R–1.3R`; a crossing counts as closed when its peak exceeds `0.15 m`. Reported statistics are `max_delta_z_m` (maximum absolute detrended deviation), `mean_rim_relief_m`, `interior_delta_z_m`, `closure_ratio` (fraction of the `16` crossings closed), and `mean_slope_deg` computed from raw profiles so regional tilt and cliffs survive for vetoes.

### 4.2 Stage 1: DINO-CV self-supervision and DualStreamProposer

**Cross-view SSL.** `TerrainEncoder` adapts the first `Conv2d` stem of `convnext_small` from 3 to 8 input channels by mean-repeating RGB weights scaled by `√(3/8)`, and keeps all backbone parameters trainable. Two views are generated from one tile: view A zeroes `(lrm_15m, neg_openness, slope_deg)`; view B zeroes `(lrm_2m, pos_openness, svf)`; `lrm_6m` and `support_log` remain shared. Each view applies independent random flips and amplitude-scaled Gaussian noise (`NOISE_STD = 0.02` times per-channel RMS). `DinoCVModel` uses `embedding_dim = 256`, `hidden_dim = 512`, `teacher_momentum = 0.996`, `teacher_temp = 0.04`, `student_temp = 0.1`, `center_momentum = 0.9`, and symmetric loss

$$\mathcal{L}_{\mathrm{DINO}} = \tfrac{1}{2}\left[-\sum_d p_t^{(B)}(d)\log p_s^{(A)}(d) - \sum_d p_t^{(A)}(d)\log p_s^{(B)}(d)\right],\quad p_t = \mathrm{softmax}\!\left(\frac{z_t - c}{\tau_t}\right),$$

with teacher parameters EMA-updated from the student. In `sw_v2_run8`, SSL used `302` stacks, `15` epochs, batch `8`, lr `5e-5`, and reduced loss from `5.445` to `4.864` (held-out overlap empty).

**Dual-stream gated residual fusion.** The proposer encodes terrain with `convnext_small` and optional 4-channel aerial with `resnet18` (both through `TerrainEncoder`). Each encoder stage is projected to `hidden_dim = 128` by a `1×1` convolution. Terrain primary features `T_l` and aligned aerial features `Â_l` are fused by a spatially varying tanh gate:

$$g_l = \mathrm{MLP}_l([T_l; \hat{A}_l]),\qquad F_l = T_l + \lambda\,\tanh(g_l)\odot \hat{A}_l,\qquad \lambda = 0.35,$$

where `MLP_l` is `Conv2d(256→128, k=3, p=1) → GELU → Conv2d(128→128, k=1)` and bilinear interpolation aligns aerial stages. During training the entire aerial stream is zeroed per sample with probability `AERIAL_DROPOUT = 0.65`, so the model cannot require NAIP. A top-down FPN (`_top_down`) upsamples and smooths with `3×3` convolutions; `fg_head` predicts foreground logits and `class_head` predicts five classes: `background, enclosure, compound, mound, linear_earthwork`.

**Loss.** With soft foreground probabilities `p = σ(fg_logits)`, target `y`, and `N` pixels,

$$\mathrm{BCE}_\gamma = \frac{1}{N}\sum (1-p_t)^\gamma\,\mathrm{BCE}_{\mathrm{w}}(\text{logit}, y),\quad p_t = p\,y + (1-p)(1-y),\quad \mathrm{pos\_weight} = 3.5,$$

$$\mathcal{L}_{\mathrm{Tversky}} = 1 - \frac{\sum p y + 1}{\sum p y + \alpha\sum p(1-y) + \beta\sum(1-p)y + 1},\qquad \alpha=0.45,\ \beta=0.55,$$

$$\mathcal{L} = \mathrm{BCE}_\gamma + 1.0\,\mathcal{L}_{\mathrm{Tversky}} + 1.0\,\mathcal{L}_{\mathrm{CE}} + w_{\mathrm{peak}}\mathcal{L}_{\mathrm{peak}},\qquad w_{\mathrm{peak}} = 0.45,\ \gamma = 0.0.$$

The negative-peak term takes `max_pool2d(y, 25, stride=1, padding=12)`, keeps background pixels where the dilated target `< 0.5`, selects the top `64` foreground logits per tile, and applies BCE against zero. It runs on every tile by default (`neg_tiles_only=False`), suppressing localized false blobs on both positive and negative tiles while the `25×25` buffer leaves nearby ruin walls unpenalized. Run12 overrode `pos_weight = 5.0`, `neg_peak_weight = 0.35`, and `Tversky α/β = 0.40/0.60`. Run8 trained `298` train / `40` validation tiles, `35` epochs, `2` hard-negative rounds, `8` mined hard negatives, `48` planted augmentations, `2,450` steps, `best_val_loss = 1.0950`, and calibrated threshold `0.115`.

**Training recipes.** The three proposer runs differ in initialization, data volume, and loss overrides; values are read from each run's `history.json`.

| Run | Init | Epochs | Train/Val | Best val loss | Steps | Planted aug. | Mined hard neg. | Final lr | Eval τ |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sw_v2_run8` | SSL encoder (`convnext_small`) | 35 | 298/40 | 1.0950 | 2,450 | 48 | 8 | `1e-5` | 0.115 |
| `sw_v2_run11` | `run10` proposer | 25 | 544/40 | 1.1344 | 3,100 | 64 | 0 | `7.5e-6` | 0.085 (`w=0.75`) |
| `sw_v2_run12` | `run11` proposer | 20 | 542/40 | 1.1074 | 2,520 | 64 | 4 | `5e-6` | 0.125 |

**Decoding and TTA.** `decode_enclosures` thresholds the foreground map at `τ`, labels 8-connected components, and enforces area bounds `[30, 20,000] m²`. Components larger than `refine_blob_area_m2 = 1,200 m²` are re-labelled at `max(τ, 0.60·p_max)`; a sub-component larger than `2,500 m²` with peak `> 1.4τ` triggers a second pass at `max(τ, 0.72·p_sub)` (tight-peak decoding). A box scores `0.5·mean(p) + 0.5·p90(p)`, gets equivalent radius `r_eq = √(area/π)`, and takes its majority class. Four-view D4 TTA averages maps after returning each view to tile orientation: evaluation rotates by `0°/90°/180°/270°`; the scanner averages identity, horizontal mirror, vertical mirror, and 180° rotation. When aerial is present and `w > 0`, the final foreground map is `max(p_dual, w·p_terrain)`. The locked soup uses `w = 0` and `τ = 0.10`; run11+`w15` used `w = 0.75, τ = 0.085`; run12 used `τ = 0.125`.

**Model soup.** Linear weight averaging requires no training and no extra inference cost:

$$\theta_{\mathrm{soup}}(\alpha) = \alpha\,\theta_{\mathrm{run11}} + (1-\alpha)\,\theta_{\mathrm{run12}},\qquad \alpha \in \{0.8, 0.7, 0.6, 0.5\}.$$

The released `proposer_soup_a80.pt` uses `α = 0.8` (`0.8·run11 + 0.2·run12`) and was selected on VAL (`qualifies = true` only for `a80`).

### 4.3 Stage 2: Zero-ML deterministic metric and GIS veto stack

`VetoStack` is deterministic and emits a `VetoDecision(passed, reasons, metrics)`. Default thresholds (`VetoThresholds`) are:

| Check | Threshold / rule | Rejection reason |
| --- | --- | --- |
| Mean ground support | `support_pts_m2 ≥ 2.0` | `insufficient_ground_support` |
| Window & unpadded box support void | fraction of cells `≥ 0.25 pts/m²` must be `≥ 0.75` | `partial_ground_support_void` |
| D8 thalweg | max flow accumulation `> max(1500, 1.5π r_px²)` | `thalweg_flow_accumulation` |
| Tile seam | max row/col median step minus background `> 0.75 m` | `tile_seam` |
| Periodic striping | axial FFT peak / off-axis mean `> 12.0` | `periodic_striping` |
| Vector buffers | roads `12 m`, buildings `10 m`, water `8 m`, powerlines `15 m`, mines `25 m` | `<layer>_buffer` |
| Relief | `max_delta_z_m < 0.15 m` | `insufficient_relief` |
| Cliff | `mean_slope_deg > 38.0°` | `cliff_slope` |
| Enclosure closure | `closure_ratio < 0.25` when `require_closure` | `low_enclosure_closure` |

The **unpadded box-support void veto** slices the raw support raster to decoded box bounds using `floor(y_min)…ceil(y_max)` and `floor(x_min)…ceil(x_max)` with no padding; coverage must reach `0.75` at `0.25 pts/m²` per cell. This catches partial ground-return voids inside a candidate that padding or interpolation would dilute, and coverage is checked on both the local window and this unpadded footprint.

`detect_seam_and_striping` computes the seam metric as the largest row/column median absolute step minus the median background step, and the striping ratio by fitting and removing a least-squares plane, applying a 2D Hann window, and comparing the peak high-frequency axial FFT magnitude (excluding axial frequencies below `max(4, dim // 6)`) with the mean off-axis magnitude (`freq_x > 0` and `freq_y > 0`), so sloped terrain and circular stone rings are not mistaken for stripes. The D8 flow limit allows closed ring-shaped basins by setting the thalweg threshold to at least `1.5` times the candidate disk area. Vector tests use `STRtree` intersection against buffered points.

**Coarse-to-fine scanner settings.** `ScanConfig` defaults are `tile_size = 512`, `stride_px = 448`, `resolution_m = 0.5`, `coarse_threshold = 0.25`, `fine_threshold = 0.25`, `critic_min_prob = 0.65`, `max_critic_plates = 100`, `terrain_floor_weight = 0.75`, `min_support_pts_m2 = 1.0` (coarse median-support prefilter), `max_missing_fraction = 0.5`, `known_match_radius_m = 150`, and `seed = 42`. Recorded corridor runs used coarse/fine thresholds `0.085–0.20`, `max_critic_plates` `40–150`, and `terrain_floor_weight = 0.0` except Tonto Pilot (`0.75`). Coarse stage runs terrain-only inference without TTA, persists hit arrays, and records `no_data` when missing fraction exceeds `0.5` or median support falls below `1.0 pts/m²`; fine stage runs dual-stream TTA, the pre-vector veto, vector vetoes, plates, critic, and ledger sealing.

**Overpass corridor prefetch and circuit breaker.** For corridor scans whose bbox spans `≤ 0.5°` on each axis, `_load_corridor_vectors` performs one corridor-level Overpass query (`25 s` timeout), caches the five GeoJSON layers in `_corridor_vectors/` with a `_complete.json` marker, and reuses them for every fine cell. Four mirrors are attempted in order; two consecutive failures place a mirror in a `300 s` cooldown, reset on success. This removes per-cell `504/502` Overpass stall loops; if prefetch fails, the scanner falls back to per-cell fetching. Before vector fetch, a DEM + support pre-veto identifies surviving boxes and skips vector work when none survive. Implementation note: `require_closure` is set from `box.class_name in ENCLOSURE_CLASS_NAMES`, where the code constant holds planted names `{"stone_ring", "rectangular_compound"}`; learned proposer labels are `enclosure`/`compound`, so the closure threshold is computed and logged but hard-closure is inactive for learned boxes in this release.

### 4.4 Stage 3: Six-panel plates and local VLM critic

**Diagnostic plates.** `render_six_panel_plate` produces a dark-theme `768×512` PNG (`9.6×6.4 in` at `80 dpi`) arranged 2×3: Fixed-Metric LRM 6 m, Chiba Red Relief, Multi-Azimuth Hillshade, NAIP RGB (or an `Unavailable` card), Ground-Return Support Density, and Detrended Radial Cross-Section. Hillshade blends eight azimuths (`0°–315°` in `45°` steps) at `45°` altitude; Chiba red relief uses `diff_clip_deg = 18°` and `slope_max_deg = 45°`; the cross-section panel plots the `8` detrended spokes.

**Critic protocol.** The critic is a local 4-bit `Qwen2.5-VL-3B-Instruct-4bit` model with a language-only LoRA adapter (vision frozen) served through MLX. Verdicts must score all five hypotheses in `[0,1]` — `archaeological_earthwork`, `natural_geology`, `modern_ranching_or_mining`, `hydrology_or_drainage`, `lidar_artifact` — and return `winning_hypothesis`, `calibrated_arch_prob`, `1–3` `evidence_observations` (`≤ 220` printable ASCII chars each), and a `falsifying_check` (`≤ 260` chars), with `additionalProperties = false`. When `llguidance` is available, `build_json_schema_logits_processor` enforces this schema during decoding; failures retry unconstrained and are re-parsed. A consistent verdict requires the winning hypothesis to carry the maximum score and `calibrated_arch_prob ≥ 0.5` exactly when `archaeological_earthwork` wins. Verdicts are cached under SHA-256 over plate bytes, backend, active model, adapter path, and candidate context; a consistency failure retries at temperature `0.2`, and all-zero hypothesis scores are rejected.

**Score-free context.** The scan critic receives measured context only: `max_delta_z_m`, `mean_rim_relief_m`, `interior_delta_z_m`, `closure_ratio`, `mean_slope_deg`, `support_pts_m2`, `lrm_max_residual_m`, `mean_elevation_m`, and `curvature_std`. Commit `bd1fa54` removed proposer `class_name` and `score` from this context so the VLM cannot anchor on detector confidence. All SFT manifests contain no `score=` leak, and scan tests assert its absence.

**LoRA SFT.** `MlxVlmLoraConfig` defaults to LoRA rank `8`, alpha `16.0`, dropout `0.0`, learning rate `1e-4`, quantization `4` bits, batch `1`, `train_vision = false`, `max_memory_gb = 20.0`, `grad_clip = 1.0`, gradient checkpointing, cache-clear threshold `2 GB`, `train_on_completions = true` (completion-only loss), gradient accumulation `4`, and cosine decay. The native `earthmark.critic.lora_runner` wraps `mlx-vlm 0.7.6` trainers over local `train.jsonl` / `validation.jsonl` without the `datasets` dependency; it sets `mx.set_memory_limit(max_memory_gb · 2³⁰)` and out-of-core cache clearing. The run8 critic used `240` balanced SFT plates (`120` positive / `120` negative; `204` train / `36` validation in the LoRA run), two watchdog-safe `48`-iteration segments via `--resume-adapter-file`, and achieved validation loss `0.0713`, token accuracy `97.48%`, and peak memory `6.11 GB`. The code's inference module also accepts other MLX-VLM models (its default constant is the 7B variant); every reported evaluation and statewide run used the recorded 3B adapter. The `20.0 GB` MLX limit keeps critic inference/SFT inside a `≤ 24 GB` unified-memory envelope.

### 4.5 Stage 4: Sealed evidence ledger, scanner, and Discovery Explorer

`EvidenceRecord` is an immutable model containing `candidate_id`, `site_hint`, latitude/longitude, `radius_m`, `proposer_score`, `class_name`, `input_hashes` (`dem`, `terrain`, `support`, optional `aerial`), `veto_passed`, `veto_reasons`, `cross_section_summary`, `critic_verdict`, `human_review_status`, `sensitivity`, `recorded_at`, and `record_seal`. The seal is

$$\mathrm{seal} = \mathrm{SHA256}\!\left(\mathrm{canonical\_json}\!\left(\mathrm{record}\setminus\{\mathrm{record\_seal}\}\right)\right),$$

using sorted keys, compact separators, and UTF-8; `EvidenceLedger.append` writes one JSONL line, flushes, and `fsync`s; `read_all(verify=True)` fails closed on malformed lines or seal mismatches. `export_public_catalog` writes schema `earthmark.public_catalog.v1`, withholds every record whose sensitivity is not `public`, and rounds published coordinates via `round_coords_for_public`.

The statewide scanner (`earthmark.pipeline.scan`) plans metric grid cells (`tile_size = 512 px`, `stride_px = 448 px`, resolution `0.5 m`, so each cell is `256 m` with `32 m` overlap) that intersect matching EPT datasets, and persists per-cell state in `scan_state.jsonl` with statuses `empty`, `no_data`, `coarse_hit`, and `error`. Coarse stage runs terrain-only without TTA; fine stage runs the full dual-stream proposer with TTA/terrain floor, applies vetoes, renders plates, invokes the critic, partitions known sites (redacting restricted matches), and seals evidence. Outputs include `discoveries.json` (schema `earthmark.arizona_scan.v1`), `discoveries.geojson`, `report.html`, and the combined Explorer payload `discoveries_combined.json` (schema `earthmark.discovery_explorer.v1`). `earthmark build-report` renders the static Discovery Explorer.

---

## 5. Experimental Evaluation & Ablations

### 5.1 Main benchmark progression

The table reports values read directly from `runs_v2/sw_v2_run8/eval_report.json`, the `runs_v2/sw_v2_run11/` and `runs_v2/sw_v2_run12/` evaluation summaries, and `runs_v2/sw_v2_soup_11_12/` summaries. `Neg. FP/km²` is the negative-control rate (`surviving negative-control candidates / negative-control area`); CI is 95% site-cluster bootstrap. `P@10` is detection-level unless marked “tile” (soup tile-level precision@10).

| System / protocol | Test set | Recall (95% CI) | Precision (95% CI) | AUROC | P@10 | Neg. FP/km² |
| --- | --- | --- | --- | ---: | ---: | ---: |
| v1 pilot (1 m; tag `v1`, `e23081c`) | `sw_test_v2` | `0.0185` | `0.0012` | — | — | — |
| **v2.0.0** (`run8`, E2E, 3B critic; `τ=0.115`) | `sw_test_v2` | `0.455` `[0.273, 0.636]` (10/22) | `0.588` `[0.416, 0.833]` (10/17) | 0.799 | 0.700 | 8.72 (`12/14` rejected) |
| `run11` + `w15` (Stage 1B+2; `τ=0.085`, `w=0.75`) | `sw_test_v2` | `0.591` `[0.385, 0.818]` (13/22) | `0.542` `[0.375, 0.755]` (13/24) | — | 0.800 | 8.72 |
| `run11` + `w15` + run8 critic (E2E) | `sw_test_v2` | `0.591` (13/22) | `0.565` (13/23) | — | — | 8.72 (1 critic failure) |
| `run12` (Stage 1B+2; `τ=0.125`, `γ=0`) | `sw_test_v2` | `0.636` `[0.455, 0.842]` (14/22) | `0.778` `[0.579, 0.944]` (14/18) | — | 0.900 | 21.80 |
| **`soup_a80`** (Stage 1B+2; `τ=0.10`, `w=0`) | `sw_test_v2` | `0.636` `[0.455, 0.864]` (14/22) | `0.609` `[0.458, 0.763]` (14/23) | **0.9091** | 0.800 (tile 1.000) | 8.72 |
| **`soup_a80`** + run8 critic (E2E) | `sw_test_v2` | `0.636` (14/22) | `0.636` (14/22) | 0.9091 | — | 8.72 (`25/25` valid verdicts) |
| `run11` + `w15` (Stage 1B+2) | `sw_test_v3_512` | `0.455` (10/22) | `0.125` (10/80) | — | 0.500 | 15.26 |
| `run12` (Stage 1B+2) | `sw_test_v3_512` | `0.409` `[0.182, 0.615]` (9/22) | `0.173` `[0.083, 0.276]` (9/52) | — | 0.400 | 22.89 |
| **`soup_a80`** (Stage 1B+2) | `sw_test_v3_512` | `0.455` `[0.273, 0.682]` (10/22) | `0.132` `[0.069, 0.221]` (10/76) | **0.8929** | 0.500 (tile 0.900) | 17.44 |
| v2.0.0 (`run8`, E2E) | `sw_real` (4 ruins, 6 neg.) | `0.500` (2/4) | `1.000` (2/2) | — | 1.000 | 20.35 (`4/4` verdicts) |
| planted-bench 512 (`run8`, `τ=0.115`) | 6 tiles, 24 pos + 18 decoys | 0.208 overall; 0.625 at `≥5 pts/m²` (5/8) | — | — | — | decoys `0/18` (0.0%) |
| planted-bench 512 (`run11`, `τ=0.085`) | 6 tiles, 24 pos + 18 decoys | 0.500 overall; 1.000 at `≥5 pts/m²` (8/8) | — | — | — | decoys `0/18` (0.0%) |

Additional verified diagnostics: v2.0.0 VAL dual/terrain AUROC `0.785`/`0.782`; `sw_test_v2` dual/terrain AUROC `0.799`/`0.789` with median separation ratio `8.7×`; shift-equivariance correlation `0.748–0.944` across six public ruins. `soup_a80` E2E removes one false positive among the `23` Stage 1B+2 detections (precision `14/23 → 14/22`), while negative-control rate is unchanged. On the secondary `sw_real` set, recall CI is `[0.0, 1.0]` with `n=4`. Planted-bench class recalls for `run8` were `2/6` stone ring, `2/6` rectangular compound, `1/6` mound, `0/6` linear canal; `run11` recovered `3/6` of each class with zero decoys triggered.

**Reading the progression.** Relative to v1, v2.0.0 is `24.6×` higher in recall and `490×` higher in precision on the frozen `sw_test_v2` protocol; the soup then lifts Stage 1B+2 recall from `0.455` to `0.636` and reported AUROC from `0.799` to `0.9091`. Precision remains limited by false positives on ruin tiles (`9` false detections among `23` Stage 1B+2 detections), and the soup's E2E critic removes only one of them (`9 → 8` false positives). Confidence intervals are wide because `n = 22`; changes of one or two sites move recall by `4.5–9.1` points.

### 5.2 Zero-training linear Model Soup Pareto frontier

The soup evaluation (`soup_eval_summary.json`) scans the interpolation weight and selects a floor weight (`0.0` or `0.75`) and threshold on VAL. `neg. med.` is `neg_tile_med`; `big>4k` is `big_gt_4k` (decoded boxes `>4,000 m²`). Only `a80` qualified under the selection rule.

| α | Floor | τ | VAL AUROC | VAL P@10 | VAL neg. med. | v2 AUROC | v2 P@10 | v2 neg. med. | v2 big>4k | v3 AUROC | v3 P@10 | v3 neg. med. | v3 big>4k |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.8** | 0.0 | 0.100 | 0.7675 | 0.80 | 0.0221 | **0.9091** | 1.00 | 0.0345 | 2 | **0.8929** | 0.90 | 0.0620 | 9 |
| 0.7 | 0.0 | 0.110 | 0.7650 | 0.80 | 0.0202 | 0.9026 | 1.00 | 0.0338 | 2 | 0.8766 | 0.90 | 0.0579 | 7 |
| 0.6 | 0.75 | 0.130 | 0.7650 | 0.80 | 0.0193 | 0.8961 | 1.00 | 0.0349 | 1 | 0.8701 | 0.80 | 0.0652 | 5 |
| 0.5 | 0.0 | 0.165 | 0.7750 | 0.80 | 0.0127 | 0.8799 | 0.90 | 0.0254 | 0 | 0.8539 | 0.80 | 0.0498 | 1 |

The frontier shows clear trade-offs: lower α (`0.5`) yields the lowest VAL negative-tile median (`0.0127`), fewest giant boxes (`0` on v2; `1` on v3), and the highest VAL AUROC (`0.775`), but loses true positives (`14` TP at `τ=0.165` vs `16` for `a80` at `τ=0.10`) and drops v2 AUROC to `0.8799`. `a80` preserves the strongest test AUROC and tile-level P@10 on both test sets while keeping the same negative-control rate as v2.0.0.

**Selected `a80` anti-blob and localization diagnostics** (from `soup_eval_summary.json`, `floor_0.0`):

| Split | Dual AUROC | Terrain AUROC | Pos. peak med. | Neg. max med. | Neg. tile med. | Boxes | Big>4k | Peak ≤15 m | Peak ≤30 m | Box ≤15 m or r_eq | Box ≤30 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sw_test_v2` | 0.9091 | 0.8442 | 0.1806 | 0.0870 | 0.0345 | 34 | 2 | 7 | 13 | 16 | 18 |
| `sw_test_v3_512` | 0.8929 | 0.8474 | 0.2179 | 0.1193 | 0.0620 | 130 | 9 | 2 | 5 | 9 | 11 |

### 5.3 Critical failure-mode and engineering ablations

**(a) `focal_gamma = 1.5 → 0.0` background-floor fix.** Focal BCE attenuates easy background gradients by `(1 − p_t)^1.5`, allowing a non-zero background floor away from ruins. Commit `2988740` restored `focal_gamma = 0.0` as the default (focal remains opt-in), so background gradients retain full weight under the weighted-BCE term. The run12 proposer audit records a validation negative-tile median of `0.0002` at the selected `τ = 0.125` (`val_auroc = 0.6775`, `P@10 = 0.6`, `tp/fp = 14/6`), consistent with the crisp-background correction. (Run12 also overrode loss weights to `pos_weight = 5.0`, `neg_peak_weight = 0.35`, Tversky `0.40/0.60`.)

**(b) Score-free critic context.** Removing `score` and `class_name` from the scan critic context (commit `bd1fa54`) flipped a live test hit from `0.18` to `0.86` archaeological probability. All SFT contexts are score-free (zero `score=` tokens across the `240`, `290`, and `310` plates of runs 8, 11-v2, and 12), and scan tests assert `score=` is absent. This prevents the VLM from rubber-stamping high proposer scores and also removes class-name leakage.

**(c) Unpadded `box_support` void veto.** Commit `bd1fa54` added the unpadded decoded-box support slice described in §4.3; a candidate whose tight footprint has `<75%` support coverage at `0.25 pts/m²` is rejected (`partial_ground_support_void`) even if its padded window looks dense. The pre-vector veto pass then skips Overpass work for cells with no surviving boxes, reducing scan overhead.

**(d) Overpass corridor prefetch and mirror breaker.** Commit `5728c5a` replaced per-cell Overpass fetching with one corridor-level prefetch (`≤0.5°` span; `25 s` timeout; cached `_corridor_vectors` with `_complete.json` marker) plus a four-mirror circuit breaker (`2` consecutive failures → `300 s` cooldown). This eliminated per-cell `504/502` stall loops; remaining scan `error` statuses (`77` tiles across the 9 corridors) are recorded as scan-state errors, and the run recorded `2` critic failures (`Tonto Pilot` and `Verde Valley`).

**(e) Stage 3 critic behavior (Eval C).** Eval C uses `36` held-out plates (`22` positives + `14` negatives, zero `score=` leak). The run8 critic achieved `auroc_prob = 0.8584` and `auroc_arch_score = 0.9003`, with `35/36` valid JSON verdicts, `0/35` inconsistent verdicts, `mean_pos = 0.7986`, `mean_neg = 0.5515`, and `4` unique probability values. A synthetic-heavy critic (`run11` first adapter) collapsed to `auroc_prob = 0.5146`, `auroc_arch_score = 0.5714`, `mean_pos = 0.9291` vs `mean_neg = 0.8800`, with only `3` unique probabilities; subsequent retraining (run11-v2: `0.6964/0.7289`, `13` unique; run12: `0.6769/0.6851`, `6` unique) improved but did not recover run8 calibration.

| Critic adapter | Plates | Valid / inconsistent | AUROC prob | AUROC arch score | Mean pos. | Mean neg. | Unique probs |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| run8 `vlm_lora_3b` (Eval C) | 36 | 35/36; 0 inconsistent | **0.8584** | **0.9003** | 0.7986 | 0.5515 | 4 |
| run11 `vlm_lora_3b` (synthetic-heavy) | 36 | 36/36; 0 inconsistent | 0.5146 | 0.5714 | 0.9291 | 0.8800 | 3 |
| run11 `vlm_lora_3b_v2` | 36 | 36/36; 0 inconsistent | 0.6964 | 0.7289 | 0.7908 | 0.5593 | 13 |
| run12 `vlm_lora_3b` | 36 | 36/36; 0 inconsistent | 0.6769 | 0.6851 | 0.8408 | 0.8148 | 6 |

**(f) Planted-feature calibration gate.** Planted tiles (`size=512`, `seed=42`, `6` tiles, `24` positives and `18` decoys across density strata `0.5–1`, `1–5`, `≥5 pts/m²`) test the proposer without real-site leakage. Both run8 and run11 trigger **`0/18` decoys**. Recall rises from `5/24` overall (`5/8 = 0.625` at `≥5 pts/m²`) in run8 to `12/24` overall (`8/8 = 1.000` at `≥5 pts/m²`) in run11; `linear_canal` is conservatively suppressed in run8 (`0/6`) and recovered to `3/6` in run11. Planted tiles do not replace the site-disjoint gate, but they catch background and decoy regressions cheaply.

---

## 6. Blind Statewide Arizona Deployment (`109.73 km²`, 9 Priority Corridors)

The locked `proposer_soup_a80` ensemble, run8 3B critic, deterministic metric/GIS veto stack, and sealed evidence ledger scanned nine public priority corridors with `0.5 m` 3D EPT LiDAR, NAIP, and Overpass vectors. Cells are `512 px` at `448 px` stride (`224 m` step), giving per-cell footprint `0.050176 km²`; `2,187` cells therefore cover **`109.734912 km²`** (`109.73 km²`). Recorded corridor thresholds ranged from `0.085` to `0.20`, critic min probability `0.65`, and known-match radius `150 m`.

### 6.1 Nine-corridor quantitative results

Per-corridor counts are pre-deduplication; statewide deduplicated totals are from `az_statewide_explorer/discoveries_combined.json`. `High-conf` means `critic_arch_prob ≥ 0.80`. `Error tiles` are scan-state entries with `status = "error"` (EPT/ingest failures); `Critic fail` counts critic plate/JSON failures.

| Corridor | Tiles | Area (km²) | Coarse hits | Veto passed | Critic judged | Critic rejected | Critic fail | Error tiles | Novel* | Known* | High-conf* | Restricted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agua Fria | 806 | 40.44 | 331 | 158 | 158 | 16 | 0 | 3 | 131 | 9 | 17 | 2 |
| Casa Grande | 150 | 7.53 | 10 | 6 | 6 | 0 | 0 | 0 | 6 | 0 | 3 | 0 |
| Homolovi | 200 | 10.04 | 113 | 153 | 153 | 9 | 0 | 1 | 137 | 7 | 23 | 0 |
| Montezuma Castle | 150 | 7.53 | 27 | 15 | 15 | 1 | 0 | 16 | 14 | 0 | 1 | 0 |
| Pueblo La Plata | 81 | 4.06 | 35 | 17 | 17 | 2 | 0 | 1 | 11 | 4 | 1 | 0 |
| Tonto Pilot | 150 | 7.53 | 98 | 197 | 196 | 196 | 1 | 37 | 0 | 0 | 0 | 0 |
| Verde Valley | 250 | 12.54 | 88 | 173 | 172 | 8 | 1 | 14 | 164 | 0 | 34 | 0 |
| Walnut Canyon | 150 | 7.53 | 1 | 1 | 1 | 0 | 0 | 5 | 1 | 0 | 1 | 0 |
| Wupatki | 250 | 12.54 | 99 | 27 | 27 | 4 | 0 | 0 | 23 | 0 | 1 | 0 |
| **Pre-dedupe total** | **2,187** | **109.73** | **802** | **747** | **745** | **236** | **2** | **77** | **487** | **20** | **81** | **2** |
| **Statewide dedup.** | **2,187** | **109.73** | — | — | — | — | — | **77** | **441** | **14** | **75** | **2** |

The funnel is `802` coarse hits → `747` veto-passed → `745` critic-judged (`2` failures, `236` rejected) → `509` accepted (`487` novel + `20` public known + `2` restricted redacted). Cross-corridor deduplication reduces this to `441` novel + `14` public known confirmations; high-confidence deduplicated candidates are `75` (`70` novel + `5` known). `Tonto Pilot` yielded `196` critic rejections and `0` surviving candidates, testing the precision of the locked stack. Per-row areas are rounded from `cells × 0.050176 km²` (`224 m` stride squared); the exact total footprint is `109.734912 km²`. `Error tiles` concentrate in Tonto Pilot (`37`) and Montezuma Castle (`16`); Agua Fria accounts for both restricted matches and `9/20` pre-deduplicated known confirmations; Verde Valley contributes `164` novel candidates (`34` high-confidence); Casa Grande recorded only `10` coarse hits in `150` tiles.

### 6.2 Blind public known-site confirmations

These candidates were discovered blind and matched after the fact to public labels within `150 m`. They are calibration evidence, not novel claims.

![r016896_c001776__c000](docs/findings/plates/r016896_c001776__c000.png)

*Figure 1. `r016896_c001776__c000` (Agua Fria): public known-site confirmation, proposer `0.930`, critic `0.86`, combined `0.800`; `max |Δz| = 2.887 m`, closure `1.00`, support `73.4 pts/m²`. Highest combined known-site score.*

![r016892_c001794__c000](docs/findings/plates/r016892_c001794__c000.png)

*Figure 2. `r016892_c001794__c000` (Agua Fria): public known-site confirmation, proposer `0.920`, critic `0.86`, combined `0.791`; `max |Δz| = 1.745 m`, closure `1.00`, support `82.6 pts/m²`.*

![r016922_c001807__c000](docs/findings/plates/r016922_c001807__c000.png)

*Figure 3. `r016922_c001807__c000` (Pueblo La Plata corridor): blind confirmation of public **Pueblo La Plata**, proposer `0.916`, critic `0.86`, combined `0.788`; `max |Δz| = 4.268 m`, closure `1.00`, support `76.9 pts/m²`.*

### 6.3 Top unmatched multi-room pueblos

These are remote-sensing hypotheses, not confirmed sites. Each plate was reviewed in `FINDINGS.md` as a morphological assessment.

![r016896_c001791__c000](docs/findings/plates/r016896_c001791__c000.png)

*Figure 4. `r016896_c001791__c000` (Agua Fria): candidate ~25 m × 40 m multi-room rectilinear stone pueblo, invisible in NAIP RGB; proposer `0.915`, critic `0.71`, combined `0.650`; `max |Δz| = 2.477 m`, mean rim relief `1.456 m`, closure `1.00`, support `64.2 pts/m²`.*

![r016897_c001792__c000](docs/findings/plates/r016897_c001792__c000.png)

*Figure 5. `r016897_c001792__c000` (Agua Fria): candidate ~20 m × 20 m multi-room masonry pueblo with outlier mounds, invisible in NAIP RGB; proposer `0.910`, critic `0.86`, combined `0.782`; `max |Δz| = 1.414 m`, closure `1.00`, support `95.2 pts/m²`.*

![r017075_c001886__c000](docs/findings/plates/r017075_c001886__c000.png)

*Figure 6. `r017075_c001886__c000` (Montezuma Castle corridor): candidate terraced hilltop complex, LiDAR-only with `NAIP RGB Unavailable`; proposer `0.870`, critic `0.71`, combined `0.617`; `max |Δz| = 6.903 m`, mean rim relief `2.881 m`, closure `1.00`, support `83.5 pts/m²`.*

### 6.4 Audited modern / natural false positives

Three candidates passed automated gates but were audited as modern or agricultural features and are excluded from archaeological claims. They remain in the raw discovery records and are documented as failure modes.

![r017103_c001860__c000](docs/findings/plates/r017103_c001860__c000.png)

*Figure 7. `r017103_c001860__c000` (Verde Valley): untagged modern gravel/aggregate quarry spoil pile; proposer `0.795`, critic `0.71`, combined `0.565`; `max |Δz| = 5.139 m`, closure `1.00`, support `72.1 pts/m²`. Audited modern false positive.*

![r017303_c002350__c000](docs/findings/plates/r017303_c002350__c000.png)

*Figure 8. `r017303_c002350__c000` (Homolovi/Winslow): modern BNSF railroad yard tracks; proposer `0.717`, critic `0.71`, combined `0.509`; `max |Δz| = 1.063 m`, closure `0.88`, support `16.0 pts/m²`. Audited modern false positive.*

![r016268_c002004__c000](docs/findings/plates/r016268_c002004__c000.png)

*Figure 9. `r016268_c002004__c000` (Casa Grande): irrigated agricultural rows / stacked farm material along a field boundary; proposer `0.814`, critic `0.87`, combined `0.708`; `max |Δz| = 0.747 m`, closure `0.81`, support `70.1 pts/m²`. Audited modern agricultural false positive.*

### 6.5 Local Apple M2 Max footprint

All stages run locally on an Apple Silicon M2 Max laptop with `64 GB` unified RAM (`device = mps` / MLX). Measured footprints:

- **Stage 1 proposer checkpoints:** `proposer_soup_a80.pt` is `~251 MB`; release bundle `earthmark-v2-sw-d1` is `487 MB` across `13` files (including `proposer.safetensors`, `ssl_encoder.safetensors`, configs, `critic_lora/`, `eval_report.json`, `5` showcase plates, and `SHA256SUMS.txt`).
- **Stage 3 critic/LoRA:** `max_memory_gb = 20.0` enforced via `mx.set_memory_limit`, cache limit `2 GB`; measured peaks were `6.11 GB` (run8), `6.123 GB` (run12), and `6.575 GB` (run11-v2). For run11-v2, two `48`-iteration segments took `270.0 s` and `308.5 s` (`578.5 s` total, ~`9.6 min`) on MPS/MLX.
- **Statewide scan:** `2,187` cells over `109.73 km²`, coarse concurrency `4`, TTA on in fine stage, resumable per-cell JSONL state; final corridor evidence records carry Dec 22–23, 2026 timestamps. Per-stage wall-clock timing for the entire scan is not instrumented in evidence records, so we report memory and artifact footprints rather than unrecorded throughput.
- **Critic inference:** 512-token cap, 120 s timeout, SHA-256 verdict cache avoids recomputing identical plate/context/model pairs.

---

## 7. Failure Analysis, Limitations & Future Work

**Untagged modern earthworks.** The `r017103_c001860__c000` quarry spoil pile and `r017303_c002350__c000` railroad yard tracks passed both proposer and critic gates. OSM `landuse=quarry` / `man_made=mine` buffers catch tagged sites, but untagged aggregate quarries and rail infrastructure remain a leading false-positive class. The Overpass query has no `railway` family; adding rail layers and industrial-landuse buffers is future work. Irrigated agricultural storage rows (`r016268_c002004__c000`, critic `0.87`) are likewise invisible to the five-layer veto and require spectral/land-use context or parcel-boundary layers.

**Scale gap.** Moving from `256 px` (`128 m`) to `512 px` (`256 m`) tiles degrades `soup_a80` from AUROC `0.9091` to `0.8929`, recall from `0.636` to `0.455`, precision from `0.609` to `0.132`, and doubles giant decoded boxes (`big_gt_4k` `2 → 9`), while localization collapses (`peak ≤15 m` `7 → 2`) and negative-control FP rises `8.72 → 17.44 km⁻²`. Operating at `512 px` appears to dilute fixed-metric features relative to the learned receptive field; training or inference at the target scale, or scale-consistent multi-resolution training, is required before statewide claims are size-invariant.

**Network and data availability.** NAIP `502/504` responses occur; the client retries transient statuses (`429,500,502,503,504`) up to three times with linear backoff, applies a `20 s` scanner timeout, and falls back to terrain-only inference when NAIP is unavailable (`AERIAL_DROPOUT = 0.65` preserves terrain competence). Plate `r017075_c001886__c000` documents a complete `NAIP RGB Unavailable` card. EPT/ingest failures produce `77` error-state tiles across the nine corridors; these remain in the metric footprint but yield no candidate.

**Critic instability and model drift.** Eval C shows a synthetic-heavy adapter collapsing (`auroc_prob = 0.5146`, `3` unique probabilities), while the run8 adapter reaches `0.8584`/`0.9003`. Later adapters (run11-v2, run12) recover partially (`0.6964`/`0.6769`) but remain below run8. The run8 Eval C had one fallback failure (`35/36` valid on `neg_urban_phx`), although end-to-end `eval_v2` produced `19/19` valid verdicts. Critic probabilities are decision aids, not calibrated archaeological probabilities.

**Statistical power.** The primary benchmark has `22` ruins and `14` negative controls; 95% CIs are wide (`recall [0.455, 0.864]`, precision `[0.458, 0.763]` for `soup_a80` on `sw_test_v2`; `sw_real` has only `4` ruins, CI `[0.0, 1.0]`). One ruin tile and one negative-control tile change several points of recall or precision. We do not claim statewide precision from `109.73 km²` of selected corridors, and `critic_arch_prob` is uncalibrated.

**Closure-gate implementation mismatch.** As noted in §4.3, the hard closure veto keys on planted class names (`stone_ring`, `rectangular_compound`) while the learned proposer emits `enclosure`/`compound`; closure is computed and reported, but the hard closure rejection is not reached on learned boxes. This affects `closure_ratio < 0.25` rejection and is a concrete repair target.

**Other look-alikes and attribution.** Circular earthen stock tanks and natural rock rings can mimic stone enclosures; `FINDINGS.md` explicitly marks a circular ring-berm candidate as ambiguous between a historic stock tank and a prehistoric ring. Remote-sensing geometry cannot establish age, cultural affiliation, or significance; all candidates require archaeological review and permits.

**Scope, selection bias, and generalization.** The nine corridors are curated public-LiDAR priorities, not a probability sample of Arizona. The `441` novel candidates therefore cannot be converted into a true-positive rate or a statewide discovery rate without field verification; the `75` high-confidence subset is a review queue, not a confirmed discovery count. Terrain-only AUROC (`0.8442` on `sw_test_v2`, `0.8474` on `sw_test_v3_512`) accounts for most of the dual-stream performance (`0.9091`/`0.8929`), so the aerial stream provides a modest gain and disappears when NAIP is unavailable. Sparse ground returns (`< 2 pts/m²`), dense canopy, and urban areas remain outside the validated regime.

**Model-card boundaries.** Proposer, critic, and combined scores are uncalibrated ordering aids; no age, cultural attribution, or significance is inferred by the pipeline. The three audited modern false positives and the circular stock-tank ambiguity show that geometry alone is insufficient. Every novel candidate in §6 is a hypothesis requiring qualified archaeological desk review and consultation with the appropriate state, federal, and tribal heritage authorities before any field visit or site designation.

**Critic context and prompt sensitivity.** The 3B critic is sensitive to SFT composition (`auroc_prob = 0.5146` for the synthetic-heavy adapter versus `0.8584` for run8). Removing detector score and class from context reduces direct anchoring, but plate rendering choices (hillshade azimuths, LRM window, panel layout) can still bias visual verdicts; prompt/plate ablations and site-disjoint probability calibration remain future work.

**Phase 2 global expansion.** Nothing in Stages 0–4 is tied to the US Southwest: fixed-metric relief encodings, deterministic metric/GIS vetoes, and the critic protocol are region-agnostic, and a target region is introduced as a `RegionConfig` with its own projected metric CRS, LiDAR/DEM source, optional optical imagery, and OpenStreetMap Overpass layers. `TRANSFER_SOURCES` already catalogues three optional external datasets for this expansion: `adaf_ireland` (ADAF Ireland, Apache-2.0, `exact_masks`), `chactun_maya` (Chactún Maya, CC BY 4.0, `exact_masks`), and `historic_england_aim_uk` (Historic England AIM, OGL, `public_external_weak`). Transfer to Ireland, the Maya lowlands, the UK, and future open-LiDAR regions requires preserving source CRS, cleaning geometries, re-running site-disjoint splits and the planted-benchmark gate in each target region, and obtaining local heritage-authority permissions; no transfer claims are made here.

---

## 8. Heritage Ethics, Redaction & Reproducibility

### 8.1 Heritage compliance and redaction

Earthmark operates under archaeological heritage-protection norms, including the U.S. Archaeological Resources Protection Act (ARPA, 16 U.S.C. §470aa et seq., including prohibited acts under §470ee), and expects users to coordinate with Arizona's AZSITE / Arizona State Museum (ASM), the State Historic Preservation Office (SHPO), federal land managers, and tribal Historic Preservation Officers (THPOs). Field visits and ground-truthing require the relevant permits and landowner/tribal permissions. Published candidate coordinates (`FINDINGS.md`) are tile-level candidate centers for verification, not site boundaries or legal extents.

Redaction is structural, not editorial:

- Restricted catalog entries are used only for matching and withholding; the `26` restricted records in `known_sites.json` are never copied into outputs.
- Every scan candidate matching a non-public catalog site increments `redacted_restricted_matches` and is dropped before evidence sealing, discovery JSON, GeoJSON, and HTML rendering. In this deployment the count is exactly **`2`**, both in Agua Fria; no restricted name, identifier, coordinate, or plate appears in `README.md`, `FINDINGS.md`, the Discovery Explorer, or this manuscript.
- Evidence records carry `sensitivity`; `export_public_catalog` withholds all `sensitivity != "public"` records and rounds published coordinates. Discovery outputs expose only public novel candidates and public known confirmations.
- Unmatched candidates are published as hypotheses for expert review. Proposer, critic, and combined scores rank review order; they are not archaeological determinations.

### 8.2 Reproducibility contract

**Environment and dependencies.** Python `3.15+`, Apache-2.0, `uv.lock` pinned dependencies, Homebrew `pdal` and `gdal`, Apple Silicon MPS/MLX (`mlx-vlm>=0.1` optional extra). The code and deterministic defaults live in `src/earthmark/`; data and run roots (`data_v2/`, `runs_v2/`) are gitignored.

**CLI.** Core commands are:

```bash
earthmark ingest-sw --out <dir>
earthmark pretrain-ssl --data-dir <dir> --out <dir>
earthmark train --manifest <path> --out <dir>
earthmark planted-bench --tiles 6 --size 512 --resolution-m 0.5 --seed 42 --out <dir>
earthmark run-eval --checkpoint <path> --test-manifest <path> --out <dir>
earthmark scan-az --proposer-checkpoint <path> --out-dir <dir>
earthmark build-report --scan-dir <dir> --out <dir>
earthmark export-release --proposer-checkpoint <path> --out <dir> --repo-id <id> --version <version>
```

Configuration is region-driven (`configs/regions/us_southwest.yaml`): `EPSG:32612`, `0.5 m`, `max_cache_gb = 4.0`, `52` AOIs across `test/val/train/negative_control`. Training uses `assert_site_disjoint` fail-closed checks, deterministic seeds (`seed = 42` default), and restores the best validation state. Critic verdicts are cached by SHA-256 over plate bytes, backend, model, adapter, and context; evidence seals recompute and fail closed on tamper. `earthmark export-release` writes `SHA256SUMS.txt`; `verify_release_checksums("release/earthmark-v2-sw-d1")` or `sha256sum -c SHA256SUMS.txt` verifies the `487 MB`, `13`-file bundle. `make check` runs `ruff check src tests`, `ty check`, and `ruff format --check src tests`; `make test` runs `pytest -q`.

**Licensing and attribution.** Project code and release artifacts are Apache-2.0 (`LICENSE`, `THIRD_PARTY_LICENSES.md`). USGS 3DEP LiDAR/DEM products and USDA NAIP imagery are U.S. federal public-domain datasets; OpenStreetMap data are © OpenStreetMap contributors under ODbL. Optional external transfer catalogs (`src/earthmark/sources/transfer.py`) carry their own terms: `adaf_ireland` (Apache-2.0), `chactun_maya` (CC BY 4.0), and `historic_england_aim_uk` (OGL, weak external supervision). The critic base model is used through local MLX-VLM; users must comply with the upstream model license when redistributing adapters.

**Data and artifact links.** Code: <https://github.com/yocontra/earthmark>; release bundle: `earthmark/earthmark-v2-sw-d1` (`v2.0.0`); USGS 3DEP: <https://www.usgs.gov/3d-elevation-program>; USDA NAIP: <https://www.fsa.usda.gov/resources/data-and-reports/national-agriculture-imagery-program-naip>; OSM Overpass: <https://overpass-api.de>. Artifact provenance for every number in this manuscript: `runs_v2/sw_v2_run8/eval_report.json`, `runs_v2/sw_v2_soup_11_12/*/eval_summary.json` and `soup_eval_summary.json`, `runs_v2/sw_v2_run11/*/eval_summary.json`, `runs_v2/sw_v2_run12/*/eval_summary.json`, `runs_v2/az_scan_*/discoveries.json`, and `runs_v2/az_statewide_explorer/discoveries_combined.json`.

---

## References

1. Hesse, R. (2010). LiDAR-derived Local Relief Models — a new tool for archaeological prospection. *Archaeological Prospection*, 17(2), 67–72. <https://doi.org/10.1002/arp.374>
2. Chiba, T., Kaneta, S., & Suzuki, Y. (2008). Red Relief Image Map: a new visualization method for three-dimensional data with high resolution. *The International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences*, Vol. XXXVII, Part B2, 1071–1076.
3. Zakšek, K., Oštir, K., & Kokalj, Ž. (2011). Sky-View Factor as a Relief Visualization Technique. *Remote Sensing*, 3(2), 398–415. <https://doi.org/10.3390/rs3020398>
4. Kokalj, Ž., & Somrak, M. (2019). Why Not a Single Image? Combining Visualizations to Facilitate Fieldwork and On-Screen Mapping. *Remote Sensing*, 11(7), 747. <https://doi.org/10.3390/rs11070747>
5. Canuto, M. A., Estrada-Belli, F., Garrison, T. G., et al. (2018). Ancient lowland Maya complexity as revealed by airborne laser scanning of northern Guatemala. *Science*, 361(6409), eaau0137. <https://doi.org/10.1126/science.aau0137>
6. Caron, M., Touvron, H., Misra, I., Jégou, H., Mairal, J., Bojanowski, P., & Joulin, A. (2021). Emerging Properties in Self-Supervised Vision Transformers. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 9650–9660. arXiv:2104.14294.
7. Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11976–11986. arXiv:2201.03545.
8. Salehi, S. S. M., Erdoğmuş, D., & Gholipour, A. (2017). Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks. *Machine Learning in Medical Imaging (MLMI)*, LNCS 10541, 379–387. <https://doi.org/10.1007/978-3-319-67389-9_44>
9. Wortsman, M., Ilharco, G., Gadre, S. Y., et al. (2022). Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. *Proceedings of the 39th International Conference on Machine Learning (ICML)*, PMLR 162. arXiv:2203.05482.
10. Bai, S., Chen, K., Liu, X., et al. (2025). Qwen2.5-VL Technical Report. arXiv:2502.13923.
11. Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *International Conference on Learning Representations (ICLR)*. arXiv:2106.09685.
12. Walker, R. S., Ferguson, J. R., Olmeda, A., Hamilton, M. J., & Elghammer, J. (2023). Predicting the geographic distribution of ancient Amazonian archaeological sites with machine learning. *PeerJ*, 11, e15137. <https://doi.org/10.7717/peerj.15137>
13. U.S. Geological Survey (2012). *Lidar Base Specification*. U.S. Geological Survey Techniques and Methods, Book 11, Chapter B4. <https://doi.org/10.3133/tm11B4>; U.S. Geological Survey, 3D Elevation Program (3DEP): <https://www.usgs.gov/3d-elevation-program>
14. U.S. Department of Agriculture, Farm Service Agency. *National Agriculture Imagery Program (NAIP)*. <https://www.fsa.usda.gov/resources/data-and-reports/national-agriculture-imagery-program-naip>
15. OpenStreetMap contributors. *Overpass API* and OpenStreetMap data (ODbL). <https://overpass-api.de>
16. Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. *Transactions on Machine Learning Research*. arXiv:2304.07193.
17. Sakai, M., Sakurai, A., Lu, S., et al. (2024). AI-accelerated Nazca survey nearly doubles the number of known figurative geoglyphs and sheds light on their purpose. *Proceedings of the National Academy of Sciences*, 121(40), e2407652121. <https://doi.org/10.1073/pnas.2407652121>
