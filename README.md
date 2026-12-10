# Earthmark

An experimental open LiDAR pipeline for ancestral earthworks in the US Southwest. Earthmark turns public 1 m lidar into bare-earth terrain derivatives, screens them with a label-efficient patch classifier plus a context U-Net, and packages shortlisted candidates for desk review. The Arizona pilot is a **negative result**: the detector does not yet work well enough to screen at scale.

![Circlestone in 1 m lidar: hillshade 315° (left) and 10 m local relief model (right). The known ring is visible but faint. The pilot model missed it; its nearest candidate is 884 m away.](docs/images/circlestone-1m.jpg)

*Circlestone, a known circular stone enclosure, in 1 m USGS 3DEP terrain. The ring is visible as a low-contrast circle near the center of each panel. The pilot model's nearest candidate to this ring is 884 m away; its top-ranked candidate is 1,934 m away.*

## Current status

There is no passing detector and no frontier release. The latest strict
frontier evaluation is `docs/artifacts/omni/v21_acceptance.json`: `passed: false`, with
**3 of 12 gates passing**. Thresholds are not lowered. The v6 result
(`docs/artifacts/omni/v6_acceptance.json`, 4/12) is historical.

Large DEM/LiDAR/candidate artifacts are not shipped in git; the small
acceptance metrics are under `docs/artifacts/`, and the data pipeline requires
re-fetching public 3DEP/NAIP sources plus the local label exports.

- **Passing gates:** Arizona frozen samples `4/4`;
  Micro-Jev external ECE `0.0277` / Brier `0.0777`.
- **Arizona:** 54 evaluated references `>=5 m²` (of 100 total; 46 are `<5 m²`),
  three-fold site-disjoint recall `0.0185`, precision proxy `0.0012`,
  false-positive area `0.220 km²/km²`. The model is **not production ready**.
- **Chactún:** AP and IoU are `null` in v21; the v6 values (`0.7785` / `0.6164`)
  are historical.
- **UK/Ireland:** unavailable in v21. No suite-wide pass.
- **Blocked on labels:** only 7 crops are audit-verified for new annotation;
  29 are excluded, 15 are unverified/hold, and 9 have existing read-only
  labels. `46/100` human polygons are `<5 m²`. The current gate scores the 54
  retained `>=5 m²` references, so perfect recall there is `54/54`; if all 100
  polygons were scored, the mathematical ceiling would be `54/100 = 0.54`.
  New enclosure-scale operator labels are required before promotion.

See [`docs/frontier/README.md`](docs/frontier/README.md) for the gate table and
[`docs/ANNOTATION.md`](docs/ANNOTATION.md) for the labeler protocol. The full
documentation index is [`docs/README.md`](docs/README.md). The legacy
hres pilot results below are archived negative results, not current frontier
status.

## Structure-boundary track

A separate 0.5 m lidar structure-footprint track uses six-band terrain, filled
manual polygons, AOI-first U-Net masks, and center/corner/IoU/boundary gates.
It remains experimental and does not change the status above. See
[`docs/hires/README.md`](docs/hires/README.md) for its blockers: unresolved QL1 provenance at
Cane Spring, missing manual polygons/held-out labels, and no field access.
Source-specific detail is in
[`docs/hires/DATA_SOURCES.md`](docs/hires/DATA_SOURCES.md).

## What this is

- A reproducible pipeline for public LiDAR: 3DEP 1 m DEM → hillshade, slope, 10 m local relief model → 3-band terrain stack → ranked candidates.
- A candidate detector, not a classifier of archaeological meaning. Every output is a place for a human to look.
- An open evaluation harness with held-out folds, false-positive rates, and explicit failure cases.
- Current work: a completed statewide negative-result campaign over 2,988 unique Arizona 1 m DEM tiles. Triage produced 8,159 rescored candidates; two audited negative batches reduced the field-gate output from 7,259 to 45. No candidate has been verified in the field.
- An archived pilot on Arizona: 15 pilot AOIs (the restricted Queen Valley AOI is removed from the public config), terrain built for 13, trained on 47 weak labels and evaluated on 4 records from 3 locations.

## What this is not

- Not a field survey. Every verification in this repository is desk-only: lidar renderings, satellite comparison, and public records. No site has been visited, and no finding has been confirmed on the ground.
- Not a substitute for tribal or State Historic Preservation Office review. New-site locations should not be published before that review.
- Not a claim of parity with field-confirmed work. Sakai et al. (2024) field-confirmed 303 Nazca geoglyphs; this pilot has zero field-confirmed sites.
- Not a "discovery" engine. The registry uses "candidate" and "potential earthwork"; no finding here meets the L3 bar for a discovery claim.
- Not a finished structure-polygon model. The archived pilot trained on weak site centers, not hand-drawn walls; the current manual labeling covers only 7 audit-verified crops and has not produced a passing model.

## Results (archived hres pilot)

These are pre-fix historical numbers from the legacy hres pilot; they do not
report frontier status. The pilot and the generalized run are both reported as
negative results. The patch classifier fits its validation crops, but
candidate-level performance on held-out weak labels is at or below chance.

### Training (folds 2-4 train, fold 1 validate; fold 0 untouched)

| Stage | Data | Best epoch | Validation metric |
|---|---|---|---|
| Patch classifier (ResNet-18, 112 m crops) | 1,160 crops train / 560 validate | 9 of 10 | AP 0.883, **optimistic: cross-fold leakage** |
| Context U-Net (EfficientNet-B0, 512 m chips) | 187 chips train / 165 validate | 16 of 25 run | last-epoch AP 0.347, Dice 0.180; best-epoch metrics not recorded |

These are patch- and chip-level scores. They are not detection precision or recall. The patch validation AP is inflated by near-duplicate sites split across folds, and the U-Net numbers are last-epoch rather than best-checkpoint values. See the audit note below.

### Held-out seed test (fold 0; 4 records / 3 distinct locations, 34.66 km²)

| Metric | Value |
|---|---|
| Average precision | 0.00287 |
| Recall at score ≥ 0.5 | 0.25 (1 of 4 records) |
| Precision at score ≥ 0.5 | 0.00633 |
| False positives | 157 |
| False positives per km² | 4.53 |
| Site detection within 50 m | 0.50 (2 of 4 records have some candidate nearby) |
| Rank I precision | 0.0 |
| Suggestions per matched label | 158 |

The run artifact `docs/artifacts/patch_unet_test_metrics.json` records `fp_per_km2 = 17.44` because it used a 9 km² denominator. The three 1.5 km-buffer AOI stacks actually cover 34.66 km²; 157 / 34.66 = 4.53 FP/km². The corrected value is used here and in `docs/RESULTS.md`; the artifact is flagged rather than silently edited.

### Failure cases

- **Circlestone**: missed. Nearest candidate 884 m from the known ring; highest-scored candidate 1,934 m away. The two Rank I candidates in the Circlestone AOI are 1,934 m and 884 m from the ring.
- **Cane Spring**: a candidate lies 11 m from the seed coordinate, but it scores 0.533 and ranks III. The single matched test label is the Instagram-derived rectangular-compound label, not the unknown-structure seed label.
- **Queen Valley**: missed. Nearest candidate 408 m from the seed coordinate; score 0.476, Rank III.
- **Rank I**: 23 Rank I candidates on the seed test, none matching a held-out label. The ranker is not usable as a triage queue yet.

### Historical pilot gate status

| Gate | Target | Actual | Status |
|---|---|---|---|
| Recall at precision ≥ 0.3 | ≥ 0.6 | 0.0 | fail |
| False positives | ≤ 2 / km² | 4.53 / km² | fail |
| Fold-0 structures within 30 m | ≥ 50% (5 of first 10) | 2 of 4 (50%); only 1 one-to-one match | partially met, n=4 |
| Circlestone | ≤ 30 m | 884 m | fail |
| Cane Spring | ≤ 30 m | 11 m, Rank III | distance only; not a pass |
| Queen Valley | ≤ 30 m | 408 m | fail |
| Screening efficiency | ≤ 20 suggestions per finding | 158 | fail |
| Rank I precision | ≥ 0.5 | 0.0 | fail |

### Baselines on the same 4 records / 3 locations / 34.66 km²

| Baseline | AP | False positives | Note |
|---|---|---|---|
| Random scores | 0.000 | 25 | sanity check |
| Classical Hough circles on LRM/hillshade | 0.000 | 600 | high recall design, unusable precision |
| DINOv2 + logistic probe | 0.000 | 7 | valid negative: 58 scored, 7 selected, 0 TP |
| Patch + U-Net | 0.00287 | 157 | this pilot |

### Audit findings (harness)

A post-run audit found defects that make the pilot's validation and patch-test numbers optimistic, not evidence of generalization:

- **Cross-fold leakage.** Several OSM way and NRHP IDs 36-82 m apart were split across folds. 137 positive crops contain features that also appear in another fold. The patch validation AP 0.883 is therefore optimistic.
- **Patch test AP 0.921 is not detection.** It is driven by 5 Perry Mesa OSM features; the seed-site patch probabilities are only 0.13-0.40. It does not mean the model finds the benchmark sites.
- **Fold-0 evaluation used all 47 labels.** `evaluate_run` evaluated fold-0 runs against the full 47-label set, which caps recall and mixes train-site labels into the test denominator. The headline must use the 4-label test subset and 34.66 km², as reported here.
- **U-Net metrics are last-epoch.** The model card's AP 0.347 and Dice 0.180 are last-epoch values; best-checkpoint metrics were not recorded.
- **Duplicate test label.** The 4 test labels are 3 physical locations: Cane Spring has both a seed label and an Instagram label 0 m apart.

Harness fixes landed after this pilot. The harness now groups physical sites at 100 m, rejects cross-split crops, filters ground truth by fold/AOI, derives area from the stack, records best-epoch metrics, dedupes at 50 m, applies manual-low-confidence sigma, and uses lattice-aware overlays. These fixes were not used to recompute the pilot numbers above: the 0.883 validation AP, 0.921 patch-test AP, and candidate metrics are the pre-fix historical result. The generalized retrain is archived and negative; see below.

### Findings registry

The verification packet generator wrote **16 candidates**, all in the Circlestone AOI, ranks I-II-III. None is for Cane Spring or Queen Valley. All 16 carry `verification_level = L1_lidar` because lidar renderings exist; no analyst has recorded observations, `reviewer` is blank, and `screening_minutes` is 0. All 16 are withheld (`public = false`, `sensitive = true`); the public site build is intentionally empty until review. The private review build shows the full atlas. There are **no L2 corroborated findings and no L3 reviewed findings**. See `docs/FINDINGS.md`.

### Generalization run (archived, negative)

A second run used 82 labels (fold 0 = 12), 1,104 positive / 2,824 negative patch crops, and 217 positive / 651 negative chips from 13 terrain AOIs and a 709-record registry filtered to 248 target records. The patch classifier reached validation AP 0.889 (10 epochs; best epoch 6). The U-Net was bounded to 3 epochs by executor time and reached validation AP 0.198 and Dice 0.096.

Held-out test: 9 ground-truth features over 169.18 km² (Tucson plus the three seed sites), 1,001 candidates, 889 selected at 0.55. AP 0.000, TP 0, precision 0, recall 0, 5.25 false positives/km². Site recall within 50 m is 3/9, but all three hits are seed sites, and at 5.25 candidates/km² proximity is not evidence. Top-10 TP is 0. On negative controls, 744 candidates over 61.28 km² = 12.14 FP/km².

Conclusion: the generalized model is not usable. Both the pilot and the general run are negative results. No working Arizona, Maya, or 50-state detector is claimed.

## How the archived hres pilot worked

1. **Region adapter.** The 3DEP adapter queries The National Map for 1 m DEM and lidar tiles, caches manifests, and retries rate limits. Arizona is the first configuration; the interface is national.
2. **Terrain stack.** Each AOI is clipped with a 200 m buffer, checked for ≥95% valid 1 m data, and rendered as hillshade 315°, hillshade 45°, slope, and a 10 m local relief model. The model input is `[LRM, hillshade 315°, slope]`, normalized to [0, 1].
3. **Weak labels and crops.** Known site centers become weak labels (sigma 20 m). Each feature yields 10 positive 112 m crops and 25 local negatives; 512 m context chips are sampled at 50% overlap.
4. **Two-stage model.** A pretrained ResNet-18 scores 112 m crops. An EfficientNet-B0 U-Net predicts a structure heatmap on 512 m chips. Candidate score is `0.7 * patch + 0.3 * U-Net`.
5. **Ranked screening.** Sliding-window inference at 5 m stride inside AOIs; NMS at 20 m; ranks I/II/III by score. The statewide coarse-to-fine path exists but was not run in the pilot; a separate native 1 m tile pass is documented in `docs/frontier/HISTORY.md`.
6. **Desk verification.** Each shortlisted candidate gets hillshades, LRM, slope, a satellite panel, model overlays, context JSON, and a notes file. Analyst review is the missing step.
7. **Evaluation.** One-to-one matching within `max(15 m, 0.5 × feature diameter)`, AP, precision/recall, FP/km², bootstrap CIs by site, and a screening ratio.

Full detail of the archived pilot: [`docs/METHODS.md`](docs/METHODS.md). Metrics: [`docs/RESULTS.md`](docs/RESULTS.md). Failure analysis: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## How this differs from prior work

| Work | Data / scale | Method | Openness | Verification |
|---|---|---|---|---|
| Sakai et al. 2024, PNAS | 10 cm RGB, 629 km² at Nazca | ImageNet-pretrained CNN; 112×112 crops; 5 m probability map; 47,410 candidates → 1,309 high-potential → 303 confirmed; about 36:1 | Training data and software restricted; paper open | **303 field-confirmed**; 1,200 screening hours + 1,440 field hours |
| ADAF (Čož et al. 2026) | 0.5 m lidar relief, Ireland | HRNet / Faster R-CNN; about 10k labeled features; barrows, ringforts, enclosures | Code Apache-2.0; weights open | Expert-labeled benchmark; no Arizona transfer tested here |
| Q2000 (Britton et al. 2026) | 1 m lidar hillshade, Maya lowlands | ArcGIS `.dlpk` object detector; precision about 0.91 on held-out regions | Model package open; ArcGIS Pro required | External validation on G-LiHT; no field confirmation |
| **This work** | 1 m 3DEP lidar terrain; pilot 4 test records / 3 locations / 34.66 km²; design target Arizona (295,000 km²) and 50 states | Patch classifier + context U-Net; 10:25 crop sampling; 5 m probability map; pilot had no hard-negative mining; a separate native statewide pass used two audited negative batches | Code and eval harness in-repo; weights not yet published; all 16 candidates withheld (public=false, sensitive=true) | **Desk-only + incomplete human review; zero field confirmation; 158:1 suggestions per matched label** |

The comparison is not flattering. Sakai et al. used 10 cm imagery, 629 km², 47,410 candidate boxes reduced to 1,309, then 303 field-confirmed geoglyphs at roughly 36 suggestions per high-potential candidate. This pilot used 1 m terrain, 34.66 km² of held-out AOIs, 4 weak records from 3 locations, produced 157 false positives, and needed 158 suggestions per matched label. No parity claim is made. Detailed comparison: [`docs/COMPARISON.md`](docs/COMPARISON.md).

## Findings examples

These are known sites used as benchmarks, not new claims. No precise coordinates are reproduced here.

- **Circlestone (Pinal County, AZ)** — known circular enclosure. The ring is visible in the 1 m LRM but the model missed it; nearest candidate 884 m, top candidate 1,934 m.
- **Cane Spring Hilltop Ruins (Gila County, AZ)** — known rectangular stone compounds. A candidate lands 11 m from the seed point but ranks III with score 0.533. This is a localization success and a ranking failure.
- **Queen Valley (Pinal County, AZ)** — user-visited, restricted location. The model missed it; nearest candidate 408 m.
- **Perry Mesa** — training AOI with 42 weak labels; no independent verification and no published finding from this pilot.

The 16 generated packets are unverified candidates near Circlestone, not examples of success. [`docs/FINDINGS.md`](docs/FINDINGS.md) lists them with scores and distances, without coordinates.

## Quickstart

Requires Python 3.15+, [`uv`](https://docs.astral.sh/uv/), GDAL, and PDAL.

The Quickstart is for an operator with the local `data_hires/` exports and
`runs/omni/` checkpoints. Those are intentionally gitignored and are **not**
included in a fresh clone. Without them the labeler has no verified tasks and
the evaluation command exits on missing checkpoints.

```bash
brew install pdal gdal
uv sync

# Annotate only audit-verified crops.
uv run python -m scripts.labeling.app --port 8765

# Reproduce the current strict evaluation read-only.
uv run earthmark frontier evaluate --run-id v21 --suites chactun,arizona,uk,ireland --strict
```

Open `http://127.0.0.1:8765/`. The labeler lists the 7 verified crops and the
9 existing-label crops. Only verified crops accept saves; existing-label crops
are read-only. See [`docs/ANNOTATION.md`](docs/ANNOTATION.md) for the audit
statuses, line and polygon proposals, autosave/draft handling, image cache
busting, reset behavior, and the export warning.

Do not bootstrap weak labels, build patches/chips, train, or infer on frozen
sample crops as part of the current workflow. The legacy pilot commands are
archived with the results above and do not represent the current state.

## Development

The toolchain targets Python 3.15: `ruff` 0.17 (all rules, preview) for lint and
format, `ty` 1.2 with every rule at error severity, pytest/coverage, and
[prek](https://prek.j178.dev) for Git hooks. `py.typed` is shipped, so the
package is type-checkable downstream.

```bash
make lint   # ruff check
make fmt    # ruff format
make type   # ty check
make check  # lint + type + format check
make test
```

Hooks are configured in `.pre-commit-config.yaml`: fast checks before each
commit, and the full pytest suite before push. `prek` is a drop-in,
pre-commit-compatible runner.

```bash
make hooks-install  # install the pre-commit and pre-push shims
make hooks-run      # run every hook against all tracked files
make hooks-update   # update pinned hook revisions
```

## Model and data

- **Terrain**: USGS 3DEP 1 m DEM (QL1 where available). Primary projects used in the pilot: `AZ_NorthCentral_B23` (Circlestone, Cane Spring), `AZ_MaricopaPinal_2020_B20` (Queen Valley), `AZ_Yavapai_2021_B21` (Perry Mesa), `AZ_Coconino_2019_B19` (Flagstaff). DEMs are public domain.
- **Imagery**: USGS The National Map Orthoimagery for satellite comparison panels; public domain, attributed in each packet.
- **Sites**: NRHP locations (406 records), OpenStreetMap (229), Wikipedia/Wikidata (71), 3 seed sites. Registry total: 709 records. OSM data is ODbL. Instagram reference posts are used for benchmarks, and their images are not redistributed.
- **Weights**: local checkpoints only (`runs/az_patch_fold0/best.pt`, `runs/az_unet_fold0/best.pt`). They are not on Hugging Face yet; upload is gated on review.
- **Model card**: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Licenses: [`LICENSE`](LICENSE).

## Limitations and ethics

- **Weak labels.** The 47 labels are site centers (43 OSM records, 3 seed sites, 1 Instagram-derived point), not structure polygons. A center can sit tens of meters from the actual wall. The broader registry includes noisy NRHP records, but none fell inside the pilot AOIs.
- **Tiny test set.** Four held-out records from three physical locations, one-to-one matched. The bootstrap 95% CI for recall is 0.00-0.75. The numbers are not stable estimates of field performance.
- **Resolution.** 1 m DEMs smooth small stone rings. The 0.5 m lidar path exists but was not built for this pilot. Structures under about 5 m are out of scope.
- **False positives.** 157 false positives at the operating threshold, 4.53 per km², and zero Rank I precision on the test set. Rocky, agricultural, and modern terrain produce convincing shapes.
- **No manual verification.** The `L1_lidar` label in the registry is set by the packet generator, not by an analyst. `reviewer` is blank and `screening_minutes` is 0 for all 16 records.
- **Sensitivity.** Queen Valley is restricted. New-site coordinates should be withheld until SHPO/tribal review. All 16 current candidates are withheld (`public = false`, `sensitive = true`); the public site build is intentionally empty until review. See [`docs/SENSITIVITY.md`](docs/SENSITIVITY.md).
- **No field confirmation.** Field access requires landowner, tribal, and SHPO coordination. Nothing here has been ground-truthed.
- **No archaeological authority.** A candidate is a hypothesis about terrain, not a determination of cultural affiliation, age, function, or significance.

## Inspiration and prior work

Earthmark exists because of a long line of open lidar and remote-sensing work. Every source below was read or consulted; annotations and caveats are in [`docs/REFERENCES.md`](docs/REFERENCES.md).

| Source | Why it matters |
|---|---|
| [LiDAR America, Instagram](https://www.instagram.com/lidar.america/) | Feature-type inspiration and Arizona examples. |
| [Circlestone post](https://www.instagram.com/p/DfkzugOnVS6/) | Circular stone enclosure benchmark. |
| [Cane Spring Hilltop Ruins post](https://www.instagram.com/p/Df2N0lWleyq/) | Rectangular stone compounds benchmark. |
| [USGS 3DEP](https://www.usgs.gov/3d-elevation-program) | National lidar/DEM source. |
| [USGS 3DEP Lidar Point Clouds on AWS](https://registry.opendata.aws/usgs-lidar/) | EPT/LAZ access model. |
| [USGS Lidar Base Specification](https://www.usgs.gov/ngp-standards-and-specifications/3d-elevation-program-standards-and-specifications) | QL and classification definitions. |
| [USGS 3DEP Spatial Metadata](https://www.usgs.gov/3d-elevation-program/3dep-spatial-metadata) | Project footprints and QA. |
| [AGIC Arizona LiDAR Acquisition Plan](https://agic.az.gov/sites/default/files/2025-10/AZLidarAcquisitionPlan_Final_Dec2019.pdf) | Statewide QL2-by-2023 context. |
| [USGS 3DEP summary for Arizona](https://pubs.usgs.gov/publication/fs20143085) | Arizona coverage and benefits. |
| [OpenTopography Perry Mesa, AZ](https://portal.opentopography.org/lidarDataset?opentopoID=OTLAS.012013.26912.1) | 2008 NCALM archaeology lidar, 61 km². |
| [OpenTopography 3DEP workflows](https://github.com/OpenTopography/OT_3DEP_Workflows) | Programmatic 3DEP access. |
| [ADAF](https://github.com/EarthObservation/adaf) | Open archaeological feature detector; Irish classes. |
| [ADAF paper](https://doi.org/10.1016/j.jasrep.2026.105733) | HRNet/Faster R-CNN, 10k+ training samples. |
| [ADAF weights](https://github.com/EarthObservation/adaf/releases) | Pretrained baselines. |
| [Q2000 Maya model](https://doi.org/10.7945/tbvg-8n31) | ArcGIS deep-learning model for 1 m lidar. |
| [Q2000 evaluation](https://link.springer.com/article/10.1007/s10816-025-09741-5) | Broadscale Maya detection, precision/recall. |
| [Sakai et al. 2024, PNAS](https://doi.org/10.1073/pnas.2407652121) | Closest prior work: 112×112 crops, pretrained CNN, 5 m probability map, 303 field-confirmed Nazca geoglyphs. |
| [Sakai et al. 2024, PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11459208/) | Methods: 10 positive crops/feature, 25 local negatives, 47,410 candidates → 1,309 high-potential, 36:1. |
| [Guardian: 303 Nazca geoglyphs](https://www.theguardian.com/world/2024/sep/26/nazca-lines-peru-new-geoglyphs) | Public-facing summary; no discovery claim. |
| [Sakai et al. 2023, JAS](https://doi.org/10.1016/j.jas.2023.105777) | Earlier deep-learning Nazca detection; small-crop lesson. |
| [Albrecht et al. 2019, IEEE Big Data](https://doi.org/10.1109/BigData47090.2019.9005548) | Learning archaeological features from lidar. |
| [Davis et al. 2021, JAS](https://doi.org/10.1016/j.jas.2021.105433) | Deep learning for Native American shell-ring detection. |
| [Argyrou & Agapiou 2022](https://doi.org/10.3390/rs14236000) | Review of AI + remote sensing in archaeology. |
| [ResNet](https://doi.org/10.1109/CVPR.2016.90) | Pretrained backbone. |
| [ImageNet](https://doi.org/10.1109/CVPR.2009.5206848) | Pretraining corpus. |
| [Shorten & Khoshgoftaar 2019](https://doi.org/10.1186/s40537-019-0197-0) | Augmentation for scarce labels. |
| [Copernicus land cover](https://www.esa-landcover-cci.org/) | Land-cover mask for candidate filtering. |
| [PAIRS](https://doi.org/10.1109/BigData.2015.7363884) | Geospatial data-cube precedent. |
| [Orengo et al. 2020, PNAS](https://www.pnas.org/doi/10.1073/pnas.2005583117) | Automated mound detection with multisensor ML. |
| [Berganzo-Besga et al. 2021](https://discovery.ucl.ac.uk/id/eprint/10136958/1/Berganzoetal.2021.pdf) | Hybrid MSRM + deep learning; about 10k tumuli; not a discovery claim. |
| [ISPRS 2021 Maya point-cloud DL](https://isprs-annals.copernicus.org/articles/VIII-M-1-2021/133/2021/isprs-annals-VIII-M-1-2021-133-2021.pdf) | 3D point-cloud classification for sites. |
| [Broadscale Maya model, JAS 2024](https://www.sciencedirect.com/science/article/abs/pii/S0305440324000906) | Multi-region model generalization. |
| [ADAF technical note, Remote Sensing 2025](https://www.mdpi.com/2072-4292/17/15/2733) | CNN object detection on lidar derivatives. |
| [JCAA 2021 cross-domain DL](https://journal.caa-international.org/articles/10.5334/jcaa.78) | Faster R-CNN/YOLO for archaeology. |
| [Lidar, Space, and Time, 2023](https://www.annualreviews.org/content/journals/10.1146/annurev-anthro-041222-093758) | Promises and limits of lidar in archaeology. |
| [Chaco Roads Revisited, 2017](https://www.cambridge.org/core/journals/advances-in-archaeological-practice/article/remote-sensing-of-chaco-roads-revisited/95BBDE6BA4A222A2A18A771DD5F54927) | Lidar documentation of linear features. |
| [Grand Canyon topographic change, USGS 2009](https://pubs.usgs.gov/sir/2009/5116/sir2009-5116.pdf) | Archaeological-site lidar QA. |
| [Picuris Pueblo drone lidar](https://experts.arizona.edu/en/publications/multi-sensor-drone-survey-of-ancestral-agricultural-landscapes-at/) | Ancestral agricultural landscapes, NM. |
| [Hohokam irrigation reevaluation, KIVA 2025](https://www.tandfonline.com/doi/full/10.1080/00231940.2024.2446700) | Canal and irrigation features. |
| [Hohokam irrigation, Human Ecology 2018](https://link.springer.com/article/10.1007/s10745-018-0023-x) | Middle Gila canal reconstruction. |
| [Early Canal Systems, American Antiquity 2023](https://www.cambridge.org/core/journals/american-antiquity/article/early-canal-systems-in-the-north-american-southwest/D351FEDCAD5BA274B6365FF04068E104) | Canal morphology and natural-channel confusion. |
| [Ceibal lidar, PLOS ONE 2018](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0191619) | Lidar settlement archaeology. |
| [Caracol lidar, PNAS 2011](https://www.pnas.org/doi/10.1073/pnas.1016538108) | Foundational Maya lidar landscape study. |
| [Roosevelt Platform Mound Study](https://core.tdar.org/document/427114/archaeology-in-america-hohokam-platform-mounds) | Hohokam platform-mound context. |
| [DINAA / Open Context (archived)](http://web.archive.org/web/20261110020404/https://opencontext.org/projects/416a274c-cf88-4471-3e31-93db825e9e4a) | Open archaeological site-data model. |
| [DINAA, Antiquity 2018](https://www.cambridge.org/core/journals/antiquity/article/abs/digital-index-of-north-american-archaeology-networking-government-data-to-navigate-an-uncertain-future-for-the-past/F0A424CD30A456783BC18D08026B9939) | Site-file aggregation and sensitivity. |
| [AZSITE Access Policy](https://azsiteapp.rc.asu.edu/Azsite/links/Access%20Policy.pdf) | Restricted Arizona site-data access. |
| [ArizonaRuins.com](https://www.arizonaruins.com/) | Arizona site typology; deliberately hides coordinates. |
| [NPS Arizona archeological sites guide](https://img1.wsimg.com/blobby/go/47bce854-2f56-4764-81ab-e3776a674f28/downloads/ArizonaArcheologicalSites.pdf) | Public site list. |
| [Hesse 2010, Local Relief Models](https://doi.org/10.1002/arp.376) | LRM visualization. |
| [Zakšek et al. 2011, Sky-View Factor](https://doi.org/10.3390/rs3020398) | Relief visualization. |
| [Doneus 2013, Openness](https://doi.org/10.3390/rs5126427) | Relief visualization. |
| [RVT](https://iaps.zrc-sazu.si/en/rvt) | Relief Visualization Toolbox. |
| [U-Net](https://arxiv.org/abs/1505.04597) | Segmentation backbone. |
| [EfficientNet](https://arxiv.org/abs/1905.11946) | Encoder. |
| [DINOv2](https://arxiv.org/abs/2304.07193) | Few-shot baseline. |
| [Focal Loss](https://arxiv.org/abs/1708.02002) | Imbalance handling. |
| [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) | U-Net implementation. |
| [PDAL](https://pdal.io/) | Point-cloud processing. |
| [GDAL](https://gdal.org/) | Raster infrastructure. |
| [COG](https://www.cogeo.org/) | Cloud-optimized GeoTIFF access. |
| [USGS The National Map Orthoimagery](https://basemap.nationalmap.gov/) | Public-domain satellite comparison. |
| [Sentinel-2](https://www.esa.int/Applications/Observing_the_Earth/Copernicus/Sentinel-2) | Optional free satellite context. |

## Citation

If you use this code or the evaluation harness, cite the repository via [`CITATION.cff`](CITATION.cff). Cite the underlying data providers separately: USGS 3DEP, USGS The National Map, OpenStreetMap contributors, and the NRHP. The pilot has no paper and no DOI yet.

## License

Code is Apache-2.0. Documentation, figures, and the README are CC BY 4.0. Source data keeps its provider license: USGS public domain, OpenStreetMap ODbL, Wikipedia CC BY-SA, Instagram images not redistributed. See [`LICENSE`](LICENSE).

## Acknowledgements

This work relies on public lidar from the USGS 3D Elevation Program and The National Map, site records from the National Register of Historic Places, OpenStreetMap contributors, Wikipedia/Wikidata, and the Arizona cultural-heritage community. The Instagram account LiDAR America provided the two Arizona reference posts that seeded feature types. The methods follow the label-efficient crop sampling demonstrated by Sakai et al. (2024), while the negative result is our own. Tribal and SHPO archaeologists were not consulted for this pilot, and their review is required before any new-site publication.
