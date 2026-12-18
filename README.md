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

- A reproducible pipeline for public LiDAR: 3DEP 1 m DEM → six-band terrain stack (DEM, 5 m smoothed local relief, sky-view factor, positive openness, slope, hillshade; four azimuth stacks) → ranked candidates.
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
report frontier status. Both the pilot and the generalized run are negative
results. Full detail: [`docs/RESULTS.md`](docs/RESULTS.md). Failure analysis:
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

| Metric | Value |
|---|---|
| Held-out average precision | 0.00287 |
| Recall at score ≥ 0.5 | 0.25 (1 of 4 records) |
| Precision at score ≥ 0.5 | 0.00633 |
| False positives | 157 |
| False positives per km² | 4.53 |
| Site detection within 50 m | 0.50 (2 of 4 records) |
| Rank I precision | 0.0 |
| Suggestions per matched label | 158 |

Training fit was not detection: patch validation AP was 0.883, inflated by
cross-fold leakage, and the U-Net's AP 0.347 and Dice 0.180 are last-epoch
values. Circlestone was missed (nearest candidate 884 m, top candidate 1,934 m),
Cane Spring was 11 m away but Rank III, and Queen Valley was missed (408 m). No
Rank I candidate matched a held-out label.

The registry has 16 L1 desk candidates, all withheld; there are no L2 or L3
findings. The generalized run over 9 features and 169.18 km² produced AP 0.000,
5.25 false positives/km², and 12.14/km² on negative controls. No detector is
usable.

Harness defects (cross-fold leakage, a 47-label fold-0 denominator, last-epoch
metrics) are documented in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md). Fixes
landed after the pilot and were not used to recompute these numbers.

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
busting, reset behavior, and export behavior.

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

Earthmark exists because of a long line of open lidar and remote-sensing work. Key sources are listed below; the full annotated bibliography with caveats is in [`docs/REFERENCES.md`](docs/REFERENCES.md).

| Source | Why it matters |
|---|---|
| [LiDAR America, Instagram](https://www.instagram.com/lidar.america/) | Feature-type inspiration and Arizona examples. |
| [Circlestone post](https://www.instagram.com/p/DfkzugOnVS6/) | Circular stone enclosure benchmark. |
| [Cane Spring Hilltop Ruins post](https://www.instagram.com/p/Df2N0lWleyq/) | Rectangular stone compounds benchmark. |
| [USGS 3DEP](https://www.usgs.gov/3d-elevation-program) | National lidar/DEM source. |
| [USGS 3DEP Lidar Point Clouds on AWS](https://registry.opendata.aws/usgs-lidar/) | EPT/LAZ access model. |
| [USGS Lidar Base Specification](https://www.usgs.gov/ngp-standards-and-specifications/3d-elevation-program-standards-and-specifications) | QL and classification definitions. |
| [OpenTopography Perry Mesa, AZ](https://portal.opentopography.org/lidarDataset?opentopoID=OTLAS.012013.26912.1) | 2008 NCALM archaeology lidar, 61 km². |
| [ADAF](https://github.com/EarthObservation/adaf) | Open archaeological feature detector; Irish classes. |
| [ADAF paper](https://doi.org/10.1016/j.jasrep.2026.105733) | HRNet/Faster R-CNN, 10k+ training samples. |
| [Q2000 Maya model](https://doi.org/10.7945/tbvg-8n31) | ArcGIS deep-learning model for 1 m lidar. |
| [Q2000 evaluation](https://link.springer.com/article/10.1007/s10816-025-09741-5) | Broadscale Maya detection, precision/recall. |
| [Sakai et al. 2024, PNAS](https://doi.org/10.1073/pnas.2407652121) | Closest prior work: 112×112 crops, pretrained CNN, 5 m probability map, 303 field-confirmed Nazca geoglyphs. |
| [Sakai et al. 2024, PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11459208/) | Methods: 10 positive crops/feature, 25 local negatives, 47,410 candidates → 1,309 high-potential, 36:1. |
| [Guardian: 303 Nazca geoglyphs](https://www.theguardian.com/world/2024/sep/26/nazca-lines-peru-new-geoglyphs) | Public-facing summary; no discovery claim. |
| [ResNet](https://doi.org/10.1109/CVPR.2016.90) | Pretrained backbone. |
| [Copernicus land cover](https://www.esa-landcover-cci.org/) | Land-cover mask for candidate filtering. |
| [RVT](https://iaps.zrc-sazu.si/en/rvt) | Relief Visualization Toolbox. |
| [U-Net](https://arxiv.org/abs/1505.04597) | Segmentation backbone. |
| [EfficientNet](https://arxiv.org/abs/1905.11946) | Encoder. |
| [DINOv2](https://arxiv.org/abs/2304.07193) | Few-shot baseline. |
| [PDAL](https://pdal.io/) | Point-cloud processing. |
| [GDAL](https://gdal.org/) | Raster infrastructure. |

## Citation

If you use this code or the evaluation harness, cite the repository via [`CITATION.cff`](CITATION.cff). Cite the underlying data providers separately: USGS 3DEP, USGS The National Map, OpenStreetMap contributors, and the NRHP. The pilot has no paper and no DOI yet.

## License

Code is Apache-2.0. Documentation, figures, and the README are CC BY 4.0. Source data keeps its provider license: USGS public domain, OpenStreetMap ODbL, Wikipedia CC BY-SA, Instagram images not redistributed. See [`LICENSE`](LICENSE).

## Acknowledgements

This work relies on public lidar from the USGS 3D Elevation Program and The National Map, site records from the National Register of Historic Places, OpenStreetMap contributors, Wikipedia/Wikidata, and the Arizona cultural-heritage community. The Instagram account LiDAR America provided the two Arizona reference posts that seeded feature types. The methods follow the label-efficient crop sampling demonstrated by Sakai et al. (2024), while the negative result is our own. Tribal and SHPO archaeologists were not consulted for this pilot, and their review is required before any new-site publication.
