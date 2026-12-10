# Comparison with prior work

This comparison is factual, not promotional. The pilot is weaker than prior work on every dimension that matters for archaeological evidence: sensor resolution, area covered, number of candidates, field confirmation, and screening efficiency.

## 1. Summary table

| Work | Data / scale | Method | Openness | Verification |
|---|---|---|---|---|
| Sakai et al. 2024, PNAS | 10 cm RGB aerial imagery, 629 km² at Nazca, Peru | ImageNet-pretrained CNN; 112×112 crops; 10 positives / 25 local negatives per feature; 5 m probability map; 47,410 candidates → 1,309 high-potential → 303 field-confirmed; about 36 candidates per high-potential candidate | Training data and software restricted; paper open | **303 field-confirmed geoglyphs**; 1,200 screening hours + 1,440 field hours |
| ADAF (Čož et al. 2026) | 0.5 m lidar relief visualizations, Ireland | HRNet / Faster R-CNN; about 10k labeled features; classes include barrows, ringforts, enclosures | Code Apache-2.0; pretrained weights open | Expert-labeled benchmark; no Arizona transfer demonstrated |
| Q2000 (Britton et al. 2026) | 1 m lidar hillshade, Maya lowlands | ArcGIS `.dlpk` object detector; precision about 0.91 on held-out regions | Model package open; ArcGIS Pro required | External validation on G-LiHT; no field confirmation |
| **This work** | 1 m 3DEP lidar terrain; pilot 4 held-out records / 3 locations / 34.66 km²; historical 15-AOI pilot config (restricted Queen Valley removed from public config); design target 295,000 km² and 50 states | Patch classifier (ResNet-18) + context U-Net (EfficientNet-B0); 10:25 crop sampling; 5 m probability map; coarse-to-fine pilot path not run; separate native 2,988-tile pass with two audited negative batches | Code, eval harness, and site build in-repo; weights not yet published; all 16 candidates withheld (`public=false`, `sensitive=true`) | **Desk-only, no analyst sign-off, zero field confirmation; AP 0.00287; 157 FP; 158:1 suggestions per matched label** |

## 2. What the numbers mean

### Sakai et al. 2024

- 10 cm RGB imagery, 112×112 px crops, ImageNet-pretrained CNN.
- 629 km² surveyed at Nazca.
- 47,410 candidate boxes examined.
- 1,309 high-potential candidates retained: 47,410 / 1,309 ≈ **36.2** candidates per high-potential candidate.
- 303 new geoglyphs field-confirmed.
- 1,200 screening hours and 1,440 field hours.
- 1,309 / 303 ≈ 4.3 high-potential candidates per confirmed geoglyph.

The often-quoted "36:1" refers to raw candidates per high-potential candidate, not high-potential candidates per confirmed site. Both ratios matter, and neither is directly comparable to this pilot's 158:1.

### This pilot

- 1 m lidar terrain, 112 m crops, ResNet-18 + EfficientNet-B0 U-Net.
- 34.66 km² of held-out AOIs, 4 weak records from 3 physical locations.
- 218 candidates scored; 158 selected at 0.5.
- 1 matched label; 157 false positives.
- **158 suggestions per matched label** (158 selected / 1 TP).
- Rank I precision 0.0; no manual review; no field confirmation.
- Harness audit: cross-fold leakage inflates patch validation AP 0.883; patch test AP 0.921 is driven by 5 Perry Mesa features, not the benchmark rings; `evaluate_run` used all 47 labels for fold-0 runs; U-Net metrics are last-epoch. A follow-up audit added 100 m physical-site grouping, cross-split crop rejection, fold/AOI-filtered ground truth, stack-derived area, best-epoch metrics, 50 m dedupe, manual-low-confidence sigma, and lattice-aware overlays. The pilot numbers predate the fix and were not recomputed.

The 158:1 figure uses a different denominator from Sakai's 36.2. It counts selected candidates per one-to-one matched weak label, not raw boxes per high-potential box. Even so, it shows that the pilot's queue is not usable: a reviewer would inspect 158 candidates to find one already-known site center, and the model missed the two benchmark sites that matter most.

A separate generalized-Arizona rerun does not rescue the comparison. With 82 labels and 1,104 / 2,824 patch crops, its held-out AP is 0.000, TP is 0, selected candidates are 889 over 169.18 km² (5.25 FP/km²), and negative controls are 12.14 FP/km². The 3/9 site recall at 50 m is all seed sites and is not evidence at that candidate density. Both runs are negative.

### ADAF

- 0.5 m lidar relief, Ireland.
- HRNet and Faster R-CNN variants; about 10k labeled features.
- Open code (Apache-2.0) and released weights.
- Classes (barrows, ringforts, enclosures) are relevant, but the model was not run on Arizona in this pilot. No transfer result is claimed.
- ADAF's 0.5 m inputs are twice the resolution of this pilot's 1 m DEM. That is a plausible reason for part of the performance gap, not an excuse for the pilot's ranking failure.

### Q2000

- 1 m lidar hillshade, Maya lowlands.
- ArcGIS deep-learning package; about 0.91 precision on held-out regions, as reported.
- External validation on G-LiHT; no field confirmation.
- Requires ArcGIS Pro; not run here.
- The reported precision is far above this pilot's 0.006. Different landscape, labels, and target classes; the comparison is a warning, not a benchmark.

## 3. Differences in method

| Dimension | Sakai 2024 | This pilot |
|---|---|---|
| Sensor | 10 cm RGB aerial | 1 m lidar DEM derivatives |
| Signal | Surface contrast | Microtopography (LRM, hillshade, slope) |
| Labels | Known geoglyph locations, crop expansion | Weak site centers, crop expansion |
| Label count | 10 crops per feature, 25 local negatives | 10 crops per feature, 25 local negatives |
| Model | Pretrained CNN | ResNet-18 + EfficientNet-B0 U-Net |
| Output | 5 m probability map | 5 m probability grid + ranked candidates |
| Scale | 629 km² | 34.66 km² held-out; separate 2,988-tile native screen, not a precision-validated statewide run |
| Verification | 303 field-confirmed | 0 field-confirmed; 16 unreviewed packets |
| Screening | 1,200 hours | 0 analyst hours recorded |
| Openness | Data/software restricted | Code/eval in-repo; weights pending |

The shared idea is label-efficient crop expansion: turn a few known features into many positive crops and local negatives, then screen a probability map. The pilot adopted that idea but applied it to weak centers and a much smaller, noisier label set.

## 4. Why this is not a parity claim

- Sakai et al. field-confirmed 303 geoglyphs. This pilot confirmed nothing in the field.
- Sakai et al. used 10 cm imagery; this pilot used 1 m DEMs, which smooth small stone rings.
- Sakai et al. screened 629 km²; this pilot screened 34.66 km² of held-out AOIs.
- Sakai et al. had 1,200 screening hours; this pilot has 0 recorded analyst hours.
- This pilot's AP is 0.00287, its Rank I precision is 0.0, and its false-positive rate is 4.53/km².

The only defensible claims are architectural: the pipeline is open, end-to-end, and reproducible; it uses lidar terrain instead of RGB; it has explicit FP/km² and screening-ratio gates; and it reports its failure. Those are engineering properties, not archaeological results.

## 5. What would make a fair future comparison

1. Manual structure polygons for 60-120 features, with 10% double annotation.
2. Hard-negative mining from the observed false positives.
3. A pre-registered threshold selected on fold 1 and evaluated once on fold 0.
4. 0.5 m lidar products where QL1 data exist.
5. An analyst-reviewed verification packet with recorded minutes.
6. A held-out region outside Arizona, evaluated zero-shot and after fine-tuning.
7. Field confirmation with permits and tribal/SHPO coordination.

Until then, the correct summary is: **Sakai et al. demonstrated a field-confirmed screening pipeline; this pilot demonstrates an open scaffold and a negative result.**
