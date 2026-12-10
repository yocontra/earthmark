# Model card: Earthmark Arizona patch + U-Net pilot

## Model details

| Field | Value |
|---|---|
| Model name | Earthmark Arizona pilot (`az_patch_fold0` + `az_unet_fold0`) |
| Version | 0.1.0, pilot |
| Type | Two-stage candidate detector: image classifier + semantic segmentation |
| Stage A | ResNet-18 (ImageNet pretrained), one logit, input 3×112×112 |
| Stage B | EfficientNet-B0 U-Net (ImageNet encoder), input 3×512×512, one heatmap channel |
| Input | Three normalized terrain bands: 10 m local relief model, hillshade 315°, slope |
| Output | 5 m candidate probability grid, ranked candidate points, U-Net heatmap |
| Fusion | `0.7 × patch_score + 0.3 × unet_score` |
| Training hardware | Apple M2 Max, MPS, float32 |
| Framework | PyTorch 2.5+, timm, segmentation_models_pytorch, albumentations |
| Checkpoints | `runs/az_patch_fold0/best.pt`, `runs/az_unet_fold0/best.pt` (local only, not yet published) |
| License | Apache-2.0 for code and weights |

## Intended use

- Research screening of public 1 m lidar terrain for possible earthworks.
- Generating a ranked queue of places for a human analyst to inspect.
- Reproducing and critiquing a label-efficient detection pipeline.
- Teaching and methods development in lidar archaeology.

The intended user is a researcher or analyst with GIS experience who understands the difference between a candidate and a verified site.

## Out-of-scope use

- Field survey replacement, cultural-resource management decisions, or regulatory compliance.
- Determining age, cultural affiliation, function, or significance.
- Publishing new-site coordinates without tribal/SHPO review.
- Screening at statewide or national scale without revalidation.
- Detecting structures smaller than about 5 m or features with no terrain expression (petroglyphs, cliff dwellings, surface artifact scatters).
- Any use where a false negative would cause harm or a false positive would trigger an unpermitted site visit.

## Training data

- 47 weak labels: 43 OSM records, 3 seed sites, and 1 Instagram post.
- The wider 709-record registry includes NRHP and Wikipedia records, but none fell inside the pilot AOIs.
- Labels are points, not polygons. Type is inherited and often `unknown_structure`.
- 624 positive 112 m crops and 1,600 negative crops (10 positive / 25 negative sampling per feature).
- 107 positive 512 m chips and 321 negative chips.
- Folds: 2-4 train, 1 validate, 0 test. Test sites forced into fold 0; no chip within 1 km of a test site appears in training.
- No manual structure polygons, no manual negative polygons, no AZSITE data.

## Evaluation data

- Four held-out records from three physical locations in fold 0: Circlestone, Cane Spring, Queen Valley, and the Instagram Cane Spring compound (0 m duplicate of the Cane Spring seed).
- Three 1.5 km-buffer AOIs covering 34.66 km².
- Matching: one-to-one within `max(15 m, 0.5 × feature diameter)`.
- Threshold 0.5, selected before the final test run.

## Metrics

### Validation (fold 1)

| Stage | Metric | Value |
|---|---|---|
| Patch | AP | 0.883 (optimistic; cross-fold leakage) |
| Patch | Accuracy | 0.877 |
| Patch | Loss | 0.306 |
| U-Net | AP | 0.347 (last epoch; best-checkpoint value not recorded) |
| U-Net | Dice | 0.180 (last epoch) |
| U-Net | Loss | 0.158 (last epoch) |

### Held-out test (fold 0, 4 records / 3 locations, 34.66 km²)

| Metric | Value |
|---|---|
| AP | 0.00287 |
| Precision | 0.00633 |
| Recall | 0.25 |
| F1 | 0.0123 |
| TP / FP / FN | 1 / 157 / 3 |
| FP/km² | 4.53 (corrected; stored artifact says 17.44 with a 9 km² denominator) |
| Site detection within 50 m | 0.50 |
| Rank I precision | 0.0 |
| Suggestions per matched label | 158 |
| Bootstrap 95% CI, recall | 0.00-0.75 |

### Per-site outcome

| Site | Nearest candidate | Top candidate | Outcome |
|---|---|---|---|
| Circlestone | 884 m | 1,934 m | missed |
| Cane Spring | 11 m, Rank III | 461 m, Rank I | localized but badly ranked |
| Queen Valley | 408 m, Rank III | 1,381 m, Rank I | missed |

### Generalization run (separate checkpoint, final and negative)

A second model was trained on 82 labels (fold 0 = 12), 1,104 positive / 2,824 negative patch crops, and 217 positive / 651 negative chips. It is not the checkpoint described by the pilot metrics above.

| Metric | Value |
|---|---|
| Patch validation AP | 0.889 (10 epochs) |
| U-Net validation | AP 0.198, Dice 0.096 (3-epoch bounded run) |
| Held-out test area | 169.18 km² (Tucson + 3 seed sites) |
| Test ground truth | 9 features |
| Candidates / selected at 0.55 | 1,001 / 889 |
| AP | 0.000 |
| TP / precision / recall | 0 / 0 / 0 |
| FP/km² | 5.25 |
| Site recall within 50 m | 3/9, all seed sites; top-10 TP 0 |
| Negative controls | 744 candidates over 61.28 km² = 12.14 FP/km² |

The 3/9 proximity result is not evidence: all hits are seed sites and the candidate density is 5.25/km². The generalized model is not usable.

## Limitations

- **Cross-fold leakage.** Several OSM way and NRHP IDs 36-82 m apart were split across folds; 137 positive crops contain cross-fold features. Patch validation AP 0.883 is optimistic.
- **Patch test AP 0.921 is not detection.** It is driven by 5 Perry Mesa OSM features; seed-site patch probabilities are 0.13-0.40.
- Validation AP overstates detection performance by orders of magnitude.
- The U-Net did not learn useful localization (Dice 0.180, last epoch).
- 157 false positives at the operating threshold; Rank I precision 0.0.
- Four test records from three locations, duplicated at Cane Spring; CIs are wide.
- `evaluate_run` used all 47 labels for fold-0 runs; only the 4-record / 34.66 km² subset is a fair held-out number.
- 1 m terrain smooths small stone features; the Circlestone ring is faint.
- The ranker is relative and uncalibrated.
- No analyst review, no L2/L3 verification, no field confirmation.
- The pilot had no hard-negative mining or manual structure labels. The later native pass added two audited negative batches but no verified field positives. No precision-validated statewide screen and no cross-state evaluation.
- A follow-up audit added 100 m physical-site grouping, cross-split crop rejection, fold/AOI-filtered ground truth, stack-derived area, best-epoch metrics, 50 m dedupe, manual-low-confidence sigma, and lattice-aware overlays. The metrics in this card predate the fix and have not been recomputed; they are the historical pilot result, not a post-fix evaluation.
- The generalized model was measured and is negative: AP 0.000, zero true positives, 5.25 FP/km², and 12.14 FP/km² on negative controls. It is not usable.
- Training and test AOIs are few and geographically similar; cross-state generalization is unknown.
- The model can learn site-context cues from weak center labels instead of structure shape.

## Ethical considerations

- Archaeological sites are sensitive. Publishing coordinates can enable looting and damage.
- The 16 generated candidates are near a known site. All are withheld (`public=false`, `sensitive=true`); the public site build is intentionally empty until review. The private review build must not be deployed.
- Tribal consultation and SHPO review are required before any new-site publication.
- The model is not a substitute for Indigenous knowledge or professional archaeological judgement.
- False positives can send people to culturally sensitive places. False negatives can create a false sense of completeness.
- The pilot uses public records that may contain errors and colonial categories. Type labels should not be treated as cultural ascriptions.

## Bias and failure modes

- Terrain bias: the model was trained mostly on Perry Mesa and tested on three other AOIs; performance on other geology is unknown.
- Label bias: NRHP and OSM records over-represent accessible, documented, and non-restricted places.
- Size bias: 1 m pixels and 112 m crops favor structures of roughly 10-100 m.
- Score bias: the ranker favors textural complexity, which occurs in natural rock and modern ground disturbance.
- Verification bias: no analyst reviewed the packets, so "L1" is a file-existence label, not a quality label.

## Environmental impact

Training ran locally on Apple MPS: 10 patch epochs and 25 U-Net epochs on 1,160 crops and 187 chips. This is a small pilot, not a large compute run. Inference on three AOIs took about 100-130 seconds each.

## Citation and contact

Cite the repository via [`CITATION.cff`](../CITATION.cff). The pilot has no paper or DOI. For questions, open an issue on the repository once it is public. Do not send sensitive coordinates by email or issue.

## License

Code and model weights: Apache-2.0. Documentation and figures: CC BY 4.0. Source data: per provider (USGS public domain, OSM ODbL, Wikipedia CC BY-SA, Instagram not redistributed).

## Hi-res (0.5 m) stage

See [hires/README.md](hires/README.md). The hi-res structure-boundary model is implemented but
not proven: manual sample/training/held-out polygons, QL1 at Cane Spring, GPU SSL,
and field review are outstanding. No 0.5 m accuracy, held-out, transfer, or
discovery claim is made. `runs/hires/*/acceptance.json` is the authority.
