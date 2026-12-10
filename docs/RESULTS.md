# Results

The Arizona pilot is a **negative result**. The pipeline runs end to end, but the detector does not separate held-out site centers from false positives, does not rank them usefully, and misses two of the three benchmark sites by hundreds of meters.

All numbers below come from artifacts in `runs/`, `data/labels/`, `data/patches/index.parquet`, and `data/chips/index.parquet`. Where an artifact contains a known denominator error, both the stored value and the corrected value are reported.

Those large run/data artifacts are local-only and gitignored; the small acceptance JSONs shipped with this repository are under `docs/artifacts/`. To rerun the pipeline, the public 3DEP/NAIP sources and local label exports must be fetched again.

## 1. Data actually used

| Item | Value |
|---|---|
| AOIs configured | 15 |
| AOIs with terrain built | 13 at the time of writing |
| Test AOIs | 3 (Circlestone, Cane Spring, Queen Valley), 1.5 km buffers |
| Test area, three stacks | 34.66 km² |
| Site registry | 709 records (406 NRHP, 229 OSM, 71 Wikipedia, 3 seed) |
| Weak label features | 47 |
| Label types | 45 unknown, 1 circular enclosure, 1 rectangular compound |
| Manual structure polygons | 0 |
| Negative polygons | 0 |
| Positive patch crops | 624 |
| Negative patch crops | 1,600 |
| Positive context chips | 107 |
| Negative context chips | 321 |
| Held-out seed labels | 4 (3 physical locations) |

The four held-out labels are the Circlestone seed, Cane Spring seed, Queen Valley seed, and the Instagram-derived rectangular compound at Cane Spring. The Instagram label and the Cane Spring seed are 0 m apart and describe the same place; one-to-one matching can only count one of them. The four labels therefore represent **three physical locations**, not four independent sites.

A separate generalization run is final and negative; see section 7. Every pilot number below uses the 47-label set.

## 2. Training metrics

Folds 2-4 train (1,160 patch crops; 187 chips), fold 1 validates (560 patch crops; 165 chips). Fold 0 is untouched.

| Stage | Epochs | Best epoch | Train loss | Validation |
|---|---|---|---|---|
| Patch ResNet-18 | 10 | 9 | 0.234 | AP 0.883 (optimistic; cross-fold leakage) |
| Context U-Net | 25 run (30 max) | 16 | 0.498 | last-epoch AP 0.347, Dice 0.180; best-epoch metrics not recorded |

The patch validation AP is not a detection metric. Positives are crops sampled around weak site centers, so the model sees the same terrain context in training and validation crops. The 0.883 is further inflated by near-duplicate sites split across folds (see section 3).

The U-Net metrics above are **last-epoch** values. The checkpoint was selected at epoch 16, but the training harness reported the final epoch's metrics in `runs/az_unet_fold0/metrics.json` and `runs/metrics.json`. The best-checkpoint AP and Dice are not recorded. This is a model-card defect, not a reason to trust the last-epoch numbers more.

## 3. Held-out detection, four records / three locations

Run: `runs/patch_unet_test`. Operating threshold 0.5. Match radius `max(15 m, 0.5 × feature diameter)`.

| Metric | Value |
|---|---|
| Candidates scored | 218 |
| Selected at threshold | 158 |
| Ground-truth labels | 4 |
| True positives | 1 |
| False positives | 157 |
| False negatives | 3 |
| Average precision | 0.00287 |
| Precision | 0.00633 |
| Recall | 0.25 |
| F1 | 0.0123 |
| Recall within 30 m | 0.50 |
| Recall within 50 m | 0.50 |
| Site detection within 50 m | 0.50 |
| FP/km², stored artifact | 17.44 |
| **FP/km², corrected area** | **4.53** |
| Rank I count | 23 |
| Rank I precision | 0.0 |
| Suggestions per matched label | 158 |
| Bootstrap 95% CI, recall | 0.00-0.75 |
| Bootstrap 95% CI, site detection | 0.00-0.75 |

The stored run used `area_km2 = 9.0`. The three 1.5 km-buffer AOI stacks cover 34.66 km²; 157 / 34.66 = 4.53. The stored `17.44` is an artifact of the wrong denominator and is not used in the README or website.

The distinction between `recall = 0.25` and `recall_within_30m = 0.50` matters. Two of the four labels have *some* candidate within 30 m, but one-to-one matching assigns only one true positive. Cane Spring's candidate is 11 m from the seed but ranks III; the matched label is the paired Instagram compound label. The unknown-structure seed is left unmatched.

### Patch-level test AP and harness audit

The patch classifier's fold-0 crop AP is 0.921. This is not a detection result and it is not evidence of generalization:

- It is driven by 5 Perry Mesa OSM features, not by the benchmark rings.
- The seed-site patch probabilities are only 0.13-0.40, which is consistent with the candidate-level misses.
- Several OSM way and NRHP IDs 36-82 m apart were split across folds; 137 positive crops contain features that also appear in another fold. This is train-validation leakage, so the validation AP 0.883 is optimistic.
- `evaluate_run` evaluated fold-0 runs against all 47 labels, which caps recall and mixes train-site labels into the test denominator. The 4-label subset and 34.66 km² area are the only fair held-out numbers in this report.
- The U-Net's reported metrics are last-epoch, not best-checkpoint.

A follow-up audit added 100 m physical-site grouping, cross-split crop rejection, fold/AOI-filtered ground truth, stack-derived area, best-epoch metrics, 50 m dedupe, manual-low-confidence sigma, and lattice-aware overlays. These fixes were not used to recompute the pilot numbers above. The 0.883 validation AP, 0.921 patch-test AP, and candidate metrics are the pre-fix historical result. The generalized run is final and negative; see section 7.

## 4. Per-site outcome

| Site | Label | Nearest candidate | Top-scored candidate | Outcome |
|---|---|---|---|---|
| Circlestone | circular enclosure | 884 m (Rank I, score 0.661) | 1,934 m (Rank I, score 0.685) | missed |
| Cane Spring | rectangular compound / unknown | 11 m (Rank III, score 0.533) | 461 m (Rank I, score 0.753) | localized, badly ranked |
| Queen Valley | unknown structure | 408 m (Rank III, score 0.476) | 1,381 m (Rank I, score 0.688) | missed |

For Queen Valley, the highest-scored candidate is 1,381 m away; the nearest is 408 m. Neither is a detection. For Cane Spring, the nearest candidate is on the compound but scores below unrelated terrain 461 m away.

The Cane Spring anomaly is instructive: the model can put a box on a real compound, then bury it in Rank III while scoring unrelated terrain higher. The ranker is not calibrated to archaeology.

## 5. Findings registry

`findings verify` produced 16 candidates, all in the Circlestone AOI, ranks I (2), II (5), and III (9). There are no packets for Cane Spring or Queen Valley. All 16 are **unreviewed shortlisted candidates** with an `L1_lidar` desk packet; `reviewer` is empty and `screening_minutes` is 0. All 16 are withheld (`public = false`, `sensitive = true`); `public_findings.json` is empty and the public site build has no finding pages. There are no L2 or L3 findings.

All 16 are 884-2,227 m from the known Circlestone ring. The closest is 884 m; the highest-scored is 1,934 m. None is a detection of the ring. See [`FINDINGS.md`](FINDINGS.md) for the full table.

## 6. Baselines

### Fair comparison: same 4 records / 3 locations, 34.66 km²

| Baseline | AP | False positives | Note |
|---|---|---|---|
| Random | 0.000 | 25 | sanity check |
| Classical Hough circles | 0.000 | 600 | circles on LRM/hillshade; unusable precision |
| DINOv2 + probe | 0.000 | 7 | valid negative: 58 scored, 7 selected, 0 TP |
| Patch + U-Net | 0.00287 | 157 | this pilot |

### Why the original fold-0 baseline runs are excluded

The first baseline runs (`runs/baseline_random`, `runs/baseline_classical`, `runs/baseline_dino`) evaluated fold 0 against all 47 weak labels and 160.2 km². That denominator includes training-site labels and caps recall, so those numbers are not comparable to the 4-label seed test. They are retained as artifacts for provenance and are not used for headline comparisons.

DINOv2 was re-run after a chip-metadata fix. On the fair 4-label set it produced 58 scored candidates, 7 selected, 7 false positives, and 0 true positives (AP 0.000). It is a valid negative, not a broken run. Its low false-positive count reflects a conservative probe, not detection skill.

## 7. Generalization run (final, negative)

Run: `runs_general/generalization.json` and `runs_general/generalization.md`. Separate checkpoints from the pilot. The follow-up audit fixes were active for this run.

| Item | Value |
|---|---|
| General labels | 82 (fold 0 = 12) |
| Patch crops | 1,104 positive / 2,824 negative (13 features produced fewer than 16 positives) |
| Context chips | 217 positive / 651 negative |
| Patch validation AP | 0.889 (10 epochs; best epoch 6) |
| U-Net validation | AP 0.198, Dice 0.096; bounded to 3 epochs by executor time (best epoch 2) |
| Test area | 169.18 km² (Tucson + Circlestone, Cane Spring, Queen Valley) |
| Test ground truth | 9 features |
| Candidates / selected at 0.55 | 1,001 / 889 |
| AP | 0.000 |
| TP / FP / FN | 0 / 889 / 9 |
| Precision / recall | 0.000 / 0.000 |
| FP/km² | 5.25 |
| Site recall within 50 m | 3 of 9 (all three are seed sites) |
| Top-10 TP | 0 |
| Negative controls | 744 candidates over 61.28 km² = 12.14 FP/km² |

The 3/9 site recall is not evidence of detection. All three hits are the seed sites already used to define the benchmark, no NRHP test site is within 586 m, and the screen emits 5.25 candidates/km². At that density a 50 m proximity is geometrically cheap. The top-10 ranked candidates contain zero true positives.

The U-Net was capped at 3 epochs because longer attempts exceeded the executor time window; the weak U-Net is part of the result, not a hidden tuning failure. The negative-control false-positive rate (12.14/km²) is worse than the pilot's corrected 4.53/km².

**Conclusion:** the generalized model is not usable. Both the pilot and the general run are negative results. No working Arizona, Maya, or 50-state detector is claimed.

## 8. Error patterns

The error gallery in `runs/patch_unet_test/error_gallery/` is dominated by high-scoring false positives:

| Rank | Candidate | Score | Location |
|---|---|---|---|
| 1 | cane_spring-00000 | 0.753 | Cane Spring AOI |
| 2 | cane_spring-00001 | 0.699 | Cane Spring AOI |
| 3 | queen_valley-00000 | 0.688 | Queen Valley AOI |
| 4 | circlestone-00000 | 0.685 | Circlestone AOI |
| 5 | cane_spring-00002 | 0.682 | Cane Spring AOI |

The same candidates appear as the top findings. High model confidence is not evidence of archaeology in this pilot.

## 9. What cannot be reported

- No precision or recall on manual structure polygons: none exist.
- No field confirmation: no site was visited.
- No L2/L3 verification: no analyst completed a packet, no public record was checked per candidate, and no tribal/SHPO consultation occurred.
- No precision-validated statewide candidate rate: the legacy coarse-to-fine pass was not run statewide. A separate native 1 m pass processed 2,988 unique tiles; its output is a candidate queue, not a validated precision estimate.
- No usable generalization: the general run is negative (AP 0.000, 0 TP, 5.25 FP/km²; 12.14 FP/km² on negative controls). Cross-state evaluation was not run.
- The 0.5 m hi-res structure-polygon model was trained (iter1) and failed; it is not usable. See `docs/hires/README.md`.
- No calibrated probability: scores are ranking scores, not probabilities that a candidate is archaeological.

## 10. Verdict

The pilot supports one conclusion: the end-to-end scaffold works, and the model plus weak labels do not. The generalized run confirms the negative: AP 0.000, zero true positives, 5.25 false positives/km², and 12.14 FP/km² on negative controls. The next step is not a larger screen. It is manual annotation of 60-120 structure polygons, hard-negative mining on the observed false positives, and a re-run of the held-out evaluation. Until then, the detector should not be used on new terrain, and the 16 existing packets should remain unpublished.

## Hi-res (0.5 m) stage

See [hires/README.md](hires/README.md). The hi-res structure-boundary model is implemented but
not proven: manual sample/training/held-out polygons, QL1 at Cane Spring, GPU SSL,
and field review are outstanding. No 0.5 m accuracy, held-out, transfer, or
discovery claim is made. `runs/hires/*/acceptance.json` is the authority.
