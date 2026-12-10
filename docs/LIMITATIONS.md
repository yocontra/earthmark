# Limitations

This is a list of reasons not to trust the pilot beyond its narrow evidence. It is deliberately longer than the results section.

## 0. Harness audit: validation and patch-test numbers are not generalization

A post-run audit found defects in the evaluation harness. These are not cosmetic:

- **Cross-fold leakage.** Several OSM way and NRHP IDs 36-82 m apart were assigned to different folds. Because the split keyed on site ID rather than spatial proximity, near-duplicate records ended up on both sides of the train/validation boundary. 137 positive crops contain features that also appear in another fold.
- **Patch validation AP 0.883 is optimistic.** The leaky near-duplicates make the validation set easier than it looks.
- **Patch test AP 0.921 is not a detection result.** It is driven by 5 Perry Mesa OSM features; the seed-site patch probabilities are only 0.13-0.40. The model can fit training-site crops without finding the benchmark rings.
- **`evaluate_run` used all 47 labels for fold-0 runs.** That denominator includes training-site labels and caps recall. Only the 4-record subset over 34.66 km² is a fair held-out number.
- **U-Net metrics are last-epoch.** The reported AP 0.347 and Dice 0.180 are final-epoch values; the best-checkpoint metrics were not recorded.
- **The test set double-counts Cane Spring.** The seed and Instagram labels are 0 m apart; 4 records represent 3 physical locations.

A follow-up audit added 100 m physical-site grouping, cross-split crop rejection, fold/AOI-filtered ground truth, stack-derived area, best-epoch metrics, 50 m dedupe, manual-low-confidence sigma, and lattice-aware overlays. The pilot numbers in this repository predate the fix and have not been recomputed. They remain the historical negative result, not a post-fix evaluation.

## 1. The labels are weak site centers, not structures

The 47 training labels are points: 43 OSM records, 3 seed sites, and 1 Instagram-derived point. A point usually marks a site centroid or a convenient record coordinate, not a wall, mound, or enclosure. It can be tens of meters from the visible structure, and for large sites it can fall in empty ground. The wider 709-record registry includes NRHP and Wikipedia records, but none of those fell inside the pilot AOIs.

Consequences:

- Positive 112 m crops are "somewhere near a known site", not "contains this structure".
- The 20 m Gaussian target is broader than many structures, so pixel-level localization is not meaningful.
- Type labels are inherited from noisy records; 45 of 47 are `unknown_structure`.
- There are no structure polygons and no negative polygons. The plan's object-level evaluation was not possible.

The README's language follows from this: the model detects candidate terrain, not archaeological features.

## 2. The test set is tiny

Four held-out records from **three physical locations**, one-to-one matched, 34.66 km². The Cane Spring seed and Instagram records are 0 m apart. The bootstrap 95% CI for recall is 0.00-0.75. A single different match would move recall from 0.25 to 0.50. This is not a stable estimate of performance, and it is not a basis for a statewide claim.

Cane Spring and its Instagram duplicate describe the same place. One-to-one matching can only count one of them, which is why `recall_within_30m = 0.50` but `recall = 0.25` is not a contradiction. It is a measurement artifact of a too-small, duplicated label set.

## 3. Validation scores are misleading

Patch validation AP is 0.883, but held-out AP is 0.00287. The gap has several causes:

- Patch AP scores individual crops; detection AP scores ranked candidates across a landscape.
- Positive crops are sampled around the same weak centers used to build the positives, so the classifier can learn site-context cues rather than structure shape.
- Fold separation is by feature, but near-duplicate sites 36-82 m apart landed in different folds, so validation is not independent.
- The patch classifier was validated on 560 crops from 11 features, not on independent sites.

The U-Net validation AP is 0.347 and Dice 0.180, and those are last-epoch values. Localization did not work.

## 4. 1 m resolution is marginal for stone rings

The Circlestone ring is visible in the 1 m LRM, but faintly and at low contrast. Small stone alignments, low walls, and shallow mounds can disappear in a 1 m DEM. The pipeline has a PDAL path to 0.5 m products, but no 0.5 m DEM was built for this pilot. The plan's "inspect preview.png and switch to 0.5 m if needed" test was not completed as a documented decision.

Structures smaller than about 5 m are out of scope. The model's 112 m crop and 1 m pixels cannot resolve them reliably.

## 5. False positives are the dominant output

At threshold 0.5, 157 of 158 selected candidates are false positives on the four-label test. The false-positive rate is 4.53 per km² against a gate of 2 per km². Rank I precision is 0.0. The top-scoring false positives (0.753, 0.699, 0.688) are indistinguishable from the top true positive by score.

Likely causes include:

- natural rock outcrops and lava edges;
- modern berms, stock tanks, fencelines, and roads;
- agricultural terracing and drainage;
- repeated circular/rectangular geology;
- an uncalibrated fusion of patch and U-Net scores.

In the pilot, hard-negative mining was planned but not run and the 500-chip negative set does not exist. The later native pass added two audited negative batches, but there is still no verified positive field set.

## 6. The ranker is not calibrated

Rank I is the top 10% of candidates by score. On a 16-candidate AOI that means 2 Rank I boxes; on a 158-candidate test it means 23. The rank labels are relative, not absolute, and do not correspond to a probability of archaeology. The best true positive at Cane Spring scores 0.533 and ranks III, while false positives score 0.753. A reviewer using Rank I as a triage queue would miss the only localization success.

## 7. The screening ratio is far worse than prior work

The pilot produced 158 suggestions per matched label. Sakai et al. (2024) reported roughly 36 suggestions per promising Nazca candidate, with 303 field-confirmed geoglyphs. The comparison is not apples-to-apples (different sensors, targets, and verification), but even on its own terms the pilot's triage efficiency is poor. It does not meet the ≤20 suggestions per finding gate.

## 8. No human review has been recorded

The 16 findings are **unreviewed shortlisted candidates**. Their `verification_level = L1_lidar` was assigned because lidar renderings exist. The packet notes still contain "Analyst observations: to be completed". `reviewer` is empty and `screening_minutes` is 0 for all 16.

There are no L2 or L3 findings. No public record was checked per candidate. No tribal or SHPO archaeologist reviewed the locations. The `review/SIGNOFF.md` gate has not been signed.

## 9. Public/private classification is conservative, but review is still absent

All 16 current candidates are withheld (`public = false`, `sensitive = true`), and `public_findings.json` is empty. The public website build is intentionally empty until review; the private review build contains the full atlas and must not be deployed.

That is the right default, but it is not a substitute for review. No analyst has recorded observations, no reviewer has signed off, and no tribal/SHPO consultation has occurred. The 16 coordinates must stay private until `review/SIGNOFF.md` is signed. See [`SENSITIVITY.md`](SENSITIVITY.md).

## 10. Baselines are incomplete or weak

- Random scores are a sanity check, not a method.
- Classical Hough circles produced 600 false positives on the fair test and AP 0. They are not a competitive baseline.
- DINOv2 is now a valid negative: 58 scored, 7 selected, 7 false positives, 0 true positives, AP 0.000. That does not make it a success; it means this probe did not discriminate. A tuned probe might behave differently.
- ADAF was not run. Q2000 was not run. No external model transfer was tested.
- The pilot has no hard-negative or active-learning baseline. The later native pass added two audited negative batches, but still has no verified positive field set.

## 11. Scale claims are design targets, not results

The code has a statewide coarse-to-fine path and 3DEP acquisition for other states. The pilot trained on 47 weak labels from 4 AOIs and evaluated on 3; a separate native 1 m pass processed 2,988 unique Arizona tile footprints. No state has a precision-validated screen, and no other state was screened. Statements about 50-state applicability describe the interface, not demonstrated accuracy.

## 12. Generalization is negative

The generalized-Arizona run is final and negative. It used terrain for 13 AOIs, a 709-record registry filtered to 248 targets, and 82 labels (fold 0 = 12), yielding 1,104 positive / 2,824 negative patch crops and 217 positive / 651 negative chips.

- Patch validation AP: 0.889 (10 epochs).
- U-Net: bounded to 3 epochs by executor time; validation AP 0.198, Dice 0.096.
- Held-out test: 9 ground-truth features over 169.18 km² (Tucson + Circlestone, Cane Spring, Queen Valley), 1,001 candidates, 889 selected at 0.55.
- AP 0.000, TP 0, precision 0, recall 0, 5.25 FP/km².
- Site recall within 50 m is 3/9, but all three are the seed sites and the candidate density is 5.25/km². Proximity is not evidence at that density. Top-10 TP is 0.
- Negative controls: 744 candidates over 61.28 km² = 12.14 FP/km².

The generalized model is not usable. Both the pilot and the general run are negative results. No working Arizona, Maya, or 50-state detector is claimed, and cross-state evaluation was not run. Do not infer national performance from these runs.

## 13. Verification is desk-only

No site was visited. Satellite absence is not disproof, and satellite presence is not confirmation of archaeological origin. Lidar can reveal modern and natural shapes that look exactly like earthworks. Field verification requires landowner permission, tribal coordination, and SHPO permitting; none was obtained.

Sakai et al.'s 303 field-confirmed geoglyphs are stronger evidence than anything in this repository. No parity is claimed.

## 14. Data-quality and licensing caveats

- The NRHP location service is noisy: categories include buildings and structures, and many records are not archaeology.
- OSM archaeology tags are inconsistent and may duplicate NRHP records.
- Wikipedia coordinates can be settlement centroids rather than site locations.
- Instagram captions are not authoritative and images are not redistributed.
- AZSITE data is restricted and was not used.
- The USGS DEM is public domain but its QL varies by project; the pilot assumed QL1 for the named projects based on metadata.
- The satellite panels use USGS orthoimagery; image dates vary and may not show subsurface features.

## 15. What would change the conclusion

Not a larger inference run. The minimal credible next step is:

1. Manually annotate 60-120 structure polygons and 600-1,000 negative chips, with 10% double annotation.
2. Rebuild crops and chips from manual geometry.
3. Mine hard negatives from the 157 observed false positives.
4. Re-run fold-0 evaluation once, with a pre-registered threshold selected on fold 1.
5. Have an analyst complete the verification packets and record minutes.
6. Resolve the public/private flags before any publication.

Until those happen, the detector is a scaffold and the 16 packets are unreviewed candidates.

## Hi-res (0.5 m) stage

See [hires/README.md](hires/README.md). The hi-res structure-boundary model is implemented but
not proven: manual sample/training/held-out polygons, QL1 at Cane Spring, GPU SSL,
and field review are outstanding. No 0.5 m accuracy, held-out, transfer, or
discovery claim is made. `runs/hires/*/acceptance.json` is the authority.
