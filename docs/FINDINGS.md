# Findings registry

**Status: 16 unreviewed shortlisted candidates. No finding is L2 or L3. No analyst has signed off. Review is pending.**

The registry is a triage artifact, not a list of discoveries. Every record is a model candidate with an automatically generated lidar packet. The `verification_level = L1_lidar` value means the packet contains lidar renderings; it does not mean a human confirmed the feature. The `reviewer` field is empty and `screening_minutes` is 0 for all 16 records.

## 1. What is in the registry

| Field | Value |
|---|---|
| Total candidates | 16 |
| AOI | Circlestone only |
| Rank I | 2 |
| Rank II | 5 |
| Rank III | 9 |
| Type | `unknown_structure` for all 16 |
| L2 corroborated | 0 |
| L3 reviewed | 0 |
| Analyst-reviewed | 0 |
| Field-confirmed | 0 |

No packets were generated for Cane Spring or Queen Valley. Those AOIs have candidates (80 and 122 respectively) but they were not written to the findings registry.

## 2. Candidates

Distances are to the known Circlestone ring, used as a benchmark. No coordinates are reproduced. The ring is a known public site; the candidates are not.

| Finding | Rank | Final | Patch | U-Net | Distance to ring |
|---|---|---|---|---|---|
| circlestone-00000 | I | 0.685 | 0.597 | 0.890 | 1,934 m |
| circlestone-00001 | I | 0.661 | 0.565 | 0.885 | 884 m |
| circlestone-00002 | II | 0.605 | 0.622 | 0.565 | 1,365 m |
| circlestone-00003 | II | 0.584 | 0.596 | 0.557 | 1,359 m |
| circlestone-00004 | II | 0.559 | 0.593 | 0.481 | 1,322 m |
| circlestone-00005 | II | 0.556 | 0.601 | 0.450 | 2,201 m |
| circlestone-00006 | II | 0.546 | 0.580 | 0.466 | 1,775 m |
| circlestone-00007 | III | 0.541 | 0.586 | 0.436 | 2,030 m |
| circlestone-00008 | III | 0.540 | 0.598 | 0.403 | 2,227 m |
| circlestone-00009 | III | 0.536 | 0.585 | 0.421 | 2,042 m |
| circlestone-00010 | III | 0.533 | 0.625 | 0.319 | 1,996 m |
| circlestone-00011 | III | 0.531 | 0.559 | 0.466 | 1,837 m |
| circlestone-00012 | III | 0.515 | 0.600 | 0.317 | 2,026 m |
| circlestone-00013 | III | 0.515 | 0.565 | 0.398 | 1,997 m |
| circlestone-00014 | III | 0.509 | 0.592 | 0.315 | 2,042 m |
| circlestone-00015 | III | 0.498 | 0.574 | 0.322 | 2,082 m |

The closest candidate is 884 m from the ring. The highest-scored candidate is 1,934 m away. None is a detection of Circlestone. All 16 cluster at 0.5-2.2 km from the ring, which is consistent with the model scoring terrain texture rather than the enclosure.

## 3. What the packets contain

Each directory under `data/verification/` has:

- `lidar_1m_hs315.jpg`, `lidar_1m_hs45.jpg`, `lidar_1m_lrm.jpg`, `lidar_1m_slope.jpg`;
- `satellite.jpg` (USGS The National Map Orthoimagery, same extent);
- `overlay.png` (hillshade plus probability heatmap and candidate circle);
- `patch_probability.png`;
- `context.json` (scores, rank, elevation, slope, distance to nearest known site);
- `notes.md` (model summary, alternative explanations, empty analyst fields).

The packets are generated, not reviewed. The notes say "Analyst observations: to be completed".

## 4. Sensitivity

All 16 records are withheld: `public = false`, `sensitive = true`, and `public_findings.json` contains zero findings. The public website build is intentionally empty until review. The private review build (`web/build.py --include-restricted`) shows the full atlas and must not be deployed.

This is the correct default. The 16 candidates are within roughly 0.9-2.2 km of the known Circlestone ring, and they are unreviewed. Do not set them public or reuse the packet images in a public presentation until the operator signs `review/SIGNOFF.md` and, for any new site, tribal/SHPO consultation is complete. See [`SENSITIVITY.md`](SENSITIVITY.md).

## 5. Benchmark sites, not findings

These are known sites used for evaluation; they are not new claims from this pilot.

| Site | Source | Outcome |
|---|---|---|
| Circlestone | Seed coordinate; Instagram post | Missed; nearest candidate 884 m, top candidate 1,934 m |
| Cane Spring Hilltop Ruins | Seed coordinate; Instagram post | Candidate 11 m from seed, Rank III, score 0.533; one-to-one matched label is the Instagram compound |
| Queen Valley | User-visited; restricted | Missed; nearest candidate 408 m, Rank III, score 0.476 |

## 6. How a candidate becomes a finding

The intended path is:

1. **L0 candidate**: model only.
2. **L1 lidar**: visible in at least two lidar renderings/resolutions; geometry consistent; natural/modern alternatives considered.
3. **L2 corroborated**: L1 plus satellite/context corroboration and a public-record check.
4. **L3 reviewed**: operator/expert review plus a publication decision; new-site publication requires tribal/SHPO consultation.

The current 16 records have only the files for L1. They have not passed the L1 judgement. Promotion requires an analyst to fill in the notes, record minutes, and sign the review.

## 7. Reproducing the packets

```bash
uv run earthmark infer --aoi circlestone
uv run earthmark findings verify --limit 200
```

The generator writes the GeoPackage, Parquet, and `public_findings.json`. It does not review them.
