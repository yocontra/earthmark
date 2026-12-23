# Arizona Discovery Findings

Public findings from the Earthmark v2 Arizona scan: a resumable coarse-to-fine discovery run over 9 priority corridors using 0.5 m 3DEP lidar terrain and NAIP aerial imagery, with a locked dual-stream proposer (`proposer_soup_a80`, `0.8 * run11 + 0.2 * run12`), a local 3B VLM critic (`run8`), a deterministic physics/GIS veto stack, and a sealed evidence ledger.

> **Verification caveat.** A candidate that is unmatched against our public site index is a **hypothesis**, not a confirmed undiscovered site. Each candidate remains unverified until qualified archaeologists and the appropriate state/tribal heritage authorities review it and conduct a field check. Remote-sensing geometry alone cannot establish cultural origin, age, or significance.

## Executive summary

The 9-corridor Arizona scan covered `2,187` tiles (`109.73 km²` of 0.5 m lidar footprint) and produced, after cross-corridor deduplication:

- `441` deduplicated novel candidates (unmatched against the preserved public site index)
- `14` deduplicated public known-site confirmations (within the 150 m known-match radius)
- `75` high-confidence candidates (`critic_arch_prob >= 0.80`)
- `2` restricted-index matches, withheld and reported **in aggregate only** — no restricted site names or coordinates appear in this report

This document presents `25` auditable 6-panel plates in three groups:

1. **14 top unmatched archaeological discoveries** — highest-priority novel candidates for satellite imagery and field review.
2. **8 blind public known-site confirmations** — public sites recovered by the blind proposer/critic pipeline, shown as a calibration check.
3. **3 audited modern / natural false positives** — anomalies that ranked as candidates but were identified as modern or agricultural features during audit and are excluded from archaeological claims.

## 9-corridor scan summary

Read directly from `runs_v2/az_scan_*/discoveries.json` and `runs_v2/az_statewide_explorer/discoveries_combined.json`.

| Corridor | Tiles | Area (km²) | Coarse hits | Novel candidates* | Known confirmations* | High-confidence* | Restricted redacted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agua Fria | 806 | 40.44 | 331 | 131 | 9 | 17 | 2 |
| Casa Grande | 150 | 7.53 | 10 | 6 | 0 | 3 | 0 |
| Homolovi | 200 | 10.04 | 113 | 137 | 7 | 23 | 0 |
| Montezuma Castle | 150 | 7.53 | 27 | 14 | 0 | 1 | 0 |
| Pueblo La Plata | 81 | 4.06 | 35 | 11 | 4 | 1 | 0 |
| Tonto Pilot | 150 | 7.53 | 98 | 0 | 0 | 0 | 0 |
| Verde Valley | 250 | 12.54 | 88 | 164 | 0 | 34 | 0 |
| Walnut Canyon | 150 | 7.53 | 1 | 1 | 0 | 1 | 0 |
| Wupatki | 250 | 12.54 | 99 | 23 | 0 | 1 | 0 |
| **Pre-dedupe sum** | **2,187** | **109.73** | **802** | **487** | **20** | **81** | **2** |
| **Statewide deduplicated** | **2,187** | **109.73** | — | **441** | **14** | **75** | **2** |

Footnotes:

- Area is `cells × (448 px stride × 0.5 m)² = cells × 0.050176 km²`; per-row areas are rounded, while the exact footprint is `109.734912 km²`. Tonto Pilot completed with `196` critic rejections and `0` surviving novel candidates; corridor runs also recorded `77` error-state tiles in total, which contribute to the footprint but not to candidate counts.
- `*` Per-corridor counts are from each `az_scan_<corridor>/discoveries.json` summary and are **before** cross-corridor deduplication. The statewide deduplicated totals (`441` novel, `14` known, `75` high-confidence, `2` restricted redacted) come from `discoveries_combined.json`; per-scan high-confidence counts sum to `81`.
- `High-confidence` means the critic archeology probability is `>= 0.80`.

## How to read the 6-panel plates

Each plate is a dark-theme diagnostic rendering used by the critic and for human audit. Panels are arranged 2 rows × 3 columns:

| Panel | Row/column | What it shows | What to look for |
| --- | --- | --- | --- |
| **Fixed-Metric LRM 6 m** | top-left | Local Relief Model at a fixed 6 m metric scale, with terrain trend removed | Closed micro-relief rings, rectangular walls, terraces, and mounds that stand out from the surrounding terrain |
| **Chiba Red Relief** | top-middle | Red-relief composite of slope and positive/negative openness | Raised rims and ridges versus depressions; a coherent ring/rectangle is stronger evidence than a single noisy edge |
| **Multi-Azimuth Hillshade** | top-right | Hillshade blended across multiple sun directions | Continuous walls, corners, roomblock edges, and terraces without directional shadow bias |
| **NAIP RGB** | bottom-left | Aerial optical imagery (or an `Unavailable` card when NAIP was not retrieved) | Whether the feature is visible in color imagery; LiDAR-only expressions may be invisible under vegetation, soil, or lighting |
| **Ground-Return Support Density** | bottom-middle | Lidar ground-return density in points/m² | Whether the anomaly is supported by real ground returns rather than interpolation across voids; sparse support lowers confidence |
| **Detrended Radial Cross-Section** | bottom-right | Detrended relief (m) versus radial distance (m) from the candidate center | Symmetric rim/berm peaks around a central low or platform; closure and rim relief summarize whether the feature is a closed enclosure |

Scores quoted below are read from the scan discoveries:

- **proposer** — dual-stream proposer probability (terrain + aerial where available; terrain-only when NAIP is missing)
- **critic** — local 3B VLM critic archeology probability
- **combined** — `proposer × critic` (rounded to 3 decimals here)
- **morphology metrics** — measured terrain evidence from the same record: `max |Δz|` (maximum peak-to-center vertical relief), mean rim relief, closure ratio, mean slope, ground-return support density, and elevation.

---

## Section 1 — Top Unmatched Archaeological Discoveries (14 plates)

These are novel candidates (unmatched against the public site index). Descriptions are **morphological assessments**, not confirmation of archaeological status. Each has direct external-imagery links for independent review.

### r016896_c001791__c000 — Agua Fria: massive rectilinear stone pueblo

- **WGS84:** `(34.2005, -112.071828)` · elevation `1,090.9 m` · class `compound` · radius `22.0 m`
- **Scores:** proposer `0.915` · critic `0.71` · combined `0.650`
- **Morphology:** Massive ~25 m × 40 m multi-room rectilinear stone pueblo on the canyon rim, invisible in NAIP RGB (LiDAR-only expression). Closed relief anomaly with `max |Δz| = 2.477 m`, mean rim relief `1.456 m`, closure `1.00`, mean slope `7.16°`, and `64.2 pts/m²` ground-return support. Strong candidate for masonry roomblock walls; top-priority field and archaeologist check.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.2005,-112.071828&t=k) · [Google Earth](https://earth.google.com/web/@34.2005,-112.071828,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.2005,-112.071828&z=17&b=imagery)

![r016896_c001791__c000](docs/findings/plates/r016896_c001791__c000.png)

### r016897_c001792__c000 — Agua Fria: ~20 m × 20 m multi-room masonry pueblo

- **WGS84:** `(34.201595, -112.069337)` · elevation `1,126.8 m` · class `enclosure` · radius `17.5 m`
- **Scores:** proposer `0.910` · critic `0.86` · combined `0.782`
- **Morphology:** ~20 m × 20 m multi-room masonry pueblo with adjacent outlier mounds; invisible in NAIP RGB. Compact closed enclosure with `max |Δz| = 1.414 m`, mean rim relief `0.965 m`, closure `1.00`, mean slope `6.24°`, and `95.2 pts/m²` ground-return support. Pairs with the roomblock `r016897_c001792__c001` about 70 m east.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.201595,-112.069337&t=k) · [Google Earth](https://earth.google.com/web/@34.201595,-112.069337,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.201595,-112.069337&z=17&b=imagery)

![r016897_c001792__c000](docs/findings/plates/r016897_c001792__c000.png)

### r016897_c001792__c001 — Agua Fria: rectilinear stone compound / roomblock

- **WGS84:** `(34.201723, -112.068554)` · elevation `1,126.8 m` · class `enclosure` · radius `14.0 m`
- **Scores:** proposer `0.435` · critic `0.86` · combined `0.374`
- **Morphology:** Rectilinear stone compound / roomblock roughly 70 m east of `r016897_c001792__c000`. Lower-amplitude but still closed anomaly (`max |Δz| = 0.769 m`, mean rim relief `0.377 m`, closure `0.94`, mean slope `2.55°`) with `66.3 pts/m²` support. Consistent with a satellite roomblock or masonry compound associated with the adjacent pueblo; moderate proposer score and high critic probability motivate inspection.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.201723,-112.068554&t=k) · [Google Earth](https://earth.google.com/web/@34.201723,-112.068554,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.201723,-112.068554&z=17&b=imagery)

![r016897_c001792__c001](docs/findings/plates/r016897_c001792__c001.png)

### r017075_c001886__c000 — Montezuma Castle: terraced hilltop complex

- **WGS84:** `(34.563239, -111.842829)` · elevation `956.0 m` · class `enclosure` · radius `15.8 m`
- **Scores:** proposer `0.870` · critic `0.71` · combined `0.617`
- **Morphology:** Multi-room rectilinear complex crowning a concentrically terraced hilltop; LiDAR-only plate with `NAIP RGB Unavailable`. Very strong relief (`max |Δz| = 6.903 m`, mean rim relief `2.881 m`, closure `1.00`, mean slope `11.43°`) and `83.5 pts/m²` support. Priority satellite imagery and field check to distinguish archaeological terracing/walls from other hillslope construction or natural benches.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.563239,-111.842829&t=k) · [Google Earth](https://earth.google.com/web/@34.563239,-111.842829,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.563239,-111.842829&z=17&b=imagery)

![r017075_c001886__c000](docs/findings/plates/r017075_c001886__c000.png)

### r017075_c001886__c001 — Montezuma Castle: western terraced wing

- **WGS84:** `(34.563233, -111.843231)` · elevation `956.0 m` · class `enclosure` · radius `6.1 m`
- **Scores:** proposer `0.657` · critic `0.86` · combined `0.565`
- **Morphology:** Western terraced wing of the same hilltop complex as `r017075_c001886__c000` (about 40 m west). Lower-amplitude enclosed anomaly (`max |Δz| = 1.371 m`, mean rim relief `0.562 m`, closure `0.88`, mean slope `8.10°`) with `113.1 pts/m²` support. Likely part of the same multi-terrace complex; evaluate jointly with the summit plate.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.563233,-111.843231&t=k) · [Google Earth](https://earth.google.com/web/@34.563233,-111.843231,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.563233,-111.843231&z=17&b=imagery)

![r017075_c001886__c001](docs/findings/plates/r017075_c001886__c001.png)

### r016895_c001789__c000 — Agua Fria: multi-room stone masonry pueblo on canyon rim

- **WGS84:** `(34.198175, -112.075817)` · elevation `1,102.9 m` · class `enclosure` · radius `17.1 m`
- **Scores:** proposer `0.661` · critic `0.71` · combined `0.469`
- **Morphology:** Multi-room stone masonry pueblo on the canyon rim, invisible in NAIP RGB. Closed anomaly with `max |Δz| = 3.066 m`, mean rim relief `1.013 m`, closure `0.94`, mean slope `5.42°`, and `56.2 pts/m²` support. Coherent raised perimeter is consistent with masonry pueblo walls; verify on satellite imagery and in the field.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.198175,-112.075817&t=k) · [Google Earth](https://earth.google.com/web/@34.198175,-112.075817,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.198175,-112.075817&z=17&b=imagery)

![r016895_c001789__c000](docs/findings/plates/r016895_c001789__c000.png)

### r016894_c001781__c000 — Agua Fria: raised rectilinear masonry lookout / promontory structure

- **WGS84:** `(34.196311, -112.096588)` · elevation `974.3 m` · class `enclosure` · radius `13.0 m`
- **Scores:** proposer `0.669` · critic `0.71` · combined `0.475`
- **Morphology:** Raised ~12 m rectilinear masonry lookout or promontory structure. Strong relief (`max |Δz| = 5.342 m`, mean rim relief `2.482 m`, closure `1.00`, mean slope `11.75°`) with `49.3 pts/m²` support. High vertical expression and steep rim make it a strong candidate for a built stone feature; field check needed to separate from natural rock outcrop or historic construction.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.196311,-112.096588&t=k) · [Google Earth](https://earth.google.com/web/@34.196311,-112.096588,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.196311,-112.096588&z=17&b=imagery)

![r016894_c001781__c000](docs/findings/plates/r016894_c001781__c000.png)

### r016911_c001798__c001 — Agua Fria: rectangular masonry outlier roomblock

- **WGS84:** `(34.230454, -112.053338)` · elevation `1,089.0 m` · class `enclosure` · radius `12.4 m`
- **Scores:** proposer `0.578` · critic `0.71` · combined `0.411`
- **Morphology:** Rectangular masonry outlier roomblock across the canyon from a known pueblo. Closed, coherent rim (`max |Δz| = 2.349 m`, mean rim relief `1.025 m`, closure `1.00`, mean slope `5.71°`) with `59.8 pts/m²` support. Plausible outlying roomblock; candidate remains unmatched in the public index.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.230454,-112.053338&t=k) · [Google Earth](https://earth.google.com/web/@34.230454,-112.053338,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.230454,-112.053338&z=17&b=imagery)

![r016911_c001798__c001](docs/findings/plates/r016911_c001798__c001.png)

### r016892_c001778__c000 — Agua Fria: rectilinear cellular stone enclosure on canyon rim

- **WGS84:** `(34.191456, -112.10311)` · elevation `828.5 m` · class `enclosure` · radius `16.1 m`
- **Scores:** proposer `0.476` · critic `0.71` · combined `0.338`
- **Morphology:** Rectilinear cellular stone enclosure on the canyon rim. Moderately strong rim (`max |Δz| = 2.260 m`, mean rim relief `0.759 m`, closure `0.75`, mean slope `9.17°`) with `43.7 pts/m²` support. Partial closure (`0.75`) may reflect erosional gaps or a cellular wall layout; lower proposer score requires field verification.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.191456,-112.10311&t=k) · [Google Earth](https://earth.google.com/web/@34.191456,-112.10311,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.191456,-112.10311&z=17&b=imagery)

![r016892_c001778__c000](docs/findings/plates/r016892_c001778__c000.png)

### r016913_c001799__c000 — Agua Fria: stone enclosure on undisturbed canyon rim bench

- **WGS84:** `(34.234679, -112.051351)` · elevation `1,078.7 m` · class `enclosure` · radius `13.6 m`
- **Scores:** proposer `0.404` · critic `0.71` · combined `0.287`
- **Morphology:** Stone enclosure on an undisturbed canyon rim bench. Closed anomaly (`max |Δz| = 2.064 m`, mean rim relief `1.058 m`, closure `1.00`, mean slope `5.38°`) with `57.8 pts/m²` support. Low proposer score but a coherent closed rim; age and cultural origin remain undetermined without field inspection.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.234679,-112.051351&t=k) · [Google Earth](https://earth.google.com/web/@34.234679,-112.051351,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.234679,-112.051351&z=17&b=imagery)

![r016913_c001799__c000](docs/findings/plates/r016913_c001799__c000.png)

### r016890_c001781__c000 — Agua Fria: isolated raised masonry/earthwork platform

- **WGS84:** `(34.187101, -112.094482)` · elevation `1,118.4 m` · class `enclosure` · radius `12.3 m`
- **Scores:** proposer `0.362` · critic `0.71` · combined `0.257`
- **Morphology:** Isolated ~15 m × 15 m raised masonry or earthwork platform on a flat open mesa top. Subtle relief (`max |Δz| = 0.637 m`, mean rim relief `0.258 m`, closure `0.62`, mean slope `2.35°`) on very dense ground returns (`131.2 pts/m²`). Low vertical expression is consistent with a low platform but also plausible as a natural bench edge; requires field check.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.187101,-112.094482&t=k) · [Google Earth](https://earth.google.com/web/@34.187101,-112.094482,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.187101,-112.094482&z=17&b=imagery)

![r016890_c001781__c000](docs/findings/plates/r016890_c001781__c000.png)

### r017300_c002374__c000 — Homolovi / Winslow: curvilinear hilltop enclosure

- **WGS84:** `(35.020103, -110.649784)` · elevation `1,481.7 m` · class `enclosure` · radius `27.3 m`
- **Scores:** proposer `0.399` · critic `0.86` · combined `0.343`
- **Morphology:** Curvilinear hilltop enclosure in undisturbed desert scrub near Homolovi / Winslow. Closed rim (`max |Δz| = 3.182 m`, mean rim relief `1.292 m`, closure `0.94`, mean slope `7.13°`) with `20.7 pts/m²` support. Critic probability `0.86` despite a lower proposer score; verify against natural drainage or rock-ring formation.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=35.020103,-110.649784&t=k) · [Google Earth](https://earth.google.com/web/@35.020103,-110.649784,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=35.020103,-110.649784&z=17&b=imagery)

![r017300_c002374__c000](docs/findings/plates/r017300_c002374__c000.png)

### r016922_c001803__c000 — Pueblo La Plata: transverse defensive masonry neck-wall

- **WGS84:** `(34.252558, -112.043147)` · elevation `1,080.5 m` · class `enclosure` · radius `18.5 m`
- **Scores:** proposer `0.165` · critic `0.71` · combined `0.117`
- **Morphology:** Transverse defensive masonry neck-wall cutting cliff-to-cliff across a narrow mesa spur at Pueblo La Plata. High-relief anomaly (`max |Δz| = 14.610 m`, mean rim relief `4.025 m`, interior relief `3.881 m`, closure `0.94`, mean slope `6.17°`) with `47.6 pts/m²` support. The large `max |Δz|` likely includes the cliff edges spanned by the wall. Very low proposer score (`0.165`) despite a strong morphological prior; targeted archaeological inspection recommended.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.252558,-112.043147&t=k) · [Google Earth](https://earth.google.com/web/@34.252558,-112.043147,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.252558,-112.043147&z=17&b=imagery)

![r016922_c001803__c000](docs/findings/plates/r016922_c001803__c000.png)

### r016896_c001778__c000 — Agua Fria: circular ring-berm enclosure

- **WGS84:** `(34.199987, -112.101885)` · elevation `1,028.6 m` · class `enclosure` · radius `12.7 m`
- **Scores:** proposer `0.490` · critic `0.71` · combined `0.348`
- **Morphology:** Circular ring-berm enclosure with closed, steep rim (`max |Δz| = 3.870 m`, mean rim relief `2.215 m`, closure `1.00`, mean slope `12.49°`) and `67.4 pts/m²` support. **Honest ambiguity:** a circular earthen ring in this Arizona rangeland setting could be a historic earthen stock tank as plausibly as a prehistoric stone ring; it should not be interpreted as archaeological without field and archival confirmation.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.199987,-112.101885&t=k) · [Google Earth](https://earth.google.com/web/@34.199987,-112.101885,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.199987,-112.101885&z=17&b=imagery)

![r016896_c001778__c000](docs/findings/plates/r016896_c001778__c000.png)

---

## Section 2 — Blind Public Known-Site Confirmations (8 plates)

These candidates were discovered blind by the proposer and critic, then matched after the fact to public labels in the preserved v1 site catalog within the `150 m` match radius. They serve as a live calibration check that the pipeline recovers real public sites from the same terrain evidence.

### r016896_c001776__c000 — Agua Fria: public known site (unnamed)

- **WGS84:** `(34.199879, -112.106815)` · elevation `1,073.4 m` · class `enclosure` · radius `23.1 m`
- **Scores:** proposer `0.930` · critic `0.86` · combined `0.800`
- **Public match:** unnamed public archaeological site (within `150 m` match radius)
- **Morphology:** Closed enclosure anomaly with strong rim (`max |Δz| = 2.887 m`, mean rim relief `1.680 m`, closure `1.00`, mean slope `6.66°`) and `73.4 pts/m²` support. Highest combined score among the known-site confirmations.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.199879,-112.106815&t=k) · [Google Earth](https://earth.google.com/web/@34.199879,-112.106815,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.199879,-112.106815&z=17&b=imagery)

![r016896_c001776__c000](docs/findings/plates/r016896_c001776__c000.png)

### r016892_c001794__c000 — Agua Fria: public known site (unnamed)

- **WGS84:** `(34.19256, -112.063517)` · elevation `1,140.5 m` · class `enclosure` · radius `22.0 m`
- **Scores:** proposer `0.920` · critic `0.86` · combined `0.791`
- **Public match:** unnamed public archaeological site (within `150 m` match radius)
- **Morphology:** Closed enclosure anomaly with coherent rim (`max |Δz| = 1.745 m`, mean rim relief `1.261 m`, closure `1.00`, mean slope `5.84°`) and dense support (`82.6 pts/m²`).
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.19256,-112.063517&t=k) · [Google Earth](https://earth.google.com/web/@34.19256,-112.063517,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.19256,-112.063517&z=17&b=imagery)

![r016892_c001794__c000](docs/findings/plates/r016892_c001794__c000.png)

### r016922_c001807__c000 — Pueblo La Plata: public known site (`Pueblo La Plata`)

- **WGS84:** `(34.25182, -112.033355)` · elevation `1,114.9 m` · class `compound` · radius `26.5 m`
- **Scores:** proposer `0.916` · critic `0.86` · combined `0.788`
- **Public match:** `Pueblo La Plata` (public site, within `150 m` match radius)
- **Morphology:** Compound anomaly matching public Pueblo La Plata, with strong closed rim (`max |Δz| = 4.268 m`, mean rim relief `2.041 m`, closure `1.00`, mean slope `7.41°`) and `76.9 pts/m²` support.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.25182,-112.033355&t=k) · [Google Earth](https://earth.google.com/web/@34.25182,-112.033355,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.25182,-112.033355&z=17&b=imagery)

![r016922_c001807__c000](docs/findings/plates/r016922_c001807__c000.png)

### r016893_c001794__c000 — Agua Fria: public known site (unnamed)

- **WGS84:** `(34.194382, -112.06382)` · elevation `1,135.1 m` · class `compound` · radius `19.1 m`
- **Scores:** proposer `0.869` · critic `0.86` · combined `0.748`
- **Public match:** unnamed public archaeological site (within `150 m` match radius)
- **Morphology:** Compound enclosure anomaly with closed rim (`max |Δz| = 1.858 m`, mean rim relief `0.902 m`, closure `1.00`, mean slope `7.28°`) and `93.9 pts/m²` support.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.194382,-112.06382&t=k) · [Google Earth](https://earth.google.com/web/@34.194382,-112.06382,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.194382,-112.06382&z=17&b=imagery)

![r016893_c001794__c000](docs/findings/plates/r016893_c001794__c000.png)

### r016905_c001781__c000 — Agua Fria: public known site (unnamed)

- **WGS84:** `(34.218717, -112.095824)` · elevation `1,067.5 m` · class `compound` · radius `17.9 m`
- **Scores:** proposer `0.866` · critic `0.71` · combined `0.615`
- **Public match:** unnamed public archaeological site (within `150 m` match radius)
- **Morphology:** Compound anomaly with closed rim (`max |Δz| = 1.377 m`, mean rim relief `0.784 m`, closure `1.00`, mean slope `7.20°`) and `87.9 pts/m²` support.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.218717,-112.095824&t=k) · [Google Earth](https://earth.google.com/web/@34.218717,-112.095824,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.218717,-112.095824&z=17&b=imagery)

![r016905_c001781__c000](docs/findings/plates/r016905_c001781__c000.png)

### r016898_c001797__c000 — Agua Fria: public known site (fieldhouse mounds, unnamed)

- **WGS84:** `(34.204446, -112.055805)` · elevation `1,149.4 m` · class `enclosure` · radius `11.9 m`
- **Scores:** proposer `0.674` · critic `0.86` · combined `0.580`
- **Public match:** unnamed public archaeological site (within `150 m` match radius)
- **Morphology:** Low-amplitude anomaly consistent with a pair of circular stone fieldhouse mounds. Subtle measurements (`max |Δz| = 0.652 m`, mean rim relief `0.088 m`, closure `0.25`, mean slope `2.76°`) reflect the low, broken mound rims; the public match supports interpretation as a subtle habitation feature.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.204446,-112.055805&t=k) · [Google Earth](https://earth.google.com/web/@34.204446,-112.055805,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.204446,-112.055805&z=17&b=imagery)

![r016898_c001797__c000](docs/findings/plates/r016898_c001797__c000.png)

### r016912_c001798__c000 — Agua Fria: public known site (unnamed)

- **WGS84:** `(34.23128, -112.055638)` · elevation `1,031.8 m` · class `enclosure` · radius `16.3 m`
- **Scores:** proposer `0.546` · critic `0.71` · combined `0.387`
- **Public match:** unnamed public archaeological site (within `150 m` match radius)
- **Morphology:** Closed enclosure anomaly with strong rim (`max |Δz| = 4.361 m`, mean rim relief `1.773 m`, closure `1.00`, mean slope `9.36°`) and `70.5 pts/m²` support.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.23128,-112.055638&t=k) · [Google Earth](https://earth.google.com/web/@34.23128,-112.055638,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.23128,-112.055638&z=17&b=imagery)

![r016912_c001798__c000](docs/findings/plates/r016912_c001798__c000.png)

### r016920_c001810__c000 — Pueblo La Plata corridor: public known site (unnamed)

- **WGS84:** `(34.248105, -112.02579)` · elevation `1,133.6 m` · class `enclosure` · radius `13.3 m`
- **Scores:** proposer `0.428` · critic `0.71` · combined `0.304`
- **Public match:** unnamed public archaeological site (within `150 m` match radius)
- **Morphology:** Subtle low-relief enclosure (`max |Δz| = 0.802 m`, mean rim relief `0.273 m`, closure `0.81`, mean slope `2.75°`) with dense support (`116.1 pts/m²`). Recovered and matched to a public unnamed site.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.248105,-112.02579&t=k) · [Google Earth](https://earth.google.com/web/@34.248105,-112.02579,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.248105,-112.02579&z=17&b=imagery)

![r016920_c001810__c000](docs/findings/plates/r016920_c001810__c000.png)

---

## Section 3 — Audited Modern / Natural False Positives (3 plates)

These anomalies passed the automated proposer/critic gates but were audited and identified as modern or agricultural features. They are documented here as false positives and are **excluded** from archaeological claims. Their plates remain useful for inspecting model failure modes.

### r017103_c001860__c000 — Verde Valley: modern gravel/aggregate quarry spoil pile

- **WGS84:** `(34.618536, -111.907856)` · elevation `984.8 m` · class `compound` · radius `19.6 m`
- **Scores:** proposer `0.795` · critic `0.71` · combined `0.565`
- **Morphology and audit:** Closed high-relief anomaly (`max |Δz| = 5.139 m`, mean rim relief `3.174 m`, closure `1.00`, mean slope `10.20°`, `72.1 pts/m²` support). Strong proposer score, but context/imagery audit identifies an untagged modern gravel/aggregate quarry spoil pile. Excluded as a modern false positive.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=34.618536,-111.907856&t=k) · [Google Earth](https://earth.google.com/web/@34.618536,-111.907856,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=34.618536,-111.907856&z=17&b=imagery)

![r017103_c001860__c000](docs/findings/plates/r017103_c001860__c000.png)

### r017303_c002350__c000 — Homolovi / Winslow: BNSF railroad yard tracks

- **WGS84:** `(35.026089, -110.709606)` · elevation `1,483.2 m` · class `compound` · radius `24.9 m`
- **Scores:** proposer `0.717` · critic `0.71` · combined `0.509`
- **Morphology and audit:** Low-relief linear-to-compound anomaly (`max |Δz| = 1.063 m`, mean rim relief `0.332 m`, closure `0.88`, mean slope `2.25°`) with sparse ground-return support (`16.0 pts/m²`). Audited as modern BNSF railroad yard tracks. Excluded as a modern false positive.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=35.026089,-110.709606&t=k) · [Google Earth](https://earth.google.com/web/@35.026089,-110.709606,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=35.026089,-110.709606&z=17&b=imagery)

![r017303_c002350__c000](docs/findings/plates/r017303_c002350__c000.png)

### r016268_c002004__c000 — Casa Grande: stacked agricultural material / farm rows

- **WGS84:** `(32.934146, -111.545671)` · elevation `433.9 m` · class `compound` · radius `18.4 m`
- **Scores:** proposer `0.814` · critic `0.87` · combined `0.708`
- **Morphology and audit:** Compound anomaly with a high critic score (`0.87`) and combined score (`0.708`); `max |Δz| = 0.747 m`, mean rim relief `0.477 m`, closure `0.81`, mean slope `6.36°`, `70.1 pts/m²` support. Audited as stacked agricultural material / farm rows along an irrigated field boundary. Excluded as a modern agricultural false positive.
- **Imagery:** [Google Maps Satellite](https://www.google.com/maps?q=32.934146,-111.545671&t=k) · [Google Earth](https://earth.google.com/web/@32.934146,-111.545671,1200a,800d,35y,0h,0t,0r) · [CalTopo](https://caltopo.com/map.html#ll=32.934146,-111.545671&z=17&b=imagery)

![r016268_c002004__c000](docs/findings/plates/r016268_c002004__c000.png)

---

## Ethical notes, redaction, and verification

- **Unmatched does not mean undiscovered or confirmed.** A novel candidate is a remote-sensing hypothesis. Confirmation requires review by qualified archaeologists and coordination with the appropriate state and tribal heritage authorities (for Arizona, AZSITE / Arizona State Museum, the State Historic Preservation Office, and tribal THPOs). Field visits require the relevant permits and landowner/tribal permissions.
- **Redaction of restricted sites.** The scan encountered `2` matches against restricted-index sites (reported as an aggregate count only). No restricted site names, identifiers, or coordinates are reproduced in this report or in `README.md`; restricted matches were withheld during aggregation.
- **Modern and natural look-alikes.** Rectilinear and circular relief anomalies can be caused by historic stock tanks, agricultural terracing/stacked farm material, quarry spoil, railroad grades, or natural rock and drainage patterns; the three audited false positives above are examples. The plates are evidence for expert review, not archaeological determinations.
- **Coordinates are candidate tile centers.** Published WGS84 coordinates are tile-level candidate centers for verification, not legal site boundaries or precise feature extents. Radar/lidar signatures and coordinates should not be treated as authoritative until field-verified.
- **Scores are decision aids.** Proposer, critic, and combined scores rank candidates for review; they are not calibrated probabilities that a feature is an archaeological site.

## Provenance and reproduction

- Per-corridor scan outputs: `runs_v2/az_scan_<corridor>/discoveries.json` (9 corridors). Statewide aggregation: `runs_v2/az_statewide_explorer/discoveries_combined.json`.
- Scan geometry and model configuration: `0.5 m` lidar tiles (`512 px`, `448 px` stride = `224 m` step, `EPSG:32612`), terrain backbone `convnext_small`, aerial backbone `resnet18`, local `mlx` critic, `150 m` known-site match radius, corridor coarse/fine thresholds between `0.085` and `0.20`.
- Rendering: 6-panel plates (`Fixed-Metric LRM 6 m`, `Chiba Red Relief`, `Multi-Azimuth Hillshade`, `NAIP RGB`, `Ground-Return Support Density`, `Detrended Radial Cross-Section`) were rendered by the Earthmark Stage 3 critic plate pipeline; the `25` public plates in `docs/findings/plates/` are reproductions of the audited candidates.

```bash
# Example reproduction shape (paths are local, gitignored runs_v2/data_v2 roots)
earthmark scan-az --proposer-checkpoint <checkpoint> --out-dir runs_v2/az_statewide
earthmark build-report --scan-dir runs_v2/az_scan_agua_fria --scan-dir runs_v2/az_scan_casa_grande \
  --scan-dir runs_v2/az_scan_homolovi --scan-dir runs_v2/az_scan_montezuma_castle \
  --scan-dir runs_v2/az_scan_pueblo_la_plata --scan-dir runs_v2/az_scan_tonto_pilot \
  --scan-dir runs_v2/az_scan_verde_valley --scan-dir runs_v2/az_scan_walnut_canyon \
  --scan-dir runs_v2/az_scan_wupatki --out runs_v2/az_statewide_explorer
```
