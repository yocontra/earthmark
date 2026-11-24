# Sensitivity and release policy

This project handles archaeological locations. The default is to withhold precise coordinates for anything that is not already published by an authoritative source. The current registry enforces that default for all 16 candidates; this document states the policy, the current state, and the review required before any change.

## 1. Policy

| Class | Meaning | Public treatment |
|---|---|---|
| **Known public site** | Location already published by a government source, Wikipedia, or a public site guide (e.g. Circlestone, Cane Spring Hilltop Ruins) | Name and approximate area may be shown; coordinates may be shown if the source already publishes them |
| **Restricted site** | User-visited, culturally sensitive, or otherwise not for publication (e.g. Queen Valley) | Region/county only; no coordinates, no map, no packet images that reveal location |
| **New candidate** | Detector output not yet reviewed | Unreviewed shortlisted candidate; no coordinates, no map, no claim |
| **New candidate, reviewed** | L2/L3 desk review plus tribal/SHPO consultation | Publication decision recorded in `review/SIGNOFF.md`; coordinates only if approved |

New-site coordinates are withheld until tribal and SHPO review. Field verification is out of scope. The repository must not become a shortcut around AZSITE access controls, and no AZSITE data is present.

## 2. Current state

### Site registry

- `data/private/sites.parquet` contains 709 records with precise coordinates where available. It is gitignored.
- `data/sites/sites_public.geojson` contains 709 records with coordinates rounded to 0.1° and a `location_withheld` flag.
- One record is marked `sensitivity = restricted`: Queen Valley.
- 75 records are marked `verified = true` because a coordinate exists (3 seed sites, 72 Wikipedia pages). This is **coordinate presence**, not archaeological verification.

### Findings registry

The registry is now gated correctly.

- `data/findings/findings.gpkg` and `findings.parquet` contain 16 candidates.
- All 16 are marked `public = false` and `sensitive = true`.
- `reviewer` is empty for all 16; `screening_minutes` is 0 for all 16.
- `data/findings/public_findings.json` contains **zero** findings.
- The public `web/dist` build is intentionally empty of finding pages until review.
- The private review build (`web/build.py --include-restricted --out review/web`) contains the full atlas and must not be deployed.
- `verification_level = L1_lidar` was assigned because lidar images exist, not because an analyst reviewed the location.

This is a sensitivity gate, not a bug. The 16 candidates are within roughly 0.9-2.2 km of the known Circlestone ring, so even approximate locality is sensitive. They remain withheld until an analyst reviews the packets and the operator signs `review/SIGNOFF.md`.

The release gate only audits coordinates for entries with `sensitive = true`. Because all 16 are now `true`, the gate actively checks for leaks. It still does not decide whether a record *should* be public, whether `L1_lidar` was earned, or whether a reviewer exists; those are operator-review responsibilities.

## 3. What the release gate checks

`earthmark release-check`:

- reads `data/findings/findings.parquet` (or `.gpkg`);
- requires a `sensitive` column;
- for every `sensitive = true` record, searches README, `docs/*.md`, and `web/dist` text for its latitude/longitude at 4-7 decimal places;
- checks `public_findings.json` for coordinates on sensitive records;
- checks for forbidden artifacts and external trackers;
- checks the README's inspiration count, comparison tokens, and field-confirmation caveat.

It does **not** check whether a `public = true` record should be private, whether an `L1_lidar` label was earned, or whether a reviewer exists. Those are operator-review responsibilities, recorded in `review/SIGNOFF.md`.

## 4. Current release posture

1. All 16 Circlestone-area candidates are withheld: `public = false`, `sensitive = true`.
2. `public_findings.json` is empty; no coordinates are exposed.
3. The public `web/dist` build contains no finding pages until review.
4. The private review build is for the operator only; never deploy it.
5. `earthmark release-check` audits the withheld coordinates and passes.

Before changing any flag:

1. An analyst must complete the packet notes, record screening minutes, and sign the review.
2. For any new site, tribal/SHPO consultation must occur before publication.
3. The operator updates `public`/`sensitive`, rebuilds `web/dist`, and reruns `earthmark release-check`.
4. The decision and rationale go into `review/SIGNOFF.md`.

## 5. Publication rules

- Use "candidate" or "potential earthwork", never "discovery".
- Say "desk-verified" only when an analyst has actually recorded observations. The current packets are "L1 desk packets, review pending".
- Do not imply field confirmation or archaeological validation.
- State the field-confirmation gap against Sakai et al. (2024) wherever results are compared.
- Keep Queen Valley restricted even if its coordinates appear in a public source.
- Attribute USGS 3DEP and The National Map; do not redistribute Instagram images.
- Do not publish any image whose extent reveals a withheld coordinate. This includes hillshade crops, satellite panels, and overlays.

## 6. If the operator overrides the policy

An override must be explicit and written down. Record:

- which finding IDs are affected;
- the new public/private state;
- who approved it and on what authority;
- whether tribal/SHPO consultation occurred;
- the date and the exact commit.

Then update this document and `review/SIGNOFF.md`. A verbal or chat-only approval is not sufficient for a public release.
