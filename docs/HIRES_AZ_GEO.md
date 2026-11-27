# Arizona hi-res orthoimagery

Native-resolution satellite/ortho context for the hi-res AOIs. Acquisition is
implemented by `scripts/fetch_hires_az.py`; the full source audit and measured
comparisons are in `runs/hires/source_audit/sat_az/REPORT.md`.

## Source decision

**Adopted: AZGeo 2023 NAIP 30 cm** —
`https://azgeo.az.gov/arcgis/rest/services/imagery/NAIP2023/ImageServer`.

| Field | Value |
|---|---|
| Provider | Arizona Geographic Information Council (AZGeo) / Arizona State Land Department, hosting USDA FSA NAIP |
| Native GSD | 0.300 m (catalog `LowPS=0.3`, export measured 0.2999-0.3003 m) |
| Acquisition | per AOI, 2023-06-14 to 2023-10-16 (from source tile name) |
| Bands | 4 (R, G, B, NIR) |
| License | Public domain, U.S. Government work (17 U.S.C. §105) |
| License URL | https://www.usgs.gov/centers/eros/science/usgs-eros-archive-aerial-photography-naip-imagery |
| Terms | NAIP has no restriction on reuse, derivatives or redistribution. |

No public source sharper than 0.30 m covers the priority AOIs. The current
`USGSNAIPImagery` crops are the **same 2023 flight** (0.96-0.99 correlation at
0.3 m), so this acquisition does **not** add ground resolution. It removes a
false resolution claim and fixes the crop geometry (below). No 0.15 m product
was found for `circlestone`, `cane_spring`, `queen_valley` or `tuzigoot`.

Rejected or inapplicable alternatives:

- **USGS NAIP / NAIP Plus mosaics** — overview-only, no per-image provenance for
  these AOIs; 0.15 m exports are interpolation.
- **Maricopa County Aerial 2023/2024/2025** — public map cache advertises a
  0.0746 m LOD but pixel tests show ~0.30 m effective detail. Only
  `queen_valley` and `pueblo_grande_s1` have fine cache tiles; `circlestone`
  has only the 0.3 m LOD11 overview; the other AOIs are blank. The 3-inch/6-inch
  products are sold deliverables, not public services, and no terms are
  published for the public cache.
- **Pima PAG 2023** — ArcGIS token required (HTTP 200, error 499). No priority
  AOI is in Pima.
- **Tucson ORTHO 2023** — public 0.1524 m, Tucson only.
- **Gila County Reconstruction 2026** — public 0.065 m, but a ~6 x 7 km
  post-flood footprint that excludes all AOIs.
- **Yavapai County** — HTTP 403 Cloudflare challenge; covers `tuzigoot` and
  `perry_mesa_s1`.
- **Pinal County** — no public ortho service found.
- **Google, Bing, Esri World Imagery** — rejected: vendor tile terms forbid
  derivative storage/redistribution.

## Legacy crop defect (important)

`scripts/make_crops.py` requests a 1024 px square from a lon/lat bbox whose
degree sides are unequal (a 120 m square is ~1.2:1 in degrees at Arizona
latitudes). ArcGIS expands the latitude side to square the bbox in degrees, so
the stored PNGs cover **1.20-1.23x more ground N-S than their JSON bounds
claim**, with anisotropic pixels (~0.117 m E-W, ~0.141 m N-S at 33.5°).

Consequences:

- Labels mapped through the JSON `west/south/east/north` are stretched
  vertically: up to ~12 m at the edge of a 120 m crop, ~26 m at the edge of the
  240 m crops.
- The old files are 2.6x-5.1x upsampled renderings of 0.30 m data; their extra
  pixels carry no independent information.

The native export follows the JSON bounds exactly (center preserved, no
coordinate shift) and uses square 0.300 m pixels in EPSG:32612. The stored PNG
extent is recoverable per AOI from
`runs/hires/source_audit/sat_az/comparison.json`
(`old_png_actual_bounds_4326`, `old_png_anisotropy`); it is not the JSON extent.

## Outputs

```
data_hires/sat_hi/az/<aoi>/
  native.tif         # EPSG:32612 GeoTIFF, 0.300 m, 4 bands RGB+NIR, deflate
  display_2048.png   # Lanczos render, resampled=true
  display_1024.png   # Lanczos render, resampled=true
  meta.json          # provenance, license, GSD, bounds, sha256, flags
  crop.json          # extent/center in the legacy crop schema + native fields
```

`meta.json` records provider, service and layer, source image id, acquisition
date, catalog GSD, measured GSD, CRS, bounds in 32612 and 4326, request URL,
HTTP bytes, SHA-256, license/terms, white fraction, and `resampled` /
`detail: native|resampled`. `bounds_shift_m` is the difference between the
requested and returned metric bounds (< 0.5 m).

Measured A/B (Laplacian on identical common grids, central 80%):

| AOI | Native px | Old N-S stretch | Lap@0.6 cur/nat | Lap@0.3 cur/nat | Corr@0.3 |
|---|---|---|---|---|---|
| circlestone | 401x399 | 1.199 | 1198 / 1284 | 558 / 979 | 0.990 |
| cane_spring | 400x399 | 1.200 | 1215 / 1044 | 473 / 554 | 0.992 |
| queen_valley | 401x399 | 1.196 | 1389 / 1252 | 687 / 814 | 0.991 |
| tuzigoot | 809x805 | 1.217 | 816 / 611 | 528 / 343 | 0.984 |
| kinishba | 808x804 | 1.204 | 1109 / 702 | 704 / 501 | 0.979 |
| wupatki_s4 | 670x667 | 1.229 | 526 / 476 | 490 / 785 | 0.959 |
| pueblo_grande_s1 | 673x670 | 1.198 | 754 / 594 | 350 / 294 | 0.995 |
| perry_mesa_s1 | 674x671 | 1.209 | 598 / 525 | 514 / 727 | 0.953 |

The 0.3 m Laplacian ratio is mixed (0.65-1.76x, median ~1.2x): the legacy file's
2.6x upsample leaves interpolation ringing that can inflate its high-frequency
energy. It is not evidence of extra detail. Correlation against the same source
is the reliable statement — information content is equal.

## Requesting higher pixel counts does not create detail

The service will happily return 0.15 m or 0.075 m rasters. Those are
interpolation: `comparison.json -> oversample_probe` records the unique-value
fraction and mean neighbour difference, which falls ~4x per halving. Do not
label them as higher resolution.

## Reproduce

```bash
uv run python scripts/fetch_hires_az.py all --all
uv run python scripts/fetch_hires_az.py all --priority
```

Outputs total ~59 MB for eight AOIs, under the 3 GB ticket cap.
