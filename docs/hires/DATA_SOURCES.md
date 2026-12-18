# Hi-res data sources

Three public sources feed the 0.5 m structure-boundary track:

- USDA NAIP / AZGeo 2023 orthoimagery at 0.3 m, for context and QA.
- USGS 3DEP QL1 lidar point clouds, interpolated to a 0.5 m bare-earth surface.
- Native NAIP rasters fetched directly from the source item, with no upsampling.

Acquisition is reproducible with `scripts/fetch_hires_az.py`,
`scripts/fetch_hires_lidar.py`, and `scripts/fetch_hires_naip.py`. Measured A/B
results and source reports are under `runs/hires/source_audit/` (gitignored):
`sat_az/REPORT.md`, `lidar/REPORT.md`, and `sat_naip/REPORT.md`.

Status: orthoimagery and lidar are acquired for the priority AOIs. Kinishba has
no public lidar and keeps the 1 m DEM fallback. The 0.25 m lidar products are
interpolation previews, never measurement products.

## Orthoimagery (AZGeo 2023 NAIP, 0.3 m)

### Source decision

Adopted: **AZGeo 2023 NAIP 30 cm**,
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
false resolution claim and fixes the crop geometry. No 0.15 m product was found
for `circlestone`, `cane_spring`, `queen_valley`, or `tuzigoot`.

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

### Legacy crop defect

Before the aspect-preservation fix, `scripts/make_crops.py` requested a 1024 px
square from a lon/lat bbox whose degree sides were unequal (a 120 m square is
~1.2:1 in degrees at Arizona latitudes). ArcGIS expanded the latitude side to
square the bbox in degrees, so the stored legacy PNGs cover **1.20-1.23x more
ground N-S than their JSON bounds claim**, with anisotropic pixels (~0.117 m
E-W, ~0.141 m N-S at 33.5°). The current script passes
`adjustAspectRatio=false` and records `aspect_preserved: true`; the legacy
files remain only as the comparison baseline below.

Consequences:

- Labels mapped through the JSON `west/south/east/north` are stretched
  vertically: up to ~12 m at the edge of a 120 m crop, ~26 m at the edge of the
  240 m crops.
- The old files are 2.6x-5.1x upsampled renderings of 0.30 m data; their extra
  pixels carry no independent information.

The native exports follow the JSON bounds exactly (center preserved, no
coordinate shift) and use square 0.300 m pixels in EPSG:32612. The old PNG
extent is recoverable per AOI from
`runs/hires/source_audit/sat_az/comparison.json`
(`old_png_actual_bounds_4326`, `old_png_anisotropy`); it is not the JSON extent.

### Outputs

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
is the reliable statement: information content is equal.

### Reproduce

```bash
uv run python scripts/fetch_hires_az.py all --all
uv run python scripts/fetch_hires_az.py all --priority
```

Outputs total ~59 MB for eight AOIs, under the 3 GB ticket cap.

### Requesting higher pixel counts does not create detail

The service returns 0.15 m or 0.075 m rasters on request. Those are
interpolation: `comparison.json -> oversample_probe` records the unique-value
fraction and mean neighbor difference, which falls ~4x per halving. Do not
label them as higher resolution.

## Native-resolution lidar terrain (QL1 point clouds)

Status: **working acquisition and terrain pipeline; five of the six priority
AOIs complete, one has no public lidar.** This section documents the raw USGS
3DEP lidar path used to replace the 1 m DEM local-relief renders in
`data_hires/lidar_crops/`. Measured results and the A/B are in
`runs/hires/source_audit/lidar/REPORT.md`.

The old preview was not high resolution. `scripts/make_lidar_crops.py` requested
a 1024 px image from the 3DEP **elevation ImageServer** (1 m source) for a
120-240 m crop and then applied a local-relief high-pass with `sigma=2.0` *in
output pixels*. At 1024 px over a 120 m crop that is a 0.23 m high-pass of a 1 m
DEM: mostly resampling noise. This pipeline instead downloads the ground
returns and interpolates a bare-earth surface at 0.5 m with no intermediate
resampling.

### Source audit

All queries are reproducible with:

```bash
uv run python scripts/fetch_hires_lidar.py inventory --crops all
```

The audit writes `runs/hires/source_audit/lidar/inventory.json` and
`inventory.csv`. Quality level, specification, acquisition dates and project
come from the authoritative
[3DEP Lidar Point Cloud index](https://index.nationalmap.gov/arcgis/rest/services/3DEPElevationIndex/MapServer/8)
(`ql`, `spec`, `p_method`, `dem_gsd_meters`, `collect_start/end`). Tiles and
sizes come from the TNM Access API (`datasets=Lidar Point Cloud (LPC)`).

| AOI | QL | Project | Acquired | 3DEP GSD | Tiles | Size | Channel |
|---|---|---|---|---|---|---|---|
| circlestone | QL 1 | AZ_NorthCentral_B23 | 2023-06-26 → 2023-08-11 | 0.5 m | 1 | 231.5 MB | rockyweb LAZ |
| cane_spring | QL 1 | AZ_USFSR3_D23 | 2023-08-30 → 2024-08-03 | 0.5 m | 2 | 168.4 MB | rockyweb LAZ |
| queen_valley | QL 1 | AZ_MaricopaPinal_2020_B20 | 2020-10-02 → 2021-12-18 | 0.5 m | 1 | 165.4 MB | AWS EPT |
| tuzigoot | QL 1 | AZ_AubreyCherry_2020_D20 | 2020-08-26 → 2020-09-10 | 0.5 m | 1 | 684.3 MB | AWS EPT |
| wupatki_s4 | QL 2 | AZ_NorthEast_D23 | 2023-05-28 → 2023-09-05 | 1.0 m | 4 | 125.7 MB | AWS EPT |
| kinishba | — | **no public LPC coverage** | — | — | 0 | 0 | — |

Notes:

- **kinishba has no QL1 and no public point cloud.** TNM returns 0 LPC products
  for the AOI+100 m extent and the 3DEP index has no polygon intersecting it;
  a wider 5 km query also returns nothing. The site is on the White Mountain
  Apache Reservation, where lidar is not distributed through TNM. No lidar
  product is fabricated for it; the 1 m DEM fallback remains the only source.
- **wupatki_s4 is QL2 only** (nominal pulse spacing ≈0.57 m measured). It is
  built and rendered, but labeled `interpolated_from_coarser`; no 0.25 m preview.
- Cane Spring is also covered by an older QL2 project
  (`CA_AZ_FEMA_R9_Lidar_2017_D18`); the QL1 `AZ_USFSR3_D23` tiles are preferred.
- The 1 km tile containing Tuzigoot is 684 MB. It is processed once and deleted
  after QA; the AOI subset is only ~320 m square.

### Access channel and HTTP 429

`https://rockyweb.usgs.gov/vdelivery/.../LPC/...` rate-limits bulk tile
requests: repeated range probes returned **HTTP 429** with a 476-byte error
page, and sustained throughput was ~40-120 KB/s. Where a project is present in
the USGS 3DEP **AWS Open Data EPT mirror**
(`s3-us-west-2.amazonaws.com/usgs-lidar-public/<workunit>/ept.json`), the AOI
subset is extracted with `readers.ept` bounds (EPSG:3857) and written as a LAZ
in EPSG:26912. This is the same USGS point cloud, not a different source.
`AZ_NorthCentral_B23` and `AZ_USFSR3_D23` are not in the mirror, so those two
sample AOIs use the authoritative rockyweb LAZ tiles with resumable downloads.

### Measured result (class-2 returns inside AOI+100 m)

| AOI | pts/m² | spacing | measurement | preview | native px | valid frac | nodata AOI+10 m |
|---|---:|---:|---|---|---:|---:|---:|
| circlestone | 7.64 | 0.362 m | 0.5 m | 0.25 m | 241 × 241 | 1.0000 | 0 |
| cane_spring | 6.65 | 0.388 m | 0.5 m | 0.25 m | 242 × 240 | 1.0000 | 0 |
| queen_valley | 7.10 | 0.375 m | 0.5 m | 0.25 m | 242 × 240 | 1.0000 | 0 |
| tuzigoot | 15.82 | 0.251 m | 0.5 m | 0.25 m | 486 × 485 | 0.9986 | 324 (river) |
| wupatki_s4 | 3.04 | 0.573 m | 0.5 m (interpolated) | — | 403 × 401 | 1.0000 | 0 |

The sample features are visible at 0.5 m: the Circlestone ring with internal
walls, the Cane Spring compound with partition walls, Tuzigoot room blocks and
terraces, Wupatki's circular structure. Queen Valley (Geiger-mode) is the least
improved. Exact A/B numbers and caveats are in the audit report.

### Terrain method

For each AOI the annotation extent is expanded by **100 m** for interpolation
edges, snapped to a 0.5 m UTM 12N (EPSG:26912) grid, and built with PDAL 2.10:

1. Read every intersecting tile / EPT subset.
2. Reproject to EPSG:26912 (`filters.reprojection`).
3. Crop to the buffered bounds.
4. Keep ASPRS ground classes **2** (default; 8/20 can be added with
   `--ground-classes 2+8+20` and are recorded if used).
5. Rasterize with `writers.gdal`, `output_type=idw`, `resolution=0.5`,
   `radius=1.5 m`, `power=2`, `window_size=3` fallback; `nodata=-9999`.

A **0.25 m preview** is built only when the measured class-2 density is
≥ 6 pts/m². It is explicitly `preview_only_not_a_measurement`: at 6-16 pts/m²
the 0.25 m cells are interpolation, not independent measurements. QL2 AOIs get
no preview.

Derived products are computed on the native 0.5 m grid:

- Hillshade: Horn gradient, mean of azimuths 45/135/225/315, altitude 35°,
  vertical exaggeration 2.
- Local relief model (LRM): `dem − gaussian(dem, σ=3 m)`, stored unclipped in
  meters; the PNG uses a symmetric display limit `p95(|lrm|)` clamped to
  [0.4, 1.5] m.
- GeoTIFFs carry the exact affine transform and CRS; PNGs are 1024 px displays
  of the native array (upsampling factor is recorded in `meta.json`).

The display grid is snapped outward to the 0.5 m lattice; the resulting extent
shift from the annotation extent is < 0.25 m and is recorded per crop as
`extent_shift_from_annotation_m`.

### Outputs

```
data_hires/lidar_hi/<crop>/
  dem_0p5m.tif                       float32 meters, native 0.5 m
  hillshade_multi_0p5m.tif|png       uint8, four-azimuth mean
  hillshade_az315_0p5m.tif           single azimuth, 315°
  lrm_0p5m.tif|png                   float32 meters, σ=3 m residual
  dem_0p25m_preview.tif              only when density ≥ 6 pts/m²
  hillshade_multi_0p25m_preview.tif|png
  lrm_0p25m_preview.tif|png
  meta.json                          source, tiles+SHA-256, point/class counts,
                                     acquisition, license, GSD, valid fraction,
                                     params, per-file SHA-256
  _work/                             buffered full-extent rasters + PDAL metadata
```

Audit:

```
runs/hires/source_audit/lidar/inventory.json|csv   project/QL/tile audit
runs/hires/source_audit/lidar/manifest.json        raw tiles and EPT resources, SHA-256
runs/hires/source_audit/lidar/raw_index.json       per-AOI raw point cloud index
runs/hires/source_audit/lidar/terrain.json         per-AOI QA (classes, density, nodata)
runs/hires/source_audit/lidar/compare.json         A/B metrics vs the 1 m renders
runs/hires/source_audit/lidar/REPORT.md            measured report
```

### Commands

```bash
# audit TNM/3DEP for the priority crops (or --crops all for the full 60)
uv run python scripts/fetch_hires_lidar.py inventory

# download / extract AOI+100 m point clouds (resumable, 6 GB cap, SHA-256)
uv run python scripts/fetch_hires_lidar.py fetch --keep-raw

# bare-earth 0.5 m DFM + 0.25 m preview where supported
uv run python scripts/fetch_hires_lidar.py terrain

# hillshade / LRM / GeoTIFF / PNG / meta.json
uv run python scripts/fetch_hires_lidar.py render

# A/B against data_hires/lidar_crops and a native 1 m 3DEP DEM
uv run python scripts/fetch_hires_lidar.py compare

# all stages, one crop
uv run python scripts/fetch_hires_lidar.py all --crops circlestone
```

Every stage is idempotent: it skips crops whose artifacts exist unless
`--force` is passed. `--crops all` processes every meta in
`data_hires/annotation_crops` (60 crops) with the same code path. Raw tiles are
deleted after terrain QA unless `--keep-raw` is set; the checksums and metadata
remain in `manifest.json`.

### Legacy-aligned display for the labeling harness

The pre-fix annotation crops are vertically stretched (~1.20-1.23x). The
labeling harness therefore uses `lrm_legacy.png`, a display-only composite that
pastes the native relief into the legacy vertical extent so existing labels and
the high-res terrain align:

```bash
uv run python scripts/align_lidar_legacy.py --crops all
```

`lrm_legacy.png` is **not** a measurement product. The GeoTIFFs remain in true
projected space.

### Data policy

USGS 3DEP Lidar Point Cloud data are U.S. Government works in the public
domain; see the
[3DEP data policy](https://www.usgs.gov/centers/3d-elevation-program/about-3dep-products-services).
Each `meta.json` records the provider, project, license, license URL,
acquisition window, and SHA-256 of the exact point-cloud files used.

Restricted sample coordinates (Queen Valley) remain local under `data_hires/`;
nothing is published by this pipeline.

### Limitations

- 0.5 m is the analysis grid, not the measurement resolution. The measured
  ground point spacing is recorded per AOI (`nominal_point_spacing_m`) and is
  0.25-0.57 m for the QL1/QL2 products here. The DEM is an IDW interpolation of
  those returns.
- Queen Valley is Geiger-mode lidar. Single-photon noise is visible as fine
  texture at 0.5 m; the measured class-2 density in this AOI is 7.1 pts/m²
  (73% of returns are unclassified/noise and are excluded). Structural
  interpretation should use the LRM, not the raw DEM.
- Tuzigoot includes the Verde River. Water returns are not class-2 ground, so
  324 half-meter cells inside the AOI+10 m window are nodata (0.14% of the
  crop). They are left as nodata, not invented.
- Kinishba cannot be built from lidar without a licensed source.
- QL2 at Wupatki cannot support a 0.5 m measurement claim; it is marked
  `interpolated_from_coarser` and has no 0.25 m preview.
- The 0.25 m products are previews. Do not use them for measurement, model
  training, or reported GSD.

## NAIP native fetcher

Status: **acquired for the priority AOIs at the source's native 0.3 m GSD.**
This section documents how the rasters were fetched, what the service actually
serves, and how to read the metadata. Measurements and the A/B against the old
annotation crops live in `runs/hires/source_audit/sat_naip/REPORT.md`.

### Why a separate fetcher

The legacy crop defect above applies to every ArcGIS `exportImage` crop.
`scripts/fetch_hires_naip.py` avoids it by:

1. querying the ImageServer catalog (`Category=1`) at the AOI center for the
   actual source item: year, `resolution_value`, acquisition date, projection;
2. requesting `size = round(extent_m / source_gsd)` with `adjustAspectRatio=false`
   so the export has one pixel per source pixel and the exact requested bounds;
3. rejecting a response whose pixel dimensions were clamped or whose reported
   extent shifted;
4. writing a georeferenced GeoTIFF in EPSG:4326 **and** a direct EPSG:26912
   (NAD83 / UTM 12N) copy that the server does not reproject;
5. measuring sharpness and spectral support against the existing annotation crop
   and probing 0.6 m and 0.15 m exports to prove the 0.3 m limit is native.

### Services checked (2026-11-26)

| Service | Endpoint | HTTP | Native GSD | Verdict |
|---|---|---|---:|---|
| USGS NAIP (TNM) | `imagery.nationalmap.gov/.../USGSNAIPImagery/ImageServer` | 200 | 0.30 m | **used**; 2023 AZ item per AOI |
| USGS NAIP Plus | `imagery.nationalmap.gov/.../USGSNAIPPlus/ImageServer` | 200 | 0.30 m | same item at these AOIs; no HRO |
| AZGeo NAIP 2023 | `azgeo.az.gov/arcgis/rest/services/imagery/NAIP2023/ImageServer` | 200 | 0.30 m | identical pixels; alternate |
| GeoPlatform NAIP 2023 | `imagery.geoplatform.gov/iipp/.../NAIP2023_CONUS/ImageServer` | 200 | 0.30 m | identical pixels; alternate |
| USDA APFO | `gis.apfo.usda.gov/arcgis/rest/services/...` | 000 | — | connection reset (TLS), both NAIP and NAIP Plus paths |
| AZGeo Hub API | `azgeo-open-data-agic.hub.arcgis.com/api/...` | 401 | — | hub item is private; the REST service above is public |

Arizona has no NAIP item newer than 2023 at these AOIs (`Year>=2024` returns
zero features), and none of the AOIs has a 6-inch HRO item in NAIP Plus. 0.3 m
is the best public NAIP resolution for these sites.

### Deliverables

```
data_hires/sat_hi/naip/<aoi>/
  native.tif          EPSG:4326, 4 bands (R,G,B,NIR), native 0.3 m pixels
  native_utm12.tif    EPSG:26912, direct source grid (no server reprojection)
  display_1024.png    Lanczos upsample for UI (marked resampled)
  display_2048.png    Lanczos upsample for UI (marked resampled)
  meta.json           provenance, GSDs, hashes, A/B and probe measurements
  crop.json           old annotation-meta schema + source_gsd_m/native_size/
                      display_size/license/date
```

`crop.json` keeps `size` as the native raster size; `display_size` is the PNG
size. Any consumer that assumed `size` equals the PNG dimensions must use
`display_size`.

`meta.json` fields worth knowing:

- `source_gsd_m` – catalog `resolution_value` (0.3).
- `effective_gsd_xy_m` – extent ÷ returned pixel count (0.30).
- `measured_effective_gsd_m` – 0.3 when the 0.15 m probe reproduces the native
  image at ≥35 dB PSNR (no new detail); otherwise `null` and the reason is in
  `resolution_verification`.
- `extent_check` – server-reported extent equals the requested bounds to 1e-9°.
- `resampled` – `false` for `native.tif`; `display_resampled` – `true` for PNGs.
- `ab_vs_current` – fixed 60 m window: Laplacian variance on the native 0.3 m
  grid for both rasters, the old crop's **actual** extent, and PSNR.
- `probes` – 0.6 m and 0.15 m exports with PSNR at the native grid and their
  radial power spectra.
- `sha256`, `utm_sha256`, `file_bytes`.

### Run

```bash
uv run python scripts/fetch_hires_naip.py --force
uv run python scripts/fetch_hires_naip.py --aoi circlestone --only-missing
```

`--service USGSNAIPPlus` switches the mosaic; the default is
`USGSNAIPImagery`. The script retries failed export responses (non-200 status
or a non-image body) with 2/4/8/16 s backoff and writes
`runs/hires/source_audit/sat_naip/metrics.json` after every run.

### Honesty rules applied

- The requested size is derived from the source GSD, never a fixed 1024.
- Clamped sizes, shifted extents, and coarser effective GSD abort the AOI.
- The 0.15 m probe must add no detail; if it does, `measured_effective_gsd_m`
  stays `null` rather than claiming the requested value.
- Display PNGs are labeled resampled; only `native.tif` and
  `native_utm12.tif` are native pixels.
- Orthoimagery is corroboration, never the source of a structure boundary.

### License

NAIP is a U.S. Government work in the public domain with no use restrictions.
Source: USDA Farm Service Agency, Aerial Photography Field Office, distributed
by USGS. Cite the acquisition year and item name from `meta.json`.
`https://www.fsa.usda.gov/programs-and-services/aerial-photography/imagery-programs/naip-imagery/index`
