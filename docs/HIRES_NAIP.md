# Native-resolution NAIP orthoimagery

Status: **acquired for the priority AOIs at the source's native 0.3 m GSD.**
This page documents how the rasters were fetched, what the service actually
serves, and how to read the metadata. Measurements and the A/B against the old
annotation crops live in
`runs/hires/source_audit/sat_naip/REPORT.md`.

## Why a separate fetcher

`scripts/make_crops.py` asks the ArcGIS `exportImage` endpoint for a fixed
1024×1024 image over a 120–240 m box. That is a request for ~0.12–0.23 m
pixels. NAIP 2023 Arizona is a **0.3 m** product, so the returned PNG is an
upsample, and ArcGIS also expands the geographic extent to keep the pixel
aspect square in degrees unless `adjustAspectRatio=false` is sent. The old
crops therefore carry an extent that differs from their JSON metadata and an
anisotropic stretch of up to 20% in latitude.

`scripts/fetch_hires_naip.py` instead:

1. queries the ImageServer catalogue (`Category=1`) at the AOI centre for the
   actual source item: year, `resolution_value`, acquisition date, projection;
2. requests `size = round(extent_m / source_gsd)` with `adjustAspectRatio=false`
   so the export has one pixel per source pixel and the exact requested bounds;
3. rejects a response whose pixel dimensions were clamped or whose reported
   extent shifted;
4. writes a georeferenced GeoTIFF in EPSG:4326 **and** a direct EPSG:26912
   (NAD83 / UTM 12N) copy that the server does not reproject;
5. measures sharpness and spectral support against the existing annotation crop
   and probes 0.6 m and 0.15 m exports to prove the 0.3 m limit is native.

## Services checked (2026-11-26)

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

## Deliverables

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

- `source_gsd_m` – catalogue `resolution_value` (0.3).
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

## Run

```bash
uv run python scripts/fetch_hires_naip.py --force
uv run python scripts/fetch_hires_naip.py --aoi circlestone --only-missing
```

`--service USGSNAIPPlus` switches the mosaic; the default is
`USGSNAIPImagery`. The script retries transient HTTP 502s with 2/4/8/16 s
backoff and writes `runs/hires/source_audit/sat_naip/metrics.json` after every
run.

## Honesty rules applied

- The requested size is derived from the source GSD, never a fixed 1024.
- Clamped sizes, shifted extents, and coarser effective GSD abort the AOI.
- The 0.15 m probe must add no detail; if it does, `measured_effective_gsd_m`
  stays `null` rather than claiming the requested value.
- Display PNGs are labelled resampled; only `native.tif` and
  `native_utm12.tif` are native pixels.
- Orthoimagery is corroboration, never the source of a structure boundary.

## Licence

NAIP is a U.S. Government work in the public domain with no use restrictions.
Source: USDA Farm Service Agency, Aerial Photography Field Office, distributed
by USGS. Cite the acquisition year and item name from `meta.json`.
`https://www.fsa.usda.gov/programs-and-services/aerial-photography/imagery-programs/naip-imagery/index`
