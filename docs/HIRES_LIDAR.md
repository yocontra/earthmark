# Native-resolution lidar terrain (QL1 point clouds)

Status: **working acquisition + terrain pipeline; five of the six priority AOIs
complete, one has no public lidar.** This page documents the raw USGS 3DEP lidar path used to replace
the 1 m DEM local-relief renders in `data_hires/lidar_crops/`. Measured results
and the A/B are in `runs/hires/source_audit/lidar/REPORT.md`.

The old preview was not high resolution. `scripts/make_lidar_crops.py` requested
a 1024 px image from the 3DEP **elevation ImageServer** (1 m source) for a
120–240 m crop and then applied a local-relief high-pass with `sigma=2.0` *in
output pixels*. At 1024 px over a 120 m crop that is a 0.23 m high-pass of a 1 m
DEM: mostly resampling noise. The pipeline here instead downloads the ground
returns and interpolates a bare-earth surface at 0.5 m with no intermediate
resampling.

## Source audit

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
page, and sustained throughput was ~40–120 KB/s. Where a project is present in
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

## Terrain method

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
≥ 6 pts/m². It is explicitly `preview_only_not_a_measurement`: at 6–16 pts/m²
the 0.25 m cells are interpolation, not independent measurements. QL2 AOIs get
no preview.

Derived products are computed on the native 0.5 m grid:

- Hillshade: Horn gradient, mean of azimuths 45/135/225/315, altitude 35°,
  vertical exaggeration 2.
- Local relief model (LRM): `dem − gaussian(dem, σ=3 m)`, stored unclipped in
  metres; the PNG uses a symmetric display limit `p95(|lrm|)` clamped to
  [0.4, 1.5] m.
- GeoTIFFs carry the exact affine transform and CRS; PNGs are 1024 px displays
  of the native array (upsampling factor is recorded in `meta.json`).

The display grid is snapped outward to the 0.5 m lattice; the resulting extent
shift from the annotation extent is < 0.25 m and is recorded per crop as
`extent_shift_from_annotation_m`.

## Outputs

```
data_hires/lidar_hi/<crop>/
  dem_0p5m.tif                       float32 metres, native 0.5 m
  hillshade_multi_0p5m.tif|png       uint8, four-azimuth mean
  hillshade_az315_0p5m.tif           single azimuth, 315°
  lrm_0p5m.tif|png                   float32 metres, σ=3 m residual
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

## Commands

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

## Legacy-aligned display for the labeling harness

The pre-fix annotation crops are vertically stretched (~1.20–1.23x). The
labeling harness therefore uses `lrm_legacy.png`, a display-only composite that
pastes the native relief into the legacy vertical extent so existing labels and
the high-res terrain align:

```bash
uv run python scripts/align_lidar_legacy.py --crops all
```

`lrm_legacy.png` is **not** a measurement product. The GeoTIFFs remain in true
projected space.

## Data policy

USGS 3DEP Lidar Point Cloud data are U.S. Government works in the public
domain; see the
[3DEP data policy](https://www.usgs.gov/centers/3d-elevation-program/about-3dep-products-services).
Each `meta.json` records the provider, project, license, license URL,
acquisition window, and SHA-256 of the exact point-cloud files used.

Restricted sample coordinates (Queen Valley) remain local under `data_hires/`;
nothing is published by this pipeline.

## Limitations

- 0.5 m is the analysis grid, not the measurement resolution. The measured
  ground point spacing is recorded per AOI (`nominal_point_spacing_m`) and is
  0.25–0.57 m for the QL1/QL2 products here. The DEM is an IDW interpolation of
  those returns.
- Queen Valley is Geiger-mode lidar. Single-photon noise is visible as fine
  texture at 0.5 m; the measured class-2 density in this AOI is 7.1 pts/m²
  (73% of returns are unclassified/noise and are excluded). Structural
  interpretation should use the LRM, not the raw DEM.
- Tuzigoot includes the Verde River. Water returns are not class-2 ground, so
  324 half-metre cells inside the AOI+10 m window are nodata (0.14% of the
  crop). They are left as nodata, not invented.
- Kinishba cannot be built from lidar without a licensed source.
- QL2 at Wupatki cannot support a 0.5 m measurement claim; it is marked
  `interpolated_from_coarser` and has no 0.25 m preview.
- The 0.25 m products are previews. Do not use them for measurement, model
  training, or reported GSD.
