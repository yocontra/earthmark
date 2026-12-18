# Annotation protocol

This is the current manual-labeling protocol for the hi-res Arizona crops. It
replaces the old weak-label/QGIS pilot protocol. Do not use `labels bootstrap`,
the legacy Codex geometry, or the frozen samples as annotation input.

## 1. Current labeling status

`data_hires/audit/crop_audit.json` is authoritative. The labeler exposes the
audit status for every crop and freezes writes outside the verified set. The
audit manifest and crop rasters are local-only and gitignored; a fresh clone
has no labelable tasks until the operator restores them.

| Status | Crops | Meaning |
|---|---:|---|
| `verified` | 7 | audited raster, documented source, labelable |
| `existing_labels` | 9 | already have frozen human labels; visible read-only |
| `unverified` | 15 | hold; do not label |
| `excluded` | 29 | frozen samples, negatives, or non-archaeological/regional crops |

The 7 verified, writable sites are:

- `besh_ba_gowah`
- `casa_grande`
- `citadel`
- `elden_pueblo`
- `homolovi`
- `sears_kay`
- `wupatki_pueblo`

The 9 `existing_labels` crops are `heldout_03`, `kinishba`,
`perry_mesa_s1`–`perry_mesa_s4`, `pueblo_grande_s1`, `tuzigoot`, and
`wupatki_s4`. They appear in the task list for context but reject saves.

The 15 `unverified` crops are `gila_basin`, `lomaki`, `mercer`,
`mercer_s1`, `mercer_s2`, `montezuma_well`, `perry_mesa`, `pueblo_grande`,
`pueblo_grande_museum`, `pueblo_grande_s2`, `pueblo_grande_s3`, `wukoki`,
and `wupatki_s1`–`wupatki_s3`.

The 29 excluded crops are the three frozen evaluation crops
(`circlestone`, `cane_spring`, `queen_valley`), `flagstaff` (regional bbox),
`gila_basin_s1` (modern building), and 24 excluded `heldout_*` records
(`heldout_03` is `existing_labels`). `data_hires/labels/sample_frozen.gpkg` is
evaluation-only; it must never be annotated, trained on, or used for threshold
selection.

## 2. Run the harness

```bash
uv run python -m scripts.labeling.app --port 8765
```

Open `http://127.0.0.1:8765/`.

The default task API (`/api/tasks`) returns only crops with audit status
`verified` or `existing_labels`. The queue's “next unreviewed” action further
restricts itself to `verified` crops. `?include_unverified=true` exists for
inspection; do not label from it.

## 3. Drawing labels

- **P / L / V** select polygon / line / select. Enter finishes a shape; Esc
  cancels it.
- Select a label or shape and drag vertices; click a midpoint to insert one.
- Draw **polygons** for enclosures, roomblocks, platforms, and other closed
  footprints.
- Draw **lines** for walls, alignments, and other linear features that are not
  a closed footprint. Lines are stored separately and export as
  `linear_feature`; do not close a wall line into a fake polygon.
- Green/cyan geometry is human work; dashed magenta is an AI proposal. Click a
  proposal to adopt it, or Hide to suppress that proposal for the crop.
- Use `No structures — mark reviewed` for a verified crop with no visible
  structure. It is recorded as `reviewed-empty` and drops out of the queue.
- Labels autosave. The crop picker shows `✓` for reviewed crops and reopens the
  last crop after reload.

### Line and polygon proposals

The labeler prefers `data_hires/frontier/predictions/<crop>.json` when present;
otherwise it falls back to the legacy Codex `filled.png` path.

- Frontier proposals with `kind: "line"` become wall-line proposals. Their
  geometry is simplified and adopting one appends it to the human `lines`
  array.
- Frontier polygon proposals are smoothed (Chaikin iterations, simplification,
  and a near-rectangle fit when the fill ratio is high) before display.
- Proposals are deduplicated by overlap/IoU and sorted by score and area.
- Legacy Codex fragments are merged, slivers and road/wall artifacts are
  dropped, and the result is filtered by area before display.

Proposals are drafts, not labels. Adopting one copies its geometry into your
editable human geometry; review and correct it before relying on it.

## 4. Audit guard

Every save calls the store's audit check. A crop whose status is not exactly
`verified` is rejected with HTTP 400:

```text
crop '<name>' is not audit-verified; labeling is frozen
```

`existing_labels` and `unverified` crops can be opened for context, but they
cannot be edited or saved. This is deliberate: it prevents accidental
relabeling of the nine training/reference crops and prevents new labels on
unaudited rasters.

## 5. Autosave, drafts, and image cache busting

- Saves are atomic JSON writes under `data_hires/human_labels/<crop>.json`.
- Unsaved work is also mirrored to browser `localStorage`. A draft is restored
  only when the backend copy is empty; otherwise the backend wins and the stale
  draft is discarded.
- The task payload embeds a modification-time version in each image URL:
  `/images/<crop>.png?v=<mtime>` and `/lidar/<crop>.png?v=<mtime>`. Images are
  served with `Cache-Control: no-store`, and the frontend keys its in-memory
  image cache by that versioned URL. A re-rendered crop therefore cannot leave
  a stale raster underneath the label overlay. Do not strip the `?v=` query or
  hand-cache the image URLs.

The LiDAR pane prefers `structure_legacy.png`, generated by
`scripts/make_structure_visual.py`. It renders a 0.10 m surface from all returns within 3 m of
the ground, as local relief (0.5 m high-pass). Keeping first returns is
essential: low walls are often the first return with ground behind them. The
height ceiling removes tree canopy while preserving 0.6--2.5 m wall courses
that disappear in a ground-only DEM or coarse hillshade. The image is then placed in the legacy
annotation-crop pixel space used by existing labels, so AI/human polygons and
the satellite remain registered without moving. Measurement products stay in
`dem_0p25m` / `dem_0p5m`; the structure layer is display-only.

When no public point cloud exists, the LiDAR tab serves a clean USGS 3DEP DEM
hillshade from the registered relief file and labels it from its sidecar as
``3DEP DEM terrain · <native_resolution_m> m (no lidar)`` (default 10 m when
the sidecar omits the resolution). Registered rasters take their label from the
sidecar: ``kind: "lidar"`` is labeled as registered LiDAR, ``kind: "dem_relief"``
as the 3DEP DEM fallback, and missing or unknown metadata as registered
terrain rather than LiDAR. Never upsample a regional DEM into a fake 1 m
local-relief product: the resulting resampling grid looks like LiDAR but is
not.

## 6. Reset behavior

The UI's **Reset all labeler labels** button requires an explicit confirmation.

- The server copies the whole `data_hires/human_labels/` directory to
  `data_hires/human_labels.backup-<UTC timestamp>/`.
- It then deletes the per-crop `*.json` files in the live directory.
- It does **not** modify `data_hires/labels/human.gpkg` or any training
  GeoPackage.
- The browser clears its local drafts and reloads.

Opening `/?reset=1` is different: it clears only `localStorage` drafts and
removes the query string. It does not touch server-side label JSON.

## 7. Export

`Download GeoJSON` calls `/api/export.geojson`. The export routine validates
its destination with `assert_safe_export`, writes the current
`data_hires/human_labels/*.json` polygons and lines to
`data_hires/labels/reviewed_labels.gpkg`, and then streams the same rows as a
GeoJSON FeatureCollection (`earthmark-labels.geojson`) in the response. It
never writes `data_hires/labels/human.gpkg` or
`data_hires/labels/human.geojson`; frozen reference files remain untouched.
When there are no polygons or lines, the export removes any existing
`reviewed_labels.gpkg` and the endpoint returns 404.

## 8. What to draw

- Draw only what is visible in the terrain rendering.
- Check at least two renderings (hillshade and local relief model). Lower
  confidence when a feature appears in only one.
- Consider natural and modern alternatives: rock outcrop, lava edge, drainage,
  tree throw, modern berm, road, stock tank, fenceline, graded pad.
- Cliff dwellings and petroglyphs have no reliable 1 m terrain expression and
  are out of scope.
- The evaluator currently scores references `>=5 m²`. That is an evaluation
  rule, not permission to omit visible small walls; do not pad geometry to
  cross the threshold.
- Use notes for visibility, rendering, and alternative explanations. Notes
  autosave with the geometry.

## 9. Historical weak-label protocol (superseded)

The original pilot created 47 weak point labels from OSM/NRHP/seed/Instagram
records, rasterized them with a 20 m Gaussian, and sampled negative crops
automatically. Those labels are site centers, not structure footprints, and
the pilot evaluation was negative. They are retained only to reproduce the
archived hres results. Do not add weak labels, bootstrap training from them,
or use them for new frontier evaluation.

## 10. Ethics

- Do not annotate restricted locations in a public notebook or shared screen.
- Keep Queen Valley and any user-supplied restricted site in `data/private/`.
- Do not upload sensitive coordinates to a cloud annotation service.
- Do not publish screenshots that include coordinates or a recognizable extent.
- If a feature may be a burial, shrine, or other sensitive place, stop and
  consult; do not add it to a public dataset.
