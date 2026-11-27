# Annotation protocol

This document describes the weak-label protocol used in the pilot and the manual protocol that must replace it before the model can be evaluated at object level.

## 1. Current weak-label protocol

The pilot has **no manual structure annotation**. The 47 labels were created by `earthmark labels bootstrap`:

- One point per AOI-assigned registry site, placed at the record coordinate.
- Type inherited from the registry (OSM, seed, or Instagram in this pilot); 45 of 47 are `unknown_structure`.
- `confidence = low`, `annotator = weak`, `notes = weak label from <source>`.
- Rasterised as a Gaussian with `sigma = 20 m`.
- Test sites forced into fold 0; remaining sites grouped by site, stratified by type and region.
- No negative polygons. Negative crops were sampled from a 50-300 m ring plus random AOI background.

This is enough to test the plumbing. It is not enough to claim object-level detection, because the point is not the structure and the 20 m target is larger than many walls.

Known failure modes of the weak labels:

- Site centroid can be hundreds of metres from the visible feature.
- NRHP records include buildings, cairns, trails, and non-archaeological properties.
- OSM tags may duplicate NRHP records or mark a general area.
- Instagram captions are descriptive, not surveyed coordinates.
- Large sites get one point, so only one part of the site is supervised.

## 2. Manual annotation target

The plan's minimum credible set:

| Item | Target |
|---|---|
| Features | 60-120 |
| Features per class | ≥12 where possible |
| Negative chips | 600-1,000 |
| Double-annotated features | 10% |
| Centre agreement | <15 m |
| Minimum structure size | 10 m |
| Negative chip size | 256 m |

Classes come from `configs/taxonomy.yaml`:

- `circular_enclosure`
- `rectangular_compound`
- `platform_mound`
- `pueblo_room_block`
- `terrace_or_check_dam`
- `canal`
- `hilltop_fort_or_wall`
- `unknown_structure`

Non-target labels: `natural`, `modern`, `cliff_dwelling_not_lidar_visible`, `petroglyph_not_lidar_visible`.

## 2b. Browser labeling harness

Use the local harness for fast polygon/linestring review:

```bash
uv run python -m scripts.labeling.app --port 8765
```

Open `http://127.0.0.1:8765/`.

- **P / L / V** draw polygon / line / select; Enter finishes, Esc cancels.
- Select a label or shape and drag vertices; click a midpoint to insert one.
- Green/cyan are human labels; dashed magenta are AI proposals. Click a proposal
  to adopt it, or Hide to suppress it for that crop.
- `No structures — mark reviewed` records a reviewed empty crop so it does not
  reappear as unlabeled.
- Labels autosave immediately; the crop picker shows `✓` for reviewed crops and
  reopens the last crop after reload. Local drafts are flushed on tab close.
- `Download GeoJSON` exports a mixed Polygon/LineString FeatureCollection.

**Known historical geometry caveat:** crop PNGs generated before
`scripts/make_crops.py` was fixed omitted `adjustAspectRatio=false`. Their stored
PNGs cover roughly 1.2× more ground N–S than their `crop.json` bounds, so labels
mapped through those bounds are stretched. Do not regenerate existing crops over
old labels without a coordinate migration. New fetches preserve the requested
extent.

## 3. QGIS setup

1. Build terrain for the AOI:
   ```bash
   uv run earthmark terrain --region az --aoi perry_mesa --resolution 1
   ```
2. Create the label GeoPackage:
   ```bash
   uv run earthmark labels init --aoi perry_mesa --out data/labels/az_labels.gpkg
   ```
   This creates layers `features`, `negatives`, and `review` in `data/labels/az_labels.gpkg`.
3. Open QGIS. Add:
   - `data/derived/<aoi>/stack.tif` (band 1 = LRM, band 2 = hillshade, band 3 = slope);
   - `data/derived/<aoi>/hillshade_315.tif` and `hillshade_45.tif`;
   - `data/derived/<aoi>/lrm_10m.tif`;
   - `data/labels/az_labels.gpkg` layers.
4. Style `features` points red, polygons yellow, `negatives` polygons blue with 40% opacity.

The GeoPackage is the source of truth. There is no `labels import` command in this release; edit the layer directly.

## 4. Drawing features

For each visible structure:

1. Draw a **point** at the centre of the structure.
2. If the structure is larger than 10 m across, also draw a **polygon** around the wall, mound, or enclosure. The polygon is the preferred geometry.
3. Fill the fields:

| Field | Value |
|---|---|
| `feature_id` | stable id, e.g. `az-perry-0001` |
| `site_id` | registry id or `manual-<aoi>-<n>` |
| `type` | canonical type from the taxonomy |
| `confidence` | `high`, `medium`, or `low` |
| `annotator` | your initials or name |
| `date` | ISO date |
| `notes` | what is visible, which rendering, alternative explanations |
| `split` | leave blank for assignment, or set `0` for test |
| `sensitive` | `true` for restricted locations |

Rules:

- Use `unknown_structure` when the geometry is clear but the type is not. Do not guess.
- Draw only what is visible in the terrain. Do not trace from satellite imagery or memory.
- Check at least two renderings: hillshade 315° and LRM. If the feature appears in only one, lower confidence.
- Consider natural alternatives: rock outcrop, lava edge, drainage, tree throw, modern berm, road, stock tank, fenceline, graded pad.
- Cliff dwellings and petroglyphs are out of scope: they have no terrain expression at 1 m.
- Structures smaller than 10 m are out of scope.

## 5. Drawing negatives

For each 256 m chip with no visible structure:

1. Draw a polygon covering the chip.
2. Set `negative_id`, `site_id`, `type` (`natural` or `modern` when identifiable), `notes`, `aoi`, `split`, `sensitive`.
3. Prefer hard negatives: rocky terrain, lava, agricultural terracing, modern earthworks, and places the model scored highly.
4. Do not use negatives that contain a feature you chose not to label.

The pilot has 0 negative polygons; the negative crops were sampled automatically. Manual negatives are required for a credible false-positive estimate.

## 6. Double annotation

- Randomly select 10% of features for a second annotator.
- Both annotators work independently, without seeing each other's geometry.
- Compare centres. Target agreement is <15 m.
- If agreement is worse, discuss the feature type and rendering, then adjudicate.
- Record disagreements in the `review` layer: `review_id`, `feature_id`, `status` (`agree`, `disagree`, `adjudicated`), `notes`.

## 7. Splits

After annotation:

- Force Circlestone and Cane Spring into fold 0.
- Keep Queen Valley in fold 0.
- Group by site so no feature from a test site appears in training.
- Stratify by type and region where counts allow.
- Ensure fold 0 has at least 10 features.
- No chip within 1 km of a test site may appear in training.

Splits live in `data/labels/splits.json`. The pilot's file is backed up as `splits_pilot_backup.json`; do not overwrite it without keeping the provenance.

## 8. Rebuilding the dataset

After editing the GeoPackage:

```bash
uv run earthmark labels validate --region az
uv run earthmark labels rasterize --gpkg data/labels/az_labels.gpkg \
  --stack data/derived/perry_mesa/stack.tif \
  --out data/labels/perry_mesa_heatmap.tif --sigma 6
uv run earthmark patches build --region az --resolution 1 --size 112
uv run earthmark chips build --region az --resolution 1 --size 512
```

Use `sigma 20` only for weak labels. Manual polygons use `sigma 6` or a polygon rasterisation.

Validation checks:

- required fields and Arizona bounds;
- duplicate ids and duplicate geometry;
- class counts;
- split isolation;
- sensitivity flags.

Run `labels validate` before building crops. A failing validation is a stop, not a warning.

## 9. What the pilot still lacks

- 0 manual features (target 60-120).
- 0 manual negatives (target 600-1,000).
- 0 double-annotated features.
- 0 analyst-filled verification packets.
- 0 field checks.

Until those exist, the model is trained on weak site centres, and the evaluation measures how well it reproduces a noisy point set, not how well it finds structures.

## 10. Ethics of annotation

- Do not annotate restricted locations in a public notebook or shared screen.
- Keep Queen Valley and any user-supplied restricted site in `data/private/`.
- Do not upload sensitive coordinates to a cloud annotation service.
- Do not publish screenshots that include coordinates or a recognisable extent.
- If a feature may be a burial, shrine, or other sensitive place, stop and consult; do not add it to a public dataset.
