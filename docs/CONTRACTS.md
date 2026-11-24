# Module contracts

Python 3.14+, **async first**, fully typed, `ruff`/`ty` clean. All public I/O is `async def`.
Use `httpx.AsyncClient`, `anyio.Path`, and `asyncio.to_thread` for blocking CPU libraries.
CPU array math may be private sync helpers; every CLI-facing entry point is async.
Read `local://earthmark-plan.md` for behavior; this file is the file/API boundary.

## Shared

`src/earthmark/types.py` (already implemented): pydantic `DemTile`, `LidarTile`, `Site`,
`Feature`, `Candidate`, `Finding`; `BBox`, `LatLon`, `Rank`, etc.
`src/earthmark/config.py` (already implemented): async `load_region`, `load_train`,
`load_eval`, `load_web`; `RegionConfig`, `AoiConfig`, `TrainConfig`, `EvalConfig`, `WebConfig`.
`src/earthmark/geo.py`: pure helpers `bbox_around`, `haversine_m`, `nms_boxes`.

Data roots (relative to repo): `data/{raw,derived,labels,patches,chips,candidates,findings,
verification,regions,sites,reference,cache,private}`; `runs/`; `web/dist/`; `review/`.
Public artifacts must never include restricted coordinates.

## regions (owner: regions agent)

`src/earthmark/regions/base.py`: `RegionSource` protocol already exists.
`src/earthmark/regions/us_3dep.py`:
- `class US3DEP: async def query_dem(self, bbox: BBox, *, max_items: int = 1000) -> list[DemTile]`
- `async def query_lidar(...) -> list[LidarTile]`
- `async def download(self, url: str, dest: Path, expected_size: int = 0) -> Path`
- `async def discover_projects(self) -> list[str]`
- `async def aoi_tiles(self, cfg: RegionConfig, aoi: str, kind: Literal["dem","lidar"]) -> list[...]`
Use TNM API `https://tnmaccess.nationalmap.gov/api/v1/products`, dataset names
`Digital Elevation Model (DEM) 1 meter` and `Lidar Point Cloud (LPC)`.
Rate-limit downloads, retry 429/5xx with backoff, `.part` then rename, verify size.

`src/earthmark/fetch.py` (owner: terrain agent):
- `async def fetch_aoi(cfg: RegionConfig, aoi: str, kind: Literal["dem","lidar"], out_dir: Path) -> list[Path]`
- `async def select_dem_for_aoi(cfg, aoi, out_dir) -> Path` (highest valid coverage; record manifest)
- `async def clip_dem(src: Path, bbox_4326: BBox, dest: Path) -> Path`
Use GDAL/rasterio; do not block the event loop.

## terrain (owner: terrain agent)

`src/earthmark/terrain.py`:
- `@dataclass(frozen=True, slots=True) class TerrainResult: out_dir: Path; stack: Path; dem: Path; preview: Path; crs: str; resolution_m: float; valid_fraction: float`
- `async def build_terrain(dem_path: Path, out_dir: Path, aoi: str, *, resolution_m: float = 1.0, lidar_paths: Sequence[Path] = ()) -> TerrainResult`
- `def terrain_stats(path: Path) -> dict[str, float | str]` (sync private accepted; public wrapper async)
- `async def build_dem_from_laz(laz_paths: Sequence[Path], dest: Path, resolution_m: float) -> Path` (PDAL subprocess via to_thread)
Outputs: `dem_1m.tif`, `hillshade_315.tif`, `hillshade_45.tif`, `lrm_10m.tif`,
`slope.tif`, `stack.tif` (3 bands float32 `[lrm, hillshade315, slope]`, nodata -9999),
`preview.png`, `preview.json`, `manifest.json`.

## sites (owner: sites agent)

`src/earthmark/sites.py`:
- `@dataclass(frozen=True, slots=True) class SiteBuildReport: count: int; precise: int; sources: dict[str,int]; sites_path: Path; public_path: Path`
- `async def build_sites(cfg: RegionConfig, out_dir: Path) -> SiteBuildReport`
- `async def fetch_instagram(shortcodes: Sequence[str]) -> list[Site]`
- `async def fetch_wikipedia_sites() -> list[Site]`
- `async def fetch_nrhp_sites(state: str = "ARIZONA") -> list[Site]`
- `async def import_csv(path: Path, region: str) -> list[Site]`
- `def validate_sites(sites: Sequence[Site], region: str) -> list[str]` (return errors; empty is pass)
- `def dedupe_sites(sites: Sequence[Site]) -> list[Site]`
Write `data/private/sites.parquet` (all) and `data/sites/sites_public.geojson` (rounded coords
or omitted for restricted). Public GeoJSON must not contain exact restricted coordinates.

## labels and chips (owner: labels agent)

`src/earthmark/labels.py`:
- `async def init_labels(stack: Path, out_gpkg: Path) -> Path` (layers features, negatives, review)
- `async def bootstrap_labels(cfg: RegionConfig, sites_path: Path, out_gpkg: Path, *, max_weak: int = 120) -> LabelReport`
  Weak labels: site centers as points, confidence low, source weak; test sites forced fold 0.
- `def assign_splits(features: Sequence[Feature], cfg: RegionConfig, seed: int = 42) -> list[Feature]`
- `async def rasterize_labels(gpkg: Path, stack: Path, out: Path, *, sigma_m: float = 6.0) -> Path`
- `def validate_labels(gpkg: Path, cfg: RegionConfig) -> list[str]`
- `@dataclass(frozen=True, slots=True) class LabelReport: features: int; positives: int; negatives: int; folds: dict[int,int]; gpkg: Path`
Write `data/labels/az_labels.gpkg`, `data/labels/splits.json`.

`src/earthmark/chips.py`:
- `@dataclass(frozen=True, slots=True) class DatasetStats: positive_patches:int; negative_patches:int; positive_chips:int; negative_chips:int; patch_dir:Path; chip_dir:Path`
- `async def build_patches(cfg, region, *, resolution: float, size: int, positive_per_feature: int, negative_per_feature: int, out_dir: Path) -> DatasetStats`
- `async def build_chips(cfg, region, *, resolution: float, size: int, stride: int, out_dir: Path) -> DatasetStats`
- `def dataset_stats(...) -> DatasetStats`
Patch `.npz` keys `x` (3,H,W float16), `y` (0/1), `feature_id`, `aoi`, `transform`,
`split`, `valid_mask`; chips `x`, `y` heatmap, `meta`. Write shards + `index.parquet`.

## eval and baselines (owner: eval agent)

`src/earthmark/eval.py`:
- `@dataclass(frozen=True, slots=True) class MatchResult: tp:int; fp:int; fn:int; matches: tuple[tuple[str,str,float],...]`
- `def match_predictions(preds: Sequence[Candidate], gts: Sequence[Feature], *, max_m: float=15.0) -> MatchResult`
- `def metrics_at(preds, gts, threshold: float, *, area_km2: float | None = None) -> dict[str,float]`
- `async def evaluate_run(run_dir: Path, labels_gpkg: Path, cfg: EvalConfig) -> dict[str,float]`
- `async def compare_runs(run_names: Sequence[str], out: Path) -> Path`
- bootstrap CIs by site; PR curve PNG; error gallery.
`src/earthmark/baselines.py`:
- `async def run_baseline(name: Literal["random","classical","dino","adaf"], cfg, region, fold, out_dir: Path) -> Path`
Classical Hough on LRM; DINOv2 via timm; ADAF timeboxed (write FAILED.md on failure).

## model and training (owner: model agent)

`src/earthmark/model.py`:
- `class PatchClassifier(nn.Module)` wrapping `timm.create_model("resnet18", pretrained=True, num_classes=1)`.
- `class ContextUNet(nn.Module)` wrapping `smp.Unet("efficientnet-b0", encoder_weights="imagenet", in_channels=3, classes=1)`.
- `def build_patch(...)`, `def build_unet(...)`, `def load_patch(path, device)`, `def load_unet(path, device)`.
- `@torch.inference_mode() def predict_patch_grid(model, stack: np.ndarray, *, size:int=112, stride:int=5, threshold:float=0.55) -> tuple[np.ndarray, list[Candidate]]`
- `def predict_unet(model, chip: np.ndarray, device) -> np.ndarray`
`src/earthmark/train.py`:
- `@dataclass(frozen=True, slots=True) class TrainReport: patch_ckpt: Path; unet_ckpt: Path; metrics: dict[str,float]`
- `async def train_all(cfg: TrainConfig, *, patches_dir: Path, chips_dir: Path, out_dir: Path) -> TrainReport`
MPS when available; seed; checkpoints `runs/az_patch_fold0/best.pt`, `runs/az_unet_fold0/best.pt`;
write `metrics.json`, `config.yaml`.
`src/earthmark/infer.py`:
- `async def infer_aoi(aoi: str, *, patch_ckpt: Path, unet_ckpt: Path, out: Path, stride: int=5) -> Path`
- write GeoPackage/GeoJSON candidates + 5 m probability grid + overlay.
`src/earthmark/screen.py`:
- `async def screen_region(cfg, *, patch_ckpt, unet_ckpt, stride_coarse, stride_fine, out: Path) -> Path`
Coarse-to-fine, NMS 20 m, resume manifest, never 5 m statewide.

## findings and web (owner: web agent)

`src/earthmark/findings.py`:
- `async def verify_finding(finding: Candidate, *, stack: Path, out_dir: Path, satellite: bool=True) -> Finding`
- `async def verify_findings(candidates: Path, *, out_dir: Path, limit: int=200) -> Path`
Packets: lidar 1 m hs315/hs45/lrm/slope, 0.5 m if LAZ, satellite, overlay, patch/unet, context.json, notes.md.
`src/earthmark/web.py` and `web/build.py`:
- `async def build_site(*, findings_path: Path, metrics_path: Path, out_dir: Path, include_restricted: bool=False) -> Path`
Pages: index, finding detail (satellite | lidar | model), methods, prior-work, transparency, about.
Jinja2 templates in `web/templates/`; CSS in `web/static/`; no Node, no external trackers.
`src/earthmark/release.py`:
- `async def release_check(root: Path) -> list[str]` (errors; empty pass).

## CLI

`src/earthmark/cli.py` is owned by the integrator. Do not edit it. Commands will call the
APIs above; keep signatures stable. If a signature must change, write `docs/CONTRACTS.md`.
