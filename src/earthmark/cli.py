"""Async-first Typer CLI for the earthmark pipeline."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, cast

import anyio
import typer
from rich.console import Console

from earthmark.config import load_region
from earthmark.frontier.cli import frontier_app

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

    from earthmark.fetch import Kind

console = Console()
app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Earthmark LiDAR archaeology pipeline."
)
sites_app = typer.Typer(no_args_is_help=True)
labels_app = typer.Typer(no_args_is_help=True)
patches_app = typer.Typer(no_args_is_help=True)
chips_app = typer.Typer(no_args_is_help=True)
eval_app = typer.Typer(no_args_is_help=True)
findings_app = typer.Typer(no_args_is_help=True)
web_app = typer.Typer(no_args_is_help=True)
hires_app = typer.Typer(no_args_is_help=True)
hires_labels_app = typer.Typer(no_args_is_help=True)
hires_statewide_app = typer.Typer(no_args_is_help=True)
hires_app.add_typer(hires_labels_app, name="labels")
hires_app.add_typer(hires_statewide_app, name="statewide")
app.add_typer(hires_app, name="hires")
app.add_typer(sites_app, name="sites")
app.add_typer(labels_app, name="labels")
app.add_typer(patches_app, name="patches")
app.add_typer(chips_app, name="chips")
app.add_typer(eval_app, name="eval")
app.add_typer(findings_app, name="findings")
app.add_typer(web_app, name="web")
app.add_typer(frontier_app, name="frontier")


async def _await_coro[R](coro: Coroutine[object, object, R]) -> R:
    return await coro


def async_command[**P, R](func: Callable[P, Awaitable[R]]) -> Callable[P, R]:
    """Run an async Typer command on an AnyIO worker loop."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        # anyio.run returns the awaited coroutine result, i.e. R.
        return cast("R", anyio.run(_await_coro, func(*args, **kwargs)))

    return wrapper


@app.command()
@async_command
async def coverage(
    region: Annotated[str, typer.Option(help="Region code")] = "az",
    out: Annotated[Path, typer.Option(help="Coverage CSV output")] = Path(
        "data/regions/az_coverage.csv"
    ),
) -> None:
    """Audit DEM/LPC coverage for every AOI without paginating the national tile list."""
    from earthmark.regions.coverage import build_coverage

    cfg = await load_region(region)
    path = await build_coverage(cfg, out)
    console.print(f"[green]coverage[/green] {path}")


@app.command()
@async_command
async def fetch(
    region: Annotated[str, typer.Option()] = "az",
    aoi: Annotated[str, typer.Option()] = "circlestone",
    kind: Annotated[str, typer.Option(help="dem or lidar")] = "dem",
    out_dir: Annotated[Path, typer.Option()] = Path("data/raw"),
) -> None:
    """Download AOI DEM or LAZ tiles with retries and size verification."""
    from earthmark.fetch import fetch_aoi

    cfg = await load_region(region)
    kind_norm = kind.lower()
    if kind_norm not in {"dem", "lidar"}:
        msg = "--kind must be dem or lidar"
        raise typer.BadParameter(msg)
    paths = await fetch_aoi(cfg, aoi, cast("Kind", kind_norm), out_dir)
    console.print(f"[green]fetched[/green] {len(paths)} files into {out_dir / aoi}")


@app.command()
@async_command
async def terrain(
    region: Annotated[str, typer.Option()] = "az",
    aoi: Annotated[str, typer.Option()] = "circlestone",
    resolution: Annotated[float, typer.Option()] = 1.0,
) -> None:
    """Build DEM derivatives, 5 m relief/openness, six-band stack, and preview."""
    from earthmark.fetch import clip_dem, select_dem_for_aoi
    from earthmark.geo import bbox_around
    from earthmark.terrain import build_terrain

    cfg = await load_region(region)
    aoi_cfg = cfg.aois[aoi]
    bbox = (
        bbox_around(aoi_cfg.center[0], aoi_cfg.center[1], aoi_cfg.buffer_m)
        if aoi_cfg.center is not None
        else aoi_cfg.bbox
    )
    if bbox is None:
        msg = f"AOI {aoi} has no extent"
        raise typer.BadParameter(msg)
    dem = await select_dem_for_aoi(cfg, aoi, Path("data/raw"))
    out_dir = Path("data/derived") / aoi
    source = out_dir / "source_dem.tif"
    await clip_dem(dem, bbox, source)
    result = await build_terrain(source, out_dir, aoi, resolution_m=resolution)
    console.print(
        f"[green]terrain[/green] {result.stack} crs={result.crs} "
        f"res={result.resolution_m} valid={result.valid_fraction:.3f}"
    )


@hires_app.command("preflight")
@async_command
async def hires_preflight(
    region: Annotated[str, typer.Option()] = "az_hires",
    out: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Verify QL1 density and tile coverage for every sample/training AOI."""
    from earthmark.hires_data import preflight_region, preflight_summary

    cfg = await load_region(region)
    target = out if out is not None else Path(cfg.data_root) / "preflight"
    report = await preflight_region(cfg, out_dir=target)
    console.print(preflight_summary(report))
    if not report.get("passed", False):
        raise typer.Exit(1)


@hires_app.command("fetch")
@async_command
async def hires_fetch(
    region: Annotated[str, typer.Option()] = "az_hires",
    aoi: Annotated[str, typer.Option()] = "circlestone",
    kind: Annotated[str, typer.Option()] = "lidar",
) -> None:
    """Download every QL1 LAZ tile intersecting an AOI plus its 200 m clip."""
    from earthmark.hires_data import fetch_aoi_lidar

    cfg = await load_region(region)
    if kind != "lidar":
        msg = "--kind must be lidar for hi-res"
        raise typer.BadParameter(msg)
    path = await fetch_aoi_lidar(cfg, aoi, out_dir=Path(cfg.data_root) / "raw")
    console.print(f"[green]fetched[/green] {path}")


@hires_app.command("terrain")
@async_command
async def hires_terrain(
    region: Annotated[str, typer.Option()] = "az_hires",
    aoi: Annotated[str, typer.Option()] = "circlestone",
    resolution: Annotated[float, typer.Option()] = 0.5,
) -> None:
    """Build the six-band terrain stack and four azimuth stacks for one AOI."""
    from earthmark.hires_data import build_aoi_terrain

    cfg = await load_region(region)
    result = await build_aoi_terrain(
        cfg,
        aoi,
        data_root=Path(cfg.data_root),
        resolution_m=resolution,
    )
    console.print(
        f"[green]terrain[/green] {result.stack} crs={result.crs} "
        f"res={result.resolution_m} valid={result.valid_fraction:.3f}"
    )


@hires_labels_app.command("assign")
@async_command
async def hires_labels_assign(
    region: Annotated[str, typer.Option()] = "az_hires",
    gpkg: Annotated[Path, typer.Option()] = Path("data_hires/labels/az_hires.gpkg"),
    seed: Annotated[int, typer.Option()] = 42,
) -> None:
    """Assign role-aware grouped folds (sample/heldout 0, validation 1, train 2-4)."""
    from earthmark.labels import assign_gpkg_splits

    cfg = await load_region(region)
    folds = await assign_gpkg_splits(gpkg, cfg, seed=seed)
    console.print(f"[green]labels[/green] folds={folds}")


@hires_labels_app.command("validate")
@async_command
async def hires_labels_validate(
    region: Annotated[str, typer.Option()] = "az_hires",
    gpkg: Annotated[Path, typer.Option()] = Path("data_hires/labels/az_hires.gpkg"),
    sample: Annotated[Path | None, typer.Option()] = None,
    heldout: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Check role folds, sample census, heldout counts, and 520 m isolation."""
    from earthmark.labels import validate_hires_labels

    cfg = await load_region(region)
    errors = validate_hires_labels(gpkg, cfg, sample_gpkg=sample, heldout_gpkg=heldout)
    if errors:
        for error in errors:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(1)
    console.print("[green]labels valid[/green]")


@hires_app.command("label-freeze")
@async_command
async def hires_label_freeze(
    region: Annotated[str, typer.Option()] = "az_hires",
    samples: Annotated[Path, typer.Option()] = Path("data_hires/labels/sample_frozen.gpkg"),
    heldout: Annotated[Path, typer.Option()] = Path("data_hires/labels/heldout_frozen.gpkg"),
    source: Annotated[Path, typer.Option()] = Path("data_hires/labels/az_hires.gpkg"),
    annotator: Annotated[str, typer.Option()] = "",
    qgis_scale: Annotated[str, typer.Option()] = "",
) -> None:
    """Freeze the four sample polygons and the heldout feature set with hashes."""
    from datetime import UTC, datetime

    from earthmark.hires import HELDOUT_MIN_FEATURES, SAMPLE_FEATURES
    from earthmark.labels import freeze_label_subset

    cfg = await load_region(region)
    _ = cfg
    metadata: dict[str, object] = {
        "frozen_at": datetime.now(UTC).isoformat(),
        "annotator": annotator,
        "qgis_scale": qgis_scale,
    }
    sample_path, sample_payload = freeze_label_subset(
        source, samples, names=SAMPLE_FEATURES, metadata=metadata, expected_role="sample"
    )
    console.print(f"[green]frozen[/green] {sample_path} n={sample_payload['features']}")
    if source.exists():
        frame = __import__("geopandas").read_file(source, layer="features")
        heldout_candidates = frame[
            (frame["split"].astype(int) == 0)
            & (~frame["feature_id"].astype(str).isin(SAMPLE_FEATURES))
        ]
        names = heldout_candidates["feature_id"].astype(str).tolist()
        if len(names) >= HELDOUT_MIN_FEATURES:
            held_path, held_payload = freeze_label_subset(
                source,
                heldout,
                names=names[:HELDOUT_MIN_FEATURES],
                metadata=metadata,
                expected_role="heldout",
            )
            console.print(f"[green]frozen[/green] {held_path} n={held_payload['features']}")
        else:
            console.print(
                f"[yellow]heldout not frozen: {len(names)} features "
                f"< {HELDOUT_MIN_FEATURES}[/yellow]"
            )


@hires_app.command("patches")
@async_command
async def hires_patches(
    region: Annotated[str, typer.Option()] = "az_hires",
    size: Annotated[int, typer.Option()] = 224,
    positive_per_feature: Annotated[int, typer.Option()] = 20,
    negative_per_feature: Annotated[int, typer.Option()] = 40,
    out: Annotated[Path, typer.Option()] = Path("data_hires/patches"),
    labels: Annotated[Path, typer.Option()] = Path("data_hires/labels/az_hires.gpkg"),
    roles: Annotated[str, typer.Option(help="Comma-separated AOI roles")] = "",
) -> None:
    """Build azimuth-aware 112 m polygon patches."""
    from earthmark.hires_chips import build_hires_patches

    cfg = await load_region(region)
    stats = await build_hires_patches(
        cfg,
        labels,
        derived_dir=Path(cfg.data_root) / "derived",
        out_dir=out,
        size=size,
        positive_per_feature=positive_per_feature,
        negative_per_feature=negative_per_feature,
        roles=tuple(role.strip() for role in roles.split(",") if role.strip()),
    )
    console.print(
        f"[green]patches[/green] +{stats.positive_patches} -{stats.negative_patches} "
        f"dropped={len(stats.dropped_features)}"
    )


@hires_app.command("chips")
@async_command
async def hires_chips(
    region: Annotated[str, typer.Option()] = "az_hires",
    size: Annotated[int, typer.Option()] = 1024,
    stride: Annotated[int, typer.Option()] = 256,
    out: Annotated[Path, typer.Option()] = Path("data_hires/chips"),
    labels: Annotated[Path, typer.Option()] = Path("data_hires/labels/az_hires.gpkg"),
    roles: Annotated[str, typer.Option(help="Comma-separated AOI roles")] = "",
) -> None:
    """Build 512 m chips with binary polygon masks and 520 m fold isolation."""
    from earthmark.hires_chips import build_hires_chips

    cfg = await load_region(region)
    stats = await build_hires_chips(
        cfg,
        labels,
        derived_dir=Path(cfg.data_root) / "derived",
        out_dir=out,
        size=size,
        stride=stride,
        roles=tuple(role.strip() for role in roles.split(",") if role.strip()),
    )
    console.print(f"[green]chips[/green] +{stats.positive_chips} -{stats.negative_chips}")


@hires_app.command("pretrain")
@async_command
async def hires_pretrain(
    region: Annotated[str, typer.Option()] = "az_hires",
    epochs: Annotated[int, typer.Option()] = 1,
    tiles: Annotated[int, typer.Option()] = 8,
    out: Annotated[Path, typer.Option()] = Path("runs/hires/ssl"),
) -> None:
    """DINO-style SSL on unlabelled training-AOI tiles; sample/heldout excluded."""
    from earthmark.config import load_train
    from earthmark.hires_ssl import pretrain

    cfg = await load_region(region)
    ssl_cfg = (await load_train("train_az_hires")).ssl
    report = await pretrain(
        cfg,
        ssl_cfg,
        data_root=Path(cfg.data_root),
        out_dir=out,
        epochs=epochs,
        tiles=tiles,
    )
    console.print(
        f"[green]ssl[/green] {report.backbone} loss={report.final_loss:.4f} device={report.device}"
    )


@hires_app.command("train")
@async_command
async def hires_train(
    config: Annotated[Path, typer.Option()] = Path("configs/train_az_hires.yaml"),
    run_id: Annotated[str, typer.Option()] = "iter1",
    region: Annotated[str, typer.Option()] = "az_hires",
    patches: Annotated[Path, typer.Option()] = Path("data_hires/patches"),
    chips: Annotated[Path, typer.Option()] = Path("data_hires/chips"),
    labels: Annotated[Path, typer.Option()] = Path("data_hires/labels/az_hires.gpkg"),
    init_patch: Annotated[Path | None, typer.Option()] = None,
    init_unet: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Train patch/U-Net on folds 2-4 and freeze fold-1 thresholds."""
    from earthmark.config import load_train
    from earthmark.hires_train import train_hires

    cfg = await load_region(region)
    manifest = await train_hires(
        cfg,
        await load_train(str(config)),
        run_dir=Path("runs/hires") / run_id,
        patches_dir=patches,
        chips_dir=chips,
        labels_gpkg=labels,
        init_patch=init_patch,
        init_unet=init_unet,
    )
    console.print(f"[green]trained[/green] {manifest['run_id']}")


@hires_app.command("hillclimb")
@async_command
async def hires_hillclimb(
    run_id: Annotated[str, typer.Option()] = "iter1",
    region: Annotated[str, typer.Option()] = "az_hires",
    labels: Annotated[Path, typer.Option()] = Path("data_hires/labels/sample_frozen.gpkg"),
    resolution: Annotated[float, typer.Option()] = 1.0,
) -> None:
    """Evaluate the sample set and record the iteration; stop on PASS_SAMPLE."""
    from datetime import UTC, datetime

    from earthmark.hires_eval import sample_evaluation

    cfg = await load_region(region)
    run_dir = Path("runs/hires") / run_id
    payload = sample_evaluation(
        cfg,
        run_dir,
        data_root=Path(cfg.data_root),
        resolution=resolution,
        label_gpkg=labels,
        artifact="sample_1m.json" if resolution >= 1.0 else "sample.json",
    )
    features = payload["features"]
    feature_count = len(features) if isinstance(features, dict) else 0
    lines = [
        f"## {run_id} ({datetime.now(UTC).date().isoformat()})",
        "",
        f"- resolution: {resolution} m",
        f"- hits: {payload['hit_count']}/{feature_count}",
        f"- bbox passes: {payload['bbox_pass_count']}/{feature_count}",
        f"- density: {payload['density_per_km2']} /km2",
        f"- failures: {payload['failures']}",
        "",
    ]
    iterations = run_dir / "iterations.md"
    iterations.parent.mkdir(parents=True, exist_ok=True)
    with iterations.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    console.print("\n".join(lines))
    if not payload["passes"]:
        raise typer.Exit(1)
    (run_dir / ("PASS_SAMPLE" if resolution < 1.0 else "PASS_SAMPLE_1M")).write_text(
        datetime.now(UTC).isoformat() + "\n", encoding="utf-8"
    )


@hires_app.command("city")
@async_command
async def hires_city(
    run_id: Annotated[str, typer.Option()] = "iter1",
    region: Annotated[str, typer.Option()] = "az_hires",
) -> None:
    """Screen city test AOIs with known-site masks and top-20 review sheets."""
    from earthmark.hires_eval import city_evaluation

    cfg = await load_region(region)
    payload = city_evaluation(cfg, Path("runs/hires") / run_id, data_root=Path(cfg.data_root))
    console.print(f"[green]city[/green] passes={payload['passes']}")
    if not payload["passes"]:
        raise typer.Exit(1)


@hires_app.command("negative")
@async_command
async def hires_negative(
    run_id: Annotated[str, typer.Option()] = "iter1",
    region: Annotated[str, typer.Option()] = "az_hires",
) -> None:
    """Measure false positives on eval-only negative controls."""
    from earthmark.hires_eval import negative_evaluation

    cfg = await load_region(region)
    payload = negative_evaluation(cfg, Path("runs/hires") / run_id, data_root=Path(cfg.data_root))
    console.print(f"[green]negative[/green] fp/km2={payload['fp_per_km2']}")
    if not payload["passes"]:
        raise typer.Exit(1)


@hires_app.command("eval-heldout")
@async_command
async def hires_eval_heldout(
    run_id: Annotated[str, typer.Option()] = "iter1",
    region: Annotated[str, typer.Option()] = "az_hires",
) -> None:
    """Run the single frozen held-out evaluation."""
    from earthmark.hires_eval import heldout_evaluation

    cfg = await load_region(region)
    payload = heldout_evaluation(cfg, Path("runs/hires") / run_id, data_root=Path(cfg.data_root))
    console.print(f"[green]heldout[/green] recall={payload['site_recall']}")
    if not payload["passes"]:
        raise typer.Exit(1)


@hires_app.command("acceptance")
@async_command
async def hires_acceptance(
    run_id: Annotated[str, typer.Option()] = "iter1",
    config: Annotated[Path, typer.Option()] = Path("configs/train_az_hires.yaml"),
) -> None:
    """Write acceptance.json: one row per gate, missing artifacts fail."""
    from earthmark.config import load_train
    from earthmark.hires_acceptance import write_acceptance

    cfg = await load_train(str(config))
    path = write_acceptance(Path("runs/hires") / run_id, cfg.gates)
    console.print(f"[green]acceptance[/green] {path}")


@hires_app.command("cross-region")
@async_command
async def hires_cross_region(
    run_id: Annotated[str, typer.Option()] = "iter1",
) -> None:
    """Zero-shot audit of Mexico, Colorado, and Alaska; writes cross_region.json."""
    from earthmark.hires_eval import cross_region_evaluation

    payload = await cross_region_evaluation(Path("runs/hires") / run_id)
    console.print(f"[green]cross-region[/green] passes={payload['passes']}")
    if not payload["passes"]:
        raise typer.Exit(1)


@hires_statewide_app.command("prepare")
def hires_statewide_prepare(
    region: Annotated[str, typer.Option()] = "az",
    workers: Annotated[int, typer.Option()] = 2,
) -> None:
    """Blocked until sample/city/negative/heldout/1 m gates pass."""
    from earthmark.hires_acceptance import require_all_passed

    _ = (region, workers)
    require_all_passed(Path("runs/hires/iter1"))
    console.print(
        "[yellow]statewide prepare is gated; gate artifacts passed, run the tile builder[/yellow]"
    )
    raise typer.Exit(2)


@hires_statewide_app.command("screen")
def hires_statewide_screen(
    run_id: Annotated[str, typer.Option()] = "PASS",
    stride_coarse: Annotated[int, typer.Option()] = 50,
    stride_fine: Annotated[int, typer.Option()] = 5,
    max_candidates: Annotated[int, typer.Option()] = 10000,
) -> None:
    """Blocked until all gates pass; never runs 5 m statewide."""
    from earthmark.hires_acceptance import require_all_passed

    _ = (stride_coarse, stride_fine, max_candidates)
    require_all_passed(Path("runs/hires") / run_id)
    console.print("[yellow]statewide screen is gated[/yellow]")
    raise typer.Exit(2)


@hires_app.command("heldout-select")
@async_command
async def hires_heldout_select(
    region: Annotated[str, typer.Option()] = "az_hires",
    out: Annotated[Path, typer.Option()] = Path("data_hires/heldout"),
    target: Annotated[int, typer.Option()] = 25,
    *,
    merge: Annotated[bool, typer.Option(help="Write a merged region YAML")] = False,
) -> None:
    """Deterministically select 25 NRHP clusters and write heldout AOIs."""
    from earthmark.hires_heldout import merge_region_config, write_selection

    cfg = await load_region(region)
    csv_path, yaml_path, clusters = await write_selection(cfg, out, target=target)
    console.print(f"[green]heldout[/green] {len(clusters)} clusters -> {csv_path} / {yaml_path}")
    if merge:
        base = Path("configs/regions") / f"{region}.yaml"
        merged = await anyio.to_thread.run_sync(merge_region_config, base, yaml_path, base)
        console.print(f"[green]merged[/green] {merged}")


@sites_app.command("build")
@async_command
async def sites_build(
    region: Annotated[str, typer.Option()] = "az",
    out_dir: Annotated[Path, typer.Option()] = Path("data"),
) -> None:
    """Aggregate Instagram, Wikipedia, NRHP, and manual seed sites."""
    from earthmark.sites import build_sites

    cfg = await load_region(region)
    report = await build_sites(cfg, out_dir)
    console.print(
        f"[green]sites[/green] {report.count} ({report.precise} precise) -> {report.sites_path}"
    )


@sites_app.command("validate")
@async_command
async def sites_validate(
    region: Annotated[str, typer.Option()] = "az",
    sites_path: Annotated[Path, typer.Option()] = Path("data/private/sites.parquet"),
) -> None:
    """Validate site provenance, bounds, duplicates, and sensitivity flags."""
    from earthmark.sites import load_sites, validate_sites

    cfg = await load_region(region)
    errors = validate_sites(await load_sites(sites_path), cfg.region)
    if errors:
        for error in errors:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(1)
    console.print("[green]sites valid[/green]")


@sites_app.command("import")
@async_command
async def sites_import(
    csv: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    region: Annotated[str, typer.Option()] = "az",
) -> None:
    """Import a user-supplied site CSV without bypassing AZSITE controls."""
    from earthmark.sites import import_csv

    sites = await import_csv(csv, region)
    console.print(f"[green]imported[/green] {len(sites)} sites (not yet written)")


@labels_app.command("init")
@async_command
async def labels_init(
    aoi: Annotated[str, typer.Option()] = "circlestone",
    out: Annotated[Path, typer.Option()] = Path("data/labels/az_labels.gpkg"),
) -> None:
    """Create feature/negative/review layers for QGIS annotation."""
    from earthmark.labels import init_labels

    path = await init_labels(Path("data/derived") / aoi / "stack.tif", out)
    console.print(f"[green]labels[/green] {path}")


@labels_app.command("bootstrap")
@async_command
async def labels_bootstrap(
    region: Annotated[str, typer.Option()] = "az",
    sites_path: Annotated[Path, typer.Option()] = Path("data/private/sites.parquet"),
    out: Annotated[Path, typer.Option()] = Path("data/labels/az_labels.gpkg"),
    max_weak: Annotated[int, typer.Option()] = 120,
) -> None:
    """Create weak site-center labels and grouped splits when manual labels are pending."""
    from earthmark.labels import bootstrap_labels

    cfg = await load_region(region)
    report = await bootstrap_labels(cfg, sites_path, out, max_weak=max_weak)
    console.print(f"[green]labels[/green] {report.features} features folds={report.folds}")


@labels_app.command("rasterize")
@async_command
async def labels_rasterize(
    gpkg: Annotated[Path, typer.Option()] = Path("data/labels/az_labels.gpkg"),
    stack: Annotated[Path, typer.Option()] = Path("data/derived/circlestone/stack.tif"),
    out: Annotated[Path, typer.Option()] = Path("data/labels/circlestone_heatmap.tif"),
    sigma: Annotated[float, typer.Option()] = 6.0,
) -> None:
    """Rasterize vector labels to a Gaussian heatmap aligned to the terrain stack."""
    from earthmark.labels import rasterize_labels

    path = await rasterize_labels(gpkg, stack, out, sigma_m=sigma)
    console.print(f"[green]heatmap[/green] {path}")


@labels_app.command("validate")
@async_command
async def labels_validate(
    region: Annotated[str, typer.Option()] = "az",
    gpkg: Annotated[Path, typer.Option()] = Path("data/labels/az_labels.gpkg"),
) -> None:
    """Check counts, class balance, split isolation, and duplicates."""
    from earthmark.labels import validate_labels

    cfg = await load_region(region)
    errors = validate_labels(gpkg, cfg)
    if errors:
        for error in errors:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(1)
    console.print("[green]labels valid[/green]")


@patches_app.command("build")
@async_command
async def patches_build(
    region: Annotated[str, typer.Option()] = "az",
    resolution: Annotated[float, typer.Option()] = 1.0,
    size: Annotated[int, typer.Option()] = 112,
    positive_per_feature: Annotated[int, typer.Option()] = 10,
    negative_per_feature: Annotated[int, typer.Option()] = 25,
    out: Annotated[Path, typer.Option()] = Path("data/patches"),
) -> None:
    """Build 3x112x112 patch crops, 10 positives and 25 local negatives per feature."""
    from earthmark.chips import build_patches

    cfg = await load_region(region)
    stats = await build_patches(
        cfg,
        region,
        resolution=resolution,
        size=size,
        positive_per_feature=positive_per_feature,
        negative_per_feature=negative_per_feature,
        out_dir=out,
    )
    console.print(f"[green]patches[/green] +{stats.positive_patches} -{stats.negative_patches}")


@chips_app.command("build")
@async_command
async def chips_build(
    region: Annotated[str, typer.Option()] = "az",
    resolution: Annotated[float, typer.Option()] = 1.0,
    size: Annotated[int, typer.Option()] = 512,
    stride: Annotated[int, typer.Option()] = 256,
    out: Annotated[Path, typer.Option()] = Path("data/chips"),
) -> None:
    """Build 512 m context chips and heatmap targets."""
    from earthmark.chips import build_chips

    cfg = await load_region(region)
    stats = await build_chips(
        cfg, region, resolution=resolution, size=size, stride=stride, out_dir=out
    )
    console.print(f"[green]chips[/green] +{stats.positive_chips} -{stats.negative_chips}")


@eval_app.command("report")
@async_command
async def eval_report(
    run_dir: Annotated[Path, typer.Argument(exists=True)],
    labels: Annotated[Path, typer.Option()] = Path("data/labels/az_labels.gpkg"),
    out: Annotated[Path, typer.Option()] = Path("runs/eval"),
) -> None:
    """Write metrics.json, report.md, PR curve, and error gallery."""
    from earthmark.config import load_eval
    from earthmark.eval import evaluate_run

    metrics = await evaluate_run(run_dir, labels, await load_eval())
    out.mkdir(parents=True, exist_ok=True)
    console.print(f"[green]metrics[/green] {metrics}")


@eval_app.command("compare")
@async_command
async def eval_compare(
    runs: Annotated[
        str, typer.Option(help="Space-separated run names")
    ] = "baseline_dino baseline_classical patch unet patch_plus_unet",
    out: Annotated[Path, typer.Option()] = Path("runs/comparison.md"),
) -> None:
    """Compare baselines and the two-stage detector on the same folds."""
    from earthmark.eval import compare_runs

    path = await compare_runs(tuple(runs.split()), out)
    console.print(f"[green]comparison[/green] {path}")


@app.command()
@async_command
async def train(
    config: Annotated[Path, typer.Option()] = Path("configs/train_az.yaml"),
    patches: Annotated[Path, typer.Option()] = Path("data/patches"),
    chips: Annotated[Path, typer.Option()] = Path("data/chips"),
    out: Annotated[Path, typer.Option()] = Path("runs"),
) -> None:
    """Train the patch classifier and context U-Net on MPS/CPU."""
    from earthmark.config import load_train
    from earthmark.train import train_all

    report = await train_all(
        await load_train(str(config)), patches_dir=patches, chips_dir=chips, out_dir=out
    )
    console.print(f"[green]trained[/green] patch={report.patch_ckpt} unet={report.unet_ckpt}")


@app.command()
@async_command
async def infer(
    aoi: Annotated[str, typer.Option()] = "circlestone",
    patch_checkpoint: Annotated[Path, typer.Option()] = Path("runs/az_patch_fold0/best.pt"),
    unet_checkpoint: Annotated[Path, typer.Option()] = Path("runs/az_unet_fold0/best.pt"),
    out: Annotated[Path, typer.Option()] = Path("data/candidates/circlestone.gpkg"),
    stride: Annotated[int, typer.Option()] = 5,
) -> None:
    """Run coarse/fine inference on one AOI and write candidates plus probability grid."""
    from earthmark.infer import infer_aoi

    path = await infer_aoi(
        aoi,
        patch_ckpt=patch_checkpoint,
        unet_ckpt=unet_checkpoint,
        out=out,
        stride=stride,
    )
    console.print(f"[green]infer[/green] {path}")


@app.command()
@async_command
async def screen(
    region: Annotated[str, typer.Option()] = "az",
    patch_checkpoint: Annotated[Path, typer.Option()] = Path("runs/az_patch_fold0/best.pt"),
    unet_checkpoint: Annotated[Path, typer.Option()] = Path("runs/az_unet_fold0/best.pt"),
    stride_coarse: Annotated[int, typer.Option()] = 50,
    stride_fine: Annotated[int, typer.Option()] = 5,
    out: Annotated[Path, typer.Option()] = Path("data/candidates/az_candidates.gpkg"),
) -> None:
    """Screen a region coarse-to-fine; never run 5 m stride statewide."""
    from earthmark.screen import screen_region

    cfg = await load_region(region)
    path = await screen_region(
        cfg,
        patch_ckpt=patch_checkpoint,
        unet_ckpt=unet_checkpoint,
        stride_coarse=stride_coarse,
        stride_fine=stride_fine,
        out=out,
    )
    console.print(f"[green]screen[/green] {path}")


@app.command()
@async_command
async def benchmark(
    aoi: Annotated[str, typer.Option()] = "circlestone",
    stride_coarse: Annotated[int, typer.Option()] = 50,
    tiles: Annotated[int, typer.Option()] = 4800,
) -> None:
    """Measure patch throughput and project statewide hours."""
    from earthmark.infer import benchmark_aoi

    result = await benchmark_aoi(aoi, stride_coarse=stride_coarse, statewide_tiles=tiles)
    console.print(result)


@findings_app.command("verify")
@async_command
async def findings_verify(
    candidates: Annotated[Path, typer.Option()] = Path("data/candidates/circlestone.gpkg"),
    limit: Annotated[int, typer.Option()] = 200,
    out: Annotated[Path, typer.Option()] = Path("data/verification"),
) -> None:
    """Generate desk-verification packets and the findings registry."""
    from earthmark.findings import verify_findings

    path = await verify_findings(candidates, out_dir=out, limit=limit)
    console.print(f"[green]findings[/green] {path}")


@web_app.command("build")
@async_command
async def web_build(
    findings: Annotated[Path, typer.Option()] = Path("data/findings/findings.gpkg"),
    metrics: Annotated[Path, typer.Option()] = Path("runs/az_patch_fold0/metrics.json"),
    out: Annotated[Path, typer.Option()] = Path("web/dist"),
    *,
    include_restricted: Annotated[bool, typer.Option()] = False,
) -> None:
    """Build the static three-panel public site."""
    from earthmark.web import build_site

    path = await build_site(
        findings_path=findings,
        metrics_path=metrics,
        out_dir=out,
        include_restricted=include_restricted,
    )
    console.print(f"[green]web[/green] {path}")


@app.command("release-check")
@async_command
async def release_check(
    root: Annotated[Path, typer.Option()] = Path(),
) -> None:
    """Fail on sensitive data, missing comparison, or unsupported claims."""
    from earthmark.release import release_check as check

    errors = await check(root)
    if errors:
        for error in errors:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(1)
    console.print("[green]release check passed[/green]")


if __name__ == "__main__":
    app()
