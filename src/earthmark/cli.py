"""Async-first Typer CLI for the earthmark pipeline."""

from __future__ import annotations

import functools
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Annotated

import anyio
import typer
from rich.console import Console

from .config import load_region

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
app.add_typer(sites_app, name="sites")
app.add_typer(labels_app, name="labels")
app.add_typer(patches_app, name="patches")
app.add_typer(chips_app, name="chips")
app.add_typer(eval_app, name="eval")
app.add_typer(findings_app, name="findings")
app.add_typer(web_app, name="web")


async def _await_coro[R](coro: Coroutine[object, object, R]) -> R:
    return await coro


def async_command[**P, R](func: Callable[P, Awaitable[R]]) -> Callable[P, R]:
    """Run an async Typer command on an AnyIO worker loop."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        return anyio.run(_await_coro, func(*args, **kwargs))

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
    from .regions.coverage import build_coverage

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
    from .fetch import fetch_aoi

    cfg = await load_region(region)
    kind_norm = kind.lower()
    if kind_norm not in {"dem", "lidar"}:
        msg = "--kind must be dem or lidar"
        raise typer.BadParameter(msg)
    paths = await fetch_aoi(cfg, aoi, kind_norm, out_dir)  # type: ignore[arg-type]
    console.print(f"[green]fetched[/green] {len(paths)} files into {out_dir / aoi}")


@app.command()
@async_command
async def terrain(
    region: Annotated[str, typer.Option()] = "az",
    aoi: Annotated[str, typer.Option()] = "circlestone",
    resolution: Annotated[float, typer.Option()] = 1.0,
) -> None:
    """Build DEM derivatives, LRM, 3-band stack, and preview."""
    from .fetch import clip_dem, select_dem_for_aoi
    from .geo import bbox_around
    from .terrain import build_terrain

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


@sites_app.command("build")
@async_command
async def sites_build(
    region: Annotated[str, typer.Option()] = "az",
    out_dir: Annotated[Path, typer.Option()] = Path("data"),
) -> None:
    """Aggregate Instagram, Wikipedia, NRHP, and manual seed sites."""
    from .sites import build_sites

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
    from .sites import load_sites, validate_sites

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
    from .sites import import_csv

    sites = await import_csv(csv, region)
    console.print(f"[green]imported[/green] {len(sites)} sites (not yet written)")


@labels_app.command("init")
@async_command
async def labels_init(
    aoi: Annotated[str, typer.Option()] = "circlestone",
    out: Annotated[Path, typer.Option()] = Path("data/labels/az_labels.gpkg"),
) -> None:
    """Create feature/negative/review layers for QGIS annotation."""
    from .labels import init_labels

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
    from .labels import bootstrap_labels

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
    from .labels import rasterize_labels

    path = await rasterize_labels(gpkg, stack, out, sigma_m=sigma)
    console.print(f"[green]heatmap[/green] {path}")


@labels_app.command("validate")
@async_command
async def labels_validate(
    region: Annotated[str, typer.Option()] = "az",
    gpkg: Annotated[Path, typer.Option()] = Path("data/labels/az_labels.gpkg"),
) -> None:
    """Check counts, class balance, split isolation, and duplicates."""
    from .labels import validate_labels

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
    from .chips import build_patches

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
    from .chips import build_chips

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
    from .config import load_eval
    from .eval import evaluate_run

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
    from .eval import compare_runs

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
    from .config import load_train
    from .train import train_all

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
    from .infer import infer_aoi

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
    from .screen import screen_region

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
    from .infer import benchmark_aoi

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
    from .findings import verify_findings

    path = await verify_findings(candidates, out_dir=out, limit=limit)
    console.print(f"[green]findings[/green] {path}")


@web_app.command("build")
@async_command
async def web_build(
    findings: Annotated[Path, typer.Option()] = Path("data/findings/findings.gpkg"),
    metrics: Annotated[Path, typer.Option()] = Path("runs/az_patch_fold0/metrics.json"),
    out: Annotated[Path, typer.Option()] = Path("web/dist"),
    include_restricted: Annotated[bool, typer.Option()] = False,
) -> None:
    """Build the static three-panel public site."""
    from .web import build_site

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
    from .release import release_check as check

    errors = await check(root)
    if errors:
        for error in errors:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(1)
    console.print("[green]release check passed[/green]")


if __name__ == "__main__":
    app()
