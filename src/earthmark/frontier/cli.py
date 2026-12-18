"""Typer surface for the Earthmark Omni frontier pipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Never

import httpx
import typer
from rich.console import Console

from earthmark.frontier.config import DEFAULT_CONFIG, load_config
from earthmark.net import make_client

if TYPE_CHECKING:
    from earthmark.frontier.sources.base import SourceTile

console = Console()
frontier_app = typer.Typer(no_args_is_help=True, add_completion=False)
dataset_app = typer.Typer(no_args_is_help=True)
synth_app = typer.Typer(no_args_is_help=True)
frontier_app.add_typer(dataset_app, name="dataset")
frontier_app.add_typer(synth_app, name="synth")


def _run_dir(root: Path, run_id: str) -> Path:
    return root / "runs" / "omni" / run_id


def _manifest(root: Path) -> Path:
    return root / "data" / "frontier" / "manifest.parquet"


def _require_chactun_rows(extracted: dict[str, Path], rows: list[SourceTile]) -> None:
    """Fail when Chactún extraction wrote masks that produced no manifest rows."""
    if extracted["masks"] and not rows:
        msg = "Chactún extraction produced masks but no rows"
        raise RuntimeError(msg)


def _unknown_source(source: str) -> Never:
    console.print(f"[red]unknown source {source}[/red]")
    raise typer.Exit(2)


def _record_unresolved(root: Path, source: str, reason: str) -> None:
    target = root / "data" / "frontier" / "unresolved_sources.json"
    payload: dict[str, str] = {}
    if target.is_file():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            payload = {str(key): str(value) for key, value in existing.items()}
    payload[source] = reason
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@dataset_app.command("fetch")
def dataset_fetch(
    source: Annotated[str, typer.Option()] = "chactun",
    root: Annotated[Path, typer.Option()] = Path(),
    max_tiles: Annotated[int, typer.Option()] = 2500,
) -> None:
    """Download a public source, extract it, and write the no-human manifest."""
    from earthmark.frontier.corpus import manifest_summary, read_manifest, write_manifest
    from earthmark.frontier.sources import chactun, he_uk, ireland

    root = root.resolve()
    existing: list[dict[str, Any]] = []
    manifest_path = _manifest(root)
    if manifest_path.is_file():
        existing = read_manifest(manifest_path)
    if source not in {"chactun", "he_uk", "ireland"}:
        _unknown_source(source)

    async def acquire() -> list[SourceTile]:
        if source == "chactun":
            archives = await chactun.download(root / "data" / "frontier")
            extracted = chactun.extract(archives, root / "data" / "frontier")
            rows = chactun.build_rows(root / "data" / "frontier")
            _require_chactun_rows(extracted, rows)
            return rows
        async with make_client() as client:
            if source == "he_uk":
                raw = root / "data" / "frontier" / "raw" / "uk"
                labels = await he_uk.fetch_labels(client, raw / "HE_AIM.geojson")
                await he_uk.fetch_tiles(client, labels, raw / "lidar", max_tiles=max_tiles)
                return he_uk.build_rows(labels, raw / "lidar")
            raw = root / "data" / "frontier" / "raw" / "ireland"
            labels = await ireland.fetch(raw / "SMR.geojson")
            return ireland.build_rows(labels, raw / "lidar")

    try:
        rows = asyncio.run(acquire())
    except (OSError, ValueError, httpx.HTTPError) as exc:
        _record_unresolved(root, source, f"{type(exc).__name__}: {exc}")
        console.print(f"[red]{source} fetch failed: {exc}[/red]")
        raise typer.Exit(1) from exc
    if not rows:
        _record_unresolved(root, source, "fetch produced no manifest rows")
        console.print(f"[red]{source} produced no rows[/red]")
        raise typer.Exit(1)
    merged = {str(row.get("tile_id")): row for row in existing}
    for row in rows:
        merged[str(row.tile_id)] = row.as_row()
    path = write_manifest(merged.values(), manifest_path)
    summary = manifest_summary(path)
    console.print(f"[green]{source}[/green] {len(rows)} tiles -> {path}")
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@dataset_app.command("az-tiles")
def dataset_az_tiles(
    root: Annotated[Path, typer.Option()] = Path(),
    labels: Annotated[Path, typer.Option()] = Path("data_hires/labels/human.gpkg"),
    out: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/tiles"),
) -> None:
    """Rebuild Arizona tiles on annotation-aligned terrain views."""
    from earthmark.frontier.tiles import build_arizona_tiles

    root = root.resolve()
    summary = build_arizona_tiles(
        root=root,
        labels_path=(root / labels).resolve(),
        out_dir=(root / out).resolve(),
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@dataset_app.command("az-instance-tiles")
def dataset_az_instance_tiles(
    root: Annotated[Path, typer.Option()] = Path(),
    labels: Annotated[Path, typer.Option()] = Path("data_hires/labels/human.gpkg"),
    out: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/instance_tiles"),
    samples: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/instance_samples"),
    *,
    no_samples: Annotated[bool, typer.Option()] = False,
    allow_unverified: Annotated[bool, typer.Option()] = False,
) -> None:
    """Build fixed-GSD instance targets for the Arizona specialist."""
    from earthmark.frontier.instance_data import build_arizona_instance_tiles

    root = root.resolve()
    summary = build_arizona_instance_tiles(
        root=root,
        out_dir=(root / out).resolve(),
        samples_dir=(root / samples).resolve(),
        labels_path=(root / labels).resolve(),
        include_samples=not no_samples,
        allow_unverified=allow_unverified,
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@dataset_app.command("az-reviewed-tiles")
def dataset_az_reviewed_tiles(
    root: Annotated[Path, typer.Option()] = Path(),
    labels: Annotated[Path, typer.Option()] = Path("data_hires/labels/reviewed_labels.gpkg"),
    out: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/instance_tiles"),
    stats: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/instance_stats.json"),
) -> None:
    """Build native-resolution tiles from reviewed polygons."""
    from earthmark.frontier.instance_data import build_reviewed_instance_tiles

    root = root.resolve()
    summary = build_reviewed_instance_tiles(
        root=root,
        out_dir=(root / out).resolve(),
        labels_path=(root / labels).resolve(),
        stats_path=(root / stats).resolve(),
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@dataset_app.command("az-bootstrap-tiles")
def dataset_az_bootstrap_tiles(
    root: Annotated[Path, typer.Option()] = Path(),
    out: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/bootstrap_tiles"),
) -> None:
    """Build fixed-GSD instance targets from AI-bootstrap and negative Arizona crops."""
    from earthmark.frontier.instance_data import build_bootstrap_instance_tiles

    root = root.resolve()
    summary = build_bootstrap_instance_tiles(
        root=root,
        out_dir=(root / out).resolve(),
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@dataset_app.command("az-synthetic-instance")
def dataset_az_synthetic_instance(
    root: Annotated[Path, typer.Option()] = Path(),
    out: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/instance_synthetic"),
    count: Annotated[int, typer.Option()] = 32,
) -> None:
    """Paste synthetic room complexes onto unlabeled Arizona terrain."""
    from earthmark.frontier.instance_synthetic import build_synthetic_instance_tiles

    root = root.resolve()
    summary = build_synthetic_instance_tiles(
        root=root,
        out_dir=(root / out).resolve(),
        count=count,
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@dataset_app.command("he-aim-tiles")
def dataset_he_aim_tiles(
    root: Annotated[Path, typer.Option()] = Path(),
    labels: Annotated[Path, typer.Option()] = Path("data/frontier/raw/uk/HE_AIM.geojson"),
    dem: Annotated[Path, typer.Option()] = Path("data/frontier/raw/uk/dem"),
    out: Annotated[Path, typer.Option()] = Path("data/frontier/raw/uk/aim_instances"),
    layer: Annotated[str, typer.Option()] = "STRUCTURE",
    limit_projects: Annotated[int | None, typer.Option()] = None,
    *,
    fetch_missing: Annotated[bool, typer.Option()] = True,
) -> None:
    """Build HE AIM STRUCTURE instance tiles for cross-domain pretraining."""
    from earthmark.frontier.sources.he_uk import build_instance_tiles

    root = root.resolve()

    async def run() -> dict[str, Any]:
        async with make_client() as client:
            return await build_instance_tiles(
                client,
                (root / labels).resolve(),
                (root / dem).resolve(),
                (root / out).resolve(),
                layer=layer,
                limit_projects=limit_projects,
                fetch_missing=fetch_missing,
            )

    summary = asyncio.run(run())
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@dataset_app.command("ireland-tiles")
def dataset_ireland_tiles(
    root: Annotated[Path, typer.Option()] = Path(),
    labels: Annotated[Path, typer.Option()] = Path("data/frontier/raw/ireland/SMR.geojson"),
    out: Annotated[Path, typer.Option()] = Path("data/frontier/raw/ireland/tiles"),
    select: Annotated[int, typer.Option()] = 20,
) -> None:
    """Fetch valid 1 m GSI LiDAR tiles around public SMR points."""
    from earthmark.frontier.tiles import build_ireland_tiles

    root = root.resolve()
    summary = asyncio.run(
        build_ireland_tiles(
            root=root,
            labels_path=(root / labels).resolve(),
            out_dir=(root / out).resolve(),
            select=select,
        )
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@dataset_app.command("manifest")
def dataset_manifest(
    root: Annotated[Path, typer.Option()] = Path(),
) -> None:
    """Print manifest counts, sources, splits, and total FOV."""
    from earthmark.frontier.corpus import manifest_summary

    path = _manifest(root.resolve())
    if not path.is_file():
        console.print(f"[red]manifest missing: {path}[/red]")
        raise typer.Exit(2)
    console.print(json.dumps(manifest_summary(path), indent=2, sort_keys=True))


@frontier_app.command("verify-no-human")
def verify_no_human(
    manifest: Annotated[Path, typer.Option()] = Path("data/frontier/manifest.parquet"),
) -> None:
    """Fail non-zero if any training row is human-derived."""
    from earthmark.frontier.corpus import verify_no_human as verify

    report = verify(manifest)
    console.print(
        f"train_rows={report.train_rows} human_rows={report.human_rows} ok={str(report.ok).lower()}"
    )
    if not report.ok:
        for violation in report.violations:
            console.print(f"[red]{violation}[/red]")
        raise typer.Exit(1)


@synth_app.command("smoke")
def synth_smoke(
    count: Annotated[int, typer.Option()] = 8,
    seed: Annotated[int, typer.Option()] = 1,
    out: Annotated[Path, typer.Option()] = Path("/tmp/omni_synth"),  # ruff: ignore[hardcoded-temp-file] - fixed scratch default for the smoke command
) -> None:
    """Generate and validate a deterministic synthetic smoke pack."""
    from earthmark.frontier.synthetic import generate, smoke_pack, validate

    written = smoke_pack(out, count=count, seed=seed)
    tile = generate(seed)
    errors = validate(tile)
    if errors:
        console.print(f"[red]{errors}[/red]")
        raise typer.Exit(1)
    console.print(
        f"[green]synth[/green] {len(written)} tiles; views={tile.views.shape} "
        f"mask={int(tile.mask.sum())} category={tile.category}"
    )


@frontier_app.command("train-localizer")
def train_localizer_cmd(
    config: Annotated[Path, typer.Option()] = DEFAULT_CONFIG,
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    domain: Annotated[str, typer.Option()] = "terrain",
    *,
    smoke: Annotated[bool, typer.Option()] = False,
    max_steps: Annotated[int | None, typer.Option()] = None,
    batch: Annotated[int, typer.Option()] = 2,
    device: Annotated[str | None, typer.Option()] = None,
    pretrained: Annotated[bool, typer.Option()] = False,
    resume: Annotated[Path | None, typer.Option()] = None,
    exclude: Annotated[str, typer.Option(help="comma-separated tile stems")] = "",
    patch_size: Annotated[int | None, typer.Option()] = None,
    positive_center: Annotated[float, typer.Option()] = 0.0,
    output_name: Annotated[str, typer.Option(help="checkpoint directory name")] = "",
) -> None:
    """Train or continue a recall-first ConvNeXt-T localizer domain."""
    from earthmark.frontier.localizer import train_localizer

    cfg = load_config(config)
    run_dir = _run_dir(root.resolve(), run_id)
    if smoke and max_steps is None:
        max_steps = 20
    metrics = train_localizer(
        manifest=_manifest(root.resolve()),
        out_dir=run_dir / (output_name or f"localizer_{domain}"),
        run_id=run_id,
        domain=domain,
        epochs=int(cfg.localizer.get("epochs", 20)),
        batch=batch,
        lr=float(cfg.localizer.get("lr", 1e-4)),
        seed=cfg.seed,
        smoke=smoke,
        max_steps=max_steps,
        device=device,
        pretrained=pretrained,
        resume_path=resume,
        exclude={item.strip() for item in exclude.split(",") if item.strip()},
        patch_size=patch_size,
        positive_center=positive_center,
    )
    console.print(
        json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2)
    )


@frontier_app.command("train-instance-localizer")
def train_instance_localizer_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "v5",
    max_steps: Annotated[int, typer.Option()] = 450,
    batch: Annotated[int, typer.Option()] = 2,
    device: Annotated[str | None, typer.Option()] = None,
    *,
    pretrained: Annotated[bool, typer.Option()] = True,
    bootstrap: Annotated[bool, typer.Option()] = False,
    exclude: Annotated[str, typer.Option(help="comma-separated crop stems")] = "",
    resume: Annotated[Path | None, typer.Option()] = None,
    instance_dir: Annotated[Path | None, typer.Option()] = None,
    synthetic: Annotated[bool, typer.Option()] = False,
    allow_unverified: Annotated[bool, typer.Option()] = False,
    instance_stats: Annotated[Path, typer.Option()] = Path(
        "data/frontier/raw/arizona/instance_stats.json"
    ),
    split: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/split_site.json"),
    inner_val_site: Annotated[str, typer.Option()] = "",
    pretrain_encoder: Annotated[Path | None, typer.Option()] = None,
    pretrain_steps: Annotated[int, typer.Option()] = 100,
    final_checkpoint: Annotated[bool, typer.Option()] = False,
    output_name: Annotated[str, typer.Option()] = "localizer_arizona_instance",
) -> None:
    """Train the multi-head fixed-GSD Arizona instance localizer."""
    from earthmark.frontier.instance_train import train_instance_localizer

    root = root.resolve()
    metrics = train_instance_localizer(
        manifest=_manifest(root),
        out_dir=_run_dir(root, run_id) / output_name,
        run_id=run_id,
        max_steps=max_steps,
        batch=batch,
        device=device,
        pretrained=pretrained,
        exclude={item.strip() for item in exclude.split(",") if item.strip()},
        include_bootstrap=bootstrap,
        resume_path=resume.resolve() if resume else None,
        instance_dir=instance_dir.resolve() if instance_dir else None,
        instance_stats=(root / instance_stats).resolve(),
        split_path=(root / split).resolve(),
        inner_val_site=inner_val_site or None,
        pretrain_encoder=(root / pretrain_encoder).resolve() if pretrain_encoder else None,
        pretrain_steps=pretrain_steps,
        final_checkpoint=final_checkpoint,
        include_synthetic=synthetic,
        allow_crops=(
            {
                path.stem
                for path in (instance_dir or Path("data/frontier/raw/arizona/instance_tiles")).glob(
                    "*.npz"
                )
            }
            if allow_unverified
            else None
        ),
    )
    console.print(
        json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2)
    )


@frontier_app.command("rank-unlabeled")
def rank_unlabeled_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "v20",
    limit: Annotated[int, typer.Option()] = 20,
    max_candidates: Annotated[int, typer.Option()] = 40,
    device: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Rank unlabeled Arizona crops for the next human-labeling round."""
    from earthmark.frontier.active import rank_unlabeled_crops

    root = root.resolve()
    run_dir = root / "runs" / "omni" / run_id
    report = rank_unlabeled_crops(
        root=root,
        model_path=run_dir / "localizer_arizona_instance_all" / "best.pt",
        out_path=run_dir / "unlabeled_rank.json",
        limit=limit,
        max_candidates=max_candidates,
        device=device,
    )
    console.print(json.dumps(report["ranked"], indent=2, sort_keys=True))


@frontier_app.command("train-dino-enclosure")
def train_dino_enclosure_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "v20",
    tile_dir: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/instance_tiles"),
    steps: Annotated[int, typer.Option()] = 300,
    batch: Annotated[int, typer.Option()] = 2,
    device: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Train the frozen DINOv3 enclosure branch (never on samples)."""
    from earthmark.frontier.dino_enclosure import train_dino_enclosure

    root = root.resolve()
    metrics = train_dino_enclosure(
        tile_dir=(root / tile_dir).resolve(),
        out_dir=(root / "runs" / "omni" / run_id / "dino_enclosure").resolve(),
        steps=steps,
        batch=batch,
        device=device,
    )
    console.print(
        json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2)
    )


@frontier_app.command("evaluate-dino-samples")
def evaluate_dino_samples_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "v20",
    device: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Evaluate the DINOv3 branch on the four frozen samples."""
    from earthmark.frontier.dino_enclosure import evaluate_dino_samples

    root = root.resolve()
    run_dir = root / "runs" / "omni" / run_id
    report = evaluate_dino_samples(
        root=root,
        checkpoint=run_dir / "dino_enclosure" / "best.pt",
        out_path=run_dir / "dino_sample_report.json",
        device=device,
    )
    console.print(json.dumps(report, indent=2, sort_keys=True))


@frontier_app.command("build-world-model")
def build_world_model_cmd(
    config: Annotated[Path, typer.Option()] = DEFAULT_CONFIG,
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    limit: Annotated[int, typer.Option()] = 2000,
    device: Annotated[str | None, typer.Option()] = None,
    *,
    prefer_vjepa: Annotated[bool, typer.Option()] = False,
) -> None:
    """Train the small masked-view predictor against frozen world features."""
    from earthmark.frontier.world_model import train_predictor

    cfg = load_config(config)
    run_dir = _run_dir(root.resolve(), run_id)
    metrics = train_predictor(
        out_dir=run_dir / "world_model",
        steps=limit,
        seed=cfg.seed,
        device=device,
        prefer_vjepa=prefer_vjepa,
    )
    console.print(json.dumps(metrics, indent=2, sort_keys=True))


@frontier_app.command("qwen-smoke")
def qwen_smoke_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    limit: Annotated[int, typer.Option()] = 3,
    backend: Annotated[str, typer.Option()] = "mlx",
) -> None:
    """Verify frozen Qwen on public Chactún positives and empty tiles."""
    from earthmark.frontier.agent import QwenVerifier, TeacherUnavailable
    from earthmark.frontier.corpus import read_manifest
    from earthmark.frontier.dataset import ChactunDataset
    from earthmark.frontier.views import montage

    run_dir = _run_dir(root.resolve(), run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for row in read_manifest(_manifest(root.resolve()))
        if row.get("source") == "chactun" and row.get("split") == "test"
    ]
    dataset = ChactunDataset(rows, view_mode="chactun")
    positives = []
    negatives = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if float(sample["mask"].sum()) > 0 and len(positives) < limit:
            positives.append(sample)
        elif float(sample["mask"].sum()) <= 0.0 and len(negatives) < limit:
            negatives.append(sample)
        if len(positives) >= limit and len(negatives) >= limit:
            break
    verifier = QwenVerifier(
        backend=backend,
        cache_path=run_dir / "qwen_smoke_cache.json",
    )
    results = []
    for expected, sample in [(True, item) for item in positives] + [
        (False, item) for item in negatives
    ]:
        try:
            verdict = verifier.verify(montage(sample["image"].numpy()))
            results.append(
                {
                    "expected": expected,
                    "predicted": verdict.archaeological,
                    "confidence": verdict.confidence,
                    "correct": verdict.archaeological == expected,
                    "backend": verdict.backend,
                }
            )
        except TeacherUnavailable as exc:
            results.append({"expected": expected, "error": str(exc), "correct": False})
    correct = sum(1 for row in results if row["correct"])
    report = {
        "correct": correct,
        "total": len(results),
        "results": results,
        "backend": backend,
    }
    (run_dir / "qwen_smoke.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    console.print(json.dumps(report, indent=2, sort_keys=True))
    if correct != len(results):
        raise typer.Exit(1)


@frontier_app.command("build-jev-dataset")
def build_jev_dataset_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    teachers: Annotated[str, typer.Option(help="comma list: jev,qwen")] = "qwen",
    count: Annotated[int, typer.Option()] = 4096,
    seed: Annotated[int, typer.Option()] = 1,
) -> None:
    """Build deterministic evidence rows and record teacher availability."""
    from earthmark.frontier.jev_data import build_jev_dataset

    run_dir = _run_dir(root.resolve(), run_id)
    summary = build_jev_dataset(
        run_dir=run_dir,
        manifest=_manifest(root.resolve()),
        count=count,
        seed=seed,
    )
    requested = [item.strip() for item in teachers.split(",") if item.strip()]
    availability = {
        "jev": "requested" if "jev" in requested else "not_requested",
        "qwen": "requested" if "qwen" in requested else "not_requested",
    }
    if "jev" in requested:
        from earthmark.frontier.agent import JevTeacher

        availability["jev"] = "available" if JevTeacher().available else "unavailable_no_key"
    summary["teachers"] = availability
    (run_dir / "jev_dataset.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@frontier_app.command("build-external-jev")
def build_external_jev_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    limit: Annotated[int, typer.Option()] = 120,
    device: Annotated[str | None, typer.Option()] = None,
    *,
    qwen: Annotated[bool, typer.Option()] = True,
    qwen_limit: Annotated[int, typer.Option()] = 500,
) -> None:
    """Build real-feature Micro-Jev evidence from public Chactún masks."""
    from earthmark.frontier.jev_external import build_external_jevs

    run_dir = _run_dir(root.resolve(), run_id)
    localizer = run_dir / "localizer_chactun" / "best.pt"
    if not localizer.is_file():
        localizer = run_dir / "localizer_terrain" / "best.pt"
    summary = build_external_jevs(
        manifest=_manifest(root.resolve()),
        localizer_path=localizer,
        out=run_dir / "jev_external.npz",
        limit=limit,
        device=device,
        world_path=run_dir / "world_model" / "jepa_predictor.pt",
        use_qwen=qwen,
        qwen_limit=qwen_limit,
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@frontier_app.command("train-micro-jev")
def train_micro_jev_cmd(
    config: Annotated[Path, typer.Option()] = DEFAULT_CONFIG,
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    epochs: Annotated[int, typer.Option()] = 24,
    *,
    qat: Annotated[bool, typer.Option()] = True,
    seed: Annotated[int, typer.Option()] = 42,
    data: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Train the calibrated typed decision model."""
    from earthmark.frontier.jev_train import train_micro_jev

    cfg = load_config(config)
    run_dir = _run_dir(root.resolve(), run_id)
    metrics = train_micro_jev(
        run_dir=run_dir,
        epochs=epochs,
        seed=seed,
        qat_from_epoch=int(cfg.micro_jev.get("qat_from_epoch", 4)) if qat else epochs + 1,
        data_path=data if data is not None else run_dir / "jev_dataset.npz",
        smoke=epochs <= 8,
    )
    console.print(
        json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2)
    )


@frontier_app.command("calibrate-micro-jev")
def calibrate_micro_jev_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    data: Annotated[Path | None, typer.Option()] = None,
    scope: Annotated[str, typer.Option()] = "synthetic_only",
) -> None:
    """Fit temperature/LUT thresholds on the disjoint calibration split."""
    from earthmark.frontier.jev_calibrate import calibrate_micro_jev

    run_dir = _run_dir(root.resolve(), run_id)
    result = calibrate_micro_jev(
        run_dir=run_dir,
        data_path=data if data is not None else run_dir / "jev_dataset.npz",
        scope=scope,
    )
    console.print(json.dumps(result, indent=2, sort_keys=True))


@frontier_app.command("quantize-micro-jev")
def quantize_micro_jev_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    data: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Export int8 weights, activation scales, and the sigmoid LUT."""
    from earthmark.frontier.jev_quantize import quantize_micro_jev

    run_dir = _run_dir(root.resolve(), run_id)
    result = quantize_micro_jev(
        run_dir=run_dir,
        data_path=data if data is not None else run_dir / "jev_dataset.npz",
    )
    console.print(json.dumps(result, indent=2, sort_keys=True))


@frontier_app.command("parity-micro-jev")
def parity_micro_jev_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    vectors: Annotated[int, typer.Option()] = 500,
    data: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Assert fixed-point torch/NumPy parity."""
    from earthmark.frontier.jev_quantize import parity_micro_jev

    run_dir = _run_dir(root.resolve(), run_id)
    result = parity_micro_jev(
        run_dir=run_dir,
        vectors=vectors,
        data_path=data if data is not None else run_dir / "jev_dataset.npz",
    )
    console.print(json.dumps(result, indent=2, sort_keys=True))
    if not result["bit_exact"]:
        raise typer.Exit(1)


@frontier_app.command("self-play")
def self_play_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    rounds: Annotated[int, typer.Option()] = 1,
    tiles: Annotated[int, typer.Option()] = 256,
    seed: Annotated[int, typer.Option()] = 42,
) -> None:
    """Run synthetic distillation rounds; no human review or teacher backend."""
    from earthmark.frontier.self_play import run_self_play

    result = run_self_play(
        run_dir=_run_dir(root.resolve(), run_id),
        rounds=rounds,
        tiles_per_round=tiles,
        seed=seed,
    )
    console.print(json.dumps(result, indent=2, sort_keys=True))


@frontier_app.command("evaluate")
def evaluate_cmd(
    config: Annotated[Path, typer.Option()] = DEFAULT_CONFIG,
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    suites: Annotated[str, typer.Option()] = "chactun,arizona,uk,ireland",
    limit: Annotated[int | None, typer.Option()] = None,
    device: Annotated[str | None, typer.Option()] = None,
    *,
    strict: Annotated[bool, typer.Option()] = False,
    split: Annotated[Path, typer.Option()] = Path("data/frontier/raw/arizona/split_site.json"),
    thresholds: Annotated[Path, typer.Option()] = Path(
        "data/frontier/raw/arizona/eval_protocol.json"
    ),
    sample_match: Annotated[str, typer.Option()] = "box",
    negatives: Annotated[Path | None, typer.Option()] = None,
    dino_checkpoint: Annotated[Path | None, typer.Option()] = None,
    sample_model: Annotated[list[Path] | None, typer.Option()] = None,
) -> None:
    """Evaluate external suites and the two Arizona held-out sets."""
    from earthmark.frontier.evaluate import evaluate_all

    if sample_model is None:
        sample_model = []
    cfg = load_config(config)
    run_dir = _run_dir(root.resolve(), run_id)
    requested = {item.strip() for item in suites.split(",") if item.strip()}
    required: list[Path] = []
    if "chactun" in requested:
        required.append(run_dir / "localizer_chactun" / "best.pt")
    if "arizona" in requested:
        required.append(run_dir / "localizer_arizona_instance_all" / "best.pt")
        split_path = root.resolve() / split
        json.loads(split_path.read_text(encoding="utf-8"))
        required.extend(
            run_dir / f"localizer_arizona_instance_fold{fold}" / "best.pt" for fold in range(3)
        )
    if "uk" in requested:
        required.append(run_dir / "localizer_uk" / "best.pt")
    if "ireland" in requested:
        required.append(run_dir / "localizer_ireland" / "best.pt")
    for path in required:
        if not path.is_file():
            console.print(f"[red]localizer missing: {path}[/red]")
            raise typer.Exit(2)
    result = evaluate_all(
        root=root.resolve(),
        run_dir=run_dir,
        config=cfg,
        localizer_chactun=run_dir / "localizer_chactun" / "best.pt",
        manifest=_manifest(root.resolve()),
        chactun_limit=limit,
        device=device,
        suites=requested,
        split_path=(root.resolve() / split),
        thresholds_path=(root.resolve() / thresholds),
        sample_match=sample_match,
        negatives_path=(root.resolve() / negatives) if negatives else None,
        dino_checkpoint=(root.resolve() / dino_checkpoint) if dino_checkpoint else None,
        sample_models=[(root.resolve() / path) for path in sample_model] or None,
    )
    console.print(json.dumps(result["gates"], indent=2, sort_keys=True))
    if strict and not result["passed"]:
        raise typer.Exit(1)


@frontier_app.command("infer")
def infer_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    aoi: Annotated[str, typer.Option()] = "circlestone",
    crops: Annotated[str, typer.Option(help="one crop name or 'all'")] = "",
    device: Annotated[str | None, typer.Option()] = None,
    *,
    teacher: Annotated[bool, typer.Option()] = True,
) -> None:
    """Write frontier proposals consumed by the labeling app."""
    from earthmark.frontier.evaluate_instance import (
        arizona_split_path,
        load_split,
        split_holdout_crops,
    )
    from earthmark.frontier.infer import infer_all, infer_aoi

    resolved_root = root.resolve()
    run_dir = _run_dir(resolved_root, run_id)
    localizer_path = run_dir / "localizer_terrain" / "best.pt"
    if not localizer_path.is_file():
        localizer_path = run_dir / "localizer" / "best.pt"
    arizona_localizer = run_dir / "localizer_arizona_instance_all" / "best.pt"
    arizona_crops = {"circlestone", "cane_spring", "queen_valley"}
    split_path = arizona_split_path(resolved_root)
    if split_path.is_file():
        arizona_crops.update(split_holdout_crops(load_split(split_path)))
    micro = run_dir / "micro_jev.bin"
    world = run_dir / "world_model" / "jepa_predictor.pt"
    if crops == "all":
        if not localizer_path.is_file() and not arizona_localizer.is_file():
            console.print(f"[red]localizer missing: {localizer_path}[/red]")
            raise typer.Exit(2)
        result = infer_all(
            root=resolved_root,
            localizer_path=localizer_path,
            micro_jev_path=micro if micro.is_file() else None,
            world_path=world if world.is_file() else None,
            device=device,
            use_teacher=teacher,
            localizer_arizona=arizona_localizer if arizona_localizer.is_file() else None,
            arizona_crops=arizona_crops,
            instance_arizona=arizona_localizer.is_file(),
        )
    else:
        target = crops or aoi
        use_arizona = target in arizona_crops and arizona_localizer.is_file()
        if use_arizona:
            from earthmark.frontier.instance_infer import infer_instance_aoi

            result = infer_instance_aoi(
                root=resolved_root,
                crop=target,
                model_path=arizona_localizer,
                device=device,
            )
        else:
            if not localizer_path.is_file():
                console.print(f"[red]localizer missing: {localizer_path}[/red]")
                raise typer.Exit(2)
            result = infer_aoi(
                root=resolved_root,
                crop=target,
                localizer_path=localizer_path,
                micro_jev_path=micro if micro.is_file() else None,
                world_path=world if world.is_file() else None,
                device=device,
                use_teacher=teacher,
                arizona=False,
            )
    console.print(json.dumps(result, indent=2, sort_keys=True))
