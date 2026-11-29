"""Typer surface for the Earthmark Omni frontier pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from .config import DEFAULT_CONFIG, load_config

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


@dataset_app.command("fetch")
def dataset_fetch(
    source: Annotated[str, typer.Option()] = "chactun",
    root: Annotated[Path, typer.Option()] = Path(),
) -> None:
    """Download a public source, extract it, and write the no-human manifest."""
    from .corpus import manifest_summary, write_manifest
    from .sources import chactun

    root = root.resolve()
    if source != "chactun":
        console.print(f"[red]source {source} is not implemented in this build[/red]")
        raise typer.Exit(2)
    archives = chactun.download(root / "data" / "frontier")
    extracted = chactun.extract(archives, root / "data" / "frontier")
    rows = chactun.build_rows(root / "data" / "frontier")
    path = write_manifest([row.as_row() for row in rows], _manifest(root))
    summary = manifest_summary(path)
    console.print(f"[green]chactun[/green] {len(rows)} tiles -> {path}")
    console.print(json.dumps(summary, indent=2, sort_keys=True))
    if extracted["masks"] and not rows:
        raise typer.Exit(1)


@dataset_app.command("manifest")
def dataset_manifest(
    root: Annotated[Path, typer.Option()] = Path(),
) -> None:
    """Print manifest counts, sources, splits, and total FOV."""
    from .corpus import manifest_summary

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
    from .corpus import verify_no_human as verify

    report = verify(manifest)
    console.print(
        f"train_rows={report.train_rows} human_rows={report.human_rows} "
        f"ok={str(report.ok).lower()}"
    )
    if not report.ok:
        for violation in report.violations:
            console.print(f"[red]{violation}[/red]")
        raise typer.Exit(1)


@synth_app.command("smoke")
def synth_smoke(
    count: Annotated[int, typer.Option()] = 8,
    seed: Annotated[int, typer.Option()] = 1,
    out: Annotated[Path, typer.Option()] = Path("/tmp/omni_synth"),
) -> None:
    """Generate and validate a deterministic synthetic smoke pack."""
    from .synthetic import generate, smoke_pack, validate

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
    smoke: Annotated[bool, typer.Option()] = False,
    max_steps: Annotated[int | None, typer.Option()] = None,
    batch: Annotated[int, typer.Option()] = 2,
    device: Annotated[str | None, typer.Option()] = None,
    pretrained: Annotated[bool, typer.Option()] = False,
) -> None:
    """Train the recall-first ConvNeXt-T localizer."""
    from .localizer import train_localizer

    cfg = load_config(config)
    run_dir = _run_dir(root.resolve(), run_id)
    if smoke and max_steps is None:
        max_steps = 20
    metrics = train_localizer(
        manifest=_manifest(root.resolve()),
        out_dir=run_dir / "localizer",
        run_id=run_id,
        epochs=int(cfg.localizer.get("epochs", 20)),
        batch=batch,
        lr=float(cfg.localizer.get("lr", 1e-4)),
        seed=cfg.seed,
        smoke=smoke,
        max_steps=max_steps,
        device=device,
        pretrained=pretrained,
    )
    console.print(json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2))


@frontier_app.command("build-world-model")
def build_world_model_cmd(
    config: Annotated[Path, typer.Option()] = DEFAULT_CONFIG,
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    limit: Annotated[int, typer.Option()] = 200,
    device: Annotated[str | None, typer.Option()] = None,
    prefer_vjepa: Annotated[bool, typer.Option()] = False,
) -> None:
    """Train the small masked-view predictor against frozen world features."""
    from .world_model import train_predictor

    cfg = load_config(config)
    _ = cfg
    run_dir = _run_dir(root.resolve(), run_id)
    metrics = train_predictor(
        out_dir=run_dir / "world_model",
        steps=limit,
        device=device,
        prefer_vjepa=prefer_vjepa,
    )
    console.print(json.dumps(metrics, indent=2, sort_keys=True))


@frontier_app.command("build-jev-dataset")
def build_jev_dataset_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    teachers: Annotated[str, typer.Option(help="comma list: jev,qwen")] = "qwen",
    count: Annotated[int, typer.Option()] = 4096,
    seed: Annotated[int, typer.Option()] = 1,
) -> None:
    """Build deterministic evidence rows and record teacher availability."""
    from .jev_data import build_jev_dataset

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
        from .agent import JevTeacher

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
) -> None:
    """Build real-feature Micro-Jev evidence from public Chactún masks."""
    from .jev_external import build_external_jevs

    run_dir = _run_dir(root.resolve(), run_id)
    summary = build_external_jevs(
        manifest=_manifest(root.resolve()),
        localizer_path=run_dir / "localizer" / "best.pt",
        out=run_dir / "jev_external.npz",
        limit=limit,
        device=device,
        world_path=run_dir / "world_model" / "jepa_predictor.pt",
    )
    console.print(json.dumps(summary, indent=2, sort_keys=True))


@frontier_app.command("train-micro-jev")
def train_micro_jev_cmd(
    config: Annotated[Path, typer.Option()] = DEFAULT_CONFIG,
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    epochs: Annotated[int, typer.Option()] = 24,
    qat: Annotated[bool, typer.Option()] = True,
    seed: Annotated[int, typer.Option()] = 42,
    data: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Train the calibrated typed decision model."""
    from .jev_train import train_micro_jev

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
    console.print(json.dumps({key: value for key, value in metrics.items() if key != "history"}, indent=2))


@frontier_app.command("calibrate-micro-jev")
def calibrate_micro_jev_cmd(
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    data: Annotated[Path | None, typer.Option()] = None,
    scope: Annotated[str, typer.Option()] = "synthetic_only",
) -> None:
    """Fit temperature/LUT thresholds on the disjoint calibration split."""
    from .jev_calibrate import calibrate_micro_jev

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
    from .jev_quantize import quantize_micro_jev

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
    from .jev_quantize import parity_micro_jev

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
    teachers: Annotated[bool, typer.Option()] = False,
) -> None:
    """Run autonomous distillation rounds; no human review."""
    from .self_play import run_self_play

    result = run_self_play(
        run_dir=_run_dir(root.resolve(), run_id),
        rounds=rounds,
        tiles_per_round=tiles,
        seed=seed,
        use_teachers=teachers,
    )
    console.print(json.dumps(result, indent=2, sort_keys=True))


@frontier_app.command("evaluate")
def evaluate_cmd(
    config: Annotated[Path, typer.Option()] = DEFAULT_CONFIG,
    root: Annotated[Path, typer.Option()] = Path(),
    run_id: Annotated[str, typer.Option()] = "omni1",
    suites: Annotated[str, typer.Option()] = "chactun,uk,ireland,gliht,arizona",
    limit: Annotated[int | None, typer.Option()] = None,
    device: Annotated[str | None, typer.Option()] = None,
    strict: Annotated[bool, typer.Option()] = False,
) -> None:
    """Evaluate external suites and the two Arizona held-out sets."""
    from .evaluate import evaluate_all

    cfg = load_config(config)
    run_dir = _run_dir(root.resolve(), run_id)
    localizer_path = run_dir / "localizer" / "best.pt"
    if not localizer_path.is_file():
        console.print(f"[red]localizer missing: {localizer_path}[/red]")
        raise typer.Exit(2)
    result = evaluate_all(
        root=root.resolve(),
        run_dir=run_dir,
        config=cfg,
        localizer_path=localizer_path,
        manifest=_manifest(root.resolve()),
        chactun_limit=limit,
        device=device,
    )
    requested = {item.strip() for item in suites.split(",") if item.strip()}
    result["requested_suites"] = sorted(requested)
    result["unsupported_suites"] = sorted(requested - {"chactun", "arizona"})
    (run_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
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
) -> None:
    """Write frontier proposals consumed by the labeling app."""
    from .infer import infer_all, infer_aoi

    run_dir = _run_dir(root.resolve(), run_id)
    localizer_path = run_dir / "localizer" / "best.pt"
    if not localizer_path.is_file():
        console.print(f"[red]localizer missing: {localizer_path}[/red]")
        raise typer.Exit(2)
    micro = run_dir / "micro_jev.bin"
    world = run_dir / "world_model" / "jepa_predictor.pt"
    if crops == "all":
        result = infer_all(
            root=root.resolve(),
            localizer_path=localizer_path,
            micro_jev_path=micro if micro.is_file() else None,
            world_path=world if world.is_file() else None,
            device=device,
        )
    else:
        target = crops or aoi
        result = infer_aoi(
            root=root.resolve(),
            crop=target,
            localizer_path=localizer_path,
            micro_jev_path=micro if micro.is_file() else None,
            world_path=world if world.is_file() else None,
            device=device,
        )
    console.print(json.dumps(result, indent=2, sort_keys=True))
