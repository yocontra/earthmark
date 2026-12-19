"""HuggingFace release packaging for Earthmark models."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import safetensors.torch
import torch
from torch import Tensor

from earthmark.hashing import sha256_file
from earthmark.jsonio import read_json, write_json
from earthmark.models import DualStreamProposer, resolve_device

if TYPE_CHECKING:
    from collections.abc import Mapping

PROPOSER_WEIGHTS_FILENAME = "proposer.safetensors"
PROPOSER_CONFIG_FILENAME = "proposer_config.json"
SSL_WEIGHTS_FILENAME = "ssl_encoder.safetensors"
SSL_CONFIG_FILENAME = "ssl_config.json"
CRITIC_LORA_DIRNAME = "critic_lora"
CRITIC_ADAPTER_FILENAME = "adapters.safetensors"
CRITIC_ADAPTER_CONFIG_FILENAME = "adapter_config.json"
EVAL_REPORT_FILENAME = "eval_report.json"
ASSETS_DIRNAME = "assets"
MODEL_CARD_FILENAME = "README.md"
CHECKSUM_FILENAME = "SHA256SUMS.txt"
RESTRICTED_MARKER = "restricted"


@dataclass(frozen=True, slots=True)
class ReleaseSpec:
    """Declarative configuration for one HuggingFace release bundle."""

    repo_id: str
    version: str
    proposer_checkpoint: Path
    out_dir: Path
    backbone: str = "convnext_small"
    aerial_backbone: str | None = "resnet18"
    hidden_dim: int = 128
    in_channels: int = 8
    num_classes: int = 5
    score_threshold: float = 0.35
    resolution_m: float = 0.5
    metric_crs: str = "EPSG:32612"
    ssl_checkpoint: Path | None = None
    critic_lora_dir: Path | None = None
    critic_base_model: str | None = None
    eval_report_path: Path | None = None
    showcase_plates: tuple[Path, ...] = ()


def _contiguous_cpu_tensor(tensor: Tensor) -> Tensor:
    return tensor.detach().to(device="cpu").contiguous()


def _load_tensor_state_dict(
    checkpoint_path: Path,
    *,
    unwrap_keys: tuple[str, ...],
) -> dict[str, Tensor]:
    """Load a PyTorch checkpoint as contiguous CPU tensors with safe weights-only mode."""
    path = Path(checkpoint_path)
    if not path.is_file():
        msg = f"checkpoint not found: {path}"
        raise FileNotFoundError(msg)
    loaded: object = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        msg = f"checkpoint {path} does not contain a state dict"
        raise TypeError(msg)
    mapping = cast("dict[object, object]", loaded)
    for candidate in unwrap_keys:
        nested = mapping.get(candidate)
        if isinstance(nested, dict):
            mapping = cast("dict[object, object]", nested)
            break
    tensors: dict[str, Tensor] = {
        key: _contiguous_cpu_tensor(value)
        for key, value in mapping.items()
        if isinstance(key, str) and isinstance(value, Tensor)
    }
    if not tensors:
        msg = f"checkpoint {path} contains no tensor entries"
        raise ValueError(msg)
    return tensors


def _proposer_config_payload(spec: ReleaseSpec) -> dict[str, object]:
    """Build the architecture and calibrated inference settings for the export."""
    return {
        "architecture": "DualStreamProposer",
        "repo_id": spec.repo_id,
        "version": spec.version,
        "format": "safetensors",
        "backbone": spec.backbone,
        "aerial_backbone": spec.aerial_backbone,
        "hidden_dim": spec.hidden_dim,
        "in_channels": spec.in_channels,
        "num_classes": spec.num_classes,
        "score_threshold": spec.score_threshold,
        "resolution_m": spec.resolution_m,
        "metric_crs": spec.metric_crs,
    }


def _contains_restricted_marker(value: object) -> bool:
    """Return whether any nested value carries a restricted sensitivity marker."""
    if isinstance(value, str):
        return value.strip().lower() == RESTRICTED_MARKER
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        for key, item in mapping.items():
            if isinstance(key, str) and key.strip().lower() == "sensitivity":
                rendered = item if isinstance(item, str) else str(item)
                if RESTRICTED_MARKER in rendered.lower():
                    return True
            if _contains_restricted_marker(item):
                return True
        return False
    if isinstance(value, list):
        items = cast("list[object]", value)
        return any(_contains_restricted_marker(item) for item in items)
    return False


def _reject_restricted_report(text: str, payload: object, *, source: Path) -> None:
    """Fail closed when an evaluation report carries restricted sensitivity data."""
    if f'"{RESTRICTED_MARKER}"' in text.lower():
        msg = f"eval report contains a restricted sensitivity marker: {source}"
        raise ValueError(msg)
    if _contains_restricted_marker(payload):
        msg = f"eval report contains a restricted sensitivity marker: {source}"
        raise ValueError(msg)


def _format_metric_scalar(value: object) -> str:
    """Render one scalar metric value for a Markdown table cell."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return f"{value}"
    return str(value)


def _flatten_metrics(value: object, *, prefix: str) -> list[tuple[str, str]]:
    """Flatten nested report structures into ordered metric name/value pairs."""
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        metrics: list[tuple[str, str]] = []
        for key in sorted(mapping, key=str):
            name = f"{prefix}.{key}" if prefix else str(key)
            metrics.extend(_flatten_metrics(mapping[key], prefix=name))
        return metrics
    if isinstance(value, list):
        items = cast("list[object]", value)
        if all(not isinstance(item, (dict, list)) for item in items):
            rendered = ", ".join(_format_metric_scalar(item) for item in items)
            return [(prefix or "values", rendered)]
        metrics = []
        for index, item in enumerate(items):
            name = f"{prefix}[{index}]" if prefix else f"[{index}]"
            metrics.extend(_flatten_metrics(item, prefix=name))
        return metrics
    if prefix:
        return [(prefix, _format_metric_scalar(value))]
    return []


def _markdown_cell(text: str) -> str:
    """Escape table-breaking characters in a Markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def _benchmark_section(eval_report: object | None) -> str:
    """Render a Markdown benchmark table from a bundled evaluation report."""
    if eval_report is None:
        return "_No evaluation report was bundled with this release._"
    metrics = _flatten_metrics(eval_report, prefix="")
    if not metrics:
        return "_Evaluation report contains no scalar metrics._"
    lines = ["| Metric | Value |", "| --- | --- |"]
    lines.extend(f"| {_markdown_cell(name)} | {_markdown_cell(value)} |" for name, value in metrics)
    return "\n".join(lines)


def _render_model_card(
    spec: ReleaseSpec,
    *,
    has_ssl: bool,
    has_critic_lora: bool,
    eval_report: object | None,
) -> str:
    """Render a publication-grade HuggingFace model card with YAML frontmatter."""
    aerial = spec.aerial_backbone if spec.aerial_backbone is not None else "none"
    ssl_status = "included" if has_ssl else "not included"
    critic_status = "included" if has_critic_lora else "not included"
    lines: list[str] = [
        "---",
        "license: apache-2.0",
        "library_name: earthmark",
        "pipeline_tag: image-segmentation",
        "tags: [geospatial, lidar, archaeology, remote-sensing, pytorch, mlx, vlm]",
        "---",
        "",
        f"# Earthmark v2 release: {spec.repo_id}",
        "",
        "## Overview",
        "",
        f"Earthmark `{spec.version}` is a dual-stream terrain and aerial proposer for",
        "detecting ancestral earthworks in the US Southwest. The terrain stream encodes",
        "LiDAR-derived morphometric stacks while the aerial stream encodes optical tiles,",
        "and a spatial gate fuses both before a top-down FPN decodes foreground and",
        "class maps at per-pixel resolution.",
        "",
        "Weights are distributed as `safetensors` files and load without pickle",
        "deserialization.",
        "",
        "## Architecture",
        "",
        "| Field | Value |",
        "| --- | --- |",
        "| Model | `DualStreamProposer` |",
        f"| Terrain backbone | `{spec.backbone}` |",
        f"| Aerial backbone | `{aerial}` |",
        f"| Hidden dimension | `{spec.hidden_dim}` |",
        f"| Terrain input channels | `{spec.in_channels}` |",
        "| Aerial input channels | `4` |",
        f"| Classes | `{spec.num_classes}` |",
        f"| Pixel resolution | `{spec.resolution_m}` m |",
        f"| Metric CRS | `{spec.metric_crs}` |",
        f"| Calibrated score threshold | `{spec.score_threshold}` |",
        f"| SSL terrain encoder | `{ssl_status}` |",
        f"| Critic LoRA adapter | `{critic_status}` |",
    ]
    if spec.critic_base_model is not None:
        lines.append(f"| Critic base model | `{spec.critic_base_model}` |")
    lines.extend(
        [
            "",
            "## Benchmarks",
            "",
            _benchmark_section(eval_report),
            "",
            "## Python quickstart",
            "",
            "```python",
            "from earthmark import load_proposer_from_release",
            "",
            'model, config, device = load_proposer_from_release("release")',
            "model.eval()",
            'print(config["version"], device)',
            "```",
            "",
            "## CLI quickstart",
            "",
            "```bash",
            "earthmark export-release \\",
            "  --proposer-checkpoint <proposer.pt> \\",
            "  --out release \\",
            f"  --repo-id {spec.repo_id} \\",
            f"  --version {spec.version} \\",
            f"  --backbone {spec.backbone} \\",
            f"  --aerial-backbone {aerial} \\",
            f"  --hidden-dim {spec.hidden_dim} \\",
            f"  --score-threshold {spec.score_threshold}",
            "```",
            "",
            "Verify bundled checksums with `sha256sum -c SHA256SUMS.txt` or the",
            "`verify_release_checksums` Python helper.",
            "",
            "## Hardware and memory",
            "",
            "- Runs on CPU, Apple Silicon (MPS), or CUDA; `load_proposer_from_release`",
            "  resolves the `auto` device token to CUDA, then MPS, then CPU.",
            "- Weights load through `safetensors` with zero pickle deserialization.",
            "- Model weights fit in a few hundred MB of RAM; allow roughly 1-2 GB free",
            "  for the Python process and tile batches during inference.",
            "",
            "## Archaeological site-protection notice",
            "",
            "This model supports research and cultural-resource management by authorized",
            "practitioners. Do not publish precise coordinates of previously unrecorded",
            "archaeological sites. Coordinate new discoveries with the relevant Tribal",
            "Historic Preservation Offices, descendant communities, and state or federal",
            "site stewards, and follow applicable site-recording and data-sharing rules",
            "(for example ARPA, NHPA Section 106, and state site-recording requirements).",
            "",
            "## License",
            "",
            "Released under the Apache-2.0 license.",
        ],
    )
    return "\n".join(lines)


def _write_checksums(out_dir: Path) -> tuple[list[str], int]:
    """Write sorted SHA-256 checksums for every bundled file and return its manifest."""
    sums_path = out_dir / CHECKSUM_FILENAME
    files = sorted(
        (path for path in out_dir.rglob("*") if path.is_file() and path != sums_path),
        key=lambda path: path.relative_to(out_dir).as_posix(),
    )
    relative_files = [path.relative_to(out_dir).as_posix() for path in files]
    lines = [
        f"{sha256_file(path)}  {relative}"
        for path, relative in zip(files, relative_files, strict=True)
    ]
    content = "\n".join(lines) + ("\n" if lines else "")
    sums_path.write_text(content, encoding="utf-8")
    return relative_files, len(lines)


def _export_ssl_encoder(spec: ReleaseSpec, out_dir: Path) -> bool:
    """Export optional SSL encoder weights and config, returning whether present."""
    if spec.ssl_checkpoint is None:
        return False
    ssl_path = Path(spec.ssl_checkpoint)
    ssl_tensors = _load_tensor_state_dict(
        ssl_path,
        unwrap_keys=("encoder", "state_dict", "model"),
    )
    safetensors.torch.save_file(
        ssl_tensors,
        str(out_dir / SSL_WEIGHTS_FILENAME),
    )
    write_json(
        out_dir / SSL_CONFIG_FILENAME,
        {
            "format": "safetensors",
            "encoder": "TerrainEncoder",
            "tensor_count": len(ssl_tensors),
            "source_filename": ssl_path.name,
        },
    )
    return True


def _export_critic_lora(spec: ReleaseSpec, out_dir: Path) -> bool:
    """Copy optional critic LoRA adapter files, returning whether present."""
    if spec.critic_lora_dir is None:
        return False
    source_dir = Path(spec.critic_lora_dir)
    adapter_source = source_dir / CRITIC_ADAPTER_FILENAME
    if not adapter_source.is_file():
        msg = f"critic LoRA adapter not found: {adapter_source}"
        raise FileNotFoundError(msg)
    target_dir = out_dir / CRITIC_LORA_DIRNAME
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(adapter_source, target_dir / CRITIC_ADAPTER_FILENAME)
    config_source = source_dir / CRITIC_ADAPTER_CONFIG_FILENAME
    if config_source.is_file():
        shutil.copy2(config_source, target_dir / CRITIC_ADAPTER_CONFIG_FILENAME)
    return True


def _load_public_eval_report(spec: ReleaseSpec, out_dir: Path) -> object | None:
    """Validate and copy the optional public evaluation report into the bundle."""
    if spec.eval_report_path is None:
        return None
    report_path = Path(spec.eval_report_path)
    if not report_path.is_file():
        msg = f"eval report not found: {report_path}"
        raise FileNotFoundError(msg)
    report_text = report_path.read_text(encoding="utf-8")
    parsed_report: object = json.loads(report_text)
    _reject_restricted_report(report_text, parsed_report, source=report_path)
    write_json(out_dir / EVAL_REPORT_FILENAME, parsed_report)
    return parsed_report


def _copy_showcase_plates(spec: ReleaseSpec, out_dir: Path) -> None:
    """Validate and copy optional PNG showcase plates into assets/."""
    if not spec.showcase_plates:
        return
    assets_dir = out_dir / ASSETS_DIRNAME
    assets_dir.mkdir(parents=True, exist_ok=True)
    seen_names: set[str] = set()
    for plate in spec.showcase_plates:
        source = Path(plate)
        if source.suffix.lower() != ".png":
            msg = f"showcase plate must be a .png file: {source}"
            raise ValueError(msg)
        if not source.is_file():
            msg = f"showcase plate not found: {source}"
            raise FileNotFoundError(msg)
        if source.name in seen_names:
            msg = f"duplicate showcase plate name: {source.name}"
            raise ValueError(msg)
        seen_names.add(source.name)
        shutil.copy2(source, assets_dir / source.name)


def export_hf_release_bundle(spec: ReleaseSpec) -> dict[str, object]:
    """Export a publication-ready HuggingFace bundle with safetensors and checksums."""
    out_dir = Path(spec.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proposer_tensors = _load_tensor_state_dict(
        Path(spec.proposer_checkpoint),
        unwrap_keys=("state_dict", "model"),
    )
    safetensors.torch.save_file(
        proposer_tensors,
        str(out_dir / PROPOSER_WEIGHTS_FILENAME),
    )
    write_json(out_dir / PROPOSER_CONFIG_FILENAME, _proposer_config_payload(spec))

    has_ssl = _export_ssl_encoder(spec, out_dir)
    has_critic_lora = _export_critic_lora(spec, out_dir)
    eval_report = _load_public_eval_report(spec, out_dir)
    _copy_showcase_plates(spec, out_dir)

    model_card = _render_model_card(
        spec,
        has_ssl=has_ssl,
        has_critic_lora=has_critic_lora,
        eval_report=eval_report,
    )
    (out_dir / MODEL_CARD_FILENAME).write_text(model_card, encoding="utf-8")

    files, checksum_count = _write_checksums(out_dir)
    return {
        "out_dir": str(out_dir),
        "files": files,
        "proposer_safetensors": PROPOSER_WEIGHTS_FILENAME,
        "has_ssl": has_ssl,
        "has_critic_lora": has_critic_lora,
        "checksum_count": checksum_count,
    }


def _config_str(config: Mapping[str, object], key: str) -> str:
    """Read a required non-empty string field from a release config."""
    value = config.get(key)
    if not isinstance(value, str):
        msg = f"proposer config field {key!r} must be a string"
        raise TypeError(msg)
    if not value:
        msg = f"proposer config field {key!r} must be non-empty"
        raise ValueError(msg)
    return value


def _config_optional_str(config: Mapping[str, object], key: str) -> str | None:
    """Read an optional string field from a release config."""
    value = config.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        msg = f"proposer config field {key!r} must be a string or null"
        raise TypeError(msg)
    return value


def _config_int(config: Mapping[str, object], key: str) -> int:
    """Read a required integer field from a release config."""
    value = config.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"proposer config field {key!r} must be an integer"
        raise TypeError(msg)
    return value


def load_proposer_from_release(
    release_dir: Path | str,
    *,
    device: str | torch.device | None = "auto",
) -> tuple[DualStreamProposer, dict[str, object], torch.device]:
    """Load the proposer from safetensors and JSON with zero pickle deserialization."""
    root = Path(release_dir)
    config_path = root / PROPOSER_CONFIG_FILENAME
    weights_path = root / PROPOSER_WEIGHTS_FILENAME
    if not config_path.is_file():
        msg = f"proposer config not found: {config_path}"
        raise FileNotFoundError(msg)
    if not weights_path.is_file():
        msg = f"proposer weights not found: {weights_path}"
        raise FileNotFoundError(msg)
    loaded_config = read_json(config_path)
    if not isinstance(loaded_config, dict):
        msg = f"proposer config must be a JSON object: {config_path}"
        raise TypeError(msg)
    config = dict(cast("Mapping[str, object]", loaded_config))
    model = DualStreamProposer(
        terrain_backbone=_config_str(config, "backbone"),
        aerial_backbone=_config_optional_str(config, "aerial_backbone"),
        pretrained=False,
        in_channels=_config_int(config, "in_channels"),
        num_classes=_config_int(config, "num_classes"),
        hidden_dim=_config_int(config, "hidden_dim"),
    )
    state_dict = safetensors.torch.load_file(str(weights_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    resolved_device = (
        device
        if isinstance(device, torch.device)
        else resolve_device(None if device is None else str(device))
    )
    model.to(resolved_device)
    model.eval()
    return model, config, resolved_device


def verify_release_checksums(release_dir: Path | str) -> bool:
    """Return whether every file listed in SHA256SUMS.txt exists and matches."""
    root = Path(release_dir)
    sums_path = root / CHECKSUM_FILENAME
    if not sums_path.is_file():
        return False
    lines = sums_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        digest, separator, relative = line.partition("  ")
        if not separator or not digest or not relative:
            return False
        target = root / relative
        if not target.is_file():
            return False
        if sha256_file(target) != digest.lower():
            return False
    return True
