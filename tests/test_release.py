"""Offline unit tests for HuggingFace release packaging."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
import safetensors.torch
import torch
import yaml
from typer.testing import CliRunner

from earthmark import (
    ReleaseSpec,
    export_hf_release_bundle,
    load_proposer_from_release,
    verify_release_checksums,
)
from earthmark.cli import app
from earthmark.jsonio import write_json
from earthmark.models import DualStreamProposer

if TYPE_CHECKING:
    from pathlib import Path


def _tiny_model() -> DualStreamProposer:
    """Return a small offline proposer for release packaging tests."""
    return DualStreamProposer(
        terrain_backbone="resnet18",
        aerial_backbone="resnet18",
        pretrained=False,
        hidden_dim=16,
    )


def _write_checkpoint(
    tmp_path: Path,
    name: str = "proposer.pt",
) -> tuple[Path, DualStreamProposer]:
    """Save a deterministic tiny proposer checkpoint and return it with the model."""
    torch.manual_seed(0)
    model = _tiny_model()
    model.eval()
    checkpoint = tmp_path / name
    torch.save(model.state_dict(), checkpoint)
    return checkpoint, model


def _base_spec(tmp_path: Path, checkpoint: Path, *, name: str = "bundle") -> ReleaseSpec:
    """Build a minimal release specification targeting a fresh output directory."""
    return ReleaseSpec(
        repo_id="earthmark/test-release",
        version="0.2.0",
        proposer_checkpoint=checkpoint,
        out_dir=tmp_path / name,
        backbone="resnet18",
        aerial_backbone="resnet18",
        hidden_dim=16,
    )


def test_export_roundtrip_weights_and_inference(tmp_path: Path) -> None:
    """Safetensors export preserves weights and loaded inference outputs."""
    checkpoint, model = _write_checkpoint(tmp_path)
    summary = export_hf_release_bundle(_base_spec(tmp_path, checkpoint))

    bundle = tmp_path / "bundle"
    assert summary["out_dir"] == str(bundle)
    assert summary["proposer_safetensors"] == "proposer.safetensors"
    assert summary["has_ssl"] is False
    assert summary["has_critic_lora"] is False
    assert summary["checksum_count"] == len(cast("list[str]", summary["files"]))
    assert verify_release_checksums(bundle) is True

    exported = safetensors.torch.load_file(
        str(bundle / "proposer.safetensors"),
        device="cpu",
    )
    original_state = model.state_dict()
    assert set(exported) == set(original_state)
    for key, tensor in original_state.items():
        assert torch.equal(exported[key], tensor)

    loaded_model, config, resolved_device = load_proposer_from_release(bundle, device="cpu")
    assert resolved_device == torch.device("cpu")
    assert config["backbone"] == "resnet18"
    assert config["hidden_dim"] == 16
    assert config["score_threshold"] == 0.35

    torch.manual_seed(7)
    terrain = torch.randn(1, 8, 32, 32)
    aerial = torch.randn(1, 4, 32, 32)
    model.eval()
    loaded_model.eval()
    with torch.no_grad():
        expected = model(terrain, aerial)
        actual = loaded_model(terrain, aerial)
    assert torch.allclose(expected.fg_logits, actual.fg_logits)
    assert torch.allclose(expected.class_logits, actual.class_logits)


def test_verify_release_checksums_detects_mutation(tmp_path: Path) -> None:
    """Checksum verification accepts a clean bundle and rejects a mutated byte."""
    checkpoint, _model = _write_checkpoint(tmp_path)
    bundle = tmp_path / "bundle"
    export_hf_release_bundle(_base_spec(tmp_path, checkpoint))
    assert verify_release_checksums(bundle) is True

    target = bundle / "proposer_config.json"
    data = bytearray(target.read_bytes())
    data[0] ^= 0xFF
    target.write_bytes(bytes(data))
    assert verify_release_checksums(bundle) is False


def test_model_card_frontmatter_and_sections(tmp_path: Path) -> None:
    """Generated README starts with valid YAML frontmatter and required metadata."""
    checkpoint, _model = _write_checkpoint(tmp_path)
    export_hf_release_bundle(_base_spec(tmp_path, checkpoint))
    readme = (tmp_path / "bundle" / "README.md").read_text(encoding="utf-8")
    lines = readme.splitlines()
    assert lines[0] == "---"
    closing = lines.index("---", 1)
    frontmatter_text = "\n".join(lines[1:closing])
    parsed: object = yaml.safe_load(frontmatter_text)
    assert isinstance(parsed, dict)
    frontmatter = cast("dict[str, object]", parsed)
    assert frontmatter.get("license") == "apache-2.0"
    assert frontmatter.get("library_name") == "earthmark"
    assert frontmatter.get("pipeline_tag") == "image-segmentation"
    body = "\n".join(lines[closing + 1 :])
    assert "load_proposer_from_release" in body
    assert "earthmark export-release" in body
    assert "Archaeological site-protection notice" in body


@pytest.mark.parametrize(
    "payload",
    [
        {"metrics": {"recall": 0.91}, "sensitivity": "restricted"},
        {"entries": [{"sensitivity": "Restricted"}]},
        {"note": "RESTRICTED"},
    ],
)
def test_restricted_eval_report_fails_closed(tmp_path: Path, payload: object) -> None:
    """Eval reports marked restricted fail closed with ValueError."""
    checkpoint, _model = _write_checkpoint(tmp_path)
    report = tmp_path / "site_eval.json"
    report.write_text(json.dumps(payload), encoding="utf-8")
    spec = replace(_base_spec(tmp_path, checkpoint), eval_report_path=report)
    with pytest.raises(ValueError, match="restricted"):
        export_hf_release_bundle(spec)
    assert not (tmp_path / "bundle" / "eval_report.json").exists()


def test_release_bundle_optional_artifacts_and_public_eval(tmp_path: Path) -> None:
    """SSL encoder, critic LoRA, eval report, and showcase plates are bundled."""
    checkpoint, _model = _write_checkpoint(tmp_path)
    torch.manual_seed(3)
    ssl_checkpoint = tmp_path / "ssl.pt"
    torch.save(
        {
            "encoder": {
                "layer.weight": torch.randn(2, 3),
                "layer.bias": torch.randn(2),
            }
        },
        ssl_checkpoint,
    )
    lora_dir = tmp_path / "lora"
    lora_dir.mkdir()
    (lora_dir / "adapters.safetensors").write_bytes(b"adapter-bytes")
    (lora_dir / "adapter_config.json").write_text('{"rank": 8}', encoding="utf-8")
    eval_report = tmp_path / "site_eval.json"
    write_json(eval_report, {"recall": 0.91, "precision": 0.84, "fp_per_km2": 0.5})
    plate = tmp_path / "showcase.png"
    plate.write_bytes(b"\x89PNG\r\n\x1a\n")
    spec = replace(
        _base_spec(tmp_path, checkpoint),
        ssl_checkpoint=ssl_checkpoint,
        critic_lora_dir=lora_dir,
        critic_base_model="test/critic-base",
        eval_report_path=eval_report,
        showcase_plates=(plate,),
    )
    summary = export_hf_release_bundle(spec)
    bundle = tmp_path / "bundle"
    assert summary["has_ssl"] is True
    assert summary["has_critic_lora"] is True
    assert verify_release_checksums(bundle) is True

    ssl_tensors = safetensors.torch.load_file(
        str(bundle / "ssl_encoder.safetensors"),
        device="cpu",
    )
    assert set(ssl_tensors) == {"layer.weight", "layer.bias"}
    assert (bundle / "ssl_config.json").is_file()
    assert (bundle / "critic_lora" / "adapters.safetensors").read_bytes() == b"adapter-bytes"
    assert (bundle / "critic_lora" / "adapter_config.json").is_file()
    assert (bundle / "eval_report.json").is_file()
    assert (bundle / "assets" / "showcase.png").read_bytes() == plate.read_bytes()
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    assert "recall" in readme
    assert "0.91" in readme
    assert "test/critic-base" in readme


def test_cli_export_release_help_and_invocation(tmp_path: Path) -> None:
    """CLI exposes export-release options and writes a verified bundle."""
    runner = CliRunner()
    help_result = runner.invoke(app, ["export-release", "--help"])
    assert help_result.exit_code == 0, help_result.output
    for option in (
        "--proposer-checkpoint",
        "--out",
        "--repo-id",
        "--version",
        "--backbone",
        "--aerial-backbone",
        "--hidden-dim",
        "--score-threshold",
        "--ssl-checkpoint",
        "--critic-lora-dir",
        "--critic-base-model",
        "--eval-report",
        "--showcase-plate",
    ):
        assert option in help_result.output

    checkpoint, _model = _write_checkpoint(tmp_path)
    out = tmp_path / "cli_bundle"
    plate_one = tmp_path / "plate_one.png"
    plate_two = tmp_path / "plate_two.png"
    plate_one.write_bytes(b"\x89PNG\r\n\x1a\n")
    plate_two.write_bytes(b"\x89PNG\r\n\x1a\n")
    result = runner.invoke(
        app,
        [
            "export-release",
            "--proposer-checkpoint",
            str(checkpoint),
            "--out",
            str(out),
            "--repo-id",
            "earthmark/cli-release",
            "--version",
            "0.2.0",
            "--backbone",
            "resnet18",
            "--aerial-backbone",
            "resnet18",
            "--hidden-dim",
            "16",
            "--score-threshold",
            "0.35",
            "--showcase-plate",
            str(plate_one),
            "--showcase-plate",
            str(plate_two),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / "proposer.safetensors").is_file()
    assert (out / "README.md").is_file()
    assert (out / "assets" / "plate_one.png").is_file()
    assert (out / "assets" / "plate_two.png").is_file()
    assert verify_release_checksums(out) is True
