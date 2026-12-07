"""Fixed-point export and bit-exact parity for Micro-Jev."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from earthmark.frontier.jev_data import load_jev_dataset
from earthmark.frontier.jev_train import load_micro_jev, split_indices
from earthmark.frontier.micro_jev import FeatureSpec, QuantizedMicroJev

if TYPE_CHECKING:
    from pathlib import Path


def quantize_micro_jev(
    *,
    run_dir: Path,
    data_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Export int8 weights, activation scales, biases, and the sigmoid LUT."""
    data_path = data_path or run_dir / "jev_dataset.npz"
    data = load_jev_dataset(data_path)
    if "site" not in data:
        data["site"] = np.asarray(
            [f"site_{index // 500}" for index in range(len(data["sequence"]))]
        )
    splits = split_indices(data["site"], seed=seed)
    calibration = splits["cal"] if len(splits["cal"]) else splits["val"]
    spec = FeatureSpec.load(run_dir / "jev_feature_spec.json")
    model = load_micro_jev(run_dir / "micro_jev.pt")
    thresholds_path = run_dir / "thresholds.json"
    temperature = 1.0
    if thresholds_path.is_file():
        thresholds = json.loads(thresholds_path.read_text(encoding="utf-8"))
        temperature = float(thresholds.get("temperature", {}).get("arch", 1.0))
    probability_lut = None
    calibration_path = run_dir / "calibration.json"
    if calibration_path.is_file():
        calibration_payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        raw_lut = calibration_payload.get("calibration_lut", {})
        if isinstance(raw_lut, dict) and raw_lut:
            probability_lut = {
                str(name): np.asarray(values, dtype=np.uint8) for name, values in raw_lut.items()
            }
    packet = QuantizedMicroJev.from_model(
        model,
        spec,
        data["sequence"][calibration],
        temperature=temperature,
        probability_lut=probability_lut,
        metadata={
            "features": 64,
            "hidden": 32,
            "steps": 4,
            "seed": seed,
            "temperature": temperature,
        },
    )
    path = packet.save(run_dir / "micro_jev.bin")
    size = path.stat().st_size
    report = {
        "path": str(path),
        "bytes": size,
        "under_100kb": size < 100 * 1024,
        "weights": {
            "w1": int(packet.w1.size),
            "heads": int(sum(value.size for value in packet.head_w.values())),
            "lut": int(packet.lut.size),
        },
        "scales": {
            "x": packet.x_scale,
            "h": packet.h_scale,
            "w1": packet.w1_scale,
            "heads": packet.head_scale,
            "out": packet.out_scale,
        },
    }
    (run_dir / "quantization.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def parity_micro_jev(
    *,
    run_dir: Path,
    vectors: int = 500,
    data_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Assert torch and NumPy fixed-point paths are bit-exact."""
    packet = QuantizedMicroJev.load(run_dir / "micro_jev.bin")
    data_path = data_path or run_dir / "jev_dataset.npz"
    data = load_jev_dataset(data_path)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(data["sequence"]), size=vectors)
    x = packet.spec.quantize(data["sequence"][indices])
    torch_logits = packet.fixed_logits_torch(torch.from_numpy(x))
    np_logits = packet.fixed_logits_np(x)
    mismatches: dict[str, int] = {}
    for name in np_logits:
        torch_values = torch_logits[name].cpu().numpy()
        mismatches[name] = int(np.sum(torch_values != np_logits[name]))
    probability_bits = 0
    for index in range(min(vectors, 50)):
        np_output = packet.predict_np(data["sequence"][indices[index]])
        torch_output = packet.probabilities_from_logits(
            {name: value[index : index + 1] for name, value in np_logits.items()}
        )
        probability_bits += int(
            abs(np_output.archaeological - float(torch_output["arch"].ravel()[0])) > 0
        )
    total_mismatch = sum(mismatches.values())
    report = {
        "vectors": vectors,
        "mismatches": mismatches,
        "total_mismatch": total_mismatch,
        "bit_exact": total_mismatch == 0 and probability_bits == 0,
        "probability_mismatches": probability_bits,
    }
    (run_dir / "parity.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report
