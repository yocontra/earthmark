"""Micro-Jev: a tiny typed, recurrent, INT8 decision model.

This is Jev-*inspired*, not TypeSafe Jev. It consumes four evidence observations
and emits six typed outputs without generating text: archaeological/modern/
natural probabilities, a structural class, boundary quality, and uncertainty.
The runtime path is fixed-point only after quantization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast, override

import numpy as np
import torch
import torch.nn.functional as F  # ruff: ignore[lowercase-imported-as-non-lowercase] - torch idiom
from torch import nn

from earthmark.frontier.config import BOUNDARY_LEVELS, TYPE_NAMES

if TYPE_CHECKING:
    from pathlib import Path

    from torch.autograd.function import FunctionCtx

FEATURES: Final[int] = 64
HIDDEN: Final[int] = 32
STEPS: Final[int] = 4
NUM_TYPES: Final[int] = len(TYPE_NAMES)
NUM_BOUNDARY: Final[int] = BOUNDARY_LEVELS
PACK_MAGIC: Final[bytes] = b"MJEV1\0\0\0"
LOGIT_SCALE: Final[float] = 4.0


@dataclass(frozen=True, slots=True)
class JevOutput:
    archaeological: float
    modern: float
    natural: float
    type_probs: tuple[float, ...]
    boundary_probs: tuple[float, ...]
    uncertainty: float

    @property
    def type_index(self) -> int:
        return int(np.argmax(self.type_probs))

    @property
    def boundary_index(self) -> int:
        return int(np.argmax(self.boundary_probs))

    def as_dict(self) -> dict[str, Any]:
        return {
            "archaeological": self.archaeological,
            "modern": self.modern,
            "natural": self.natural,
            "type": TYPE_NAMES[self.type_index],
            "type_probs": list(self.type_probs),
            "boundary_quality": self.boundary_index,
            "boundary_probs": list(self.boundary_probs),
            "uncertainty": self.uncertainty,
        }


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Clip ranges for deterministic feature quantization."""

    names: tuple[str, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]

    @classmethod
    def default(cls) -> FeatureSpec:
        names = tuple(f"f{index:02d}" for index in range(FEATURES))
        return cls(names=names, low=(-1.0,) * FEATURES, high=(1.0,) * FEATURES)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"names": self.names, "low": self.low, "high": self.high},
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: Path) -> FeatureSpec:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(names=tuple(data["names"]), low=tuple(data["low"]), high=tuple(data["high"]))

    def quantize(self, sequence: np.ndarray) -> np.ndarray:
        """Quantize ``(...,4,64)`` normalized features to int8."""
        array = np.asarray(sequence, dtype=np.float32)
        low = np.asarray(self.low, dtype=np.float32)
        high = np.asarray(self.high, dtype=np.float32)
        span = np.maximum(high - low, 1e-6)
        scaled = np.clip((array - low) / span, 0.0, 1.0)
        return np.rint(scaled * 254.0 - 127.0).astype(np.int16).clip(-127, 127).astype(np.int8)


class _FakeQuant(torch.autograd.Function):
    @staticmethod
    @override
    def forward(ctx: FunctionCtx, x: torch.Tensor) -> torch.Tensor:
        scale = 127.0 / torch.clamp(x.abs().amax(), min=1e-6)
        return torch.round(x * scale) / scale

    @staticmethod
    @override
    def backward(ctx: FunctionCtx, *grad_output: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return grad_output


def _fake_quant(x: torch.Tensor) -> torch.Tensor:
    return cast("torch.Tensor", _FakeQuant.apply(x))


class MicroJev(nn.Module):
    """64+32 recurrent input, 64 hidden, typed heads (<0.1 MB INT8)."""

    def __init__(self, *, features: int = FEATURES, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.features = features
        self.hidden = hidden
        self.fc1 = nn.Linear(features + hidden, 64)
        self.head_arch = nn.Linear(64, 1)
        self.head_modern = nn.Linear(64, 1)
        self.head_natural = nn.Linear(64, 1)
        self.head_type = nn.Linear(64, NUM_TYPES)
        self.head_boundary = nn.Linear(64, NUM_BOUNDARY)
        self.head_uncertainty = nn.Linear(64, 1)

    @override
    def forward(
        self,
        sequence: torch.Tensor,
        *,
        quantize: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Process ``(B,4,64)`` features and return logits/probabilities."""
        if sequence.ndim != 3 or sequence.shape[1:] != (STEPS, self.features):
            msg = f"sequence must be (B,{STEPS},{self.features}), got {tuple(sequence.shape)}"
            raise ValueError(msg)
        state = torch.zeros(sequence.shape[0], self.hidden, device=sequence.device)
        hidden = state
        for step in range(STEPS):
            observation = sequence[:, step]
            if quantize:
                observation = _fake_quant(observation)
            combined = torch.cat([observation, state], dim=1)
            hidden = F.relu(self.fc1(combined))
            if quantize:
                hidden = _fake_quant(hidden)
            state = hidden[:, : self.hidden]

        def head(layer: nn.Linear) -> torch.Tensor:
            output = cast("torch.Tensor", layer(hidden))
            return _fake_quant(output) if quantize else output

        return {
            "archaeological": torch.sigmoid(head(self.head_arch)).squeeze(1),
            "modern": torch.sigmoid(head(self.head_modern)).squeeze(1),
            "natural": torch.sigmoid(head(self.head_natural)).squeeze(1),
            "type": head(self.head_type),
            "boundary": head(self.head_boundary),
            "uncertainty": torch.sigmoid(head(self.head_uncertainty)).squeeze(1),
            "hidden": hidden,
        }

    @torch.no_grad()
    def predict(self, sequence: np.ndarray, *, device: str | None = None) -> JevOutput:
        tensor = torch.from_numpy(np.asarray(sequence, dtype=np.float32))
        if tensor.ndim == 2:
            tensor = tensor[None]
        target = torch.device(device) if device is not None else next(self.parameters()).device
        output = self.forward(tensor.to(target))
        return JevOutput(
            archaeological=float(output["archaeological"][0].cpu()),
            modern=float(output["modern"][0].cpu()),
            natural=float(output["natural"][0].cpu()),
            type_probs=tuple(
                float(value) for value in torch.softmax(output["type"][0], dim=0).cpu()
            ),
            boundary_probs=tuple(
                float(value) for value in torch.softmax(output["boundary"][0], dim=0).cpu()
            ),
            uncertainty=float(output["uncertainty"][0].cpu()),
        )


@dataclass(slots=True)
class QuantizedMicroJev:
    """Fixed-point export; all forward arithmetic is integer until the LUT."""

    x_scale: float
    h_scale: float
    w1: np.ndarray
    b1: np.ndarray
    w1_scale: float
    head_w: dict[str, np.ndarray]
    head_b: dict[str, np.ndarray]
    head_scale: dict[str, float]
    out_scale: dict[str, float]
    lut: np.ndarray
    spec: FeatureSpec
    metadata: dict[str, Any]
    calibration_lut: dict[str, np.ndarray] | None = None

    @classmethod
    def from_model(
        cls,
        model: MicroJev,
        spec: FeatureSpec,
        calibration: np.ndarray,
        *,
        temperature: float = 1.0,
        metadata: dict[str, Any] | None = None,
        probability_lut: dict[str, np.ndarray] | None = None,
    ) -> QuantizedMicroJev:
        model.eval()
        sequence = torch.from_numpy(np.asarray(calibration, dtype=np.float32))
        with torch.no_grad():
            output = model(sequence)
            max(float(output["hidden"].abs().max()), 1e-6)
            state = torch.zeros(sequence.shape[0], model.hidden)
            hidden_max = 1e-6
            for step in range(STEPS):
                hidden = F.relu(model.fc1(torch.cat([sequence[:, step], state], dim=1)))
                hidden_max = max(hidden_max, float(hidden.abs().max()))
                state = hidden[:, : model.hidden]
        x_scale = 1.0 / 127.0
        h_scale = hidden_max / 127.0

        def qweight(weight: torch.Tensor) -> tuple[np.ndarray, float]:
            values = weight.detach().cpu().numpy()
            scale = max(float(np.abs(values).max()), 1e-8) / 127.0
            return np.rint(values / scale).clip(-127, 127).astype(np.int8), scale

        w1, w1_scale = qweight(model.fc1.weight)
        b1 = np.rint(model.fc1.bias.detach().cpu().numpy() / (x_scale * w1_scale)).astype(np.int64)
        head_names = ("arch", "modern", "natural", "type", "boundary", "uncertainty")
        layers = {
            "arch": model.head_arch,
            "modern": model.head_modern,
            "natural": model.head_natural,
            "type": model.head_type,
            "boundary": model.head_boundary,
            "uncertainty": model.head_uncertainty,
        }
        head_w: dict[str, np.ndarray] = {}
        head_b: dict[str, np.ndarray] = {}
        head_scale: dict[str, float] = {}
        for name in head_names:
            layer = layers[name]
            weight, scale = qweight(layer.weight)
            head_w[name] = weight
            head_scale[name] = scale
            head_b[name] = np.rint(layer.bias.detach().cpu().numpy() / (h_scale * scale)).astype(
                np.int64
            )

        logits = np.arange(-128, 128, dtype=np.float32) / 127.0 * LOGIT_SCALE
        lut = (
            np.rint(255.0 / (1.0 + np.exp(-logits / max(temperature, 1e-3))))
            .clip(0, 255)
            .astype(np.uint8)
        )
        calibrated = (
            {
                name: np.asarray(values, dtype=np.uint8).clip(0, 255)
                for name, values in probability_lut.items()
            }
            if probability_lut is not None
            else None
        )
        if calibrated is not None:
            for values in calibrated.values():
                if values.shape != (256,):
                    msg = "probability_lut entries must have shape (256,)"
                    raise ValueError(msg)
        packet = cls(
            x_scale=x_scale,
            h_scale=h_scale,
            w1=w1,
            b1=b1,
            w1_scale=w1_scale,
            head_w=head_w,
            head_b=head_b,
            head_scale=head_scale,
            out_scale=dict.fromkeys(head_names, 1.0),
            lut=lut,
            spec=spec,
            metadata=metadata or {},
            calibration_lut=calibrated,
        )
        # The integer accumulators have their own scale; deriving the LUT
        # index scale from float logits sends almost every value to saturation.
        integer_logits = packet.fixed_logits_np(spec.quantize(np.asarray(calibration)))
        packet.out_scale = {
            name: max(float(np.abs(values).max()), 1.0) / 127.0
            for name, values in integer_logits.items()
        }
        # Quantized hidden/weights shift the typed head logits. Correct the
        # per-class bias on the calibration set so argmax classes survive
        # export; the Noul heads remain calibrated by the LUT.
        with torch.no_grad():
            for name in ("type", "boundary"):
                float_logits = layers[name](output["hidden"]).cpu().numpy()
                actual = integer_logits[name].astype(np.float64) * (h_scale * head_scale[name])
                residual = (float_logits - actual).mean(axis=0)
                packet.head_b[name] += np.rint(
                    residual / max(h_scale * head_scale[name], 1e-8)
                ).astype(np.int64)
        return packet

    def fixed_logits_np(self, x: np.ndarray) -> dict[str, np.ndarray]:
        state = np.zeros((x.shape[0], HIDDEN), dtype=np.int64)
        last_hidden = np.zeros((x.shape[0], 64), dtype=np.int64)
        for step in range(STEPS):
            combined = np.concatenate([x[:, step].astype(np.int64), state], axis=1)
            acc = combined @ self.w1.T.astype(np.int64) + self.b1[None, :]
            hidden = np.maximum(acc, 0)
            hidden_q = np.rint(hidden * self.x_scale * self.w1_scale / self.h_scale)
            hidden_q = hidden_q.astype(np.int64).clip(-127, 127)
            last_hidden = hidden_q
            state = hidden_q[:, :HIDDEN]
        logits: dict[str, np.ndarray] = {}
        for name, weight in self.head_w.items():
            acc = last_hidden @ weight.T.astype(np.int64) + self.head_b[name][None, :]
            logits[name] = acc
        return logits

    def fixed_logits_torch(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Torch integer path used only for parity/profiling."""
        state = torch.zeros(x.shape[0], HIDDEN, dtype=torch.int64, device=x.device)
        last_hidden = torch.zeros(x.shape[0], 64, dtype=torch.int64, device=x.device)
        w1 = torch.from_numpy(self.w1).to(x.device).long()
        b1 = torch.from_numpy(self.b1).to(x.device).long()
        for step in range(STEPS):
            combined = torch.cat([x[:, step].long(), state], dim=1)
            acc = combined @ w1.T + b1[None, :]
            hidden = torch.clamp(acc, min=0)
            hidden_q = torch.round(hidden * self.x_scale * self.w1_scale / self.h_scale)
            last_hidden = hidden_q.long().clamp(-127, 127)
            state = last_hidden[:, :HIDDEN]
        output: dict[str, torch.Tensor] = {}
        for name, weight in self.head_w.items():
            acc = (
                last_hidden @ torch.from_numpy(weight).to(x.device).long().T
                + torch.from_numpy(self.head_b[name]).to(x.device).long()[None, :]
            )
            output[name] = acc
        return output

    def probabilities_from_logits(self, logits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Apply the 256-byte sigmoid LUT to quantized logits."""
        output: dict[str, np.ndarray] = {}
        for name, values in logits.items():
            scale = self.out_scale[name]
            q = np.rint(values / scale).clip(-128, 127).astype(np.int16) + 128
            if name in {"type", "boundary"}:
                # Softmax on the logit scale; typed heads have >1 channel.
                output[name] = values.astype(np.float64)
            else:
                table = (
                    self.calibration_lut.get(name, self.lut)
                    if self.calibration_lut is not None
                    else self.lut
                )
                output[name] = table[q].astype(np.float32) / 255.0
        return output

    def predict_np(self, sequence: np.ndarray) -> JevOutput:
        x = self.spec.quantize(np.asarray(sequence)[None])
        logits = self.fixed_logits_np(x)
        probs = self.probabilities_from_logits(logits)
        type_logits = logits["type"][0]
        boundary_logits = logits["boundary"][0]
        type_probs = torch.softmax(torch.from_numpy(type_logits).float(), dim=0).numpy()
        boundary_probs = torch.softmax(torch.from_numpy(boundary_logits).float(), dim=0).numpy()
        return JevOutput(
            archaeological=float(probs["arch"].ravel()[0]),
            modern=float(probs["modern"].ravel()[0]),
            natural=float(probs["natural"].ravel()[0]),
            type_probs=tuple(float(value) for value in type_probs),
            boundary_probs=tuple(float(value) for value in boundary_probs),
            uncertainty=float(probs["uncertainty"].ravel()[0]),
        )

    def save(self, path: Path) -> Path:
        """Pack into a compact, versioned ``.npz`` (<100 KB expected)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "magic": PACK_MAGIC.decode("ascii"),
            "x_scale": self.x_scale,
            "h_scale": self.h_scale,
            "w1_scale": self.w1_scale,
            "head_scale": self.head_scale,
            "out_scale": self.out_scale,
            "metadata": self.metadata,
            "spec": {"names": self.spec.names, "low": self.spec.low, "high": self.spec.high},
        }
        with path.open("wb") as handle:
            arrays: dict[str, np.ndarray] = {
                "header": np.asarray(json.dumps(header, sort_keys=True)),
                "w1": self.w1,
                "b1": self.b1,
                "lut": self.lut,
            }
            arrays.update({f"head_w_{name}": value for name, value in self.head_w.items()})
            arrays.update({f"head_b_{name}": value for name, value in self.head_b.items()})
            if self.calibration_lut is not None:
                arrays.update(
                    {f"cal_{name}": value for name, value in self.calibration_lut.items()}
                )
            np.savez_compressed(handle, **arrays, allow_pickle=False)
        return path

    @classmethod
    def load(cls, path: Path) -> QuantizedMicroJev:
        with np.load(path) as data:
            header = json.loads(str(data["header"].item()))
            spec_data = header["spec"]
            spec = FeatureSpec(
                tuple(spec_data["names"]), tuple(spec_data["low"]), tuple(spec_data["high"])
            )
            head_w = {
                name: data[f"head_w_{name}"]
                for name in ("arch", "modern", "natural", "type", "boundary", "uncertainty")
            }
            head_b = {
                name: data[f"head_b_{name}"]
                for name in ("arch", "modern", "natural", "type", "boundary", "uncertainty")
            }
            calibration_lut = {
                name: data[f"cal_{name}"]
                for name in ("arch", "modern", "natural")
                if f"cal_{name}" in data
            }
            return cls(
                x_scale=float(header["x_scale"]),
                h_scale=float(header["h_scale"]),
                w1=data["w1"],
                b1=data["b1"],
                w1_scale=float(header["w1_scale"]),
                head_w=head_w,
                head_b=head_b,
                head_scale={key: float(value) for key, value in header["head_scale"].items()},
                out_scale={key: float(value) for key, value in header["out_scale"].items()},
                lut=data["lut"],
                spec=spec,
                metadata=header.get("metadata", {}),
                calibration_lut=calibration_lut or None,
            )


def decision_policy(
    output: JevOutput,
    *,
    accept_arch: float = 0.70,
    max_modern: float = 0.20,
    max_uncertainty: float = 0.30,
) -> str:
    """Return ``accept``, ``escalate`` or ``reject``."""
    if output.archaeological < 0.30 or output.archaeological > 0.70:
        if (
            output.archaeological >= accept_arch
            and output.modern <= max_modern
            and output.uncertainty <= max_uncertainty
            and output.boundary_index >= 2
        ):
            return "accept"
        if output.archaeological <= 0.30:
            return "reject"
        return "escalate"
    return "escalate"


def deterministic_floor(
    *,
    area_m2: float,
    aspect: float,
    inside_aoi: bool = True,
) -> str | None:
    """Cheap pre-model rejection; return a reason or ``None``."""
    if not inside_aoi:
        return "outside_aoi"
    if area_m2 < 3.0:
        return "area_lt_3m2"
    if aspect > 12.0:
        return "aspect_gt_12"
    return None


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, *, bins: int = 15
) -> float:
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), 0.0, 1.0)
    targets = np.asarray(labels, dtype=np.float64)
    if len(probs) == 0:
        return float("nan")
    order = np.argsort(probs)
    chunks = np.array_split(order, min(bins, len(probs)))
    total = 0.0
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        total += (len(chunk) / len(probs)) * abs(
            float(probs[chunk].mean()) - float(targets[chunk].mean())
        )
    return total


def brier(probabilities: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((np.asarray(probabilities) - np.asarray(labels)) ** 2))


def _train_loss(output: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    arch = batch["arch"].float()
    modern = batch["modern"].float()
    natural = batch["natural"].float()
    type_target = batch["type"].long()
    boundary_target = batch["boundary"].long()
    uncertainty_target = batch["uncertainty"].float()
    teacher_arch = batch["teacher_arch"].float()
    teacher_modern = batch["teacher_modern"].float()
    teacher_natural = batch["teacher_natural"].float()

    def balanced_bce(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        frequency = target.mean().clamp(1e-4, 1.0 - 1e-4)
        positive_weight = (1.0 / frequency).clamp(1.0, 5.0)
        negative_weight = (1.0 / (1.0 - frequency)).clamp(1.0, 5.0)
        weight = torch.where(target > 0.5, positive_weight, negative_weight)
        return F.binary_cross_entropy(prediction, target, weight=weight)

    bce = (
        balanced_bce(output["archaeological"], arch)
        + balanced_bce(output["modern"], modern)
        + balanced_bce(output["natural"], natural)
    ) / 3.0
    type_ce = F.cross_entropy(output["type"], type_target)
    boundary_ce = F.cross_entropy(output["boundary"], boundary_target)
    uncertainty_bce = F.binary_cross_entropy(output["uncertainty"], uncertainty_target)
    brier = (
        (output["archaeological"] - teacher_arch) ** 2
        + (output["modern"] - teacher_modern) ** 2
        + (output["natural"] - teacher_natural) ** 2
    ).mean() / 3.0
    kl = (
        F.binary_cross_entropy(output["archaeological"], teacher_arch)
        + F.binary_cross_entropy(output["modern"], teacher_modern)
        + F.binary_cross_entropy(output["natural"], teacher_natural)
    ) / 3.0
    return (
        0.5 * bce
        + 0.2 * type_ce
        + 0.1 * boundary_ce
        + 0.1 * brier
        + 0.1 * kl
        + 0.1 * uncertainty_bce
    )
