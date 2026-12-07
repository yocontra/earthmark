#!/usr/bin/env python
"""Average two compatible small-structure checkpoints into a model soup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.5, help="weight on checkpoint A")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    alpha = float(args.alpha)
    a = torch.load(args.a, map_location="cpu", weights_only=False)
    b = torch.load(args.b, map_location="cpu", weights_only=False)
    state_a = a["model"]
    state_b = b["model"]
    if set(state_a) != set(state_b):
        msg = "checkpoint state dictionaries have different keys"
        raise ValueError(msg)
    soup = {
        key: (alpha * state_a[key].float() + (1.0 - alpha) * state_b[key].float()).to(
            state_a[key].dtype
        )
        for key in state_a
    }
    payload = dict(a)
    payload["model"] = soup
    payload["config"] = dict(a.get("config", {}))
    payload["config"]["soup"] = {
        "a": str(args.a),
        "b": str(args.b),
        "alpha": alpha,
    }
    payload["selection"] = "model_soup"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    print(json.dumps({"out": str(args.out), "alpha": alpha, "keys": len(soup)}))


if __name__ == "__main__":
    main()
