"""Verify a registered checkpoint and run BevNet on one synthetic CPU input."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from bordereye.ml.bev.core.inference import load_bevnet_checkpoint


def main():
    root = Path(__file__).resolve().parents[1]
    registry = json.loads((root / "models/registry.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", choices=[item["file"] for item in registry],
                        default="models/bevnet-wisar3d-18ch-finetuned.pt",
                        help="repository-relative checkpoint path")
    args = parser.parse_args()
    row = next(item for item in registry if item["file"] == args.weights)
    path = root / row["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["expected_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {path.name}. Run git lfs pull.")
    model, _, _, channels = load_bevnet_checkpoint(path, torch.device("cpu"))
    model.eval()
    with torch.inference_mode():
        heatmap, boxes, mask = model(torch.zeros(1, len(channels), 64, 64))
    print(f"{len(channels)} input channels, {heatmap.shape[1]} classes")
    print(f"Heatmap {tuple(heatmap.shape)}, box regression {tuple(boxes.shape)}, mask {tuple(mask.shape)}")


if __name__ == "__main__":
    main()
