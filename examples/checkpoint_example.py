"""Verify the fine-tuned checkpoint and run BevNet on one synthetic CPU input."""
import hashlib
import json
from pathlib import Path

import torch

from bordereye.ml.bev.core.inference import load_bevnet_checkpoint


def main():
    root = Path(__file__).resolve().parents[1]
    registry = json.loads((root / "models/registry.json").read_text(encoding="utf-8"))
    row = next(item for item in registry if item["id"] == "seed3102_finetune20")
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
