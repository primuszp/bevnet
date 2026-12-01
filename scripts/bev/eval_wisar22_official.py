"""Evaluate a 22-class BorderEye BEV checkpoint on the official WiSAR3D test split.

Runs sliding-window inference, class-aware rotated NMS, and the official
WiSAR3D class-specific center-distance AP calculation. The untouched ``test``
tiles must correspond one-to-one with official WiSAR3D frames.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from bordereye.geometry import polygon_iou
from bordereye.ml.bev.core.inference import (
    load_bevnet_checkpoint,
    run_sliding_window,
)
from bordereye.ml.bev.core.metrics import wisar_official_vehicle_ap as official_ap
from bordereye.ml.bev.core.normalization import validate_norm_config
from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES
from bordereye.ml.bev.evaluation import load_tile

from bordereye.ml.bev.benchmark.wisar22 import DISTANCE_THRESHOLDS_M


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--nms-iou", type=float, default=0.20)
    parser.add_argument(
        "--score-mode",
        choices=("hm", "hm_seg_center", "hm_seg_obb", "hm_seg_center_obb"),
        default="hm",
        help="detection ranking score; default preserves the historical evaluator",
    )
    parser.add_argument(
        "--postprocess-config", type=Path,
        help="accepted class_score_spec/class_nms_iou calibration JSON",
    )
    parser.add_argument("--win", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--infer-batch-size", type=int, default=1)
    parser.add_argument("--max-boxes-per-frame", type=int, default=500)
    parser.add_argument("--start-index", type=int, default=0,
                        help="zero-based first test frame (for disjoint evaluation shards)")
    parser.add_argument("--max-tiles", type=int, default=0)
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--center-correction", type=Path,
                        help="validation-fitted class translations in world metres")
    return parser.parse_args()


def class_aware_nms(
    detections: list[dict], threshold: float | dict[str, float],
    max_items: int | None = None,
) -> list[dict]:
    """Exact class-aware NMS, optionally stopping at the global score prefix."""
    kept: list[dict] = []
    limit = int(max_items) if max_items is not None else len(detections)
    accepted_verts: list[list[np.ndarray]] = [[] for _ in WISAR3D_CLASSES]
    accepted_circles = np.empty((len(WISAR3D_CLASSES), max(limit, 1), 3), np.float64)
    accepted_counts = np.zeros(len(WISAR3D_CLASSES), np.int64)
    radius_slack = 1e-9
    for detection in sorted(detections, key=lambda row: row["score"], reverse=True):
        verts = np.asarray(detection["verts"], np.float64)
        center = verts.mean(axis=0)
        radius = float(np.sqrt(((verts - center) ** 2).sum(axis=1).max()))
        class_id = int(detection["class_id"])
        count = int(accepted_counts[class_id])
        circles = accepted_circles[class_id, :count]
        if count:
            distances = np.hypot(center[0] - circles[:, 0], center[1] - circles[:, 1])
            limits = (radius + circles[:, 2]) * (1.0 + radius_slack) + radius_slack
            overlap_candidates = np.flatnonzero(distances <= limits)
        else:
            overlap_candidates = ()
        class_threshold = (
            float(threshold[WISAR3D_CLASSES[class_id]])
            if isinstance(threshold, dict) else float(threshold)
        )
        if any(
            polygon_iou(verts, accepted_verts[class_id][int(index)]) > class_threshold
            for index in overlap_candidates
        ):
            continue
        kept.append(detection)
        accepted_verts[class_id].append(verts)
        accepted_circles[class_id, count] = (float(center[0]), float(center[1]), radius)
        accepted_counts[class_id] += 1
        # Input is globally score-sorted, so lower-ranked candidates cannot
        # enter the requested output prefix once it is full.
        if max_items is not None and len(kept) >= max_items:
            break
    return kept


def calibrated_score(detection: dict, spec: str) -> float:
    """Apply a validation-selected score while preserving the raw v8 outputs."""
    if spec == "hm":
        return float(detection["hm_score"])
    if spec.startswith("obb_"):
        floor = float(spec.removeprefix("obb_"))
        return float(detection["hm_score"]) * (
            floor + (1.0 - floor) * float(detection["seg_obb_support"])
        )
    raise ValueError(f"unsupported calibrated score spec: {spec}")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    center_shifts = {}
    if args.center_correction:
        center_shifts = json.loads(args.center_correction.read_text())['class_shift_xy_m']
        for name, shift in center_shifts.items():
            if name not in WISAR3D_CLASSES or len(shift) != 2 or not np.isfinite(shift).all():
                raise ValueError('Invalid centre correction')
    class_score_spec = None
    nms_threshold: float | dict[str, float] = args.nms_iou
    if args.postprocess_config:
        calibration = json.loads(args.postprocess_config.read_text(encoding="utf-8"))
        selected = calibration.get("accepted") or calibration
        class_score_spec = {
            name: str(selected["class_score_spec"][name]) for name in WISAR3D_CLASSES
        }
        nms_threshold = {
            name: float(selected["class_nms_iou"][name]) for name in WISAR3D_CLASSES
        }
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, checkpoint, scales, channel_names = load_bevnet_checkpoint(args.weights, device)
    num_classes = int(checkpoint.get("args", {}).get("num_classes", 1))
    if num_classes != len(WISAR3D_CLASSES):
        raise ValueError(f"expected 22-class checkpoint, got num_classes={num_classes}")
    norm = validate_norm_config(checkpoint.get("norm_config", {"mode": "legacy_tile_percentile"}))
    if args.split == "validation":
        names = checkpoint.get("val_tiles")
        if not names or set(names) & set(checkpoint.get("train_tiles", [])):
            raise ValueError("checkpoint must contain disjoint train/validation tile manifests")
        if any(Path(name).name != name for name in names):
            raise ValueError("validation manifest must contain filenames only")
        paths = sorted(args.dataset_dir / "train" / name for name in names)
        if any(not path.is_file() for path in paths):
            raise FileNotFoundError("missing validation tile")
    else:
        paths = sorted((args.dataset_dir / "test").glob("wisar_*.npz"))
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    paths = paths[args.start_index:]
    if args.max_tiles:
        paths = paths[:args.max_tiles]
    if not paths:
        raise FileNotFoundError(f"no test tiles under {args.dataset_dir / 'test'}")

    ground_truth = {name: {} for name in WISAR3D_CLASSES}
    predictions = {name: [] for name in WISAR3D_CLASSES}
    prediction_rows = []
    start = time.time()
    for index, path in enumerate(paths, 1):
        channels, _names, origin, cell, boxes, *_ = load_tile(
            path, scales, channel_names, norm, "valid")
        with np.load(path, allow_pickle=False) as data:
            frame = str(data["source_frame"]).zfill(6)
            classes = np.asarray(data["box_classes"], np.int64)
        for class_id, name in enumerate(WISAR3D_CLASSES):
            ground_truth[name][frame] = np.asarray(
                boxes[classes == class_id, :2], np.float64).reshape(-1, 2)
        detections, _, _ = run_sliding_window(
            model, channels, device, cell=cell, win=args.win, overlap=args.overlap,
            conf=args.conf, score_mode=("hm" if class_score_spec else args.score_mode), amp=False,
            batch_size=args.infer_batch_size, origin=origin,
            # v3 and older checkpoints used doubled yaw for all classes.
            # Only new checkpoints bearing this explicit contract are decoded
            # with WiSAR's class-aware official convention.
            orientation_source=(
                "wisar" if checkpoint.get("orientation_encoding") == "wisar_class_aware_v1"
                else "generic"
            ),
        )
        if class_score_spec:
            for row in detections:
                row["score"] = calibrated_score(
                    row, class_score_spec[WISAR3D_CLASSES[row["class_id"]]])
        detections = [row for row in detections if row["score"] >= args.conf]
        detections = class_aware_nms(
            detections, nms_threshold, max_items=args.max_boxes_per_frame,
        )[:args.max_boxes_per_frame]
        for detection in detections:
            name = WISAR3D_CLASSES[detection["class_id"]]
            # A class-wide translation preserves within-class NMS overlaps.
            shift = center_shifts.get(name, (0.0, 0.0))
            detection['cx'] += shift[0]
            detection['cy'] += shift[1]
            row = (frame, float(detection["score"]), float(detection["cx"]), float(detection["cy"]))
            predictions[name].append(row)
            prediction_rows.append({
                "frame": frame, "class": name, "class_id": detection["class_id"],
                "score": row[1], "cx": row[2], "cy": row[3],
                "z": float(detection["z"]), "length": float(detection["L"]),
                "width": float(detection["W"]), "height": float(detection["height"]),
                "yaw_rad": float(detection["th"]),
            })
        if index == 1 or index % 25 == 0 or index == len(paths):
            print(f"[{index}/{len(paths)}] predictions={len(prediction_rows)} elapsed={time.time()-start:.1f}s", flush=True)

    per_class = {}
    for name in WISAR3D_CLASSES:
        ranked = sorted(predictions[name], key=lambda row: row[1], reverse=True)
        threshold_rows = [official_ap(ground_truth[name], ranked, value)
                          for value in DISTANCE_THRESHOLDS_M[name]]
        per_class[name] = {
            "gt": int(sum(len(value) for value in ground_truth[name].values())),
            "predictions": len(ranked),
            "distance_thresholds_m": list(DISTANCE_THRESHOLDS_M[name]),
            "per_threshold": threshold_rows,
            "ap": float(np.mean([row["ap"] for row in threshold_rows])),
        }
    result = {
        "definition": "Official WiSAR3D class-specific center-distance AP",
        "split": args.split,
        "center_correction": str(args.center_correction) if args.center_correction else None,
        "tile_names": [path.name for path in paths],
        "checkpoint": str(args.weights.resolve()), "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "frames": len(paths), "confidence_floor": args.conf, "nms_iou": nms_threshold,
        "score_mode": ("classwise_calibrated" if class_score_spec else args.score_mode),
        "postprocess_config": (
            str(args.postprocess_config.resolve()) if args.postprocess_config else None),
        "max_boxes_per_frame": args.max_boxes_per_frame,
        "mAP": float(np.mean([row["ap"] for row in per_class.values()])),
        "per_class": per_class, "elapsed_seconds": time.time() - start,
    }
    (args.out_dir / "wisar22_official_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    with (args.out_dir / "wisar22_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in prediction_rows:
            stream.write(json.dumps(row) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
