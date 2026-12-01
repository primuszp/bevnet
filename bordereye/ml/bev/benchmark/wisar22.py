"""WiSAR22 metric kernel; historical local protocol, pending upstream parity audit."""
from __future__ import annotations
import math
import numpy as np
from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES

DISTANCE_THRESHOLDS_M = {
    "Vehicle": (0.19, 0.95, 1.72), "Mattress": (0.08, 0.38, 0.69),
    "Ball": (0.03, 0.13, 0.23), "Gazebo": (0.29, 1.44, 2.59),
    "Canopy": (0.32, 1.60, 2.88), "Chair": (0.05, 0.24, 0.43),
    "Small_table": (0.06, 0.29, 0.52), "Big_table": (0.08, 0.41, 0.73),
    "Tripod_pipe": (0.06, 0.29, 0.52), "Barrel": (0.05, 0.26, 0.47),
    "Tent": (0.21, 1.07, 1.92), "Box": (0.05, 0.23, 0.41),
    "Drone_case": (0.07, 0.36, 0.64), "Small_bin": (0.03, 0.16, 0.29),
    "Ramp": (0.07, 0.34, 0.62), "Sitting_person": (0.06, 0.31, 0.57),
    "Standing_person": (0.05, 0.25, 0.45), "Cone": (0.01, 0.06, 0.11),
    "Flag": (0.06, 0.31, 0.56), "Pipe": (0.02, 0.10, 0.17),
    "Porta_potty": (0.11, 0.57, 1.02), "Play_tunnel": (0.03, 0.17, 0.30),
}
PI_ORIENTATION_NAMES = {
    "Mattress", "Gazebo", "Canopy", "Small_table", "Big_table", "Box",
    "Drone_case", "Pipe", "Play_tunnel",
}
NO_ORIENTATION_NAMES = {"Ball", "Barrel", "Small_bin", "Cone", "Flag"}
MIN_RECALL, MIN_PRECISION, MEAN_AP_WEIGHT = 0.1, 0.1, 3

def _yaw_error(pred: float, gt: float, period: float) -> float:
    return abs((pred - gt + period / 2.0) % period - period / 2.0)


def _scale_error(pred: np.ndarray, gt: np.ndarray) -> float:
    # Boxes are [x, y, z, length, width, height, yaw].  Aligned 3-D scale IoU.
    intersection = float(np.prod(np.minimum(pred[3:6], gt[3:6])))
    union = float(np.prod(pred[3:6]) + np.prod(gt[3:6]) - intersection)
    return 1.0 - intersection / union if union > 0 else 1.0


def _metric_arrays(gt_by_frame, predictions, threshold: float, *, quality: bool, class_name: str):
    """Official greedy score-order matching and 101-bin interpolation."""
    npos = sum(len(items) for items in gt_by_frame.values())
    if npos == 0:
        zero = np.zeros(101, np.float64)
        one = np.ones(101, np.float64)
        return zero, zero, zero, one, one, one
    tp, fp, conf = [], [], []
    match_conf, trans, scale, orient = [], [], [], []
    taken: set[tuple[str, int]] = set()
    for pred in sorted(predictions, key=lambda item: item["score"], reverse=True):
        frame = pred["frame"]
        candidates = gt_by_frame.get(frame, ())
        best_index, best_distance = None, float("inf")
        for index, gt in enumerate(candidates):
            if (frame, index) in taken:
                continue
            distance = math.hypot(float(gt[0]) - pred["cx"], float(gt[1]) - pred["cy"])
            if distance < best_distance:
                best_index, best_distance = index, distance
        conf.append(pred["score"])
        if best_index is None or best_distance >= threshold:
            tp.append(0)
            fp.append(1)
            continue
        taken.add((frame, best_index))
        tp.append(1)
        fp.append(0)
        if quality:
            gt = candidates[best_index]
            pred_box = np.array([pred["cx"], pred["cy"], pred["z"], pred["length"], pred["width"], pred["height"], pred["yaw_rad"]], np.float64)
            match_conf.append(pred["score"])
            trans.append(best_distance)
            scale.append(_scale_error(pred_box, gt))
            period = math.pi if class_name in PI_ORIENTATION_NAMES else 2.0 * math.pi
            orient.append(_yaw_error(float(pred_box[6]), float(gt[6]), period))
    if not tp:
        zero, one = np.zeros(101, np.float64), np.ones(101, np.float64)
        return zero, zero, zero, one, one, one
    tp, fp, conf = np.cumsum(tp, dtype=float), np.cumsum(fp, dtype=float), np.asarray(conf, np.float64)
    recall_raw, precision_raw = tp / npos, tp / (tp + fp)
    recall = np.linspace(0.0, 1.0, 101)
    precision = np.interp(recall, recall_raw, precision_raw, right=0.0)
    confidence = np.interp(recall, recall_raw, conf, right=0.0)
    if not quality or not match_conf:
        one = np.ones(101, np.float64)
        return recall, precision, confidence, one, one, one
    match_conf = np.asarray(match_conf, np.float64)

    def align(values):
        cumulative = np.cumsum(values, dtype=float) / np.arange(1, len(values) + 1)
        return np.interp(confidence[::-1], match_conf[::-1], cumulative[::-1])[::-1]
    return recall, precision, confidence, align(np.asarray(trans)), align(np.asarray(scale)), align(np.asarray(orient))


def _ap(precision: np.ndarray) -> float:
    values = precision[round(100 * MIN_RECALL) + 1:] - MIN_PRECISION
    return float(np.maximum(values, 0.0).mean() / (1.0 - MIN_PRECISION))


def _tp_error(values: np.ndarray, confidence: np.ndarray) -> float:
    first = round(100 * MIN_RECALL) + 1
    non_zero = np.nonzero(confidence)[0]
    last = int(non_zero[-1]) if len(non_zero) else 0
    return 1.0 if last < first else float(values[first:last + 1].mean())


def evaluate_predictions(gt, predictions) -> dict:
    """Evaluate class -> frame -> [x,y,z,l,w,h,yaw] GT and class -> row lists.

    Pure calculation: no filesystem, inference, fitting or global argv changes.
    Caller must supply all 22 classes and an explicit common frame universe.
    """
    if set(gt) != set(WISAR3D_CLASSES) or set(predictions) != set(WISAR3D_CLASSES):
        raise ValueError("Expected exactly the 22 WiSAR classes")
    frames = set(gt[WISAR3D_CLASSES[0]])
    if not frames or any(set(v) != frames for v in gt.values()):
        raise ValueError("GT requires a nonempty common frame manifest")
    if any(row["frame"] not in frames for rows in predictions.values() for row in rows):
        raise ValueError("Prediction outside the evaluation frame manifest")
    per_class, ap_values, ate_values, ase_values, aoe_values = {}, [], [], [], []
    for name in WISAR3D_CLASSES:
        ap_thresholds = []
        for threshold in DISTANCE_THRESHOLDS_M[name]:
            _, precision, _, _, _, _ = _metric_arrays(gt[name], predictions[name], threshold, quality=False, class_name=name)
            ap_thresholds.append(_ap(precision))
        tp_threshold = DISTANCE_THRESHOLDS_M[name][1]
        _, _, confidence, trans, scale, orient = _metric_arrays(gt[name], predictions[name], tp_threshold, quality=True, class_name=name)
        row = {
            "ap": float(np.mean(ap_thresholds)), "ap_per_threshold": ap_thresholds,
            "ate": _tp_error(trans, confidence), "ase": _tp_error(scale, confidence),
            "aoe": None if name in NO_ORIENTATION_NAMES else _tp_error(orient, confidence),
            "gt": int(sum(len(value) for value in gt[name].values())), "predictions": len(predictions[name]),
        }
        per_class[name] = row
        ap_values.append(row["ap"])
        ate_values.append(row["ate"])
        ase_values.append(row["ase"])
        if row["aoe"] is not None:
            aoe_values.append(row["aoe"])
    m_ap, m_ate, m_ase, m_aoe = map(float, (np.mean(ap_values), np.mean(ate_values), np.mean(ase_values), np.mean(aoe_values)))
    nds = (MEAN_AP_WEIGHT * m_ap + max(0.0, 1 - m_ate) + max(0.0, 1 - m_ase) + max(0.0, 1 - m_aoe)) / (MEAN_AP_WEIGHT + 3)
    result = {"definition": "Official WiSAR3D nuScenes-derived quality metrics", "frames": len(next(iter(gt.values()), {})), "mAP": m_ap, "mATE": m_ate, "mASE": m_ase, "mAOE_rad": m_aoe, "mAOE_deg": float(np.degrees(m_aoe)), "NDS": float(nds), "per_class": per_class}
    return result
